//! Transcribe audio using Qwen3-ASR.
//!
//! Usage:
//!   cargo run --release --example transcribe [model_dir] <audio_path> [--language LANG]
//!       [--context "free text"] [--keywords a,b,c] [--keywords-file terms.txt] [--max-keywords N]
//!       [--rep-penalty 1.05] [--max-tokens-per-sec 6] [--max-tokens N] [--unguarded]
//!
//! Context biasing: names, product names and domain terms given via --context/--keywords are
//! placed in the prompt's system turn (as the official qwen-asr toolkit does), steering the
//! model towards those spellings. --keywords-file takes one term per line ('#' comments and a
//! trailing tab-separated count are ignored); the first --max-keywords (default 50) are used.
//!
//! Decoding guards (on by default, see `SamplingConfig`): a repetition penalty against loops and a
//! token budget proportional to the audio length against hallucinated text on non-speech audio.
//! --unguarded turns both off; --rep-penalty 1.0 / --max-tokens-per-sec 0 turn one off.
//!
//! Model path resolution:
//!   1. Command line argument (e.g. ~/.OminiX/models/qwen3-asr-0.6b)
//!   2. QWEN3_ASR_MODEL_PATH environment variable
//!   3. ~/.OminiX/models/qwen3-asr-1.7b
//!
//! Supports: WAV, FLAC, MP3, M4A, OGG (non-WAV requires ffmpeg)

use qwen3_asr_mlx::{Qwen3ASR, SamplingConfig, default_model_path};
use qwen3_asr_mlx::audio;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut model_dir = None;
    let mut audio_path = None;
    let mut language = "Chinese".to_string();
    let mut context: Option<String> = None;
    let mut keywords: Vec<String> = Vec::new();
    let mut max_keywords = 50usize;
    let mut config = SamplingConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rep-penalty" => {
                i += 1;
                if i < args.len() {
                    config.repetition_penalty = args[i].parse().unwrap_or(config.repetition_penalty);
                }
            }
            "--max-tokens-per-sec" => {
                i += 1;
                if i < args.len() {
                    config.max_tokens_per_second = args[i].parse().unwrap_or(config.max_tokens_per_second);
                }
            }
            "--max-tokens" => {
                i += 1;
                if i < args.len() {
                    config.max_tokens = args[i].parse().unwrap_or(config.max_tokens);
                }
            }
            "--unguarded" => {
                config = SamplingConfig::unguarded();
            }
            "--language" | "--lang" | "-l" => {
                i += 1;
                if i < args.len() {
                    language = args[i].clone();
                }
            }
            "--context" | "-c" => {
                i += 1;
                if i < args.len() {
                    context = Some(args[i].clone());
                }
            }
            "--keywords" | "-k" => {
                i += 1;
                if i < args.len() {
                    keywords.extend(args[i].split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
                }
            }
            "--keywords-file" => {
                i += 1;
                if i < args.len() {
                    let text = std::fs::read_to_string(&args[i])
                        .unwrap_or_else(|e| { eprintln!("Cannot read {}: {}", args[i], e); std::process::exit(1) });
                    keywords.extend(
                        text.lines()
                            .map(|l| l.split('\t').next().unwrap_or("").trim().to_string())
                            .filter(|l| !l.is_empty() && !l.starts_with('#')),
                    );
                }
            }
            "--max-keywords" => {
                i += 1;
                if i < args.len() {
                    max_keywords = args[i].parse().unwrap_or(max_keywords);
                }
            }
            s if !s.starts_with("--") => {
                if audio_path.is_some() {
                    // ignore extra args
                } else if model_dir.is_some() {
                    audio_path = Some(std::path::PathBuf::from(s));
                } else {
                    if s.ends_with(".wav") || s.ends_with(".m4a") || s.ends_with(".mp3")
                        || s.ends_with(".flac") || s.ends_with(".ogg") || s.ends_with(".aac")
                    {
                        audio_path = Some(std::path::PathBuf::from(s));
                    } else {
                        model_dir = Some(std::path::PathBuf::from(s));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(default_model_path);
    let audio_path = audio_path.unwrap_or_else(|| {
        eprintln!("Usage: transcribe [model_dir] <audio.wav> [--language Chinese|English|...] [--context TEXT] [--keywords a,b,c] [--keywords-file FILE] [--rep-penalty F] [--max-tokens-per-sec F] [--max-tokens N] [--unguarded]\n");
        eprintln!("Examples:");
        eprintln!("  cargo run --release --example transcribe -- audio.wav");
        eprintln!("  cargo run --release --example transcribe -- ~/.OminiX/models/qwen3-asr-0.6b audio.wav");
        eprintln!("  cargo run --release --example transcribe -- audio.wav --language English");
        eprintln!("  cargo run --release --example transcribe -- talk.wav --keywords 具身智能,仓颉,vLLM");
        eprintln!("  cargo run --release --example transcribe -- talk.wav --keywords-file finetune/gosim_terms.txt --max-keywords 40");
        std::process::exit(1);
    });

    // Combine explicit context with keyword list (keywords appended as a sentence).
    if keywords.len() > max_keywords {
        keywords.truncate(max_keywords);
    }
    let kw_sentence = Qwen3ASR::keywords_prompt(&keywords, &language);
    let context: Option<String> = match (context, kw_sentence.is_empty()) {
        (Some(c), true) => Some(c),
        (Some(c), false) => Some(format!("{}\n{}", c.trim(), kw_sentence)),
        (None, false) => Some(kw_sentence),
        (None, true) => None,
    };
    if let Some(c) = &context {
        println!("Context ({} keywords): {}", keywords.len(), if c.chars().count() > 120 { format!("{}…", c.chars().take(120).collect::<String>()) } else { c.clone() });
    }

    println!("Loading model from {}...", model_dir.display());
    let start = Instant::now();
    let mut model = Qwen3ASR::load(&model_dir).expect("Failed to load model");
    println!("Model loaded in {:.2}s\n", start.elapsed().as_secs_f32());

    // Load audio (convert non-WAV formats via ffmpeg)
    let (samples, sample_rate) = load_audio(&audio_path);
    let duration_secs = samples.len() as f32 / sample_rate as f32;
    println!("Audio: {:.1}s ({} samples @ {}Hz)", duration_secs, samples.len(), sample_rate);

    // Resample to 16kHz
    let samples = audio::resample(&samples, sample_rate, 16000).expect("Resample failed");

    let start = Instant::now();
    let text = model.transcribe_samples_with_context_and_config(&samples, &language, context.as_deref(), &config)
        .expect("Transcription failed");
    let elapsed = start.elapsed().as_secs_f32();

    println!("\n=== Transcription ({:.2}s, {:.1}x realtime) ===", elapsed, duration_secs / elapsed);
    println!("{}", text);
}

/// Load audio from file. For non-WAV formats, convert via ffmpeg.
fn load_audio(path: &std::path::Path) -> (Vec<f32>, u32) {
    let ext = path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    if ext == "wav" {
        return audio::load_wav(path).expect("Failed to load WAV");
    }

    // Convert non-WAV to WAV using ffmpeg
    eprintln!("Converting {} to WAV via ffmpeg...", ext.to_uppercase());
    let tmp_wav = std::env::temp_dir().join(format!("qwen3_asr_{}.wav", std::process::id()));

    let status = std::process::Command::new("ffmpeg")
        .args([
            "-i", &path.to_string_lossy(),
            "-ar", "16000",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-y",
            &tmp_wav.to_string_lossy(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("Failed to run ffmpeg. Is ffmpeg installed?");

    if !status.success() {
        eprintln!("ffmpeg conversion failed");
        std::process::exit(1);
    }

    let result = audio::load_wav(&tmp_wav).expect("Failed to load converted WAV");
    let _ = std::fs::remove_file(&tmp_wav);
    result
}
