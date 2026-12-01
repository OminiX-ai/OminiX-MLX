//! Batch synthesis from a JSONL manifest: loads the model once, writes one WAV per item,
//! skips items whose output already exists (resumable), and never aborts on a single bad item.
//!
//! Manifest line: {"id":"ts00001","text":"...","speaker":"vivian","language":"chinese","seed":1,"speed":1.0}
//!
//!   batch_synthesize -m MODEL_DIR --manifest items.jsonl -o out_dir --log out_dir/log.jsonl [--shard 0 --shards 2]
use clap::Parser;
use serde::Deserialize;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use qwen3_tts_mlx::{normalize_audio, save_wav, SynthesizeOptions, Synthesizer};

#[derive(Parser)]
#[command(
    name = "qwen3-tts-batch",
    about = "Batch Qwen3-TTS synthesis from a JSONL manifest"
)]
struct Args {
    /// Path to the model directory
    #[arg(short, long)]
    model_dir: String,

    /// JSONL manifest (id, text, optional speaker/language/seed/speed)
    #[arg(long)]
    manifest: String,

    /// Output directory for {id}.wav files
    #[arg(short, long)]
    out_dir: String,

    /// Per-item JSONL log (appended): id, status, seconds, frames, timing
    #[arg(long)]
    log: Option<String>,

    /// Process only manifest lines whose index % shards == shard
    #[arg(long, default_value = "0")]
    shard: usize,
    #[arg(long, default_value = "1")]
    shards: usize,

    /// Stop after this many synthesized items (0 = all)
    #[arg(long, default_value = "0")]
    limit: usize,

    /// Runaway guard: cap generated codec frames at this multiple of the text token count
    #[arg(long, default_value = "16.0")]
    max_frames_per_token: f32,

    /// Minimum frames allowed by the runaway guard
    #[arg(long, default_value = "60")]
    min_frames_cap: i32,

    /// Cap on MLX's buffer cache in GB (freed GPU buffers kept for reuse); 0 = clear after every item
    #[arg(long, default_value = "4")]
    cache_limit_gb: f64,

    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_k: Option<i32>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    repetition_penalty: Option<f32>,

    /// Default speaker / language when the manifest line omits them
    #[arg(long, default_value = "vivian")]
    default_speaker: String,
    #[arg(long, default_value = "chinese")]
    default_language: String,
}

#[derive(Deserialize)]
struct Item {
    id: String,
    text: String,
    speaker: Option<String>,
    language: Option<String>,
    seed: Option<u64>,
    speed: Option<f32>,
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let args = Args::parse();
    std::fs::create_dir_all(&args.out_dir)?;

    let items: Vec<Item> = BufReader::new(File::open(&args.manifest)?)
        .lines()
        .filter_map(|l| l.ok())
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Item>(&l))
        .collect::<Result<_, _>>()?;
    let mine: Vec<(usize, &Item)> = items
        .iter()
        .enumerate()
        .filter(|(i, _)| i % args.shards == args.shard)
        .collect();
    let todo: Vec<&(usize, &Item)> = mine
        .iter()
        .filter(|(_, it)| {
            !Path::new(&args.out_dir)
                .join(format!("{}.wav", it.id))
                .exists()
        })
        .collect();
    eprintln!(
        "manifest {} items, shard {}/{} -> {} items, {} already done, {} to synthesize",
        items.len(),
        args.shard,
        args.shards,
        mine.len(),
        mine.len() - todo.len(),
        todo.len()
    );

    let t0 = Instant::now();
    let mut synth = Synthesizer::load(&args.model_dir)?;
    mlx_rs_core::memory::set_cache_limit((args.cache_limit_gb * 1e9) as usize);
    eprintln!(
        "model loaded in {:.1}s; speakers {:?}",
        t0.elapsed().as_secs_f32(),
        synth.speakers()
    );
    let mut log = match &args.log {
        Some(p) => Some(OpenOptions::new().create(true).append(true).open(p)?),
        None => None,
    };

    let mut n_done = 0usize;
    let mut n_bad = 0usize;
    let mut audio_secs = 0f64;
    let t_run = Instant::now();
    for (k, (idx, it)) in todo.iter().enumerate() {
        if args.limit > 0 && n_done >= args.limit {
            break;
        }
        let text = it.text.trim();
        let n_tok = synth
            .tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().len())
            .unwrap_or(32) as f32;
        let cap = ((n_tok * args.max_frames_per_token) as i32).max(args.min_frames_cap);
        let speaker = it
            .speaker
            .clone()
            .unwrap_or_else(|| args.default_speaker.clone());
        let language = it
            .language
            .clone()
            .unwrap_or_else(|| args.default_language.clone());
        let opts = SynthesizeOptions {
            speaker: &speaker,
            language: &language,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            max_new_tokens: Some(cap),
            seed: it.seed,
            speed_factor: it.speed,
            repetition_penalty: args.repetition_penalty,
        };
        let out = Path::new(&args.out_dir).join(format!("{}.wav", it.id));
        let t = Instant::now();
        let (status, secs, frames, gen_ms) = match synth.synthesize_with_timing(text, &opts) {
            Ok((samples, timing)) => {
                let secs = samples.len() as f64 / synth.sample_rate as f64;
                // runaway (hit the cap) or empty outputs are logged but not written
                let status = if samples.is_empty() {
                    "empty"
                } else if timing.generation_frames as i32 >= cap {
                    "runaway"
                } else {
                    "ok"
                };
                if status == "ok" {
                    let samples = normalize_audio(&samples, 0.95);
                    save_wav(&samples, synth.sample_rate, &out)?;
                }
                (status, secs, timing.generation_frames, timing.generation_ms)
            }
            Err(e) => {
                eprintln!("ERROR {}: {e}", it.id);
                ("error", 0.0, 0, 0.0)
            }
        };
        let wall = t.elapsed().as_secs_f64();
        if args.cache_limit_gb == 0.0 {
            mlx_rs_core::memory::clear_cache();
        }
        let mem = mlx_rs_core::memory::memory_snapshot();
        if status == "ok" {
            n_done += 1;
            audio_secs += secs;
        } else {
            n_bad += 1;
        }
        if let Some(f) = log.as_mut() {
            writeln!(
                f,
                "{}",
                serde_json::json!({"id": it.id, "idx": idx, "status": status, "secs": (secs * 1000.0).round() / 1000.0,
                    "frames": frames, "text_tokens": n_tok as usize, "cap": cap, "gen_ms": gen_ms.round(),
                    "wall_s": (wall * 100.0).round() / 100.0, "active_mb": mem.active / 1_000_000, "cache_mb": mem.cache / 1_000_000, "speaker": speaker, "language": language, "seed": it.seed, "speed": it.speed})
            )?;
        }
        if k % 20 == 0 || status != "ok" {
            let el = t_run.elapsed().as_secs_f64();
            eprintln!(
                "[{}/{}] {} {} {:.1}s audio in {:.1}s | total {:.0} s audio / {:.0} s wall = {:.2}x RT, bad {} | {}",
                k + 1,
                todo.len(),
                it.id,
                status,
                secs,
                wall,
                audio_secs,
                el,
                audio_secs / el.max(1e-6),
                n_bad,
                mem
            );
        }
    }
    let el = t_run.elapsed().as_secs_f64();
    eprintln!(
        "done: {} ok, {} bad, {:.1} min audio in {:.1} min ({:.2}x realtime)",
        n_done,
        n_bad,
        audio_secs / 60.0,
        el / 60.0,
        audio_secs / el.max(1e-6)
    );
    Ok(())
}
