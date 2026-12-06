//! Transcribe many clips with one model load (evaluation harness for the shipped crate path).
//!
//! Usage:
//!   cargo run --release --example batch_transcribe -- <model_dir> <manifest.jsonl> <out.jsonl>
//!       [--language Chinese] [--cache-limit-gb 4] [--rep-penalty F] [--max-tokens-per-sec F] [--unguarded]
//!
//! Manifest rows: {"audio": "<key>", "path": "<local wav>", "context": "<optional system-turn text>"}.
//! "path" defaults to "audio"; an empty or missing "context" means no context. A row may also carry
//! "language" to override --language. Output rows: {"audio": "<key>", "hyp": "...", "secs", "elapsed"}
//! (plus "error" when a clip fails). Keys already present in <out.jsonl> are skipped, so an
//! interrupted run resumes where it stopped.
//!
//! Decoding is exactly `transcribe_samples_with_context_and_config` with `SamplingConfig::default()`
//! (guards on, echo guard on when a context is given) unless overridden by the flags.
//! The MLX buffer cache is capped (default 4 GB): with variable-length inputs it otherwise grows
//! without bound over a long run.

use qwen3_asr_mlx::audio;
use qwen3_asr_mlx::{Qwen3ASR, SamplingConfig};
use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut pos: Vec<String> = Vec::new();
    let mut language = "Chinese".to_string();
    let mut cache_limit_gb = 4.0f64;
    let mut config = SamplingConfig::default();
    let mut i = 1;
    while i < args.len() {
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {}", args[*i - 1]);
                std::process::exit(2)
            })
        };
        match args[i].as_str() {
            "--language" | "--lang" | "-l" => language = next(&mut i),
            "--cache-limit-gb" => cache_limit_gb = next(&mut i).parse().expect("--cache-limit-gb"),
            "--rep-penalty" => {
                config.repetition_penalty = next(&mut i).parse().expect("--rep-penalty")
            }
            "--max-tokens-per-sec" => {
                config.max_tokens_per_second = next(&mut i).parse().expect("--max-tokens-per-sec")
            }
            "--unguarded" => config = SamplingConfig::unguarded(),
            s if s.starts_with("--") => {
                eprintln!("unknown flag {s}");
                std::process::exit(2)
            }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    if pos.len() != 3 {
        eprintln!("Usage: batch_transcribe <model_dir> <manifest.jsonl> <out.jsonl> [--language L] [--cache-limit-gb G] [--rep-penalty F] [--max-tokens-per-sec F] [--unguarded]");
        std::process::exit(2);
    }
    let (model_dir, manifest, out_path) = (&pos[0], &pos[1], &pos[2]);

    if cache_limit_gb > 0.0 {
        mlx_rs_core::memory::set_cache_limit((cache_limit_gb * 1e9) as usize);
    }

    let rows: Vec<serde_json::Value> =
        std::io::BufReader::new(std::fs::File::open(manifest).expect("open manifest"))
            .lines()
            .map(|l| l.expect("read manifest"))
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(&l).expect("manifest row is not JSON"))
            .collect();

    let mut done: HashSet<String> = HashSet::new();
    if let Ok(f) = std::fs::File::open(out_path) {
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(a) = v.get("audio").and_then(|a| a.as_str()) {
                    done.insert(a.to_string());
                }
            }
        }
    }
    let todo: Vec<&serde_json::Value> = rows
        .iter()
        .filter(|r| !done.contains(r["audio"].as_str().unwrap_or("")))
        .collect();
    println!(
        "{} rows in manifest, {} already done, {} to transcribe",
        rows.len(),
        rows.len() - todo.len(),
        todo.len()
    );
    if todo.is_empty() {
        return;
    }

    let t_load = Instant::now();
    let mut model = Qwen3ASR::load(model_dir).expect("Failed to load model");
    println!(
        "Model {} loaded in {:.2}s",
        model_dir,
        t_load.elapsed().as_secs_f32()
    );

    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_path)
        .expect("open output");
    let (mut audio_secs, mut busy_secs, mut errors) = (0f64, 0f64, 0usize);
    let t_run = Instant::now();
    for (n, r) in todo.iter().enumerate() {
        let key = r["audio"].as_str().expect("row without \"audio\"");
        let path = r.get("path").and_then(|p| p.as_str()).unwrap_or(key);
        let context = r
            .get("context")
            .and_then(|c| c.as_str())
            .filter(|c| !c.trim().is_empty());
        let lang = r
            .get("language")
            .and_then(|l| l.as_str())
            .unwrap_or(&language);

        let t = Instant::now();
        let result = audio::load_wav(path)
            .and_then(|(s, sr)| audio::resample(&s, sr, 16000))
            .and_then(|s| {
                let secs = s.len() as f64 / 16000.0;
                model
                    .transcribe_samples_with_context_and_config(&s, lang, context, &config)
                    .map(|h| (h, secs))
            });
        let elapsed = t.elapsed().as_secs_f64();
        let row = match result {
            Ok((hyp, secs)) => {
                audio_secs += secs;
                busy_secs += elapsed;
                serde_json::json!({"audio": key, "hyp": hyp, "secs": secs, "elapsed": elapsed})
            }
            Err(e) => {
                errors += 1;
                eprintln!("ERROR {key}: {e}");
                serde_json::json!({"audio": key, "hyp": "", "error": e.to_string(), "elapsed": elapsed})
            }
        };
        writeln!(out, "{}", row).expect("write output");
        out.flush().expect("flush output");
        if (n + 1) % 50 == 0 || n + 1 == todo.len() {
            println!(
                "[{}/{}] {:.2} h audio, {:.1}x realtime, {} errors, wall {:.0}s",
                n + 1,
                todo.len(),
                audio_secs / 3600.0,
                audio_secs / busy_secs.max(1e-9),
                errors,
                t_run.elapsed().as_secs_f64()
            );
        }
    }
    println!("DONE {} rows, {} errors", todo.len(), errors);
}
