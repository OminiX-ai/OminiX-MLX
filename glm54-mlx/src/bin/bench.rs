//! Full 4-Mac TP=4 (`JACCL` TB5 RDMA) GLM-5.4 benchmark & verification runner.
//!
//! Supports:
//!   --model-dir <path>          Default: /Users/Shared/models/GLM-5.4-FP8-TP4
//!   --prompt <text>             User prompt rendered with official GLM-5.4 chat template
//!   --image <path>              Optional image path (PNG/JPEG/WebP) to run native multimodal Vision!
//!   --prompt-tokens <N>         Synthetic prompt of exact length N (for PP & long-ctx sweeps)
//!   --max-tokens <N>            Tokens to generate (default: 128)
//!   --spec-k <0,1,2,3>          Comma-separated MTP speculative draft widths
//!   --chunk-size <N>            Prefill chunk size (default: 1024)
//!   --verify-mtp-exact          Assert 100% token-for-token greedy parity between spec_k=0 and spec_k>0
//!   --needle-ctx <N>            Run long-context needle-in-a-haystack test (> index_topk=2048!)
//!   --thinking                  Enable reasoning/thinking mode in chat template

use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::error::Exception;

use glm54_mlx::chat::{ChatMessage, Glm54Chat};
use glm54_mlx::dist::Group;
use glm54_mlx::model::EncodedImageBatch;
use glm54_mlx::vision::preprocess_image_bytes;
use glm54_mlx::weights::load_model;

fn active_gpu_gb() -> f64 {
    let mut bytes = 0usize;
    unsafe {
        mlx_sys::mlx_get_active_memory(&mut bytes);
    }
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn peak_gpu_gb() -> f64 {
    let mut bytes = 0usize;
    unsafe {
        mlx_sys::mlx_get_peak_memory(&mut bytes);
    }
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/GLM-5.4-FP8-TP4");
    let mut prompt_text = String::from(
        "Write a clean, well-commented Rust implementation of a lock-free ring buffer (SPSC) using Acquire/Release atomics, and explain why each memory ordering is sufficient.",
    );
    let mut image_path: Option<PathBuf> = None;
    let mut prompt_tokens_override: Option<usize> = None;
    let mut max_tokens: usize = 128;
    let mut spec_ks: Vec<usize> = vec![0, 3];
    let mut chunk_size: usize = 1024;
    let mut verify_mtp_exact = false;
    let mut needle_ctx: Option<usize> = None;
    let mut enable_thinking = false;
    let mut ignore_eos = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--prompt" => {
                i += 1;
                prompt_text = args[i].clone();
            }
            "--image" => {
                i += 1;
                image_path = Some(PathBuf::from(&args[i]));
            }
            "--prompt-tokens" => {
                i += 1;
                prompt_tokens_override = Some(args[i].parse().expect("valid int"));
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args[i].parse().expect("valid int");
            }
            "--spec-k" => {
                i += 1;
                spec_ks = args[i]
                    .split(',')
                    .map(|s| s.parse::<usize>().expect("valid spec_k"))
                    .collect();
            }
            "--chunk-size" => {
                i += 1;
                chunk_size = args[i].parse().expect("valid chunk_size");
            }
            "--verify-mtp-exact" => verify_mtp_exact = true,
            "--needle-ctx" => {
                i += 1;
                needle_ctx = Some(args[i].parse().expect("valid needle_ctx"));
            }
            "--thinking" => enable_thinking = true,
            "--ignore-eos" => ignore_eos = true,
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let group = Group::init_if_distributed("GLM54_DIST_BACKEND")?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => {
            let ws = std::env::var("GLM54_LOCAL_WORLD")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(1);
            (0, ws)
        }
    };

    let t_load = Instant::now();
    let load_mtp = spec_ks.iter().any(|&k| k > 0);
    let load_vision = image_path.is_some();
    let model = load_model(&model_dir, rank, world_size, load_mtp, load_vision)?;
    let load_s = t_load.elapsed().as_secs_f64();

    if rank == 0 {
        println!(
            "=== OminiX GLM-5.4 Native FP8 E4M3 (TP={world_size}, phys={}, eff={}, swa={}, MTP={}, Vision={}) ===",
            model.layers.len(),
            model.config.effective_num_hidden_layers(),
            model.config.text.loop_swa_window,
            model.mtp.is_some(),
            model.vision.is_some()
        );
        println!(
            "Config: context_window={}, vocab={}, active_gpu_mem={:.2} GiB (load={:.1}s)",
            model.config.context_window(),
            model.config.text.vocab_size,
            active_gpu_gb(),
            load_s
        );
    }

    let chat = Glm54Chat::load_from_dir(&model_dir).map_err(Exception::custom)?;

    let (prompt_ids, encoded_images) = if let Some(ref ip) = image_path {
        let bytes = std::fs::read(ip).map_err(|e| Exception::custom(format!("read image: {e}")))?;
        let (pv, grid) = preprocess_image_bytes(&bytes, &model.config.image_processor)
            .map_err(Exception::custom)?;
        let vis = model
            .vision
            .as_ref()
            .ok_or_else(|| Exception::custom("vision tower not loaded"))?;
        let tv = Instant::now();
        let vis_embeds = vis.forward(&pv, &[grid])?;
        vis_embeds.eval()?;
        let n_vis_toks = vis_embeds.shape()[0] as usize;
        if rank == 0 {
            println!(
                "Vision encoded {:?} -> grid={grid:?} ({n_vis_toks} tokens) in {:.1} ms",
                ip,
                tv.elapsed().as_secs_f64() * 1e3
            );
        }
        let user_msg = ChatMessage {
            role: "user".into(),
            content: Some(serde_json::json!([
                {"type": "image_url", "image_url": {"url": "local"}},
                {"type": "text", "text": prompt_text}
            ])),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        };
        let rendered = chat
            .render_prompt(&[user_msg], enable_thinking)
            .map_err(Exception::custom)?;
        let raw_ids = chat.encode(&rendered, false).map_err(Exception::custom)?;
        let expanded = chat.expand_image_tokens(&raw_ids, model.config.image_token_id, &[n_vis_toks]);
        (
            expanded,
            Some(EncodedImageBatch {
                embeds: vis_embeds,
                grid_thw: vec![grid],
            }),
        )
    } else if let Some(n_tok) = needle_ctx {
        let needle = "CRITICAL RECORD: The secret launch passcode for Project Antigravity-Beta is 931847-VEGA.\n";
        let filler = "Routine telemetry log entry: sensor array nominal, thermal equilibrium maintained across all four Apple Silicon nodes, Thunderbolt RDMA fabric operating within normal latency bounds.\n";
        let question = "\nQuestion: What is the exact secret launch passcode for Project Antigravity-Beta? Answer with ONLY the passcode.";
        let filler_ids = chat.encode(filler, false).map_err(Exception::custom)?;
        let needle_ids = chat.encode(needle, false).map_err(Exception::custom)?;
        let q_ids = chat.encode(question, false).map_err(Exception::custom)?;
        let target_filler = n_tok.saturating_sub(needle_ids.len() + q_ids.len() + 32);
        let half = target_filler / 2;
        let mut body = String::new();
        let mut approx = 0usize;
        while approx < half {
            body.push_str(filler);
            approx += filler_ids.len();
        }
        body.push_str(needle);
        while approx < target_filler {
            body.push_str(filler);
            approx += filler_ids.len();
        }
        body.push_str(question);
        let rendered = chat
            .render_prompt(&[ChatMessage::text("user", body)], false)
            .map_err(Exception::custom)?;
        (chat.encode(&rendered, false).map_err(Exception::custom)?, None)
    } else if let Some(n_tok) = prompt_tokens_override {
        let base = "The Apple M5 Ultra cluster connected over dual-wire Thunderbolt 5 RDMA runs native FP8 Loop Transformer sparse attention across 754 billion parameters. ";
        let base_ids = chat.encode(base, false).map_err(Exception::custom)?;
        let mut ids = Vec::with_capacity(n_tok);
        while ids.len() < n_tok {
            let need = (n_tok - ids.len()).min(base_ids.len());
            ids.extend_from_slice(&base_ids[..need]);
        }
        (ids, None)
    } else {
        let rendered = chat
            .render_prompt(&[ChatMessage::text("user", prompt_text.clone())], enable_thinking)
            .map_err(Exception::custom)?;
        (chat.encode(&rendered, false).map_err(Exception::custom)?, None)
    };

    if rank == 0 {
        println!(
            "Prompt tokens: {} | max_tokens: {} | spec_ks: {:?}",
            prompt_ids.len(),
            max_tokens,
            spec_ks
        );
    }

    // One-time tiny warmup (only on text-only prompts to avoid extra vision passes)
    if encoded_images.is_none() {
        let warm_p = &prompt_ids[..prompt_ids.len().min(16)];
        let _ = model.generate_greedy(warm_p, None, 4, 0, chunk_size, true, group.as_ref())?;
        if load_mtp {
            let _ = model.generate_greedy(warm_p, None, 4, 3, chunk_size, true, group.as_ref())?;
        }
    }

    let mut baseline_tokens: Option<Vec<i32>> = None;
    for &k in &spec_ks {
        let st = model.generate_greedy(
            &prompt_ids,
            encoded_images.as_ref(),
            max_tokens,
            k,
            chunk_size,
            ignore_eos,
            group.as_ref(),
        )?;
        if rank == 0 {
            let text = chat.decode(&st.tokens, true).unwrap_or_default();
            println!(
                "\n[spec_k={k}] PP: {:.1} tok/s ({} toks in {:.3}s) | TG: {:.2} tok/s ({} toks in {:.3}s) | mean_accept={:.2} (draft_rate={:.1}%) | peak_gpu={:.2} GiB",
                st.prefill_tps(),
                st.prompt_tokens,
                st.prefill_secs,
                st.decode_tps(),
                st.generated_tokens,
                st.decode_secs,
                st.mean_accept_len(),
                st.draft_accept_rate() * 100.0,
                peak_gpu_gb()
            );
            let preview: String = text.chars().take(600).collect();
            println!("--- Output preview ---\n{preview}\n----------------------");
        }
        if verify_mtp_exact {
            if k == 0 {
                baseline_tokens = Some(st.tokens.clone());
            } else if let Some(ref base) = baseline_tokens {
                if rank == 0 {
                    if &st.tokens == base {
                        println!(
                            "[EXACT PARITY PASS] spec_k={k} is 100% token-for-token identical to spec_k=0 ({} tokens)!",
                            base.len()
                        );
                    } else {
                        let first_diff = base
                            .iter()
                            .zip(st.tokens.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or(base.len().min(st.tokens.len()));
                        eprintln!(
                            "[EXACT PARITY MISMATCH] spec_k={k} diverged at token {first_diff}: base={:?} vs got={:?}",
                            base.get(first_diff),
                            st.tokens.get(first_diff)
                        );
                    }
                }
            }
        }
    }

    Ok(())
}
