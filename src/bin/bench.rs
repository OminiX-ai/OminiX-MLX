//! Full 4-Mac TP=4 (`JACCL` TB5 RDMA) GLM-5.3 benchmark & verification runner.
//!
//! Supports:
//!   --model-dir <path>          Default: /Users/Shared/models/GLM-5.3-FP8-TP4
//!   --prompt <text>             User prompt rendered with official GLM-5.3 chat template
//!   --prompt-tokens <N>         Synthetic prompt of exact length N (for PP & long-ctx sweeps)
//!   --max-tokens <N>            Tokens to generate (default: 128)
//!   --spec-k <0,1,2,3>          Comma-separated MTP speculative draft widths to benchmark
//!   --chunk-size <N>            Prefill chunk size (default: 1024)
//!   --verify-mtp-exact          Assert 100% token-for-token greedy parity between spec_k=0 and spec_k>0
//!   --needle-ctx <N>            Run long-context needle-in-a-haystack test (> index_topk=2048!)
//!   --thinking                  Enable reasoning/thinking mode in chat template

use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::error::Exception;

use glm53_mlx::chat::{ChatMessage, Glm53Chat};
use glm53_mlx::dist::Group;
use glm53_mlx::weights::load_model;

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
    let mut model_dir = PathBuf::from("/Users/Shared/models/GLM-5.3-FP8-TP4");
    let mut prompt_text = String::from(
        "Write a clean, well-commented Rust implementation of a lock-free ring buffer (SPSC) using Acquire/Release atomics, and explain why each memory ordering is sufficient.",
    );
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

    let group = Group::init_if_distributed()?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => {
            let ws = std::env::var("GLM53_LOCAL_WORLD")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(1);
            (0, ws)
        }
    };

    let t_load = Instant::now();
    let load_mtp = spec_ks.iter().any(|&k| k > 0);
    let model = load_model(&model_dir, rank, world_size, load_mtp)?;
    let load_s = t_load.elapsed().as_secs_f64();

    if rank == 0 {
        println!(
            "=== OminiX GLM-5.3 Native FP8 E4M3 (TP={world_size}, layers={}, MTP={}) ===",
            model.layers.len(),
            model.mtp.is_some()
        );
        println!(
            "Config: context_window={}, vocab={}, active_gpu_mem={:.2} GiB (load={:.1}s)",
            model.config.context_window(),
            model.config.vocab_size,
            active_gpu_gb(),
            load_s
        );
    }

    let chat = Glm53Chat::load_from_dir(&model_dir).map_err(Exception::custom)?;

    let prompt_ids = if let Some(n_tok) = needle_ctx {
        // Construct a long-context needle-in-a-haystack prompt (> index_topk=2048!)
        let needle = "CRITICAL RECORD: The secret launch passcode for Project Antigravity-Alpha is 749281-ORION.\n";
        let filler = "Routine telemetry log entry: sensor array nominal, thermal equilibrium maintained across all four Apple Silicon nodes, Thunderbolt RDMA fabric operating within normal latency bounds.\n";
        let question = "\nQuestion: What is the exact secret launch passcode for Project Antigravity-Alpha? Answer with ONLY the passcode.";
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
            .render_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: body,
                }],
                false,
            )
            .map_err(Exception::custom)?;
        chat.encode(&rendered, false).map_err(Exception::custom)?
    } else if let Some(n_tok) = prompt_tokens_override {
        let base = "The Apple M5 Ultra cluster connected over dual-wire Thunderbolt 5 RDMA runs native FP8 sparse attention across 753 billion parameters. ";
        let base_ids = chat.encode(base, false).map_err(Exception::custom)?;
        let mut ids = Vec::with_capacity(n_tok);
        while ids.len() < n_tok {
            let need = (n_tok - ids.len()).min(base_ids.len());
            ids.extend_from_slice(&base_ids[..need]);
        }
        ids
    } else {
        let rendered = chat
            .render_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: prompt_text.clone(),
                }],
                enable_thinking,
            )
            .map_err(Exception::custom)?;
        chat.encode(&rendered, false).map_err(Exception::custom)?
    };

    if rank == 0 {
        println!(
            "Prompt tokens: {} | max_tokens: {} | spec_ks: {:?}",
            prompt_ids.len(),
            max_tokens,
            spec_ks
        );
    }

    let mut baseline_tokens: Option<Vec<i32>> = None;

    // One-time tiny Metal kernel JIT warmup (excludes cold shader compile from spec_k=0 PP/TG!)
    {
        let warm_p = &prompt_ids[..prompt_ids.len().min(16)];
        let _ = model.generate_greedy(warm_p, 4, 0, chunk_size, true, group.as_ref())?;
        if load_mtp {
            let _ = model.generate_greedy(warm_p, 4, 3, chunk_size, true, group.as_ref())?;
        }
    }

    // Quick 1-step timing breakdown (graph_build_ms vs eval_ms, MLA-78L vs MoE-78L) when GLM53_PROFILE=1
    if std::env::var("GLM53_PROFILE").map(|v| v == "1").unwrap_or(false) {
        let mut c = model.new_cache();
        let p_in = mlx_rs::Array::from_slice(&prompt_ids[..prompt_ids.len().min(64)], &[1, prompt_ids.len().min(64) as i32]);
        let h0 = model.forward_hidden(&p_in, &mut c, group.as_ref())?;
        h0.eval()?;

        // Measure 5 M=1 steps split into graph_build vs eval!
        let mut build_ms = 0.0;
        let mut eval_ms = 0.0;
        let mut tok = 100i32;
        for _ in 0..5 {
            let t0 = Instant::now();
            let inp = mlx_rs::Array::from_slice(&[tok], &[1, 1]);
            let h = model.forward_hidden(&inp, &mut c, group.as_ref())?;
            let idx_refs: Vec<&mlx_rs::Array> = c.layers.iter().filter_map(|lc| lc.idx_k.as_ref()).collect();
            let t1 = Instant::now();
            let next = model.lm_head_argmax_with_extras(&h, &idx_refs, group.as_ref())?[0];
            let t2 = Instant::now();
            build_ms += t1.duration_since(t0).as_secs_f64() * 1e3;
            eval_ms += t2.duration_since(t1).as_secs_f64() * 1e3;
            tok = next;
        }
        // Measure 78 layers of MLA-only vs MoE-only on M=1!
        let x1 = mlx_rs::ops::zeros_dtype(&[1, 1, model.config.hidden_size], mlx_rs::Dtype::Bfloat16)?;
        x1.eval()?;
        let tm0 = Instant::now();
        let mut hx = x1.clone();
        let mut prev_tk: Option<mlx_rs::Array> = None;
        for (li, l) in model.layers.iter().enumerate() {
            let (r, tk) = l.self_attn.forward(&hx, &mut c.layers[li], prev_tk.as_ref(), None, &model.fp8, &model.idx_kernel, group.as_ref())?;
            hx = hx.add(&r)?;
            prev_tk = tk;
        }
        let tm1 = Instant::now();
        hx.eval()?;
        let tm2 = Instant::now();

        let te0 = Instant::now();
        let mut hm = x1.clone();
        for l in model.layers.iter() {
            let r = l.mlp.forward(&hm, &model.fp8, group.as_ref())?;
            hm = hm.add(&r)?;
        }
        let te1 = Instant::now();
        hm.eval()?;
        let te2 = Instant::now();

        // Detailed MLP/MoE sub-breakdown on ALL 78 real layers (179 GiB cold DRAM!)
        let x2d = x1.reshape(&[1, model.config.hidden_size])?;
        x2d.eval()?;
        // 1) 75L router only
        let tr0 = Instant::now();
        let mut inds_v = Vec::with_capacity(78);
        let mut sc_v = Vec::with_capacity(78);
        for l in model.layers.iter() {
            if let glm53_mlx::moe::MlpLayer::Moe(ref m) = l.mlp {
                let (ii, ss) = m.gate.route(&x2d, &model.fp8)?;
                inds_v.push(ii);
                sc_v.push(ss);
            }
        }
        let mut route_refs: Vec<&mlx_rs::Array> = Vec::with_capacity(150);
        for ii in &inds_v { route_refs.push(ii); }
        for ss in &sc_v { route_refs.push(ss); }
        mlx_rs::transforms::eval(route_refs)?;
        let tr_ms = tr0.elapsed().as_secs_f64() * 1e3;

        // 2) 75L moe_decode_fused only (using real routed inds/scores, serially chained)
        let tf0 = Instant::now();
        let mut hf = x2d.clone();
        let mut mi = 0usize;
        for l in model.layers.iter() {
            if let glm53_mlx::moe::MlpLayer::Moe(ref m) = l.mlp {
                let y = model.fp8.moe_decode_fused(
                    &hf,
                    &inds_v[mi],
                    &sc_v[mi],
                    &m.switch_gate,
                    &m.switch_up,
                    &m.switch_down,
                    &m.shared_gate,
                    &m.shared_up,
                    &m.shared_down,
                )?;
                hf = hf.add(&y.multiply(mlx_rs::Array::from_f32(1e-3).as_dtype(mlx_rs::Dtype::Bfloat16)?)?)?;
                mi += 1;
            }
        }
        hf.eval()?;
        let tf_ms = tf0.elapsed().as_secs_f64() * 1e3;

        // 3) 3L Dense MLP only
        let td0 = Instant::now();
        let mut hd = x1.clone();
        for l in model.layers.iter() {
            if let glm53_mlx::moe::MlpLayer::Dense(ref d) = l.mlp {
                let y = d.forward(&hd, &model.fp8, None)?;
                hd = hd.add(&y)?;
            }
        }
        hd.eval()?;
        let td_ms = td0.elapsed().as_secs_f64() * 1e3;

        if rank == 0 {
            println!("=== GLM53_PROFILE (78 REAL LAYERS, 179 GiB RESIDENT, M=1) ===");
            println!("  Full M=1 step (avg 5): graph_build={:.2} ms | eval={:.2} ms | total={:.2} ms", build_ms / 5.0, eval_ms / 5.0, (build_ms + eval_ms) / 5.0);
            println!("  78L MLA-only         : graph_build={:.2} ms | eval={:.2} ms | total={:.2} ms", tm1.duration_since(tm0).as_secs_f64()*1e3, tm2.duration_since(tm1).as_secs_f64()*1e3, tm2.duration_since(tm0).as_secs_f64()*1e3);
            println!("  78L MLP/MoE-only     : graph_build={:.2} ms | eval={:.2} ms | total={:.2} ms", te1.duration_since(te0).as_secs_f64()*1e3, te2.duration_since(te1).as_secs_f64()*1e3, te2.duration_since(te0).as_secs_f64()*1e3);
            println!("    -> 75L router only : {:.2} ms ({:.3} ms/L)", tr_ms, tr_ms / 75.0);
            println!("    -> 75L MoE fused   : {:.2} ms ({:.3} ms/L)", tf_ms, tf_ms / 75.0);
            println!("    -> 3L Dense MLP    : {:.2} ms ({:.3} ms/L)", td_ms, td_ms / 3.0);
        }
        return Ok(());
    }

    for &k in &spec_ks {
        // Warmup 1 short run if first spec_k
        let st = model.generate_greedy(
            &prompt_ids,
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
                        println!("[EXACT PARITY PASS] spec_k={k} is 100% token-for-token identical to spec_k=0 ({} tokens)!", base.len());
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
