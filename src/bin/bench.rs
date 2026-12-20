//! 4-Mac TP=4 / Single-Mac benchmark binary (`mistral5-bench`) for Mistral 5 Flash (`NemoChonk-Flash-422B`).

use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::error::Exception;

use mistral5_mlx::dist::Group;
use mistral5_mlx::model::{step_continuous_batch, DecodeSession, SamplingParams};
use mistral5_mlx::mxfp4::DenseQuantMode;
use mistral5_mlx::tekken::{ChatMessage, Mistral5Chat};
use mistral5_mlx::weights::load_model;

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4");
    let mut prompt_text = "Write a concise Rust implementation of Dijkstra's shortest path algorithm with binary heap.".to_string();
    let mut max_tokens: usize = 128;
    let mut spec_k: usize = 3;
    let mut effort = "low".to_string();
    let mut temp: f32 = 0.0;
    let mut prompt_repeat: usize = 1;
    let mut batch_size: usize = 1;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--prompt" => {
                i += 1;
                prompt_text = args[i].clone();
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args[i].parse().unwrap_or(128);
            }
            "--spec-k" => {
                i += 1;
                spec_k = args[i].parse().unwrap_or(3);
            }
            "--effort" => {
                i += 1;
                effort = args[i].clone();
            }
            "--temp" => {
                i += 1;
                temp = args[i].parse().unwrap_or(0.0);
            }
            "--repeat" => {
                i += 1;
                prompt_repeat = args[i].parse().unwrap_or(1);
            }
            "--batch" => {
                i += 1;
                batch_size = args[i].parse::<usize>().unwrap_or(1).max(1);
            }
            _ => {}
        }
        i += 1;
    }

    let group = Group::init_if_distributed()?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => (0, 1),
    };
    let rank_dir = if model_dir.join(format!("rank{rank}")).exists() {
        model_dir.join(format!("rank{rank}"))
    } else {
        model_dir.clone()
    };

    let model = load_model(&rank_dir, rank, world_size, spec_k > 0)?;
    let chat = Mistral5Chat::from_dir(&rank_dir).map_err(Exception::custom)?;

    let full_prompt = if prompt_repeat > 1 {
        let pad = "The quick brown fox jumps over the lazy dog. ".repeat(prompt_repeat);
        format!("{pad}\n\n{prompt_text}")
    } else {
        prompt_text.clone()
    };
    let msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a helpful coding assistant.".into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            image_grids: vec![],
        },
        ChatMessage {
            role: "user".into(),
            content: full_prompt,
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            image_grids: vec![],
        },
    ];
    let (prompt_ids, cp) = chat.encode_chat_prompt(&msgs, &[], Some(&effort));
    let sampling = SamplingParams {
        temperature: temp,
        top_p: 1.0,
        min_p: if temp > 0.0 { 0.005 } else { 0.0 },
        seed: 42,
    };

    // Warmup 1 step so Metal pipelines compile
    {
        let cache = model.new_cache()?;
        let (mut sess, _) = DecodeSession::start(
            &model,
            &prompt_ids[..prompt_ids.len().min(32)],
            None,
            &chat.eos_ids,
            4,
            spec_k,
            sampling,
            None,
            cache,
            0,
            group.as_ref(),
        )?;
        let _ = sess.step_quantum(&model, 2, group.as_ref())?;
    }

    // Timed run (B=1 single-slot or B>1 true continuous batching!)
    let extra_prompts = [
        "Write a concise Rust implementation of an LRU cache with O(1) get and put.",
        "Write a concise Python implementation of Tarjan's strongly connected components algorithm.",
        "Write a concise C++ implementation of a lock-free SPSC ring buffer.",
        "Write a concise Rust implementation of A* search on a 2D grid with obstacles.",
        "Write a concise Python implementation of a Red-Black tree insertion algorithm.",
        "Write a concise Go implementation of a token-bucket rate limiter.",
        "Write a concise Rust implementation of Suffix Array construction using prefix doubling.",
    ];

    if batch_size == 1 {
        let cache = model.new_cache()?;
        let (mut sess, _) = DecodeSession::start(
            &model,
            &prompt_ids,
            None,
            &chat.eos_ids,
            max_tokens,
            spec_k,
            sampling,
            cp,
            cache,
            0,
            group.as_ref(),
        )?;
        while !sess.finished {
            let _ = sess.step_quantum(&model, 32, group.as_ref())?;
        }
        let (stats, _cache) = sess.into_stats_and_cache();

        if rank == 0 {
            let dense_mode = DenseQuantMode::from_env().as_str();
            println!("================================================================");
            println!(
                "Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) TP={world_size} B=1 spec_k={spec_k} dense_mxfp8={dense_mode}"
            );
            println!(
                "  prompt={} tok | prefill={:.2}s ({:.1} tok/s)",
                stats.prompt_tokens,
                stats.prefill_secs,
                stats.prefill_tps()
            );
            println!(
                "  gen={} tok | decode={:.2}s ({:.2} tok/s) | steps={} (ngram={}) | accept={:.2} tok/step ({:.1}% draft hit)",
                stats.generated_tokens,
                stats.decode_secs,
                stats.decode_tps(),
                stats.verify_steps,
                stats.ngram_steps,
                stats.mean_accept_len(),
                stats.draft_accept_rate() * 100.0
            );
            println!("----------------------------------------------------------------");
            println!("{}", chat.decode(&stats.tokens, false));
            println!("================================================================");
        }
    } else {
        let mut sessions: Vec<DecodeSession> = Vec::with_capacity(batch_size);
        let t_prefill = Instant::now();
        for b_idx in 0..batch_size {
            let slot_prompt = if b_idx == 0 {
                prompt_text.clone()
            } else {
                extra_prompts[(b_idx - 1) % extra_prompts.len()].to_string()
            };
            let slot_full = if prompt_repeat > 1 {
                let pad = "The quick brown fox jumps over the lazy dog. ".repeat(prompt_repeat);
                format!("{pad}\n\n{slot_prompt}")
            } else {
                slot_prompt
            };
            let slot_msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: "You are a helpful coding assistant.".into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    name: None,
                    image_grids: vec![],
                },
                ChatMessage {
                    role: "user".into(),
                    content: slot_full,
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                    name: None,
                    image_grids: vec![],
                },
            ];
            let (slot_ids, slot_cp) = chat.encode_chat_prompt(&slot_msgs, &[], Some(&effort));
            let cache = model.new_cache()?;
            let mut slot_sampling = sampling;
            slot_sampling.seed = sampling.seed.wrapping_add(b_idx as u64);
            let (sess, _) = DecodeSession::start(
                &model,
                &slot_ids,
                None,
                &chat.eos_ids,
                max_tokens,
                spec_k,
                slot_sampling,
                slot_cp,
                cache,
                0,
                group.as_ref(),
            )?;
            sessions.push(sess);
        }
        let prefill_wall = t_prefill.elapsed().as_secs_f64();

        let t_decode = Instant::now();
        loop {
            let mut active: Vec<&mut DecodeSession> =
                sessions.iter_mut().filter(|s| !s.finished).collect();
            if active.is_empty() {
                break;
            }
            let _ = step_continuous_batch(&model, &mut active, 16, group.as_ref())?;
        }
        let decode_wall = t_decode.elapsed().as_secs_f64();

        if rank == 0 {
            let dense_mode = DenseQuantMode::from_env().as_str();
            let stats_vec: Vec<_> = sessions
                .into_iter()
                .map(|s| s.into_stats_and_cache().0)
                .collect();
            let total_prompt: usize = stats_vec.iter().map(|s| s.prompt_tokens).sum();
            let total_gen_decode: usize = stats_vec
                .iter()
                .map(|s| s.generated_tokens.saturating_sub(1))
                .sum();
            let total_gen_all: usize = stats_vec.iter().map(|s| s.generated_tokens).sum();
            let total_steps: usize = stats_vec.iter().map(|s| s.verify_steps).sum();
            let total_ngram: usize = stats_vec.iter().map(|s| s.ngram_steps).sum();
            let total_drafted: usize = stats_vec.iter().map(|s| s.total_drafted).sum();
            let total_acc: usize = stats_vec.iter().map(|s| s.total_accepted_drafts).sum();
            let agg_tps = if decode_wall > 0.0 {
                total_gen_decode as f64 / decode_wall
            } else {
                0.0
            };
            let per_slot_tps = agg_tps / batch_size as f64;
            let mean_accept = if total_steps > 0 {
                total_gen_decode as f64 / total_steps as f64
            } else {
                1.0
            };
            let hit_pct = if total_drafted > 0 {
                100.0 * total_acc as f64 / total_drafted as f64
            } else {
                0.0
            };
            println!("================================================================");
            println!(
                "Mistral 5 Flash CONTINUOUS BATCHING TP={world_size} B={batch_size} spec_k={spec_k} dense_mxfp8={dense_mode}"
            );
            println!(
                "  total_prompt={} tok | prefill_wall={:.2}s ({:.1} tok/s)",
                total_prompt,
                prefill_wall,
                total_prompt as f64 / prefill_wall.max(1e-6)
            );
            println!(
                "  total_gen={} tok ({} decode) | decode_wall={:.2}s | AGG={:.2} tok/s ({:.2} tok/s/slot)",
                total_gen_all, total_gen_decode, decode_wall, agg_tps, per_slot_tps
            );
            println!(
                "  slot_steps={} (ngram={}) | accept={:.2} tok/step ({:.1}% draft hit)",
                total_steps, total_ngram, mean_accept, hit_pct
            );
            for (idx, st) in stats_vec.iter().enumerate() {
                let preview = chat.decode(&st.tokens, false);
                let first_line = preview.lines().next().unwrap_or("");
                println!(
                    "  [slot {idx}] gen={} tok steps={} (ng={}) accept={:.2} | {:.80}",
                    st.generated_tokens,
                    st.verify_steps,
                    st.ngram_steps,
                    st.mean_accept_len(),
                    first_line
                );
            }
            println!("================================================================");
        }
    }
    Ok(())
}
