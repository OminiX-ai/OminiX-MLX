//! 4-Mac TP=4 / Single-Mac benchmark binary (`mistral5-bench`) for Mistral 5 Flash (`NemoChonk-Flash-422B`).

use std::path::PathBuf;

use mlx_rs::error::Exception;

use mistral5_mlx::dist::Group;
use mistral5_mlx::model::{DecodeSession, SamplingParams};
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

    // Timed run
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
        println!("================================================================");
        println!("Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) TP={world_size} spec_k={spec_k}");
        println!(
            "  prompt={} tok | prefill={:.2}s ({:.1} tok/s)",
            stats.prompt_tokens,
            stats.prefill_secs,
            stats.prefill_tps()
        );
        println!(
            "  gen={} tok | decode={:.2}s ({:.2} tok/s) | steps={} | accept={:.2} tok/step ({:.1}% draft hit)",
            stats.generated_tokens,
            stats.decode_secs,
            stats.decode_tps(),
            stats.verify_steps,
            stats.mean_accept_len(),
            stats.draft_accept_rate() * 100.0
        );
        println!("----------------------------------------------------------------");
        println!("{}", chat.decode(&stats.tokens, false));
        println!("================================================================");
    }
    Ok(())
}
