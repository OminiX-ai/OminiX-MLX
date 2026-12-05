//! Qwen4-35B-A3B end-to-end text (+ optional MTP speculative / multimodal Vision) CLI example.
//!
//! Loads `/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp` with **SSD N-gram offload** by default
//! (keeping the 11.9 GiB PLE n-gram table on SSD via read-only mmap so resident RAM stays
//! ~20-24 GiB), formats prompts with Qwen4's native thinking-enabled chat protocol, streams
//! generated tokens, and reports load time, TTFT, decode tok/s, MLX GPU memory, and peak RSS.
//!
//! Example:
//! ```bash
//! cargo run --release -p qwen4-mlx --example generate -- \
//!   --model-dir /Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp \
//!   --prompt "What is 17 * 23? Show your reasoning concisely." \
//!   --max-tokens 96 --reasoning-effort low
//! ```

use std::io::{self, Write};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use mlx_rs::{ops::indexing::IndexOp, transforms::eval, Array};
use mlx_rs_core::memory::{clear_cache, memory_snapshot};
use qwen4_mlx::{
    load_model_with_options, load_qwen4_tokenizer, parse_assistant_response_ids, sample,
    stop_token_ids, ChatMessage, ChatOptions, ContentPart, MessageContent, MtpSpeculativeDecoder,
    PleMode, Qwen4ChatEncoder, Qwen4LoadOptions, Qwen4TokenizerProtocol, ReasoningEffort,
    SpeculativeConfig, IMAGE_PAD_ID,
};

const DEFAULT_MODEL_DIR: &str = "/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp";
const DEFAULT_PROMPT: &str =
    "What is 17 * 23? Think briefly and give the exact final answer.";

struct Args {
    model_dir: PathBuf,
    prompt: String,
    system: Option<String>,
    max_tokens: usize,
    temp: f32,
    reasoning_effort: ReasoningEffort,
    ple_mode: PleMode,
    use_mtp: bool,
    mtp_drafts: usize,
    image_path: Option<PathBuf>,
    raw_prompt: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: generate [OPTIONS]\n\
         \n\
         Options:\n\
           --model-dir <PATH>         Checkpoint directory (default: {DEFAULT_MODEL_DIR})\n\
           --prompt <TEXT>            User prompt\n\
           --system <TEXT>            Optional extra system prompt\n\
           --max-tokens <N>           Max new tokens to generate (default: 96)\n\
           --temp <F32>               Sampling temperature; 0.0 = greedy (default: 0.0)\n\
           --reasoning-effort <LVL>   xhigh | high | low | off (default: low)\n\
           --ple-mode <MODE>          ssd | ram | off (default: ssd)\n\
           --mtp                      Enable 1-layer MTP speculative decoding\n\
           --mtp-drafts <K>           Draft tokens per MTP round (default: 2)\n\
           --image <PATH>             Optional image file (loads vision_tower)\n\
           --raw                      Tokenize prompt directly without chat template\n\
           -h, --help                 Show this help"
    );
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        model_dir: PathBuf::from(DEFAULT_MODEL_DIR),
        prompt: DEFAULT_PROMPT.to_string(),
        system: None,
        max_tokens: 96,
        temp: 0.0,
        reasoning_effort: ReasoningEffort::Low,
        ple_mode: PleMode::Ssd,
        use_mtp: false,
        mtp_drafts: 2,
        image_path: None,
        raw_prompt: false,
    };

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model-dir" => {
                let v = it.next().ok_or("--model-dir requires a path")?;
                args.model_dir = PathBuf::from(v);
            }
            "--prompt" => {
                args.prompt = it.next().ok_or("--prompt requires text")?;
            }
            "--system" => {
                args.system = Some(it.next().ok_or("--system requires text")?);
            }
            "--max-tokens" => {
                let v = it.next().ok_or("--max-tokens requires an integer")?;
                args.max_tokens = v.parse().map_err(|_| format!("invalid --max-tokens: {v}"))?;
            }
            "--temp" => {
                let v = it.next().ok_or("--temp requires a float")?;
                args.temp = v.parse().map_err(|_| format!("invalid --temp: {v}"))?;
            }
            "--reasoning-effort" => {
                let v = it.next().ok_or("--reasoning-effort requires a value")?;
                args.reasoning_effort = ReasoningEffort::from_str(&v)
                    .map_err(|e| format!("invalid --reasoning-effort: {e}"))?;
            }
            "--ple-mode" => {
                let v = it.next().ok_or("--ple-mode requires ssd|ram|off")?;
                args.ple_mode = match v.as_str() {
                    "ssd" => PleMode::Ssd,
                    "ram" => PleMode::InRam,
                    "off" => PleMode::Off,
                    other => return Err(format!("invalid --ple-mode {other:?} (expected ssd|ram|off)")),
                };
            }
            "--mtp" => {
                args.use_mtp = true;
            }
            "--mtp-drafts" => {
                let v = it.next().ok_or("--mtp-drafts requires an integer")?;
                args.mtp_drafts = v.parse().map_err(|_| format!("invalid --mtp-drafts: {v}"))?;
            }
            "--image" => {
                let v = it.next().ok_or("--image requires a path")?;
                args.image_path = Some(PathBuf::from(v));
            }
            "--raw" => {
                args.raw_prompt = true;
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

/// Process peak resident set size in GiB via `getrusage(RUSAGE_SELF)`.
fn peak_rss_gib() -> f64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0.0;
        }
        #[cfg(target_os = "macos")]
        {
            // On macOS, ru_maxrss is in bytes.
            usage.ru_maxrss as f64 / (1024.0 * 1024.0 * 1024.0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            // On Linux/BSD, ru_maxrss is in KiB.
            usage.ru_maxrss as f64 / (1024.0 * 1024.0)
        }
    }
}

/// Expand each single `<|image_pad|>` placeholder token into `n_vis_tokens` copies.
fn expand_image_pad_tokens(tokens: &[u32], n_vis_tokens: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len() + n_vis_tokens);
    let mut expanded = false;
    for &t in tokens {
        if t == IMAGE_PAD_ID && !expanded {
            out.extend(std::iter::repeat_n(IMAGE_PAD_ID, n_vis_tokens));
            expanded = true;
        } else {
            out.push(t);
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {e}");
            print_usage();
            std::process::exit(2);
        }
    };

    let load_vision = args.image_path.is_some();
    let load_opts = Qwen4LoadOptions {
        ple_mode: args.ple_mode,
        load_mtp: args.use_mtp,
        load_vision,
    };

    println!(
        "Loading Qwen4 model from {} (ple={}, mtp={}, vision={})...",
        args.model_dir.display(),
        args.ple_mode.as_str(),
        args.use_mtp,
        load_vision
    );
    let t_load = Instant::now();
    let tokenizer = load_qwen4_tokenizer(&args.model_dir)?;
    let mut model = load_model_with_options(&args.model_dir, load_opts)?;
    let load_secs = t_load.elapsed().as_secs_f64();

    let mem_after_load = memory_snapshot();
    println!(
        "Loaded in {:.2}s | PLE={} | MTP={} | Vision={} | MLX active={:.2} GiB | Peak RSS={:.2} GiB",
        load_secs,
        model.has_ple(),
        model.has_mtp(),
        model.has_vision(),
        mem_after_load.active as f64 / (1024.0 * 1024.0 * 1024.0),
        peak_rss_gib(),
    );

    // Optional vision encoding before chat tokenization so we know exact visual token count.
    let mut image_embeds_opt: Option<Array> = None;
    let mut image_grids: Vec<[i32; 3]> = Vec::new();
    let mut n_vis_tokens = 0usize;
    if let Some(img_path) = &args.image_path {
        let bytes = std::fs::read(img_path)?;
        let (embeds, grid_thw) = model.encode_image_bytes(&bytes)?;
        eval([&embeds])?;
        n_vis_tokens = embeds.shape()[0] as usize;
        println!(
            "Encoded image {} -> grid_thw={:?}, {} visual tokens",
            img_path.display(),
            grid_thw,
            n_vis_tokens
        );
        image_embeds_opt = Some(embeds);
        image_grids.push(grid_thw);
    }

    // Format and tokenize prompt using Qwen4's native anti-injection segment encoder.
    let prompt_ids: Vec<u32> = if args.raw_prompt {
        tokenizer.encode(&args.prompt, true)?
    } else {
        let mut messages = Vec::new();
        if let Some(sys) = &args.system {
            messages.push(ChatMessage::system(sys.as_str()));
        }
        let user_msg = if image_embeds_opt.is_some() {
            ChatMessage::user(MessageContent::Parts(vec![
                ContentPart::Image,
                ContentPart::Text {
                    text: args.prompt.clone(),
                },
            ]))
        } else {
            ChatMessage::user(args.prompt.as_str())
        };
        messages.push(user_msg);

        let thinking_enabled = args.reasoning_effort != ReasoningEffort::Off;
        let chat_opts = ChatOptions {
            add_generation_prompt: true,
            enable_thinking: Some(thinking_enabled),
            reasoning_effort: Some(args.reasoning_effort),
            ..ChatOptions::default()
        };
        let encoder = Qwen4ChatEncoder::new();
        let base_ids = encoder.render_tokens(&messages, &[], &chat_opts, &tokenizer)?;
        if n_vis_tokens > 0 {
            expand_image_pad_tokens(&base_ids, n_vis_tokens)
        } else {
            base_ids
        }
    };

    let stop_ids = stop_token_ids();
    let thinking_prefilled = !args.raw_prompt && args.reasoning_effort != ReasoningEffort::Off;
    println!(
        "Prompt tokens: {} | reasoning_effort={} | max_tokens={} | temp={}",
        prompt_ids.len(),
        args.reasoning_effort.as_str(),
        args.max_tokens,
        args.temp,
    );
    println!("--- Generation ---");
    if thinking_prefilled {
        print!("<think>");
        io::stdout().flush()?;
    }

    let mut cache = model.make_cache();
    let mut generated: Vec<u32> = Vec::with_capacity(args.max_tokens);
    let mut printed_text = String::new();
    let mut stop_reason = "max_tokens";

    let ttft_ms: f64;
    let decode_tokens: usize;
    let decode_secs: f64;
    let mut mtp_summary: Option<String> = None;

    let flush_stream = |toks: &[u32], printed: &mut String| -> Result<(), Box<dyn std::error::Error>> {
        let full = tokenizer.decode(toks)?;
        if full.len() > printed.len() && full.starts_with(printed.as_str()) {
            print!("{}", &full[printed.len()..]);
            io::stdout().flush()?;
            *printed = full;
        }
        Ok(())
    };

    if args.use_mtp && image_embeds_opt.is_none() {
        let mtp = model
            .take_mtp_module()
            .ok_or("MTP requested but mtp_module was not loaded")?;
        let spec_cfg = SpeculativeConfig {
            num_draft_tokens: args.mtp_drafts.max(1),
            temperature: args.temp,
            stop_token_ids: stop_ids.clone(),
            ..SpeculativeConfig::default()
        };
        let mut decoder = MtpSpeculativeDecoder::new(mtp, spec_cfg);

        let t_prefill = Instant::now();
        let first_tok = decoder.prefill(&mut model, &mut cache, &prompt_ids)?;
        ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        if stop_ids.contains(&first_tok) {
            stop_reason = "eos";
            decode_tokens = 0;
            decode_secs = 0.0;
        } else {
            generated.push(first_tok);
            flush_stream(&generated, &mut printed_text)?;

            let t_decode = Instant::now();
            while generated.len() < args.max_tokens {
                let round = decoder.step_round(&mut model, &mut cache)?;
                let mut hit_stop = false;
                for tok in round.tokens {
                    if stop_ids.contains(&tok) {
                        stop_reason = "eos";
                        hit_stop = true;
                        break;
                    }
                    generated.push(tok);
                    if generated.len() >= args.max_tokens {
                        break;
                    }
                }
                flush_stream(&generated, &mut printed_text)?;
                if hit_stop {
                    break;
                }
            }
            decode_secs = t_decode.elapsed().as_secs_f64();
            decode_tokens = generated.len().saturating_sub(1);
        }

        let st = &decoder.stats;
        mtp_summary = Some(format!(
            "rounds={} drafted={} accepted={} accept_rate={:.1}% tokens/round={:.2}",
            st.rounds,
            st.total_drafted,
            st.total_accepted,
            st.acceptance_rate() * 100.0,
            st.tokens_per_round(),
        ));
    } else {
        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
        let prompt_arr = Array::from_slice(&prompt_i32, &[1, prompt_i32.len() as i32]);

        let t_prefill = Instant::now();
        let logits = if let Some(img_emb) = image_embeds_opt.as_ref() {
            model
                .forward_multimodal(
                    &prompt_arr,
                    Some(img_emb),
                    &image_grids,
                    None,
                    &[],
                    &mut cache,
                )?
                .logits
        } else {
            model.forward(&prompt_arr, &mut cache)?
        };
        let first_arr = sample(&logits.index((.., -1, ..)), args.temp)?;
        eval([&first_arr])?;
        let mut current_tok = first_arr.item::<i32>() as u32;
        ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        if stop_ids.contains(&current_tok) {
            stop_reason = "eos";
            decode_tokens = 0;
            decode_secs = 0.0;
        } else {
            generated.push(current_tok);
            flush_stream(&generated, &mut printed_text)?;

            let t_decode = Instant::now();
            while generated.len() < args.max_tokens {
                let step_in = Array::from_slice(&[current_tok as i32], &[1, 1]);
                let step_logits = model.forward(&step_in, &mut cache)?;
                let next_arr = sample(&step_logits.index((.., -1, ..)), args.temp)?;
                eval([&next_arr])?;
                current_tok = next_arr.item::<i32>() as u32;

                if stop_ids.contains(&current_tok) {
                    stop_reason = "eos";
                    break;
                }
                generated.push(current_tok);
                flush_stream(&generated, &mut printed_text)?;

                if generated.len() % 32 == 0 {
                    clear_cache();
                }
            }
            decode_secs = t_decode.elapsed().as_secs_f64();
            decode_tokens = generated.len().saturating_sub(1);
        }
    }

    println!("\n--- End Generation ---");

    if thinking_prefilled {
        if let Ok(parsed) = parse_assistant_response_ids(&generated, &tokenizer, None, true) {
            if let Some(reason) = parsed.reasoning_content {
                println!(
                    "[Parsed Thinking] {} chars",
                    reason.trim().chars().count()
                );
            }
            if let Some(ans) = parsed.content {
                println!("[Parsed Answer] {}", ans.trim());
            }
        }
    }

    let decode_tps = if decode_secs > 0.0 {
        decode_tokens as f64 / decode_secs
    } else {
        0.0
    };
    let mem = memory_snapshot();
    let gib = 1024.0 * 1024.0 * 1024.0;
    println!("\n=== Benchmark Summary ===");
    println!("Load time:        {:.2} s (PLE={})", load_secs, args.ple_mode.as_str());
    println!("Prompt tokens:    {}", prompt_ids.len());
    println!("Generated tokens: {} (stop={})", generated.len(), stop_reason);
    println!("TTFT:             {:.1} ms", ttft_ms);
    println!(
        "Decode speed:     {:.2} tok/s ({} decode tokens in {:.2} s)",
        decode_tps, decode_tokens, decode_secs
    );
    if let Some(mtp) = mtp_summary {
        println!("MTP stats:        {mtp}");
    }
    println!(
        "MLX memory:       active={:.2} GiB, cache={:.2} GiB, peak={:.2} GiB",
        mem.active as f64 / gib,
        mem.cache as f64 / gib,
        mem.peak as f64 / gib,
    );
    println!("Peak RSS:         {:.2} GiB", peak_rss_gib());

    Ok(())
}
