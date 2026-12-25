//! End-to-End 4-Mac Apple Silicon `Qwen-Image-2.1` CLI & Benchmark.
//!
//! Usage (1 Mac or 4 Macs via launch4.sh):
//!   qwen-image21 --model-dir /Users/Shared/models/Qwen-Image-2.1-Turbo \
//!     --prompt "A capybara wearing a wizard hat, reading a book by candlelight, oil painting" \
//!     --width 1024 --height 1024 --seed 42 --repeat 3 --vae-halo 6 --out /tmp/qimg21_out.png

use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, zeros},
    Array, Dtype,
};

use qwen_image21_mlx::{
    dist::Dist,
    dit::{QwenImage21DiT, IN_CH},
    text_encoder::Qwen3VLTextEncoder,
    vae::QwenImage21VAE,
};

fn build_flowmatch_sigmas(model_dir: &Path, steps: &mut usize, seq_len: usize) -> Vec<f32> {
    // 1. Check model_index.json for Turbo fixed sample_sigmas
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("model_index.json")) {
        if let Ok(j) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(arr) = j.get("sample_sigmas").and_then(|v| v.as_array()) {
                if !arr.is_empty() {
                    let mut sigs: Vec<f32> = arr
                        .iter()
                        .filter_map(|v| v.as_f64().map(|x| x as f32))
                        .collect();
                    *steps = sigs.len();
                    sigs.push(0.0);
                    return sigs;
                }
            }
        }
    }

    // 2. Dynamic exponential shifting (Base 40-step)
    let mut base_seq = 256.0f64;
    let mut max_seq = 8192.0f64;
    let mut base_shift = 0.5f64;
    let mut max_shift = 0.9f64;
    let mut shift_term = -1.0f64;
    let mut use_dyn = true;
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("scheduler/scheduler_config.json")) {
        if let Ok(sj) = serde_json::from_str::<serde_json::Value>(&raw) {
            base_seq = sj.get("base_image_seq_len").and_then(|v| v.as_f64()).unwrap_or(256.0);
            max_seq = sj.get("max_image_seq_len").and_then(|v| v.as_f64()).unwrap_or(8192.0);
            base_shift = sj.get("base_shift").and_then(|v| v.as_f64()).unwrap_or(0.5);
            max_shift = sj.get("max_shift").and_then(|v| v.as_f64()).unwrap_or(0.9);
            use_dyn = sj.get("use_dynamic_shifting").and_then(|v| v.as_bool()).unwrap_or(true);
            if let Some(st) = sj.get("shift_terminal").and_then(|v| v.as_f64()) {
                shift_term = st;
            }
        }
    }

    let n = *steps;
    let mut s = vec![0.0f64; n];
    for i in 0..n {
        let frac = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
        s[i] = 1.0 + frac * ((1.0 / n as f64) - 1.0);
    }
    if use_dyn {
        let m = (max_shift - base_shift) / (max_seq - base_seq);
        let b = base_shift - m * base_seq;
        let mu = (seq_len as f64) * m + b;
        let emu = mu.exp();
        for v in &mut s {
            if *v >= 1.0 {
                *v = 1.0;
            } else {
                *v = emu / (emu + (1.0 / *v - 1.0));
            }
        }
        if shift_term > 0.0 {
            let one_minus_last = 1.0 - *s.last().unwrap();
            let scale_f = one_minus_last / (1.0 - shift_term);
            for v in &mut s {
                *v = 1.0 - (1.0 - *v) / scale_f;
            }
        }
    }
    let mut out: Vec<f32> = s.into_iter().map(|v| v as f32).collect();
    out.push(0.0);
    out
}

/// Deterministic Box-Muller standard normal noise (identical across ranks for a given seed).
fn deterministic_randn(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        x.clamp(1e-12, 1.0 - 1e-12)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < n {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

fn compute_psnr(a: &[u8], b: &[u8]) -> f64 {
    let mut mse = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        mse += d * d;
    }
    mse /= a.len().max(1) as f64;
    if mse < 1e-12 {
        99.9
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/Qwen-Image-2.1-Turbo");
    let mut prompt = "A capybara wearing a wizard hat, reading a book by candlelight, oil painting".to_string();
    let mut out_path = PathBuf::from("/tmp/qimg21_out.png");
    let mut width: i32 = 1024;
    let mut height: i32 = 1024;
    let mut steps: usize = 8;
    let mut seed: u64 = 42;
    let mut repeat: usize = 2;
    let mut vae_halo: i32 = 6;
    let mut verify_vae = false;
    let mut cache_stride: usize = 1;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--prompt" => { i += 1; prompt = args[i].clone(); }
            "--out" => { i += 1; out_path = PathBuf::from(&args[i]); }
            "--width" => { i += 1; width = args[i].parse().unwrap(); }
            "--height" => { i += 1; height = args[i].parse().unwrap(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--repeat" => { i += 1; repeat = args[i].parse().unwrap(); }
            "--vae-halo" => { i += 1; vae_halo = args[i].parse().unwrap(); }
            "--verify-vae" => { verify_vae = true; }
            "--cache-stride" => { i += 1; cache_stride = args[i].parse().unwrap(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    // Strict co-resident GPU safety caps so live dsv41-serve on ms001-ms004 is never pressured!
    let _ = mlx_rs_core::memory::set_cache_limit(4 * 1024 * 1024 * 1024);
    let _ = mlx_rs_core::memory::set_wired_limit(24 * 1024 * 1024 * 1024);

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let world = dist.world();

    let lat_h = height / 16;
    let lat_w = width / 16;
    let s_img = (lat_h * lat_w) as usize;

    // 1. Broadcast sigmas from Rank 0
    let sigmas = if rank == 0 {
        let s = build_flowmatch_sigmas(&model_dir, &mut steps, s_img);
        let mut hdr = (s.len() as u32).to_le_bytes();
        dist.broadcast_bytes_from_rank0(&mut hdr)?;
        let mut sb = vec![0u8; s.len() * 4];
        for (idx, &v) in s.iter().enumerate() {
            sb[idx * 4..(idx + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        dist.broadcast_bytes_from_rank0(&mut sb)?;
        s
    } else {
        let mut hdr = [0u8; 4];
        dist.broadcast_bytes_from_rank0(&mut hdr)?;
        let n = u32::from_le_bytes(hdr) as usize;
        let mut sb = vec![0u8; n * 4];
        dist.broadcast_bytes_from_rank0(&mut sb)?;
        let mut s = Vec::with_capacity(n);
        for idx in 0..n {
            s.push(f32::from_le_bytes(sb[idx * 4..(idx + 1) * 4].try_into().unwrap()));
        }
        steps = n - 1;
        s
    };

    // 2. Encode prompt on Rank 0 with Qwen3-VL-8B, broadcast tiny [L_txt, 4096] BF16, then drop TE to free 16 GB RAM!
    let (txt_hidden, te_ms) = if rank == 0 {
        let te = Qwen3VLTextEncoder::load(&model_dir)?;
        let t0 = Instant::now();
        let emb = te.encode_prompt(&prompt)?;
        let te_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let l_txt = emb.shape()[0] as u32;
        let mut lbuf = l_txt.to_le_bytes();
        dist.broadcast_bytes_from_rank0(&mut lbuf)?;
        let bcast_emb = dist.broadcast_from_rank0(Some(&emb), &[l_txt as i32, 4096], Dtype::Bfloat16)?;
        drop(te);
        unsafe { mlx_sys::mlx_clear_cache() };
        (bcast_emb, te_ms)
    } else {
        let mut lbuf = [0u8; 4];
        dist.broadcast_bytes_from_rank0(&mut lbuf)?;
        let l_txt = u32::from_le_bytes(lbuf) as i32;
        let bcast_emb = dist.broadcast_from_rank0(None, &[l_txt, 4096], Dtype::Bfloat16)?;
        (bcast_emb, 0.0)
    };
    dist.barrier()?;

    // 3. Load + Quantize W8A8 NAX + TB5-Broadcast 32L DiT & AutoencoderKLQwenImage21 VAE
    let t_load = Instant::now();
    let dit = QwenImage21DiT::load(&model_dir, &dist)?;
    let vae = QwenImage21VAE::load(&model_dir, &dist)?;
    let load_s = t_load.elapsed().as_secs_f64();

    // 4. Precompute per-step AdaLN modulation tables once
    let mut mods = Vec::with_capacity(steps);
    for s_idx in 0..steps {
        mods.push(dit.compute_modulation(sigmas[s_idx])?);
    }

    let mut last_rgb = Vec::new();
    let mut last_latents: Option<Array> = None;

    for rep in 0..repeat {
        dist.barrier()?;
        let t_e2e = Instant::now();

        let mut prep = dit.prepare_generation(&txt_hidden, lat_h, lat_w, &dist)?;
        let noise = deterministic_randn(s_img * (IN_CH as usize), seed);
        let lat_full_f32 = Array::from_slice(&noise, &[s_img as i32, IN_CH]);
        let lat_full_bf16 = lat_full_f32.as_dtype(Dtype::Bfloat16)?;

        let pad_img = prep.sl_img * (world as i32) - prep.s_img;
        let lat_pad_f32 = if pad_img > 0 {
            let z = zeros::<f32>(&[pad_img, IN_CH])?;
            concatenate_axis(&[&lat_full_f32, &z], 0)?
        } else {
            lat_full_f32.clone()
        };
        let loi = (rank as i32) * prep.sl_img;
        let mut lat_loc_f32 = lat_pad_f32.index((loi..loi + prep.sl_img, ..)).contiguous()?;
        lat_loc_f32.eval()?;

        // Step 0: full [txt | img] + extract Prefix KV Cache
        let ts0 = Instant::now();
        let pred0_loc = dit.forward_step0(&lat_full_bf16, &mods[0], &mut prep, &dist)?;
        let dt0 = sigmas[1] - sigmas[0];
        lat_loc_f32 = lat_loc_f32
            .add(&pred0_loc.as_dtype(Dtype::Float32)?.multiply(Array::from_f32(dt0))?)?;
        lat_loc_f32.eval()?;
        dist.barrier()?;
        let step0_ms = ts0.elapsed().as_secs_f64() * 1000.0;

        // Steps 1..N-1: IMG-ONLY + Prefix KV Cache + UNMASKED SDPA + Ulysses SP=4 INT8 A2A!
        let ts1 = Instant::now();
        let mut last_pred = pred0_loc;
        for si in 1..steps {
            let skip = cache_stride > 1
                && steps >= 16
                && si >= 4
                && si < steps - 4
                && ((si - 4) % cache_stride != 0);
            if !skip {
                let lat_loc_bf16 = lat_loc_f32.as_dtype(Dtype::Bfloat16)?;
                last_pred = dit.forward_step_cached(&lat_loc_bf16, &mods[si], &prep, &dist)?;
            }
            let dti = sigmas[si + 1] - sigmas[si];
            lat_loc_f32 = lat_loc_f32
                .add(&last_pred.as_dtype(Dtype::Float32)?.multiply(Array::from_f32(dti))?)?;
            lat_loc_f32.eval()?;
        }
        dist.barrier()?;
        let steady_ms = ts1.elapsed().as_secs_f64() * 1000.0;

        // Gather final latents [S_img, 64] onto Rank 0
        let final_lat = if world > 1 {
            dist.all_gather(&lat_loc_f32)?.index((..prep.s_img, ..)).contiguous()?
        } else {
            lat_loc_f32.index((..prep.s_img, ..)).contiguous()?
        };
        final_lat.eval()?;
        let dit_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

        // Parallel Spatial-Strip VAE decode across all 4 Macs!
        let (rgb, vae_mid_ms, vae_strip_ms) = vae.decode_parallel(
            if rank == 0 { Some(&final_lat) } else { None },
            lat_h,
            lat_w,
            vae_halo,
            &dist,
        )?;
        let total_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

        if rank == 0 {
            let per_steady = if steps > 1 {
                steady_ms / (steps - 1) as f64
            } else {
                0.0
            };
            println!(
                "[rep {}/{}] world={} {}x{} steps={} halo={} | step0={:.1}ms steady={:.1}ms ({:.1}ms/step) dit={:.1}ms | vae_mid={:.1}ms vae_strip={:.1}ms (vae={:.1}ms) | TOTAL={:.3}s (te={:.1}ms load={:.2}s)",
                rep + 1,
                repeat,
                world,
                width,
                height,
                steps,
                vae_halo,
                step0_ms,
                steady_ms,
                per_steady,
                dit_ms,
                vae_mid_ms,
                vae_strip_ms,
                vae_mid_ms + vae_strip_ms,
                total_ms / 1000.0,
                te_ms,
                load_s,
            );
            last_rgb = rgb;
            last_latents = Some(final_lat);
        }
    }

    // Optional: verify 4-Mac Spatial-Strip VAE PSNR vs single-card full VAE on Rank 0!
    if verify_vae && rank == 0 && world > 1 {
        if let Some(ref lat) = last_latents {
            let single = Dist::single();
            let (ref_rgb, ref_mid, ref_up) = vae.decode_parallel(Some(lat), lat_h, lat_w, 0, &single)?;
            let psnr = compute_psnr(&last_rgb, &ref_rgb);
            println!(
                "[verify-vae] 1-Mac full VAE={:.1}ms (mid={:.1}ms up={:.1}ms) | 4-Mac halo={} PSNR={:.2} dB",
                ref_mid + ref_up,
                ref_mid,
                ref_up,
                vae_halo,
                psnr,
            );
        }
    }

    if rank == 0 && !last_rgb.is_empty() {
        let img = image::RgbImage::from_raw(width as u32, height as u32, last_rgb)
            .expect("valid RGB image buffer");
        img.save(&out_path)
            .map_err(|e| Exception::custom(format!("save {}: {e}", out_path.display())))?;
        println!("Saved image to {}", out_path.display());
    }

    dist.barrier()?;
    Ok(())
}
