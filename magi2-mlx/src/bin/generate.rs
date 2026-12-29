//! 4-Mac distributed MAGI-2 (482B NVFP4) denoising engine (`magi2-generate`).
//!
//! Reads pre-encoded Qwen3.5-27B prompt features (`--cond cond.safetensors`, containing `text` [L, 5120]
//! and optional `first_frame` [48, 1, H, W] and optional deterministic `video_noise` / `audio_noise`),
//! runs 16-step shifted Euler denoising across 4 Macs on Metal 4 NAX `nvfp4`, and writes denoised
//! `(video_latent [48, T, H, W], audio_latent [A, 64])` to `--out latents.safetensors`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, zeros},
    Array, Dtype,
};

use magi2_mlx::{
    config::Magi2Config,
    dist::Dist,
    dit::Magi2Transformer,
    sequence::{latent_lengths, resolve_size, shift_schedule, Magi2Sequence},
};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MAGI-2-NVFP4".to_string();
    let mut cond_path = String::new();
    let mut out_path = "/Users/Shared/models/MAGI-2-NVFP4/out_latents.safetensors".to_string();
    let mut seconds = 5.0f64;
    let mut resolution = "540p".to_string();
    let mut aspect_ratio = "16:9".to_string();
    let mut fps = 12.5f64;
    let mut steps_override: Option<usize> = None;
    let mut max_layers: Option<usize> = None;
    let mut seed = 42u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--cond" => { i += 1; cond_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--seconds" => { i += 1; seconds = args[i].parse().unwrap(); }
            "--resolution" => { i += 1; resolution = args[i].clone(); }
            "--aspect-ratio" => { i += 1; aspect_ratio = args[i].clone(); }
            "--fps" => { i += 1; fps = args[i].parse().unwrap(); }
            "--steps" => { i += 1; steps_override = Some(args[i].parse().unwrap()); }
            "--max-layers" => { i += 1; max_layers = Some(args[i].parse().unwrap()); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let cache_limit_gb: usize = std::env::var("MAGI2_MLX_CACHE_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    unsafe {
        let mut prev = 0usize;
        mlx_sys::mlx_set_cache_limit(&mut prev, cache_limit_gb << 30);
    }

    let dist = Dist::from_env()?;
    let cfg = Magi2Config::load(PathBuf::from(&model_dir).join("config.json"))?;
    let ec = &cfg.evaluation_config;
    let steps = steps_override.unwrap_or(ec.num_inference_steps);
    let (width, height) = resolve_size(&resolution, &aspect_ratio)?;
    let (t_lat, a_lat) = latent_lengths(seconds, fps, ec.vae_stride[0]);
    let h_lat = height / ec.vae_stride[1];
    let w_lat = width / ec.vae_stride[2];

    if dist.is_main() {
        eprintln!(
            "[magi2-generate] world={}, {}x{} @ {}fps ({}s -> T={}, H={}, W={}, A={}), steps={}, seed={}",
            dist.world(), width, height, fps, seconds, t_lat, h_lat, w_lat, a_lat, steps, seed
        );
    }

    let t_load = Instant::now();
    let model = Magi2Transformer::load(&model_dir, cfg.arch_config.clone(), &dist, max_layers)?;
    dist.barrier()?;
    if dist.is_main() {
        eprintln!(
            "[magi2-generate] {} layers loaded in {:.2}s",
            max_layers.unwrap_or(cfg.arch_config.num_layers),
            t_load.elapsed().as_secs_f64()
        );
    }

    // Load conditioning features (broadcast from rank 0)
    let cond_r0 = if dist.is_main() {
        let m = Array::load_safetensors(&cond_path)
            .map_err(|e| Exception::custom(format!("load cond {cond_path}: {e:?}")))?;
        Some(m)
    } else {
        None
    };

    let meta_r0 = if dist.is_main() {
        let m = cond_r0.as_ref().unwrap();
        let text_len = m["text"].shape()[0];
        let has_ff = if m.contains_key("first_frame") { 1i32 } else { 0 };
        let has_vn = if m.contains_key("video_noise") { 1i32 } else { 0 };
        let has_an = if m.contains_key("audio_noise") { 1i32 } else { 0 };
        Some(Array::from_slice(&[text_len, has_ff, has_vn, has_an], &[4]))
    } else {
        None
    };
    let meta = dist.broadcast_from_rank0(meta_r0.as_ref(), &[4], Dtype::Int32)?;
    meta.eval()?;
    let ms = meta.as_slice::<i32>();
    let (text_len, has_ff, has_vn, has_an) = (ms[0], ms[1] != 0, ms[2] != 0, ms[3] != 0);

    let text = dist.broadcast_from_rank0(
        cond_r0.as_ref().map(|m| &m["text"]),
        &[text_len, cfg.arch_config.text_in_channels as i32],
        Dtype::Bfloat16,
    )?;
    let first_frame = if has_ff {
        Some(dist.broadcast_from_rank0(
            cond_r0.as_ref().map(|m| &m["first_frame"]),
            &[ec.z_dim as i32, 1, h_lat as i32, w_lat as i32],
            Dtype::Float32,
        )?)
    } else {
        None
    };

    mlx_rs::random::seed(seed)?;
    let mut video = if has_vn {
        dist.broadcast_from_rank0(
            cond_r0.as_ref().map(|m| &m["video_noise"]),
            &[ec.z_dim as i32, t_lat as i32, h_lat as i32, w_lat as i32],
            Dtype::Float32,
        )?
    } else {
        mlx_rs::random::normal::<f32>(&[ec.z_dim as i32, t_lat as i32, h_lat as i32, w_lat as i32], None, None, None)?
    };
    let mut audio = if has_an {
        dist.broadcast_from_rank0(
            cond_r0.as_ref().map(|m| &m["audio_noise"]),
            &[a_lat as i32, cfg.arch_config.audio_in_channels as i32],
            Dtype::Float32,
        )?
    } else {
        mlx_rs::random::normal::<f32>(&[a_lat as i32, cfg.arch_config.audio_in_channels as i32], None, None, None)?
    };

    let seq = Magi2Sequence::build_t2v_i2v(
        &ec.data_proxy_config,
        (t_lat, h_lat, w_lat),
        fps,
        ec.vae_stride[0],
        a_lat,
        &text,
        dist.world(),
    )?;
    if dist.is_main() {
        eprintln!("[magi2-generate] sequence valid={} total={} tokens", seq.valid, seq.total);
    }

    let video_ts = shift_schedule(steps, ec.shift);
    let audio_ts = shift_schedule(steps, ec.audio_shift);
    let v_ch = ec.z_dim as i32;
    let a_ch = cfg.arch_config.audio_in_channels as i32;
    let out_ch = v_ch.max(a_ch);
    let rest_zeros = zeros::<f32>(&[(seq.total - seq.v_tokens - seq.a_tokens) as i32, out_ch])?;
    let vid_pad_zeros = if v_ch < out_ch {
        Some(zeros::<f32>(&[seq.v_tokens as i32, out_ch - v_ch])?)
    } else {
        None
    };

    let t_denoise = Instant::now();
    for step in 0..steps {
        let t_step = Instant::now();
        if let Some(ref ff) = first_frame {
            video = concatenate_axis(&[ff, &video.index((.., 1.., .., ..))], 1)?;
        }
        let mut vt_vec = vec![video_ts[step]; t_lat];
        if first_frame.is_some() {
            vt_vec[0] = 0.0;
        }
        let tf = seq.build_time_features(&vt_vec, audio_ts[step]);

        // Pack x [total, 64]: [video_tokens | audio_tokens | zeros]
        let v_tok = video.reshape(&[v_ch, seq.v_tokens as i32])?.t();
        let v_tok_64 = if let Some(ref zp) = vid_pad_zeros {
            concatenate_axis(&[&v_tok, zp], 1)?
        } else {
            v_tok
        };
        let x_all = concatenate_axis(&[&v_tok_64, &audio, &rest_zeros], 0)?;

        let out = model.forward(
            &x_all,
            &seq.text_padded,
            &seq.coords_4axis,
            &seq.modality,
            &tf,
            seq.valid,
            &dist,
        )?;

        let v_vel = out
            .index((..(seq.v_tokens as i32), ..v_ch))
            .reshape(&[t_lat as i32, h_lat as i32, w_lat as i32, v_ch])?
            .transpose_axes(&[3, 0, 1, 2])?;
        let a_vel = out.index((seq.v_tokens as i32)..((seq.v_tokens + seq.a_tokens) as i32));

        let dt_v = video_ts[step] - video_ts[step + 1];
        let dt_a = audio_ts[step] - audio_ts[step + 1];
        video = video.subtract(&v_vel.multiply(Array::from_f32(dt_v))?)?;
        if let Some(ref ff) = first_frame {
            video = concatenate_axis(&[ff, &video.index((.., 1.., .., ..))], 1)?;
        }
        audio = audio.subtract(&a_vel.multiply(Array::from_f32(dt_a))?)?;
        mlx_rs::transforms::eval([&video, &audio])?;

        if dist.is_main() {
            eprintln!("[magi2-generate] step {}/{} in {:.2}s", step + 1, steps, t_step.elapsed().as_secs_f64());
        }
    }
    dist.barrier()?;

    if dist.is_main() {
        eprintln!("[magi2-generate] denoising done in {:.2}s; saving {}", t_denoise.elapsed().as_secs_f64(), out_path);
        let mut out_map = HashMap::new();
        out_map.insert("video_latent".to_string(), video.contiguous()?);
        out_map.insert("audio_latent".to_string(), audio.contiguous()?);
        Array::save_safetensors(out_map, None, &out_path)
            .map_err(|e| Exception::custom(format!("save {out_path}: {e:?}")))?;
        eprintln!("[magi2-generate] WROTE {out_path}");
    }
    Ok(())
}
