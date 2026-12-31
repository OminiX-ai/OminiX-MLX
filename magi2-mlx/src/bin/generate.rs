//! 4-Mac distributed MAGI-2 (482B NVFP4) denoising CLI (`magi2-generate`).
//!
//! Supports T2V, I2V (`--image <path>`), and R2V (`--ref-groups <json>`), with Metal 4 NAX
//! INT8 GQA SageAttention-2 (`--sage-attn 1|0`) and 4-Mac synchronized TeaCache (`--teacache 0.15`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};

use magi2_mlx::{
    config::Magi2Config,
    dist::Dist,
    dit::Magi2Transformer,
    ear_vae::EarVaeEncoder,
    pipeline::{broadcast_references, encode_references, parse_ref_groups, run_denoise_loop},
    sequence::{latent_lengths, resolve_size, Magi2Sequence, References},
    wan_vae_enc::Wan22VaeEncoder,
};

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MAGI-2-NVFP4".to_string();
    let mut cond_path = String::new();
    let mut out_path = "/Users/Shared/models/MAGI-2-NVFP4/out_latents.safetensors".to_string();
    let mut image_path: Option<String> = None;
    let mut ref_groups_spec = String::new();
    let mut seconds = 5.0f64;
    let mut resolution = "540p".to_string();
    let mut aspect_ratio = "16:9".to_string();
    let mut fps = 25.0f64;
    let mut steps_override: Option<usize> = None;
    let mut max_layers: Option<usize> = None;
    let mut seed = 42u64;
    let mut teacache_thresh = 0.0f32;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--cond" => { i += 1; cond_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--image" => { i += 1; image_path = Some(args[i].clone()); }
            "--ref-groups" => { i += 1; ref_groups_spec = args[i].clone(); }
            "--seconds" => { i += 1; seconds = args[i].parse().unwrap(); }
            "--resolution" => { i += 1; resolution = args[i].clone(); }
            "--aspect-ratio" => { i += 1; aspect_ratio = args[i].clone(); }
            "--fps" => { i += 1; fps = args[i].parse().unwrap(); }
            "--steps" => { i += 1; steps_override = Some(args[i].parse().unwrap()); }
            "--max-layers" => { i += 1; max_layers = Some(args[i].parse().unwrap()); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--teacache" => { i += 1; teacache_thresh = args[i].parse().unwrap(); }
            "--sage-attn" => {
                i += 1;
                std::env::set_var("MAGI2_SAGE_ATTN", &args[i]);
            }
            "--sol-keep" => {
                i += 1;
                std::env::set_var("MAGI2_SOL_KEEP", &args[i]);
            }
            "--solver" => {
                i += 1;
                std::env::set_var("MAGI2_SOLVER", &args[i]);
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let cache_limit_gb: usize = std::env::var("MAGI2_MLX_CACHE_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    unsafe {
        let mut prev = 0usize;
        mlx_sys::mlx_set_cache_limit(&mut prev, cache_limit_gb << 30);
    }

    let dist = Dist::from_env()?;
    let mdir = PathBuf::from(&model_dir);
    let cfg = Magi2Config::load(mdir.join("config.json"))?;
    let ec = &cfg.evaluation_config;
    let steps = steps_override.unwrap_or(ec.num_inference_steps);
    let (width, height) = resolve_size(&resolution, &aspect_ratio)?;
    let (t_lat, a_lat) = latent_lengths(seconds, fps, ec.vae_stride[0]);
    let h_lat = height / ec.vae_stride[1];
    let w_lat = width / ec.vae_stride[2];

    if dist.is_main() {
        eprintln!(
            "[magi2-generate] world={}, {}x{} @ {}fps ({}s -> T={}, H={}, W={}, A={}), steps={}, seed={}, teacache={}, sage_attn={}, i2v={}, refs={}",
            dist.world(), width, height, fps, seconds, t_lat, h_lat, w_lat, a_lat, steps, seed,
            teacache_thresh,
            std::env::var("MAGI2_SAGE_ATTN").unwrap_or_else(|_| "1".into()),
            image_path.is_some(),
            !ref_groups_spec.is_empty()
        );
    }

    let t_load = Instant::now();
    let model = Magi2Transformer::load(&mdir, cfg.arch_config.clone(), &dist, max_layers)?;
    dist.barrier()?;
    if dist.is_main() {
        eprintln!(
            "[magi2-generate] {} layers loaded in {:.2}s",
            max_layers.unwrap_or(cfg.arch_config.num_layers),
            t_load.elapsed().as_secs_f64()
        );
    }

    // Rank 0 loads conditioning safetensors and encodes optional I2V first_frame + R2V references
    let mut cond_r0 = if dist.is_main() {
        let m = Array::load_safetensors(&cond_path)
            .map_err(|e| Exception::custom(format!("load cond {cond_path}: {e:?}")))?;
        Some(m)
    } else {
        None
    };

    let mut refs_r0: Option<References> = if dist.is_main() {
        Some(References::default())
    } else {
        None
    };
    if dist.is_main() {
        let groups = parse_ref_groups(&ref_groups_spec)?;
        let need_wan = image_path.is_some()
            || groups.iter().any(|g| g.image_path.is_some() || g.video_path.is_some());
        let need_ear = groups.iter().any(|g| g.audio_path.is_some() || g.video_path.is_some());

        let wan_enc = if need_wan {
            let p = mdir.join("vae/wan22_vae_enc.safetensors");
            Some(Wan22VaeEncoder::load(&p, Dtype::Float32)?)
        } else {
            None
        };
        if let Some(ref img_p) = image_path {
            let t_enc = Instant::now();
            let ff = wan_enc.as_ref().unwrap().encode_first_frame(img_p, width, height)?;
            eprintln!(
                "[magi2-generate] encoded I2V first frame {img_p} -> {:?} in {:.2}s",
                ff.shape(),
                t_enc.elapsed().as_secs_f64()
            );
            cond_r0.as_mut().unwrap().insert("first_frame".to_string(), ff);
        }
        if !groups.is_empty() {
            let t_ref = Instant::now();
            let ear_enc = if need_ear {
                Some(EarVaeEncoder::load(
                    mdir.join("ear_vae/ear_vae_44k.safetensors"),
                    mdir.join("audio_latent_stats.safetensors"),
                )?)
            } else {
                None
            };
            let refs = match (wan_enc.as_ref(), ear_enc.as_ref()) {
                (Some(w), Some(e)) => encode_references(&groups, w, e)?,
                (Some(w), None) => {
                    let mut r = References::default();
                    for g in &groups {
                        if let Some(ref ip) = g.image_path {
                            r.images.push(w.encode_reference_image(ip)?);
                        }
                    }
                    r
                }
                (None, Some(e)) => {
                    let mut r = References::default();
                    for g in &groups {
                        if let Some(ref ap) = g.audio_path {
                            r.audios.push(e.encode_audio_file(ap)?);
                            r.audio_parents.push(-1);
                        }
                    }
                    r
                }
                (None, None) => References::default(),
            };
            eprintln!(
                "[magi2-generate] encoded R2V refs (aud={}, img={}, vid={}) in {:.2}s",
                refs.audios.len(), refs.images.len(), refs.videos.len(),
                t_ref.elapsed().as_secs_f64()
            );
            refs_r0 = Some(refs);
        }
        unsafe { mlx_sys::mlx_clear_cache(); }
    }

    let meta_r0 = cond_r0.as_ref().map(|m| {
        let text_len = m["text"].shape()[0];
        let has_ff = if m.contains_key("first_frame") { 1i32 } else { 0 };
        let has_vn = if m.contains_key("video_noise") { 1i32 } else { 0 };
        let has_an = if m.contains_key("audio_noise") { 1i32 } else { 0 };
        Array::from_slice(&[text_len, has_ff, has_vn, has_an], &[4])
    });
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
    let refs = broadcast_references(&dist, refs_r0.as_ref())?;

    mlx_rs::random::seed(seed)?;
    let video_init = if has_vn {
        dist.broadcast_from_rank0(
            cond_r0.as_ref().map(|m| &m["video_noise"]),
            &[ec.z_dim as i32, t_lat as i32, h_lat as i32, w_lat as i32],
            Dtype::Float32,
        )?
    } else {
        mlx_rs::random::normal::<f32>(&[ec.z_dim as i32, t_lat as i32, h_lat as i32, w_lat as i32], None, None, None)?
    };
    let audio_init = if has_an {
        dist.broadcast_from_rank0(
            cond_r0.as_ref().map(|m| &m["audio_noise"]),
            &[a_lat as i32, cfg.arch_config.audio_in_channels as i32],
            Dtype::Float32,
        )?
    } else {
        mlx_rs::random::normal::<f32>(&[a_lat as i32, cfg.arch_config.audio_in_channels as i32], None, None, None)?
    };

    let seq = Magi2Sequence::build_with_refs(
        &ec.data_proxy_config,
        (t_lat, h_lat, w_lat),
        fps,
        ec.vae_stride[0],
        a_lat,
        &text,
        &refs,
        dist.world(),
    )?;
    if dist.is_main() {
        eprintln!(
            "[magi2-generate] sequence valid={} total={} tokens (ref_tokens={})",
            seq.valid, seq.total, seq.ref_tokens
        );
    }

    let t_denoise = Instant::now();
    let (video, audio, skipped) = run_denoise_loop(
        &model,
        &cfg,
        &dist,
        &seq,
        video_init,
        audio_init,
        first_frame.as_ref(),
        steps,
        teacache_thresh,
    )?;
    dist.barrier()?;

    if dist.is_main() {
        eprintln!(
            "[magi2-generate] denoising done in {:.2}s (skipped {skipped}/{steps} via TeaCache); saving {}",
            t_denoise.elapsed().as_secs_f64(),
            out_path
        );
        let mut out_map = HashMap::new();
        out_map.insert("video_latent".to_string(), video.contiguous()?);
        out_map.insert("audio_latent".to_string(), audio.contiguous()?);
        Array::save_safetensors(out_map, None, &out_path)
            .map_err(|e| Exception::custom(format!("save {out_path}: {e:?}")))?;
        eprintln!("[magi2-generate] WROTE {out_path}");
    }
    Ok(())
}
