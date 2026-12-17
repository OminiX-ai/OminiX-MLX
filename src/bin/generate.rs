//! End-to-end 4-Mac MiniMax-H3 Text-to-Video+Audio generator in native OminiX-MLX.
//!
//! Supports:
//!   - Classic BF16 / Turbo 4-step LoRA + 36-layer ViT Video VAE
//!   - Real-Time `Lakonik/pi-H3` 2-step/4-step DWD (`SolH3DWDHead`, zero 36L Video VAE, pruned rank-8 AdaLN)
//!   - Training-free `Sol-Attn` block-sparse 3D video attention with exact centroid residual
//!   - 22 MB `TinyH3VideoDecoder` (`taeh3_madebyollin.safetensors`, ~60-150 ms 4-Mac decode)
//!   - Custom working resolution (`--width` / `--height`) + `<15 ms` Metal Lanczos-3+CAS 2x SR upscaler.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{clip, indexing::IndexOp},
    Array, Dtype,
};

use minimax_h3_mlx::{
    audio_vae::AudioVAEDecoder,
    dist::Dist,
    dit::{MiniMaxH3DiT, ParallelMode},
    lora::LoRAStore,
    packing::{
        align_num_frames, audio_latent_num_frames, patchify_video_latents, resolve_canvas_size,
        unpack_audio_tokens, unpatchify_video_tokens, video_latent_num_frames, PackedSequence,
    },
    pi_h3::PiH3Adapter,
    scheduler::{MiniMaxH3Scheduler, ScheduleKind},
    sol_attn::SolAttnConfig,
    text_encoder::Qwen3VLTextEncoder,
    tiny_vae::TinyH3VideoDecoder,
    upscaler::upscale_rgb_metal,
    video_vae::VideoVAEDecoder,
};

fn write_wav_stereo_f32(path: &std::path::Path, wav: &Array, sample_rate: u32) -> Result<(), Exception> {
    let flat = wav.reshape(&[2, -1])?.transpose_axes(&[1, 0])?.contiguous()?;
    flat.eval()?;
    let data: &[f32] = flat.as_slice::<f32>();
    let num_samples = data.len();
    let mut pcm = Vec::with_capacity(num_samples * 2);
    for &s in data {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        pcm.extend_from_slice(&q.to_le_bytes());
    }
    let data_bytes = pcm.len() as u32;
    let riff_size = 36 + data_bytes;
    let mut f = File::create(path).map_err(|e| Exception::custom(format!("create wav: {e}")))?;
    f.write_all(b"RIFF").unwrap();
    f.write_all(&riff_size.to_le_bytes()).unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap();
    f.write_all(&2u16.to_le_bytes()).unwrap();
    f.write_all(&sample_rate.to_le_bytes()).unwrap();
    f.write_all(&(sample_rate * 4).to_le_bytes()).unwrap();
    f.write_all(&4u16.to_le_bytes()).unwrap();
    f.write_all(&16u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&data_bytes.to_le_bytes()).unwrap();
    f.write_all(&pcm).unwrap();
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MiniMax-H3/FL2VA".to_string();
    let mut prompt = "A cinematic tracking shot of ocean waves crashing against dark volcanic cliffs at golden sunset, warm amber sunlight reflecting on spray, crisp crashing surf and distant seagulls.".to_string();
    let mut seconds = 5.0f64;
    let mut req_width: Option<usize> = None;
    let mut req_height: Option<usize> = None;
    let mut upscale_w: Option<usize> = None;
    let mut upscale_h: Option<usize> = None;
    let mut steps = 4usize;
    let mut schedule_s = "simple".to_string();
    let mut seed = 42u64;
    let mut mode_s = "sp-tp".to_string();
    let mut lora_path: Option<String> = None;
    let mut lora_scale = 1.0f32;
    let mut pi_h3_path: Option<String> = None;
    let mut pruned_adaln_path = "/Users/Shared/models/MiniMax-H3/pruned_adaln/folded_biases.safetensors".to_string();
    let mut sol_keep: Option<f32> = None;
    let mut tiny_vae_path: Option<String> = None;
    let mut vae_dtype_s = "float16".to_string();
    let mut vae_batch = 8usize;
    let mut out_dir = "/Users/Shared/h3-agy/out".to_string();
    let mut save_latents = false;
    let mut load_latents_init: Option<String> = None;
    let mut nax_group: Option<i32> = None;
    let mut use_bf16_nax = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--prompt" => { i += 1; prompt = args[i].clone(); }
            "--seconds" => { i += 1; seconds = args[i].parse().unwrap(); }
            "--width" => { i += 1; req_width = Some(args[i].parse().unwrap()); }
            "--height" => { i += 1; req_height = Some(args[i].parse().unwrap()); }
            "--upscale-w" => { i += 1; upscale_w = Some(args[i].parse().unwrap()); }
            "--upscale-h" => { i += 1; upscale_h = Some(args[i].parse().unwrap()); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--schedule" => { i += 1; schedule_s = args[i].clone(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--mode" => { i += 1; mode_s = args[i].clone(); }
            "--lora" => { i += 1; lora_path = Some(args[i].clone()); }
            "--lora-scale" => { i += 1; lora_scale = args[i].parse().unwrap(); }
            "--pi-h3" => { i += 1; pi_h3_path = Some(args[i].clone()); }
            "--pruned-adaln" => { i += 1; pruned_adaln_path = args[i].clone(); }
            "--sol-attn" => { i += 1; sol_keep = Some(args[i].parse().unwrap()); }
            "--tiny-vae" => { i += 1; tiny_vae_path = Some(args[i].clone()); }
            "--vae-dtype" => { i += 1; vae_dtype_s = args[i].clone(); }
            "--vae-batch" => { i += 1; vae_batch = args[i].parse().unwrap(); }
            "--out-dir" => { i += 1; out_dir = args[i].clone(); }
            "--save-latents" => { save_latents = true; }
            "--init-safetensors" => { i += 1; load_latents_init = Some(args[i].clone()); }
            "--nax-group" => { i += 1; nax_group = Some(args[i].parse().unwrap()); }
            "--no-bf16-nax" => { use_bf16_nax = false; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let mode = if dist.world() == 1 {
        ParallelMode::Single
    } else {
        match mode_s.as_str() {
            "single" => ParallelMode::Single,
            "sp-tp" | "sptp" => ParallelMode::SpTp,
            "sp-tp-pipe" | "sptp-pipe" | "pipe" => ParallelMode::SpTpPipe,
            "ulysses" => ParallelMode::Ulysses,
            other => panic!("unknown mode: {other}"),
        }
    };
    let vae_dtype = match vae_dtype_s.as_str() {
        "float16" | "fp16" => Dtype::Float16,
        "bfloat16" | "bf16" => Dtype::Bfloat16,
        "float32" | "fp32" => Dtype::Float32,
        other => panic!("unknown vae-dtype: {other}"),
    };

    let (default_h, default_w) = resolve_canvas_size(16.0, 9.0);
    let height = req_height.unwrap_or(default_h);
    let width = req_width.unwrap_or(default_w);
    assert!(height % 32 == 0 && width % 32 == 0, "height/width must be multiples of 32");
    let frames = align_num_frames((seconds * 24.0).round() as usize);
    let lf = video_latent_num_frames(frames);
    let lh = height / 16;
    let lw = width / 16;
    let la = audio_latent_num_frames(frames);

    let t_total = Instant::now();

    // =========================================================================
    // Phase 1: Truncated 50-layer Qwen3-VL-32B Text Encoder (TP=world)
    // =========================================================================
    dist.barrier()?;
    let t_te_load = Instant::now();
    let te = Qwen3VLTextEncoder::load(format!("{model_dir}/text_encoder"), 50, &dist)?;
    dist.barrier()?;
    let te_load_s = t_te_load.elapsed().as_secs_f64();

    let t_te_run = Instant::now();
    let (text_embeds, text_tags) = te.encode_prompt(&prompt, &dist)?;
    dist.barrier()?;
    let te_run_s = t_te_run.elapsed().as_secs_f64();
    drop(te);
    unsafe { mlx_sys::mlx_clear_cache() };

    if rank == 0 {
        println!(
            "[Phase 1] TextEncoder (TP={}): tokens={} load={:.2}s encode={:.2}s",
            dist.world(), text_tags.len(), te_load_s, te_run_s
        );
    }

    // Build packed geometry & schedule
    let layout = PackedSequence::build(&text_tags, lf, lh, lw, la, [1, 2, 2], &[])?;
    let (cos, sin) = layout.build_rope(16, 10000.0)?;
    let sched_kind = match schedule_s.as_str() {
        "simple" => ScheduleKind::SimpleEuler,
        "diffusers" => ScheduleKind::DiffusersEuler,
        "piflow" | "pi-flow" => ScheduleKind::PiFlowEuler,
        other => panic!("unknown schedule: {other} (expected simple|diffusers|piflow)"),
    };
    let sched_arg = if sched_kind == ScheduleKind::DiffusersEuler { steps + 1 } else { steps };
    let v_sched = MiniMaxH3Scheduler::new(12.0, sched_arg, sched_kind);
    let a_sched = MiniMaxH3Scheduler::new(3.0, sched_arg, sched_kind);
    let num_steps = v_sched.num_steps();
    let mut ts: Vec<f32> = Vec::new();
    for &v in &v_sched.timesteps {
        if !ts.contains(&v) {
            ts.push(v);
        }
    }
    for &a in &a_sched.timesteps {
        if !ts.contains(&a) {
            ts.push(a);
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let sol_cfg = sol_keep.map(|keep_frac| SolAttnConfig {
        prefix: layout.video_start as i32,
        bq: ((lh / 2) * (lw / 2)) as i32,
        bk: 64,
        keep_frac,
        chunk_q: 10,
        temporal_anchor: true,
    });

    // =========================================================================
    // Phase 2: 33B MiniMax-H3 DiT (Standard or pi-H3 2-step DWD + Sol-Attn)
    // =========================================================================
    dist.barrier()?;
    let t_dit_load = Instant::now();
    let pi_adapter = match pi_h3_path.as_deref() {
        Some(p) => Some(PiH3Adapter::load(p, &pruned_adaln_path)?),
        None => None,
    };
    let lora = match (pi_adapter.is_none(), lora_path.as_deref()) {
        (true, Some(p)) => Some(LoRAStore::load(p, lora_scale)?),
        _ => None,
    };
    let (dit, cache) = if let Some(ref pi) = pi_adapter {
        MiniMaxH3DiT::load_with_pi_h3(
            format!("{model_dir}/transformer"),
            pi,
            &ts,
            mode,
            &dist,
            nax_group,
            use_bf16_nax,
        )?
    } else {
        MiniMaxH3DiT::load_with_modulation_cache(
            format!("{model_dir}/transformer"),
            &ts,
            mode,
            &dist,
            lora.as_ref(),
            nax_group,
            use_bf16_nax,
        )?
    };
    dist.barrier()?;
    let dit_load_s = t_dit_load.elapsed().as_secs_f64();

    let (mut video_rows, mut audio_rows) = if let Some(ref init_path) = load_latents_init {
        let init = Array::load_safetensors(init_path)
            .map_err(|e| Exception::custom(format!("load init safetensors: {e:?}")))?;
        let v_init = init.get("video_noise").expect("missing video_noise").as_dtype(Dtype::Float32)?;
        let a_init = init.get("audio_noise").expect("missing audio_noise").as_dtype(Dtype::Float32)?;
        (patchify_video_latents(&v_init, [1, 2, 2])?, a_init.transpose_axes(&[0, 2, 1])?.reshape(&[-1, 32])?)
    } else {
        mlx_rs::random::seed(seed)?;
        let v_noise = mlx_rs::random::normal::<f32>(&[1, 24, lf as i32, lh as i32, lw as i32], None, None, None)?;
        let a_noise = mlx_rs::random::normal::<f32>(&[2, 32, la as i32], None, None, None)?;
        (
            patchify_video_latents(&v_noise, [1, 2, 2])?,
            a_noise.transpose_axes(&[0, 2, 1])?.reshape(&[-1, 32])?,
        )
    };
    mlx_rs::transforms::eval([&video_rows, &audio_rows])?;

    let use_dwd = pi_adapter.is_some() && tiny_vae_path.is_none();
    let t_denoise = Instant::now();
    let refined_text = dit.encode_text_tokens(&text_embeds)?;
    let mut final_vid_hidden: Option<Array> = None;
    let mut final_vt_idx: i32 = 0;

    for s in 0..num_steps {
        let vt = v_sched.timesteps[s];
        let at = a_sched.timesteps[s];
        let vt_idx = ts.iter().position(|&x| x == vt).unwrap() as i32;
        let at_idx = ts.iter().position(|&x| x == at).unwrap() as i32;
        let (t_idx, adaln_idx) = layout.build_step_adaln_indices(vt_idx, at_idx, 0);
        let want_hidden = use_dwd && (s + 1 == num_steps);

        let ts0 = Instant::now();
        let (v_vel, a_vel, vid_hid) = dit.forward_step_ext(
            &refined_text,
            &video_rows,
            &audio_rows,
            &layout,
            &t_idx,
            &adaln_idx,
            &cos,
            &sin,
            &cache,
            &dist,
            sol_cfg.as_ref(),
            want_hidden,
        )?;
        if want_hidden {
            final_vid_hidden = vid_hid;
            final_vt_idx = vt_idx;
        }
        video_rows = v_sched.step_euler(s, &v_vel, &video_rows)?;
        audio_rows = a_sched.step_euler(s, &a_vel, &audio_rows)?;
        mlx_rs::transforms::eval([&video_rows, &audio_rows])?;
        dist.barrier()?;
        let dt = ts0.elapsed().as_secs_f64();
        if rank == 0 {
            println!("  [DiT] step {}/{}: {:.2}s", s + 1, num_steps, dt);
        }
    }
    let dit_denoise_s = t_denoise.elapsed().as_secs_f64();
    let dwd_scale_final = cache.dwd_scale.as_ref().map(|a| a.index(final_vt_idx));
    let dwd_shift_final = cache.dwd_shift.as_ref().map(|a| a.index(final_vt_idx));
    drop(dit);
    drop(cache);
    drop(lora);
    unsafe { mlx_sys::mlx_clear_cache() };

    let video_latents = unpatchify_video_tokens(&video_rows, lf, lh, lw, 24, [1, 2, 2])?;
    let audio_latents = unpack_audio_tokens(&audio_rows, la)?;
    mlx_rs::transforms::eval([&video_latents, &audio_latents])?;

    if rank == 0 {
        println!(
            "[Phase 2] DiT ({:?}, world={}, sol={:?}): seq={} load+adaln={:.2}s denoise={:.2}s ({:.2}s/step)",
            mode, dist.world(), sol_keep, layout.seq_len, dit_load_s, dit_denoise_s, dit_denoise_s / num_steps as f64
        );
        if save_latents {
            std::fs::create_dir_all(&out_dir).ok();
            let mut map: HashMap<String, Array> = HashMap::new();
            map.insert("video_latents".to_string(), video_latents.clone());
            map.insert("audio_latents".to_string(), audio_latents.clone());
            map.insert("text_embeds".to_string(), text_embeds.clone());
            Array::save_safetensors(map, None, PathBuf::from(&out_dir).join("latents.safetensors"))
                .map_err(|e| Exception::custom(format!("save latents: {e:?}")))?;
        }
    }

    // =========================================================================
    // Phase 3: Video Decode (DWD SolH3DWDHead OR TinyVAE OR Full 36L ViT VAE) + AudioVAE
    // =========================================================================
    dist.barrier()?;
    let t_vdec_load = Instant::now();
    let (vdec_name, vvae_load_s, vvae_dec_s, rgb_f32_opt) = if use_dwd {
        let head = pi_adapter.as_ref().unwrap().build_dwd_head(&dist, Dtype::Bfloat16)?;
        dist.barrier()?;
        let load_s = t_vdec_load.elapsed().as_secs_f64();
        let td = Instant::now();
        let rgb = head.decode_from_dit_hidden(
            final_vid_hidden.as_ref().unwrap(),
            dwd_scale_final.as_ref().unwrap(),
            dwd_shift_final.as_ref().unwrap(),
            lf,
            lh / 2,
            lw / 2,
            frames,
            &dist,
        )?;
        dist.barrier()?;
        let dec_s = td.elapsed().as_secs_f64();
        drop(head);
        ("DWD-Sol8L", load_s, dec_s, if rank == 0 { Some(rgb) } else { None })
    } else if let Some(ref tpath) = tiny_vae_path {
        let tvae = TinyH3VideoDecoder::load(tpath, Dtype::Float16)?;
        dist.barrier()?;
        let load_s = t_vdec_load.elapsed().as_secs_f64();
        let td = Instant::now();
        let rgb = tvae.decode_distributed(&video_latents, frames, &dist)?;
        dist.barrier()?;
        let dec_s = td.elapsed().as_secs_f64();
        drop(tvae);
        ("TinyVAE", load_s, dec_s, if rank == 0 { Some(rgb) } else { None })
    } else {
        let vvae = VideoVAEDecoder::load(format!("{model_dir}/video_vae"), vae_dtype, vae_batch)?;
        dist.barrier()?;
        let load_s = t_vdec_load.elapsed().as_secs_f64();
        let td = Instant::now();
        let z_denorm = vvae.denormalize(&video_latents)?;
        let video_opt = vvae.decode_distributed(&z_denorm, &dist)?;
        dist.barrier()?;
        let dec_s = td.elapsed().as_secs_f64();
        drop(vvae);
        let rgb_opt = if rank == 0 {
            let vid = video_opt.unwrap().index((0, .., ..frames as i32, .., ..));
            let p_mean = Array::from_slice(&[0.485f32, 0.456, 0.406], &[3, 1, 1, 1]);
            let p_std = Array::from_slice(&[0.229f32, 0.224, 0.225], &[3, 1, 1, 1]);
            let f32_rgb = clip(&vid.multiply(&p_std)?.add(&p_mean)?, (0.0f32, 1.0f32))?
                .transpose_axes(&[1, 2, 3, 0])?
                .contiguous()?;
            Some(f32_rgb)
        } else {
            None
        };
        ("ViT-36L", load_s, dec_s, rgb_opt)
    };
    drop(pi_adapter);
    unsafe { mlx_sys::mlx_clear_cache() };

    if rank == 0 {
        let mut rgb_f32 = rgb_f32_opt.unwrap();
        let mut out_w = width;
        let mut out_h = height;
        let mut sr_s = 0.0f64;
        if let (Some(uw), Some(uh)) = (upscale_w, upscale_h) {
            let tsr = Instant::now();
            rgb_f32 = upscale_rgb_metal(&rgb_f32, uh as i32, uw as i32)?;
            rgb_f32.eval()?;
            sr_s = tsr.elapsed().as_secs_f64();
            out_w = uw;
            out_h = uh;
        }

        let ta0 = Instant::now();
        let avae = AudioVAEDecoder::load(format!("{model_dir}/audio_vae"))?;
        let avae_load_s = ta0.elapsed().as_secs_f64();
        let ta1 = Instant::now();
        let az_denorm = avae.denormalize(&audio_latents)?;
        let wav = avae.decode(&az_denorm)?;
        let avae_dec_s = ta1.elapsed().as_secs_f64();

        std::fs::create_dir_all(&out_dir).ok();
        write_wav_stereo_f32(&PathBuf::from(&out_dir).join("audio.wav"), &wav, avae.sample_rate as u32)?;

        let rgb_u8 = rgb_f32
            .multiply(Array::from_f32(255.0))?
            .round(None)?
            .as_dtype(Dtype::Uint8)?
            .contiguous()?;
        rgb_u8.eval()?;
        let rgb_path = PathBuf::from(&out_dir).join("video.rgb");
        std::fs::write(&rgb_path, rgb_u8.as_slice::<u8>())
            .map_err(|e| Exception::custom(format!("write video.rgb: {e}")))?;

        let total_s = t_total.elapsed().as_secs_f64();
        println!(
            "[Phase 3] {vdec_name} (world={}): load={:.2}s decode={:.2}s sr={:.2}s | AudioVAE: load={:.2}s decode={:.2}s",
            dist.world(), vvae_load_s, vvae_dec_s, sr_s, avae_load_s, avae_dec_s
        );
        println!(
            "SUMMARY mode={:?} world={} work={}x{} out={}x{} frames={} steps={} vdec={} sol={:?} total_s={:.2} te_s={:.2} dit_load_s={:.2} dit_denoise_s={:.2} sec_per_step={:.2} vvae_s={:.2} sr_s={:.2} avae_s={:.2}",
            mode, dist.world(), width, height, out_w, out_h, frames, num_steps, vdec_name, sol_keep,
            total_s, te_load_s + te_run_s, dit_load_s, dit_denoise_s, dit_denoise_s / num_steps as f64,
            vvae_load_s + vvae_dec_s, sr_s, avae_load_s + avae_dec_s
        );
    }
    dist.barrier()?;
    Ok(())
}
