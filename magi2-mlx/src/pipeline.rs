//! Shared MAGI-2 pipeline helpers used by both `magi2-generate` and `magi2-daemon`:
//! - R2V reference group parsing & encoding (`Wan22VaeEncoder` + `EarVaeEncoder`)
//! - Cross-rank broadcast of UTF-8 JSON control messages and variable-shape reference tensors
//! - Shifted Euler denoising loop with I2V first-frame pinning + 4-Mac TeaCache
//! - Resident `TurboVAED` + `EAR_VAE` + VideoToolbox (`mux_mp4_44k`) / `ffmpeg` muxing.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype,
};
use serde::{Deserialize, Serialize};

use crate::{
    config::Magi2Config,
    dist::Dist,
    dit::{Magi2Transformer, TeaCacheState},
    ear_vae::{write_wav_stereo_i16, EarVaeDecoder, EarVaeEncoder},
    sequence::{shift_schedule, tail_frames, Magi2Sequence, References},
    turbo_vaed::TurboVAED,
    wan_vae_enc::{load_reference_video_rgb_u8, Wan22VaeEncoder},
};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RefGroupSpec {
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default)]
    pub video_path: Option<String>,
    #[serde(default)]
    pub audio_path: Option<String>,
}

/// Parse `--ref-groups` from either an inline JSON array string or a path to a JSON file.
pub fn parse_ref_groups(spec: &str) -> Result<Vec<RefGroupSpec>, Exception> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let raw = if Path::new(trimmed).is_file() {
        std::fs::read_to_string(trimmed)
            .map_err(|e| Exception::custom(format!("read ref_groups {trimmed}: {e}")))?
    } else {
        trimmed.to_string()
    };
    serde_json::from_str::<Vec<RefGroupSpec>>(&raw)
        .map_err(|e| Exception::custom(format!("parse ref_groups JSON: {e}")))
}

/// Encode all R2V reference groups on Rank 0 into normalized MAGI-2 `References` latents.
pub fn encode_references(
    groups: &[RefGroupSpec],
    wan_enc: &Wan22VaeEncoder,
    ear_enc: &EarVaeEncoder,
) -> Result<References, Exception> {
    let mut refs = References::default();
    for g in groups {
        if let Some(ref img_p) = g.image_path {
            refs.images.push(wan_enc.encode_reference_image(img_p)?);
        } else if let Some(ref vid_p) = g.video_path {
            let vid_idx = refs.videos.len() as i32;
            let (rgb, t, h, w) = load_reference_video_rgb_u8(vid_p)?;
            refs.videos.push(wan_enc.encode_rgb_u8(&rgb, t, h, w)?);
            // Pair explicit audio_path or the video's own audio track (if present)
            let aud_src = g.audio_path.as_deref().unwrap_or(vid_p.as_str());
            if let Ok(aud_lat) = ear_enc.encode_audio_file(aud_src) {
                refs.audios.push(aud_lat);
                refs.audio_parents.push(vid_idx);
            }
        } else if let Some(ref aud_p) = g.audio_path {
            refs.audios.push(ear_enc.encode_audio_file(aud_p)?);
            refs.audio_parents.push(-1);
        }
    }
    Ok(refs)
}

/// Broadcast an arbitrary-length UTF-8 JSON string from Rank 0 to all ranks (Single / JACCL / TcpMesh).
pub fn broadcast_utf8_json(dist: &Dist, rank0_msg: Option<&str>) -> Result<String, Exception> {
    if dist.world() <= 1 {
        return Ok(rank0_msg.unwrap_or("").to_string());
    }
    let bytes_r0 = rank0_msg.map(|s| s.as_bytes());
    let len_arr_r0 = bytes_r0.map(|b| Array::from_slice(&[b.len() as i32], &[1]));
    let len_arr = dist.broadcast_from_rank0(len_arr_r0.as_ref(), &[1], Dtype::Int32)?;
    len_arr.eval()?;
    let n = len_arr.as_slice::<i32>()[0] as usize;
    if n == 0 {
        return Ok(String::new());
    }
    let payload_r0 = bytes_r0.map(|b| Array::from_slice(b, &[n as i32]));
    let payload = dist.broadcast_from_rank0(payload_r0.as_ref(), &[n as i32], Dtype::Uint8)?;
    payload.eval()?;
    let out = payload.as_slice::<u8>().to_vec();
    String::from_utf8(out).map_err(|e| Exception::custom(format!("utf8 json broadcast: {e}")))
}

fn broadcast_nd_array(
    dist: &Dist,
    rank0_arr: Option<&Array>,
    ndim: usize,
    dtype: Dtype,
) -> Result<Array, Exception> {
    if dist.world() <= 1 {
        return Ok(rank0_arr.expect("rank0 array required").as_dtype(dtype)?);
    }
    let sh_r0 = rank0_arr.map(|a| {
        assert_eq!(a.shape().len(), ndim);
        Array::from_slice(a.shape(), &[ndim as i32])
    });
    let sh_arr = dist.broadcast_from_rank0(sh_r0.as_ref(), &[ndim as i32], Dtype::Int32)?;
    sh_arr.eval()?;
    let sh = sh_arr.as_slice::<i32>().to_vec();
    dist.broadcast_from_rank0(rank0_arr, &sh, dtype)
}

/// Broadcast `References` from Rank 0 to all ranks (0-overhead fast path when empty!).
pub fn broadcast_references(dist: &Dist, rank0_refs: Option<&References>) -> Result<References, Exception> {
    if dist.world() <= 1 {
        return Ok(rank0_refs.cloned().unwrap_or_default());
    }
    let counts_r0 = rank0_refs.map(|r| {
        Array::from_slice(
            &[r.audios.len() as i32, r.images.len() as i32, r.videos.len() as i32],
            &[3],
        )
    });
    let counts = dist.broadcast_from_rank0(counts_r0.as_ref(), &[3], Dtype::Int32)?;
    counts.eval()?;
    let cs = counts.as_slice::<i32>();
    let (n_aud, n_img, n_vid) = (cs[0] as usize, cs[1] as usize, cs[2] as usize);
    if n_aud == 0 && n_img == 0 && n_vid == 0 {
        return Ok(References::default());
    }

    let audio_parents = if n_aud > 0 {
        let p_r0 = rank0_refs.map(|r| Array::from_slice(&r.audio_parents, &[n_aud as i32]));
        let p = dist.broadcast_from_rank0(p_r0.as_ref(), &[n_aud as i32], Dtype::Int32)?;
        p.eval()?;
        p.as_slice::<i32>().to_vec()
    } else {
        Vec::new()
    };

    let mut audios = Vec::with_capacity(n_aud);
    for k in 0..n_aud {
        audios.push(broadcast_nd_array(dist, rank0_refs.map(|r| &r.audios[k]), 2, Dtype::Float32)?);
    }
    let mut images = Vec::with_capacity(n_img);
    for k in 0..n_img {
        images.push(broadcast_nd_array(dist, rank0_refs.map(|r| &r.images[k]), 4, Dtype::Float32)?);
    }
    let mut videos = Vec::with_capacity(n_vid);
    for k in 0..n_vid {
        videos.push(broadcast_nd_array(dist, rank0_refs.map(|r| &r.videos[k]), 4, Dtype::Float32)?);
    }
    Ok(References {
        audios,
        images,
        videos,
        audio_parents,
    })
}

/// Cooperative step-level OASP GPU yield configuration for co-hosting `magi2-daemon`
/// alongside the primary 4-Mac distributed LLM (`dsv41-serve`).
///
/// Between DiT denoising steps, Rank 0 polls `GET http://<state_addr>/v1/oasp/state`.
/// While the primary LLM reports `active_slots + waiting_count > 0`, all 4 ranks release
/// ephemeral Metal allocator caches and sleep on CPU (0% GPU usage, 0s weight reload) until
/// the LLM turns drain or `max_total_ms` is reached.
#[derive(Debug, Clone)]
pub struct StepYieldConfig {
    pub state_addr: String,
    pub poll_ms: u64,
    pub max_total_ms: u64,
}

impl StepYieldConfig {
    pub fn new(state_addr: impl Into<String>, max_total_ms: u64) -> Self {
        Self {
            state_addr: state_addr.into(),
            poll_ms: 500,
            max_total_ms,
        }
    }
}

/// Parse `(active_slots, waiting_count)` from a raw HTTP response returned by `/v1/oasp/state`.
pub fn parse_oasp_state_busy(http_resp: &str) -> Option<(usize, usize)> {
    let body = http_resp
        .split_once("\r\n\r\n")
        .or_else(|| http_resp.split_once("\n\n"))
        .map(|(_, b)| b)
        .unwrap_or(http_resp)
        .trim();
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let active = v.get("active_slots").and_then(|x| x.as_u64())? as usize;
    let waiting = v
        .get("waiting_count")
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    Some((active, waiting))
}

fn probe_primary_llm_busy(state_addr: &str) -> Option<(usize, usize)> {
    let addr: SocketAddr = state_addr.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(150)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(150)));
    let req = format!(
        "GET /v1/oasp/state HTTP/1.1\r\nHost: {state_addr}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::with_capacity(2048);
    let _ = stream.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    parse_oasp_state_busy(&text)
}

fn maybe_yield_between_steps(
    dist: &Dist,
    cfg: &StepYieldConfig,
    step: usize,
    steps: usize,
    total_yielded_ms: &mut u64,
) -> Result<(), Exception> {
    if cfg.state_addr.trim().is_empty() || cfg.max_total_ms == 0 {
        return Ok(());
    }
    let poll_ms = cfg.poll_ms.max(100);
    let mut step_yield_ms = 0u64;
    let mut cleared_cache = false;

    loop {
        let should_wait_r0 = if dist.is_main() {
            if *total_yielded_ms >= cfg.max_total_ms {
                0i32
            } else if let Some((active, waiting)) = probe_primary_llm_busy(&cfg.state_addr) {
                if active + waiting > 0 {
                    if step_yield_ms == 0 {
                        eprintln!(
                            "[magi2-oasp-yield] pausing before step {}/{} (primary LLM active_slots={active}, waiting={waiting})",
                            step + 1,
                            steps
                        );
                    }
                    1i32
                } else {
                    0i32
                }
            } else {
                0i32
            }
        } else {
            0i32
        };

        let flag_r0 = if dist.is_main() {
            Some(Array::from_slice(&[should_wait_r0], &[1]))
        } else {
            None
        };
        let flag_arr = dist.broadcast_from_rank0(flag_r0.as_ref(), &[1], Dtype::Int32)?;
        flag_arr.eval()?;
        if flag_arr.as_slice::<i32>()[0] == 0 {
            break;
        }
        if !cleared_cache {
            unsafe {
                mlx_sys::mlx_clear_cache();
            }
            cleared_cache = true;
        }
        std::thread::sleep(Duration::from_millis(poll_ms));
        step_yield_ms += poll_ms;
        *total_yielded_ms += poll_ms;
    }

    if step_yield_ms > 0 && dist.is_main() {
        eprintln!(
            "[magi2-oasp-yield] resuming step {}/{} after {:.1}s yield (total_yield={:.1}s)",
            step + 1,
            steps,
            step_yield_ms as f64 / 1000.0,
            *total_yielded_ms as f64 / 1000.0
        );
    }
    Ok(())
}

/// Flow-matching ODE solver for the MAGI-2 denoising loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DenoiseSolver {
    /// Standard 1st-order shifted Euler (`x_{k+1} = x_k - dt * v_k`).
    #[default]
    Euler,
    /// Variable-step 2nd-order Adams-Bashforth multistep flow-matching solver (0 extra NFEs!).
    /// Linearly extrapolates velocity from `(t_{k-1}, v_{k-1})` and `(t_k, v_k)` with stability-clamped
    /// ratio `r = min(dt_k / (2 * dt_{k-1}), 0.5)`. Automatically falls back to 1st-order Euler on
    /// step 0 and on/immediately after TeaCache-skipped steps so cache error is never amplified.
    Ab2,
}

impl DenoiseSolver {
    pub fn parse_opt(spec: Option<&str>, steps: usize) -> Self {
        let raw = spec
            .map(|s| s.to_string())
            .or_else(|| std::env::var("MAGI2_SOLVER").ok())
            .unwrap_or_else(|| "auto".to_string());
        match raw.trim().to_ascii_lowercase().as_str() {
            "euler" | "1" | "first" => Self::Euler,
            "ab2" | "dpm2m" | "2" | "second" => Self::Ab2,
            _ => {
                if steps <= 14 {
                    Self::Ab2
                } else {
                    Self::Euler
                }
            }
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::Ab2 => "ab2",
        }
    }
}

/// Compute variable-step AB2 extrapolation factor `r = clamp(dt_cur / (2 * dt_prev), 0.0, 0.5)`.
#[inline]
pub fn ab2_extrap_ratio(dt_cur: f32, dt_prev: f32) -> f32 {
    if dt_prev <= 1e-8 || dt_cur <= 0.0 {
        0.0
    } else {
        (dt_cur / (2.0 * dt_prev)).clamp(0.0, 0.5)
    }
}

/// Run the full `0..steps` denoising loop across all ranks with I2V first-frame pinning
/// and optional 4-Mac synchronized TeaCache. Returns `(video_latent, audio_latent, skipped_steps)`.
#[allow(clippy::too_many_arguments)]
pub fn run_denoise_loop(
    model: &Magi2Transformer,
    cfg: &Magi2Config,
    dist: &Dist,
    seq: &Magi2Sequence,
    video: Array,
    audio: Array,
    first_frame: Option<&Array>,
    steps: usize,
    teacache_thresh: f32,
) -> Result<(Array, Array, usize), Exception> {
    let solver = DenoiseSolver::parse_opt(None, steps);
    let (v, a, skipped, _yield_ms) = run_denoise_loop_with_opts(
        model,
        cfg,
        dist,
        seq,
        video,
        audio,
        first_frame,
        steps,
        teacache_thresh,
        solver,
        None,
    )?;
    Ok((v, a, skipped))
}

/// Same as [`run_denoise_loop`], plus optional OASP cooperative step-level GPU yield to the
/// primary distributed LLM (`dsv41-serve`). Returns `(video, audio, skipped_steps, total_yield_ms)`.
#[allow(clippy::too_many_arguments)]
pub fn run_denoise_loop_with_yield(
    model: &Magi2Transformer,
    cfg: &Magi2Config,
    dist: &Dist,
    seq: &Magi2Sequence,
    video: Array,
    audio: Array,
    first_frame: Option<&Array>,
    steps: usize,
    teacache_thresh: f32,
    yield_cfg: Option<&StepYieldConfig>,
) -> Result<(Array, Array, usize, u64), Exception> {
    let solver = DenoiseSolver::parse_opt(None, steps);
    run_denoise_loop_with_opts(
        model,
        cfg,
        dist,
        seq,
        video,
        audio,
        first_frame,
        steps,
        teacache_thresh,
        solver,
        yield_cfg,
    )
}

/// Full denoising loop with explicit [`DenoiseSolver`] (`Euler` or 2nd-order `Ab2`) and optional
/// OASP cooperative step-level GPU yield.
#[allow(clippy::too_many_arguments)]
pub fn run_denoise_loop_with_opts(
    model: &Magi2Transformer,
    cfg: &Magi2Config,
    dist: &Dist,
    seq: &Magi2Sequence,
    mut video: Array,
    mut audio: Array,
    first_frame: Option<&Array>,
    steps: usize,
    teacache_thresh: f32,
    solver: DenoiseSolver,
    yield_cfg: Option<&StepYieldConfig>,
) -> Result<(Array, Array, usize, u64), Exception> {
    let ec = &cfg.evaluation_config;
    let (t_lat, h_lat, w_lat) = seq.grid;
    let v_ch = ec.z_dim as i32;
    let video_ts = shift_schedule(steps, ec.shift);
    let audio_ts = shift_schedule(steps, ec.audio_shift);

    let mut tc_state = if teacache_thresh > 0.0 {
        Some(TeaCacheState::new(teacache_thresh))
    } else {
        None
    };
    let mut total_yielded_ms = 0u64;
    let mut prev_v_vel: Option<Array> = None;
    let mut prev_a_vel: Option<Array> = None;
    let mut prev_dt_v = 0.0f32;
    let mut prev_dt_a = 0.0f32;
    let mut prev_was_skipped = false;

    for step in 0..steps {
        if let Some(yc) = yield_cfg {
            maybe_yield_between_steps(dist, yc, step, steps, &mut total_yielded_ms)?;
        }
        let t_step = Instant::now();
        if let Some(ff) = first_frame {
            video = concatenate_axis(&[ff, &video.index((.., 1.., .., ..))], 1)?;
        }
        let mut vt_vec = vec![video_ts[step]; t_lat];
        if first_frame.is_some() {
            vt_vec[0] = 0.0;
        }
        let tf = seq.build_time_features(&vt_vec, audio_ts[step]);
        let x_all = seq.pack_x(&video, &audio)?;

        let out = model.forward_step(
            &x_all,
            &seq.text_padded,
            &seq.coords_4axis,
            &seq.modality,
            &tf,
            seq.valid,
            dist,
            step,
            steps,
            tc_state.as_mut(),
        )?;

        let v_vel = out
            .index((..(seq.v_tokens as i32), ..v_ch))
            .reshape(&[t_lat as i32, h_lat as i32, w_lat as i32, v_ch])?
            .transpose_axes(&[3, 0, 1, 2])?;
        let a_vel = out.index((seq.v_tokens as i32)..((seq.v_tokens + seq.a_tokens) as i32));

        let dt_v = video_ts[step] - video_ts[step + 1];
        let dt_a = audio_ts[step] - audio_ts[step + 1];
        let cur_skipped = tc_state.as_ref().map(|t| t.last_was_skipped()).unwrap_or(false);
        let use_ab2 = solver == DenoiseSolver::Ab2
            && !cur_skipped
            && !prev_was_skipped
            && prev_v_vel.is_some();

        let (v_eff, a_eff) = if use_ab2 {
            let rv = ab2_extrap_ratio(dt_v, prev_dt_v);
            let ra = ab2_extrap_ratio(dt_a, prev_dt_a);
            let pv = prev_v_vel.as_ref().unwrap();
            let pa = prev_a_vel.as_ref().unwrap();
            let ve = v_vel
                .multiply(Array::from_f32(1.0 + rv))?
                .subtract(&pv.multiply(Array::from_f32(rv))?)?;
            let ae = a_vel
                .multiply(Array::from_f32(1.0 + ra))?
                .subtract(&pa.multiply(Array::from_f32(ra))?)?;
            (ve, ae)
        } else {
            (v_vel.clone(), a_vel.clone())
        };

        video = video.subtract(&v_eff.multiply(Array::from_f32(dt_v))?)?;
        if let Some(ff) = first_frame {
            video = concatenate_axis(&[ff, &video.index((.., 1.., .., ..))], 1)?;
        }
        audio = audio.subtract(&a_eff.multiply(Array::from_f32(dt_a))?)?;
        if solver == DenoiseSolver::Ab2 {
            mlx_rs::transforms::eval([&video, &audio, &v_vel, &a_vel])?;
            prev_v_vel = Some(v_vel);
            prev_a_vel = Some(a_vel);
            prev_dt_v = dt_v;
            prev_dt_a = dt_a;
            prev_was_skipped = cur_skipped;
        } else {
            mlx_rs::transforms::eval([&video, &audio])?;
        }

        if dist.is_main() {
            eprintln!(
                "[magi2-denoise] step {}/{} ({}) in {:.2}s",
                step + 1,
                steps,
                if use_ab2 { "ab2" } else { "euler" },
                t_step.elapsed().as_secs_f64()
            );
        }
    }
    let skipped = tc_state.as_ref().map(|t| t.skipped_steps).unwrap_or(0);
    Ok((video, audio, skipped, total_yielded_ms))
}

#[derive(Debug, Clone, Serialize)]
pub struct DecodeMetrics {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub clip_s: f64,
    pub vdec_s: f64,
    pub avae_s: f64,
    pub mux_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct MuxPostOptions {
    /// Enable Dual-ANE CoreML `SPAN-2x` 2x neural super-resolution (`0%` GPU contention!).
    pub upscale_ane: bool,
    /// Temporal optical-flow frame-rate multiplier via hardware `VTFrameProcessor` (`1` = native, `2` = 12.5->25fps).
    pub interp_fps: usize,
    /// Optional exact output width/height after ANE 2x SR (e.g. `1280x720` or default full 2x `1792x1024`).
    pub out_width: Option<usize>,
    pub out_height: Option<usize>,
}

/// Find compiled CoreML `SPAN-2x` `.mlmodelc` matching `(width, height)` in `/Users/Shared/models/SR-2x/coreml`.
pub fn find_ane_sr_model(width: usize, height: usize) -> Option<String> {
    let dir = Path::new("/Users/Shared/models/SR-2x/coreml");
    let exact = dir.join(format!("sr2x_span_{width}x{height}.mlmodelc"));
    if exact.exists() {
        return Some(exact.to_string_lossy().to_string());
    }
    let compact = dir.join(format!("sr2x_compact_{width}x{height}.mlmodelc"));
    if compact.exists() {
        return Some(compact.to_string_lossy().to_string());
    }
    None
}

/// Decode video + stereo 44.1 kHz audio using resident VAEs and mux into H.264 + AAC MP4
/// with optional Dual-ANE 2x super-resolution and hardware optical-flow 2x frame interpolation.
#[allow(clippy::too_many_arguments)]
pub fn decode_and_mux(
    turbo: &TurboVAED,
    ear_dec: &EarVaeDecoder,
    model_dir: &Path,
    video_latent: &Array,
    audio_latent: &Array,
    out_mp4: &str,
    out_wav: Option<&str>,
    fps: f64,
) -> Result<DecodeMetrics, Exception> {
    decode_and_mux_with_opts(
        turbo,
        ear_dec,
        model_dir,
        video_latent,
        audio_latent,
        out_mp4,
        out_wav,
        fps,
        &MuxPostOptions::default(),
    )
}

/// Decode video + stereo 44.1 kHz audio with optional Dual-ANE `SPAN-2x` SR and hardware `VTFrameProcessor` 2x interp.
#[allow(clippy::too_many_arguments)]
pub fn decode_and_mux_with_opts(
    turbo: &TurboVAED,
    ear_dec: &EarVaeDecoder,
    model_dir: &Path,
    video_latent: &Array,
    audio_latent: &Array,
    out_mp4: &str,
    out_wav: Option<&str>,
    fps: f64,
    opts: &MuxPostOptions,
) -> Result<DecodeMetrics, Exception> {
    let t0 = Instant::now();
    let tail = tail_frames(fps);
    let (rgb_bytes, dims) = turbo.decode_rgb_u8(video_latent, tail)?;
    let vdec_s = t0.elapsed().as_secs_f64();
    mux_rgb_and_audio_with_opts(
        &rgb_bytes,
        dims,
        vdec_s,
        ear_dec,
        model_dir,
        audio_latent,
        out_mp4,
        out_wav,
        fps,
        opts,
    )
}

/// 4-Mac distributed video decode (`TurboVAED::decode_rgb_u8_dist`) + Rank-0 audio decode & mux.
/// All ranks call this collectively; Rank 0 returns `Some(DecodeMetrics)` and workers return `None`.
#[allow(clippy::too_many_arguments)]
pub fn decode_and_mux_dist_with_opts(
    turbo: &TurboVAED,
    ear_dec: Option<&EarVaeDecoder>,
    dist: &Dist,
    model_dir: &Path,
    video_latent: &Array,
    audio_latent: &Array,
    out_mp4: Option<&str>,
    out_wav: Option<&str>,
    fps: f64,
    opts: &MuxPostOptions,
) -> Result<Option<DecodeMetrics>, Exception> {
    let t0 = Instant::now();
    let tail = tail_frames(fps);
    let res = turbo.decode_rgb_u8_dist(video_latent, tail, dist)?;
    let vdec_s = t0.elapsed().as_secs_f64();
    if let Some((rgb_bytes, dims)) = res {
        let dm = mux_rgb_and_audio_with_opts(
            &rgb_bytes,
            dims,
            vdec_s,
            ear_dec.expect("rank 0 EarVaeDecoder required"),
            model_dir,
            audio_latent,
            out_mp4.expect("rank 0 out_mp4 required"),
            out_wav,
            fps,
            opts,
        )?;
        Ok(Some(dm))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn mux_rgb_and_audio_with_opts(
    rgb_bytes: &[u8],
    dims: [usize; 3],
    vdec_s: f64,
    ear_dec: &EarVaeDecoder,
    model_dir: &Path,
    audio_latent: &Array,
    out_mp4: &str,
    out_wav: Option<&str>,
    fps: f64,
    opts: &MuxPostOptions,
) -> Result<DecodeMetrics, Exception> {
    let [n_frames, height, width] = dims;
    if let Some(parent) = Path::new(out_mp4).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let t1 = Instant::now();
    let wav = ear_dec.decode(audio_latent)?;
    wav.eval()?;
    let samples = wav.as_slice::<f32>();
    let avae_s = t1.elapsed().as_secs_f64();

    let wav_path = out_wav
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{out_mp4}.tmp.wav"));
    if let Some(parent) = Path::new(&wav_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    write_wav_stereo_i16(&wav_path, samples, EarVaeDecoder::SAMPLE_RATE)
        .map_err(|e| Exception::custom(format!("write wav {wav_path}: {e}")))?;

    let t2 = Instant::now();
    let interp = opts.interp_fps.max(1);
    let ane_model = if opts.upscale_ane {
        find_ane_sr_model(width, height)
    } else {
        None
    };
    let use_ane_bin = ane_model.is_some()
        || interp > 1
        || opts.out_width.is_some()
        || opts.out_height.is_some();
    let ane_mux_bin = model_dir.join("bin/ane_sr_mux_44k");
    let mux_bin = model_dir.join("bin/mux_mp4_44k");

    let mut final_w = if ane_model.is_some() { width * 2 } else { width };
    let mut final_h = if ane_model.is_some() { height * 2 } else { height };
    if let Some(ow) = opts.out_width { final_w = ow; }
    if let Some(oh) = opts.out_height { final_h = oh; }
    let mut final_frames = n_frames;
    let mut final_fps = fps;

    if use_ane_bin && ane_mux_bin.exists() {
        let rgb_path = format!("{out_mp4}.tmp.rgb");
        std::fs::write(&rgb_path, rgb_bytes)
            .map_err(|e| Exception::custom(format!("write {rgb_path}: {e}")))?;
        let mut cmd = Command::new(&ane_mux_bin);
        cmd.args([
            &rgb_path,
            &wav_path,
            out_mp4,
            &width.to_string(),
            &height.to_string(),
            &format!("{fps}"),
            "--ane-model",
            ane_model.as_deref().unwrap_or("none"),
            "--interp",
            &interp.to_string(),
        ]);
        if let Some(ow) = opts.out_width {
            cmd.args(["--out-width", &ow.to_string()]);
        }
        if let Some(oh) = opts.out_height {
            cmd.args(["--out-height", &oh.to_string()]);
        }
        let status = cmd
            .status()
            .map_err(|e| Exception::custom(format!("spawn {}: {e}", ane_mux_bin.display())))?;
        let _ = std::fs::remove_file(&rgb_path);
        if out_wav.is_none() {
            let _ = std::fs::remove_file(&wav_path);
        }
        if !status.success() {
            return Err(Exception::custom(format!("ane_sr_mux_44k exited with {status}")));
        }
        if interp > 1 {
            final_frames = n_frames * interp;
            final_fps = fps * (interp as f64);
        }
    } else if mux_bin.exists() {
        let rgb_path = format!("{out_mp4}.tmp.rgb");
        std::fs::write(&rgb_path, rgb_bytes)
            .map_err(|e| Exception::custom(format!("write {rgb_path}: {e}")))?;
        let status = Command::new(&mux_bin)
            .args([
                &rgb_path,
                &wav_path,
                out_mp4,
                &width.to_string(),
                &height.to_string(),
                &format!("{fps}"),
            ])
            .status()
            .map_err(|e| Exception::custom(format!("spawn {}: {e}", mux_bin.display())))?;
        let _ = std::fs::remove_file(&rgb_path);
        if out_wav.is_none() {
            let _ = std::fs::remove_file(&wav_path);
        }
        if !status.success() {
            return Err(Exception::custom(format!("mux_mp4_44k exited with {status}")));
        }
        final_w = width;
        final_h = height;
    } else {
        let ffmpeg = if Path::new("/opt/homebrew/bin/ffmpeg").exists() {
            "/opt/homebrew/bin/ffmpeg"
        } else {
            "ffmpeg"
        };
        let mut child = Command::new(ffmpeg)
            .args([
                "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", &format!("{width}x{height}"),
                "-r", &format!("{fps}"),
                "-i", "pipe:0",
                "-i", &wav_path,
                "-c:v", "libx264", "-crf", "17", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-bf", "0",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                out_mp4,
            ])
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| Exception::custom(format!("spawn ffmpeg: {e}")))?;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(rgb_bytes)
            .map_err(|e| Exception::custom(format!("write ffmpeg stdin: {e}")))?;
        let status = child
            .wait()
            .map_err(|e| Exception::custom(format!("wait ffmpeg: {e}")))?;
        if out_wav.is_none() {
            let _ = std::fs::remove_file(&wav_path);
        }
        if !status.success() {
            return Err(Exception::custom(format!("ffmpeg exited with {status}")));
        }
        final_w = width;
        final_h = height;
    }
    let mux_s = t2.elapsed().as_secs_f64();
    Ok(DecodeMetrics {
        frames: final_frames,
        width: final_w,
        height: final_h,
        clip_s: (final_frames as f64) / final_fps,
        vdec_s,
        avae_s,
        mux_s,
    })
}

#[cfg(test)]
mod tests {
    use super::{ab2_extrap_ratio, parse_oasp_state_busy, DenoiseSolver};
    use crate::sequence::shift_schedule;

    #[test]
    fn ab2_beats_euler_on_curved_shifted_flow_ode() {
        let integrate = |steps: usize, use_ab2: bool| -> f32 {
            let ts = shift_schedule(steps, 7.0);
            let mut x = 0.0f32;
            let mut prev_v = 0.0f32;
            let mut prev_dt = 0.0f32;
            for k in 0..steps {
                let t = ts[k];
                let dt = ts[k] - ts[k + 1];
                let v = -3.0 * t * t;
                let v_eff = if use_ab2 && k > 0 {
                    let r = ab2_extrap_ratio(dt, prev_dt);
                    (1.0 + r) * v - r * prev_v
                } else {
                    v
                };
                x -= dt * v_eff;
                prev_v = v;
                prev_dt = dt;
            }
            (x - 1.0).abs()
        };
        let err_euler_16 = integrate(16, false);
        let err_ab2_12 = integrate(12, true);
        assert!(
            err_ab2_12 < err_euler_16,
            "12-step AB2 ({err_ab2_12:.5}) should beat 16-step Euler ({err_euler_16:.5})"
        );
        assert_eq!(DenoiseSolver::parse_opt(Some("euler"), 12), DenoiseSolver::Euler);
        assert_eq!(DenoiseSolver::parse_opt(Some("ab2"), 16), DenoiseSolver::Ab2);
        assert_eq!(DenoiseSolver::parse_opt(Some("auto"), 12), DenoiseSolver::Ab2);
        assert_eq!(DenoiseSolver::parse_opt(Some("auto"), 16), DenoiseSolver::Euler);
    }

    #[test]
    fn parse_oasp_state_counts_from_http_response() {
        let busy = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"active_slots\":2,\"waiting_count\":1}";
        assert_eq!(parse_oasp_state_busy(busy), Some((2, 1)));

        let idle = "HTTP/1.1 200 OK\r\n\r\n{\"active_slots\":0,\"waiting_count\":0}";
        assert_eq!(parse_oasp_state_busy(idle), Some((0, 0)));

        let minimal = "{\"active_slots\":3}";
        assert_eq!(parse_oasp_state_busy(minimal), Some((3, 0)));

        assert_eq!(parse_oasp_state_busy("HTTP/1.1 503 Unavailable\r\n\r\nerror"), None);
    }
}
