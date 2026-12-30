//! Persistent 4-Mac Resident Real-Time MiniMax-H3 Daemon (`h3-daemon`).
//!
//! Keeps all Track-1 models pinned in unified RAM across `ms001`-`ms004` (~22 GB/Mac total,
//! coexisting cleanly with live `dsv41-serve`):
//!   - 50-layer TP=4 `Qwen3-VL-32B` Text Encoder (~16 GB/Mac)
//!   - 50-layer TP=4 `MiniMax-H3` Pruned-AdaLN `pi-H3` 2-step DiT in W8A8 NAX (~5.5 GB/Mac)
//!   - 8-layer TP=4 `SolH3DWDHead` (~0.3 GB/Mac) + 22 MB `TinyH3VideoDecoder` + `AudioVAE` (~0.3 GB)
//!
//! Rank 0 accepts newline-delimited JSON requests on TCP `--port 8021` (or HTTP `POST /generate`),
//! broadcasts each request to ranks 1..3 over JACCL TB5 RDMA (<0.1 ms), generates with ZERO load
//! latency, muxes to H.264+AAC MP4 via Apple VideoToolbox, and returns JSON timings.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use mlx_rs::{error::Exception, ops::{concatenate_axis, indexing::IndexOp}, Array, Dtype};
use serde::{Deserialize, Serialize};

use minimax_h3_mlx::{
    audio_vae::AudioVAEDecoder,
    dist::Dist,
    dit::{MiniMaxH3DiT, ParallelMode},
    packing::{
        align_num_frames, audio_latent_num_frames, patchify_video_latents, unpack_audio_tokens,
        unpatchify_video_tokens, video_latent_num_frames, PackedSequence, KEYFRAME_NOISE_AUG,
    },
    pi_h3::PiH3Adapter,
    scheduler::{MiniMaxH3Scheduler, ScheduleKind},
    sol_attn::SolAttnConfig,
    text_encoder::Qwen3VLTextEncoder,
    tiny_vae::TinyH3VideoDecoder,
    upscaler::upscale_rgb_metal,
};

const CTRL_BUF_LEN: usize = 32768;
const STEP0_CACHE_MAX: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Step0Key {
    prompt: String,
    cond_path: Option<String>,
    keyframe_anchors: Vec<String>,
    width: usize,
    height: usize,
    frames: usize,
    steps: usize,
    seed: u64,
    sol_keep_step0_bits: Option<u32>,
    sol_anchor: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct GenRequest {
    prompt: String,
    #[serde(default = "d_seconds")]
    seconds: f64,
    #[serde(default = "d_width")]
    width: usize,
    #[serde(default = "d_height")]
    height: usize,
    #[serde(default)]
    upscale_w: Option<usize>,
    #[serde(default)]
    upscale_h: Option<usize>,
    #[serde(default = "d_steps")]
    steps: usize,
    #[serde(default = "d_seed")]
    seed: u64,
    #[serde(default = "d_sol_keep")]
    sol_keep: Option<f32>,
    #[serde(default)]
    sol_keep_step0: Option<f32>,
    #[serde(default = "d_sol_anchor")]
    sol_anchor: bool,
    #[serde(default = "d_decoder")]
    decoder: String, // "dwd" | "tiny"
    #[serde(default = "d_out_dir")]
    out_dir: String,
    #[serde(default = "d_mux")]
    mux_mp4: bool,
    #[serde(default)]
    mux_async: bool,
    #[serde(default = "d_sr_mode")]
    sr_mode: String, // "metal" (Lanczos+CAS on GPU) | "ane" (Dual-ANE CoreML SPAN-2x Neural SR)
    #[serde(default = "d_ane_workers")]
    ane_workers: usize,
    #[serde(default)]
    preview_only: bool,
    #[serde(default)]
    preview_steps: Option<usize>,
    #[serde(default)]
    preview_frames: Option<usize>,
    #[serde(default)]
    cond_path: Option<String>,
    #[serde(default)]
    keyframe_anchors: Vec<String>,
    /// OASP cooperative step-level GPU yield when primary LLM (`H3_YIELD_STATE_ADDR`) is busy.
    #[serde(default)]
    yield_on_llm: Option<bool>,
    /// Optional total yield budget in seconds for this request (overrides `H3_YIELD_MAX_S`).
    #[serde(default)]
    yield_max_s: Option<u64>,
    #[serde(default)]
    shutdown: bool,
}

fn d_seconds() -> f64 { 5.0 }
fn d_width() -> usize { 768 }
fn d_height() -> usize { 448 }
fn d_steps() -> usize { 2 }
fn d_seed() -> u64 { 42 }
fn d_sol_keep() -> Option<f32> { Some(0.20) }
fn d_sol_anchor() -> bool { true }
fn d_decoder() -> String { "dwd".to_string() }
fn d_out_dir() -> String { "/Users/Shared/h3-agy/out/daemon_last".to_string() }
fn d_mux() -> bool { true }
fn d_sr_mode() -> String { "metal".to_string() }
fn d_ane_workers() -> usize { 2 }

#[derive(Debug, Serialize)]
struct GenResponse {
    ok: bool,
    error: Option<String>,
    mp4_path: Option<String>,
    preview_paths: Option<Vec<String>>,
    resumed_step0: bool,
    sr_backend: String,
    work_res: String,
    out_res: String,
    frames: usize,
    clip_s: f64,
    total_s: f64,
    effective_fps: f64,
    realtime_factor: f64,
    te_s: f64,
    dit_s: f64,
    yield_s: f64,
    vdec_s: f64,
    sr_s: f64,
    avae_s: f64,
    mux_s: f64,
}

fn write_ppm_rgb(path: &std::path::Path, rgb: &[u8], w: usize, h: usize) -> Result<(), Exception> {
    let mut f = File::create(path).map_err(|e| Exception::custom(format!("create ppm: {e}")))?;
    let hdr = format!("P6\n{w} {h}\n255\n");
    f.write_all(hdr.as_bytes()).map_err(|e| Exception::custom(format!("write ppm hdr: {e}")))?;
    f.write_all(rgb).map_err(|e| Exception::custom(format!("write ppm body: {e}")))?;
    Ok(())
}

fn write_wav_stereo_planar_slice(path: &std::path::Path, planar: &[f32], sample_rate: u32) -> Result<(), Exception> {
    let n = planar.len() / 2;
    let mut pcm = Vec::with_capacity(n * 4);
    for i in 0..n {
        let l = (planar[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (planar[n + i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        pcm.extend_from_slice(&l.to_le_bytes());
        pcm.extend_from_slice(&r.to_le_bytes());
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

/// Parse `(active_slots, waiting_count)` from a raw HTTP response returned by `/v1/oasp/state`.
fn parse_oasp_state_busy(http_resp: &str) -> Option<(usize, usize)> {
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

/// Cooperative step-level OASP GPU yield between H3 DiT/decode phases when primary LLM is active.
/// Rank 0 probes `state_addr/v1/oasp/state` and broadcasts a 1-int tick flag every 250ms so all 4
/// ranks clear ephemeral Metal caches and yield 100% GPU compute cleanly without JACCL timeouts.
fn maybe_yield_to_primary_llm(
    dist: &Dist,
    state_addr: &str,
    max_total_ms: u64,
    phase_label: &str,
    total_yielded_ms: &mut u64,
) -> Result<(), Exception> {
    if state_addr.trim().is_empty() || max_total_ms == 0 {
        return Ok(());
    }
    let poll_ms = 250u64;
    let mut phase_yield_ms = 0u64;
    let mut cleared_cache = false;

    loop {
        let should_wait_r0 = if dist.rank() == 0 {
            if *total_yielded_ms >= max_total_ms {
                0i32
            } else if let Some((active, waiting)) = probe_primary_llm_busy(state_addr) {
                if active + waiting > 0 {
                    if phase_yield_ms == 0 {
                        println!(
                            "[h3-oasp-yield] pausing before {phase_label} (primary LLM active_slots={active}, waiting={waiting})"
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

        let flag_r0 = if dist.rank() == 0 {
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
        phase_yield_ms += poll_ms;
        *total_yielded_ms += poll_ms;
    }

    if phase_yield_ms > 0 && dist.rank() == 0 {
        println!(
            "[h3-oasp-yield] resuming {phase_label} after {:.2}s yield (total_yield={:.2}s)",
            phase_yield_ms as f64 / 1000.0,
            *total_yielded_ms as f64 / 1000.0
        );
    }
    Ok(())
}

/// Broadcast a UTF-8 JSON string from rank 0 to all ranks over JACCL using `all_sum` on i32 bytes.
fn broadcast_json(dist: &Dist, rank0_msg: Option<&str>) -> Result<String, Exception> {
    let mut buf = vec![0i32; CTRL_BUF_LEN];
    if dist.rank() == 0 {
        let bytes = rank0_msg.unwrap_or("").as_bytes();
        assert!(bytes.len() + 4 <= CTRL_BUF_LEN, "request exceeds CTRL_BUF_LEN");
        buf[0] = bytes.len() as i32;
        for (i, &b) in bytes.iter().enumerate() {
            buf[i + 1] = b as i32;
        }
    }
    let arr = Array::from_slice(&buf, &[CTRL_BUF_LEN as i32]);
    let synced = if dist.world() > 1 { dist.all_sum(&arr)? } else { arr };
    synced.eval()?;
    let out = synced.as_slice::<i32>();
    let len = out[0].clamp(0, (CTRL_BUF_LEN - 1) as i32) as usize;
    let bytes: Vec<u8> = out[1..1 + len].iter().map(|&v| v as u8).collect();
    String::from_utf8(bytes).map_err(|e| Exception::custom(format!("utf8 broadcast: {e}")))
}

fn read_http_or_json(stream: &mut std::net::TcpStream) -> Option<(String, bool)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).ok()? == 0 {
        return None;
    }
    let trimmed = first_line.trim();
    if trimmed.starts_with('{') {
        return Some((trimmed.to_string(), false));
    }
    // HTTP request: parse Content-Length
    let mut content_len = 0usize;
    let is_health = trimmed.starts_with("GET /health");
    loop {
        let mut hdr = String::new();
        if reader.read_line(&mut hdr).ok()? == 0 {
            break;
        }
        let h = hdr.trim();
        if h.is_empty() {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    if is_health {
        let body = "{\"status\":\"ok\",\"service\":\"h3-daemon\"}\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(), body
        );
        let _ = stream.write_all(resp.as_bytes());
        return None;
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some((String::from_utf8_lossy(&body).to_string(), true))
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MiniMax-H3/FL2VA".to_string();
    let mut pi_h3_path = "/Users/Shared/models/MiniMax-H3/pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors".to_string();
    let mut pruned_adaln_path = "/Users/Shared/models/MiniMax-H3/pruned_adaln/folded_biases.safetensors".to_string();
    let mut tiny_vae_path = "/Users/Shared/models/MiniMax-H3/taeh3/taeh3_madebyollin.safetensors".to_string();
    let mut mux_bin = "/Users/Shared/h3-agy/bin/mux_mp4".to_string();
    let mut ane_mux_bin = "/Users/Shared/h3-agy/bin/ane_sr_mux".to_string();
    let mut ane_model_dir = "/Users/Shared/models/SR-2x/coreml".to_string();
    let mut port: u16 = 8021;
    let mut nax_group: Option<i32> = Some(0);
    let mut use_bf16_nax = true;
    let mut use_pipe = true;
    let mut use_ulysses = false;
    let mut yield_state_addr = std::env::var("H3_YIELD_STATE_ADDR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none") && s != "0");
    let default_yield_max_s: u64 = std::env::var("H3_YIELD_MAX_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--pi-h3" => { i += 1; pi_h3_path = args[i].clone(); }
            "--pruned-adaln" => { i += 1; pruned_adaln_path = args[i].clone(); }
            "--tiny-vae" => { i += 1; tiny_vae_path = args[i].clone(); }
            "--mux-bin" => { i += 1; mux_bin = args[i].clone(); }
            "--ane-mux-bin" => { i += 1; ane_mux_bin = args[i].clone(); }
            "--ane-model-dir" => { i += 1; ane_model_dir = args[i].clone(); }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--nax-group" => { i += 1; nax_group = Some(args[i].parse().unwrap()); }
            "--yield-state-addr" => {
                i += 1;
                let v = args[i].trim().to_string();
                yield_state_addr = if v.is_empty() || v.eq_ignore_ascii_case("none") || v == "0" {
                    None
                } else {
                    Some(v)
                };
            }
            "--bf16" => { nax_group = None; }
            "--no-bf16-nax" => { use_bf16_nax = false; }
            "--no-pipe" => { use_pipe = false; }
            "--ulysses" => { use_ulysses = true; }
            "--sptp" => { use_ulysses = false; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let mode = if dist.world() == 1 {
        ParallelMode::Single
    } else if use_ulysses {
        ParallelMode::Ulysses
    } else if use_pipe {
        ParallelMode::SpTpPipe
    } else {
        ParallelMode::SpTp
    };

    let t_boot = Instant::now();
    // Cap parked MLX activation cache to 4 GiB per rank so co-resident LLM+H3 workloads never starve macOS watchdogd.
    let cache_limit_gb: usize = std::env::var("H3_MLX_CACHE_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    unsafe {
        let mut prev = 0usize;
        mlx_sys::mlx_set_cache_limit(&mut prev, cache_limit_gb << 30);
    }
    if rank == 0 {
        println!(
            "[h3-daemon] Loading resident 4-Mac Track-1 stack (world={}, mode={:?}, nax_group={:?}, cache_limit={}GB)...",
            dist.world(), mode, nax_group, cache_limit_gb
        );
    }

    // 1. Resident Text Encoder (TP=4)
    let te = Qwen3VLTextEncoder::load(format!("{model_dir}/text_encoder"), 50, &dist)?;
    // 2. Resident pi-H3 Adapter + Pruned DiT (W8A8 NAX ~5.5 GB/Mac!)
    let pi = PiH3Adapter::load(&pi_h3_path, &pruned_adaln_path)?;
    let default_v = MiniMaxH3Scheduler::new(12.0, 2, ScheduleKind::PiFlowEuler);
    let default_a = MiniMaxH3Scheduler::new(3.0, 2, ScheduleKind::PiFlowEuler);
    let mut default_ts = Vec::new();
    for &t in default_v.timesteps.iter().chain(default_a.timesteps.iter()) {
        if !default_ts.contains(&t) { default_ts.push(t); }
    }
    default_ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (dit, mut cached_mod) = MiniMaxH3DiT::load_with_pi_h3(
        format!("{model_dir}/transformer"),
        &pi,
        &default_ts,
        mode,
        &dist,
        nax_group,
        use_bf16_nax,
    )?;
    let mut cached_ts = default_ts;

    // 3. Resident DWD Head (8L TP=4 W8A8 NAX) + TinyVAE (22 MB) + BF16 AudioVAE
    //    (split stereo across rank 1 [L] + rank 2 [R] when world>=3 for ~2x faster audio decode
    //     overlapped with rank 0 DWD gather/unpatch + RGB disk write!)
    let dwd_head = pi.build_dwd_head(&dist, Dtype::Bfloat16)?;
    let tiny_vae = TinyH3VideoDecoder::load(&tiny_vae_path, Dtype::Float16)?;
    let stereo_split_audio = dist.world() >= 3;
    let loads_audio = if stereo_split_audio {
        rank == 1 || rank == 2
    } else if dist.world() > 1 {
        rank == 1
    } else {
        rank == 0
    };
    let avae = if loads_audio {
        Some(AudioVAEDecoder::load_with_dtype(format!("{model_dir}/audio_vae"), Dtype::Bfloat16)?)
    } else {
        None
    };
    let audio_sample_rate: u32 = 32000;
    let mut prev_mux_handle: Option<std::thread::JoinHandle<()>> = None;
    dist.barrier()?;

    let listener = if rank == 0 {
        let l = TcpListener::bind(format!("127.0.0.1:{port}"))
            .map_err(|e| Exception::custom(format!("bind port {port}: {e}")))?;
        println!(
            "[h3-daemon] READY in {:.2}s on http://127.0.0.1:{port} (POST /generate or JSON line)",
            t_boot.elapsed().as_secs_f64()
        );
        Some(l)
    } else {
        None
    };

    // Keep last prompt/conditioning embedding cached so repeated/tweak/tournament runs skip TE completely!
    let mut last_cond_key: Option<(String, Option<String>)> = None;
    let mut last_text: Option<(Array, Vec<i32>, Option<Array>)> = None;
    // Deterministic FIFO cache of post-Step-0 Euler states across all ranks so tournament winners resume at Step 1 with zero wasted Step-0 compute!
    let mut step0_cache: Vec<(Step0Key, Array, Array)> = Vec::new();

    loop {
        let mut client_opt = None;
        let mut is_http = false;
        let req_json = if rank == 0 {
            let l = listener.as_ref().unwrap();
            let (mut stream, _) = l.accept().map_err(|e| Exception::custom(format!("accept: {e}")))?;
            let Some((body, http)) = read_http_or_json(&mut stream) else {
                continue;
            };
            if body.len() + 4 > CTRL_BUF_LEN {
                let err_body = format!(
                    "{{\"ok\":false,\"error\":\"request too large ({} bytes > {} limit)\"}}\n",
                    body.len(),
                    CTRL_BUF_LEN - 4
                );
                if http {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err_body.len(),
                        err_body
                    );
                } else {
                    let _ = stream.write_all(err_body.as_bytes());
                }
                continue;
            }
            client_opt = Some(stream);
            is_http = http;
            broadcast_json(&dist, Some(&body))?
        } else {
            broadcast_json(&dist, None)?
        };

        let req: GenRequest = match serde_json::from_str(&req_json) {
            Ok(r) => r,
            Err(e) => {
                if let Some(mut s) = client_opt {
                    let body = format!("{{\"ok\":false,\"error\":\"bad json: {e}\"}}\n");
                    if is_http {
                        let _ = write!(s, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                    } else {
                        let _ = s.write_all(body.as_bytes());
                    }
                }
                continue;
            }
        };

        if req.shutdown {
            if let Some(h) = prev_mux_handle.take() {
                let _ = h.join();
            }
            if let Some(mut s) = client_opt {
                let body = "{\"ok\":true,\"shutdown\":true}\n";
                if is_http {
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                } else {
                    let _ = s.write_all(body.as_bytes());
                }
            }
            break;
        }

        let t0 = Instant::now();
        let width = (req.width / 32).max(2) * 32;
        let height = (req.height / 32).max(2) * 32;
        let frames = align_num_frames((req.seconds * 24.0).round() as usize);
        let clip_s = (frames as f64) / 24.0;
        let lf = video_latent_num_frames(frames);
        let lh = height / 16;
        let lw = width / 16;
        let la = audio_latent_num_frames(frames);

        // Phase 1: Text / Multimodal FL2VA Conditioning Encode (cached if identical prompt + cond_path)
        let t_te0 = Instant::now();
        let cur_cond_key = (req.prompt.clone(), req.cond_path.clone());
        let (text_embeds, text_tags, cond_video_rows_opt) = if last_cond_key.as_ref() == Some(&cur_cond_key) {
            last_text.as_ref().unwrap().clone()
        } else if let Some(ref cpath) = req.cond_path {
            let loaded_r0 = if rank == 0 {
                let m = Array::load_safetensors(PathBuf::from(cpath))
                    .map_err(|e| Exception::custom(format!("load cond_path {cpath}: {e:?}")))?;
                Some(m)
            } else {
                None
            };
            let meta_arr = if rank == 0 {
                let m = loaded_r0.as_ref().unwrap();
                let seq = m["input_ids"].shape()[0];
                let n_cond = m["cond_video_rows"].shape()[0];
                let hdim = m["vision_scattered"].shape()[1];
                let rdim = m["mrope_cos"].shape()[3];
                Some(Array::from_slice(&[seq, n_cond, hdim, rdim], &[4]))
            } else {
                None
            };
            let meta = dist.broadcast_from_rank0(meta_arr.as_ref(), &[4], Dtype::Int32)?;
            meta.eval()?;
            let ms = meta.as_slice::<i32>();
            let (seq, n_cond, hdim, rdim) = (ms[0], ms[1], ms[2], ms[3]);

            let bcast = |name: &str, shape: &[i32], dt: Dtype| -> Result<Array, Exception> {
                let arr_ref = loaded_r0.as_ref().and_then(|m| m.get(name));
                dist.broadcast_from_rank0(arr_ref, shape, dt)
            };
            let cond_rows = bcast("cond_video_rows", &[n_cond, 96], Dtype::Float32)?;
            let input_ids = bcast("input_ids", &[seq], Dtype::Int32)?;
            let tags_arr = bcast("token_tags", &[seq], Dtype::Int32)?;
            let visual_mask = bcast("visual_mask", &[seq], Dtype::Int32)?;
            let vis_scat = bcast("vision_scattered", &[seq, hdim], Dtype::Bfloat16)?;
            let ds0 = bcast("deepstack_0", &[seq, hdim], Dtype::Bfloat16)?;
            let ds1 = bcast("deepstack_1", &[seq, hdim], Dtype::Bfloat16)?;
            let ds2 = bcast("deepstack_2", &[seq, hdim], Dtype::Bfloat16)?;
            let mrope_cos = bcast("mrope_cos", &[1, 1, seq, rdim], Dtype::Float32)?;
            let mrope_sin = bcast("mrope_sin", &[1, 1, seq, rdim], Dtype::Float32)?;

            let te_emb = te.encode_multimodal(
                &input_ids,
                &visual_mask,
                &vis_scat,
                &[ds0, ds1, ds2],
                &mrope_cos,
                &mrope_sin,
                &dist,
            )?;
            tags_arr.eval()?;
            let tags_vec = tags_arr.as_slice::<i32>().to_vec();
            let res = (te_emb, tags_vec, Some(cond_rows));
            last_cond_key = Some(cur_cond_key);
            last_text = Some(res.clone());
            step0_cache.clear();
            res
        } else {
            let (te_emb, tags_vec) = te.encode_prompt(&req.prompt, &dist)?;
            let res = (te_emb, tags_vec, None);
            last_cond_key = Some(cur_cond_key);
            last_text = Some(res.clone());
            step0_cache.clear();
            res
        };
        let te_s = t_te0.elapsed().as_secs_f64();
        if rank == 0 {
            eprintln!(
                "[h3-daemon] req i2v={} {}x{} {}f steps={} | te={:.2}s",
                cond_video_rows_opt.is_some(),
                width,
                height,
                frames,
                req.steps,
                te_s
            );
        }

        // Schedule & Modulation Cache (recomputed in <15ms only if any timestep is missing, incl. 0.999 for FL2VA!)
        let v_sched = MiniMaxH3Scheduler::new(12.0, req.steps, ScheduleKind::PiFlowEuler);
        let a_sched = MiniMaxH3Scheduler::new(3.0, req.steps, ScheduleKind::PiFlowEuler);
        let mut needed_ts: Vec<f32> = Vec::new();
        for &t in v_sched.timesteps.iter().chain(a_sched.timesteps.iter()) {
            if !needed_ts.iter().any(|&x| (x - t).abs() < 1e-6) {
                needed_ts.push(t);
            }
        }
        if cond_video_rows_opt.is_some() {
            for &vt in &v_sched.timesteps {
                let ct = vt.max(KEYFRAME_NOISE_AUG);
                if !needed_ts.iter().any(|&x| (x - ct).abs() < 1e-6) {
                    needed_ts.push(ct);
                }
            }
        }
        let all_ts_cached = needed_ts
            .iter()
            .all(|&t| cached_ts.iter().any(|&x| (x - t).abs() < 1e-6));
        if !all_ts_cached {
            for &t in &needed_ts {
                if !cached_ts.iter().any(|&x| (x - t).abs() < 1e-6) {
                    cached_ts.push(t);
                }
            }
            cached_ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cached_mod = MiniMaxH3DiT::build_pi_h3_modulation_cache(&pi, &cached_ts, dit.cfg.num_layers, dit.cfg.hidden_size)?;
        }

        let anchor_strs: Vec<String> = if cond_video_rows_opt.is_some() {
            if req.keyframe_anchors.is_empty() {
                vec!["first".to_string()]
            } else {
                req.keyframe_anchors.clone()
            }
        } else {
            Vec::new()
        };
        let anchor_refs: Vec<&str> = anchor_strs.iter().map(|s| s.as_str()).collect();
        let layout = PackedSequence::build(&text_tags, lf, lh, lw, la, [1, 2, 2], &anchor_refs)?;
        let (cos, sin) = layout.build_rope(16, 10000.0)?;
        let sol_cfg = req.sol_keep.map(|keep_frac| SolAttnConfig {
            prefix: layout.video_start as i32,
            bq: ((lh / 2) * (lw / 2)) as i32,
            bk: 64,
            keep_frac,
            chunk_q: 32,
            temporal_anchor: req.sol_anchor,
        });

        let run_steps = if req.preview_only {
            req.preview_steps.unwrap_or(1).clamp(1, req.steps)
        } else {
            req.steps
        };
        let eff_sol0_bits = req.sol_keep_step0.or(req.sol_keep).map(f32::to_bits);
        let s0_key = Step0Key {
            prompt: req.prompt.clone(),
            cond_path: req.cond_path.clone(),
            keyframe_anchors: anchor_strs.clone(),
            width,
            height,
            frames,
            steps: req.steps,
            seed: req.seed,
            sol_keep_step0_bits: eff_sol0_bits,
            sol_anchor: req.sol_anchor,
        };

        let init_latents = || -> Result<(Array, Array), Exception> {
            mlx_rs::random::seed(req.seed)?;
            // Exact upstream RNG draw order: conditioning noise FIRST, then target video, then audio!
            let cond_noised_opt = if let Some(ref c_rows) = cond_video_rows_opt {
                let c_noise = mlx_rs::random::normal::<f32>(c_rows.shape(), None, None, None)?;
                let cn = c_rows
                    .as_dtype(Dtype::Float32)?
                    .multiply(Array::from_f32(KEYFRAME_NOISE_AUG))?
                    .add(&c_noise.multiply(Array::from_f32(1.0 - KEYFRAME_NOISE_AUG))?)?;
                Some(cn)
            } else {
                None
            };
            let v_noise = mlx_rs::random::normal::<f32>(&[1, 24, lf as i32, lh as i32, lw as i32], None, None, None)?;
            let a_noise = mlx_rs::random::normal::<f32>(&[2, 32, la as i32], None, None, None)?;
            let target_vr = patchify_video_latents(&v_noise, [1, 2, 2])?;
            let vr = if let Some(ref cn) = cond_noised_opt {
                concatenate_axis(&[cn, &target_vr], 0)?
            } else {
                target_vr
            };
            let ar = a_noise.transpose_axes(&[0, 2, 1])?.reshape(&[-1, 32])?;
            mlx_rs::transforms::eval([&vr, &ar])?;
            Ok((vr, ar))
        };

        let mut start_step = 0usize;
        let mut resumed_step0 = false;
        let (mut video_rows, mut audio_rows) = if run_steps >= 2 {
            if let Some(pos) = step0_cache.iter().position(|(k, _, _)| *k == s0_key) {
                start_step = 1;
                resumed_step0 = true;
                (step0_cache[pos].1.clone(), step0_cache[pos].2.clone())
            } else {
                init_latents()?
            }
        } else {
            init_latents()?
        };

        // Phase 2: DiT Denoising (0.00s load!) with optional OASP step-level yield to primary LLM
        let use_dwd = req.decoder != "tiny" && run_steps == req.steps;
        let do_yield = req.yield_on_llm.unwrap_or(yield_state_addr.is_some())
            && yield_state_addr.is_some();
        let yield_addr_str = yield_state_addr.as_deref().unwrap_or("");
        let yield_budget_ms = req.yield_max_s.unwrap_or(default_yield_max_s).saturating_mul(1000);
        let mut total_yield_ms = 0u64;

        let t_dit0 = Instant::now();
        let refined_text = dit.encode_text_tokens(&text_embeds)?;
        let mut final_vid_hidden: Option<Array> = None;
        let mut final_vt_idx: i32 = 0;
        let mut preview_x0_video: Option<Array> = None;
        let n_cond_v = layout.num_cond_video as i32;

        for s in start_step..run_steps {
            if do_yield {
                maybe_yield_to_primary_llm(
                    &dist,
                    yield_addr_str,
                    yield_budget_ms,
                    &format!("dit step {}/{}", s + 1, run_steps),
                    &mut total_yield_ms,
                )?;
            }
            let vt = v_sched.timesteps[s];
            let at = a_sched.timesteps[s];
            let vt_idx = cached_ts.iter().position(|&x| (x - vt).abs() < 1e-6).unwrap() as i32;
            let at_idx = cached_ts.iter().position(|&x| (x - at).abs() < 1e-6).unwrap() as i32;
            let cond_t = vt.max(KEYFRAME_NOISE_AUG);
            let cond_v_idx = if n_cond_v > 0 {
                cached_ts.iter().position(|&x| (x - cond_t).abs() < 1e-6).unwrap() as i32
            } else {
                0
            };
            let (t_idx, adaln_idx) = layout.build_step_adaln_indices(vt_idx, at_idx, cond_v_idx);
            let want_hidden = use_dwd && (s + 1 == req.steps);
            let step_sol_cfg = sol_cfg.map(|mut c| {
                if s == 0 {
                    if let Some(k0) = req.sol_keep_step0 {
                        c.keep_frac = k0;
                    }
                }
                c
            });
            let (v_vel, a_vel, vid_hid) = dit.forward_step_ext(
                &refined_text,
                &video_rows,
                &audio_rows,
                &layout,
                &t_idx,
                &adaln_idx,
                &cos,
                &sin,
                &cached_mod,
                &dist,
                step_sol_cfg.as_ref(),
                want_hidden,
            )?;
            if want_hidden {
                final_vid_hidden = vid_hid;
                final_vt_idx = vt_idx;
            }
            let target_v = if n_cond_v > 0 {
                video_rows.index(n_cond_v..)
            } else {
                video_rows.clone()
            };
            if req.preview_only && run_steps < req.steps && s + 1 == run_steps {
                let sigma_from_t = 1.0f32 - vt;
                let x0 = target_v
                    .as_dtype(Dtype::Float32)?
                    .add(&v_vel.as_dtype(Dtype::Float32)?.multiply(Array::from_f32(sigma_from_t))?)?;
                x0.eval()?;
                preview_x0_video = Some(x0);
            }
            let stepped_v = v_sched.step_euler(s, &v_vel, &target_v)?;
            video_rows = if n_cond_v > 0 {
                let cond_slice = video_rows.index(..n_cond_v);
                concatenate_axis(&[&cond_slice, &stepped_v], 0)?
            } else {
                stepped_v
            };
            audio_rows = a_sched.step_euler(s, &a_vel, &audio_rows)?;
            mlx_rs::transforms::eval([&video_rows, &audio_rows])?;

            // Cache Step-0 Euler output when running a 1-step preview of a multi-step schedule so winning seed skips Step 0!
            if req.preview_only && s == 0 && req.steps >= 2 {
                if let Some(pos) = step0_cache.iter().position(|(k, _, _)| *k == s0_key) {
                    step0_cache[pos] = (s0_key.clone(), video_rows.clone(), audio_rows.clone());
                } else {
                    if step0_cache.len() >= STEP0_CACHE_MAX {
                        step0_cache.remove(0);
                    }
                    step0_cache.push((s0_key.clone(), video_rows.clone(), audio_rows.clone()));
                }
            }
        }
        dist.barrier()?;
        let dit_yield_s = (total_yield_ms as f64) / 1000.0;
        let dit_s = (t_dit0.elapsed().as_secs_f64() - dit_yield_s).max(0.0);

        if do_yield {
            maybe_yield_to_primary_llm(
                &dist,
                yield_addr_str,
                yield_budget_ms,
                "video decode",
                &mut total_yield_ms,
            )?;
        }
        let yield_s = (total_yield_ms as f64) / 1000.0;

        // Phase 3: Video Decode (DWD 8L or TinyVAE 22MB)
        // Determine on rank 0 whether we can take the direct 4-Mac sharded Uint8 DWD path
        // (zero full-video FP32 allocation, skips all_gather(BF16) -> 4x sharded proj_out + fused u8)
        // and broadcast 1 i32 flag so all 4 ranks stay in exact lockstep.
        let ane_model_path = PathBuf::from(&ane_model_dir)
            .join(format!("sr2x_span_{width}x{height}.mlmodelc"));
        let use_ane_sr_r0 = rank == 0
            && req.sr_mode.eq_ignore_ascii_case("ane")
            && req.mux_mp4
            && req.upscale_w == Some(width * 2)
            && req.upscale_h == Some(height * 2)
            && ane_model_path.exists()
            && PathBuf::from(&ane_mux_bin).exists();
        let use_dwd_u8 = if use_dwd {
            let flag_r0 = if rank == 0 {
                let want_u8 = req.preview_only
                    || use_ane_sr_r0
                    || req.upscale_w.is_none()
                    || req.upscale_h.is_none();
                Some(Array::from_slice(&[if want_u8 { 1i32 } else { 0i32 }], &[1]))
            } else {
                None
            };
            let flag = dist.broadcast_from_rank0(flag_r0.as_ref(), &[1], Dtype::Int32)?;
            flag.eval()?;
            flag.as_slice::<i32>()[0] != 0
        } else {
            false
        };

        let t_vdec0 = Instant::now();
        let (rgb_f32_opt, rgb_u8_opt) = if use_dwd_u8 {
            let u8_arr = dwd_head.decode_from_dit_hidden_u8(
                final_vid_hidden.as_ref().unwrap(),
                &cached_mod.dwd_scale.as_ref().unwrap().index(final_vt_idx),
                &cached_mod.dwd_shift.as_ref().unwrap().index(final_vt_idx),
                lf,
                lh / 2,
                lw / 2,
                frames,
                &dist,
            )?;
            (None, Some(u8_arr))
        } else if use_dwd {
            let f32_arr = dwd_head.decode_from_dit_hidden(
                final_vid_hidden.as_ref().unwrap(),
                &cached_mod.dwd_scale.as_ref().unwrap().index(final_vt_idx),
                &cached_mod.dwd_shift.as_ref().unwrap().index(final_vt_idx),
                lf,
                lh / 2,
                lw / 2,
                frames,
                &dist,
            )?;
            (Some(f32_arr), None)
        } else {
            let targ_fallback = if n_cond_v > 0 {
                video_rows.index(n_cond_v..)
            } else {
                video_rows.clone()
            };
            let v_src = preview_x0_video.as_ref().unwrap_or(&targ_fallback);
            let vlat = unpatchify_video_tokens(v_src, lf, lh, lw, 24, [1, 2, 2])?;
            (Some(tiny_vae.decode_distributed(&vlat, frames, &dist)?), None)
        };
        let vdec_s = t_vdec0.elapsed().as_secs_f64();

        if req.preview_only {
            if rank == 0 {
                std::fs::create_dir_all(&req.out_dir).ok();
                let n_pf = req.preview_frames.unwrap_or(4).clamp(1, frames);
                let indices: Vec<usize> = if n_pf == 1 {
                    vec![frames / 2]
                } else {
                    let (lo, hi) = if frames >= 16 { (6usize, frames - 6) } else { (0usize, frames - 1) };
                    (0..n_pf).map(|k| lo + k * (hi - lo) / (n_pf - 1)).collect()
                };
                let mut paths = Vec::with_capacity(n_pf);
                for (k, &fi) in indices.iter().enumerate() {
                    let frame_u8 = if let Some(ref u8_all) = rgb_u8_opt {
                        let f = u8_all.index(fi as i32).contiguous()?;
                        f.eval()?;
                        f
                    } else {
                        let f = rgb_f32_opt
                            .as_ref()
                            .unwrap()
                            .index(fi as i32)
                            .multiply(Array::from_f32(255.0))?
                            .round(None)?
                            .as_dtype(Dtype::Uint8)?
                            .contiguous()?;
                        f.eval()?;
                        f
                    };
                    let p = PathBuf::from(&req.out_dir).join(format!("preview_{k}_f{fi:03}.ppm"));
                    write_ppm_rgb(&p, frame_u8.as_slice::<u8>(), width, height)?;
                    paths.push(p.to_string_lossy().to_string());
                }
                let total_s = t0.elapsed().as_secs_f64();
                let gen_s = te_s + dit_s + vdec_s;
                let resp = GenResponse {
                    ok: true,
                    error: None,
                    mp4_path: None,
                    preview_paths: Some(paths),
                    resumed_step0,
                    sr_backend: "none".to_string(),
                    work_res: format!("{width}x{height}"),
                    out_res: format!("{width}x{height}"),
                    frames,
                    clip_s,
                    total_s,
                    effective_fps: (frames as f64) / gen_s.max(1e-6),
                    realtime_factor: clip_s / gen_s.max(1e-6),
                    te_s,
                    dit_s,
                    yield_s,
                    vdec_s,
                    sr_s: 0.0,
                    avae_s: 0.0,
                    mux_s: 0.0,
                };
                let body = format!("{}\n", serde_json::to_string(&resp).unwrap());
                println!("[h3-daemon] [preview] {body}");
                if let Some(mut s) = client_opt {
                    if is_http {
                        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                    } else {
                        let _ = s.write_all(body.as_bytes());
                    }
                }
            }
            unsafe { mlx_sys::mlx_clear_cache() };
            dist.barrier()?;
            continue;
        }

        // Phase 4: Overlap parallel BF16 AudioVAE decode (rank 1 = L, rank 2 = R when world>=3)
        //          WITH rank-0 DWD unpatch + SR + RGB disk write!
        if stereo_split_audio && (rank == 1 || rank == 2) {
            let ch = (rank - 1) as i32;
            let audio_latents = unpack_audio_tokens(&audio_rows, la)?.index(ch..(ch + 1));
            let av = avae.as_ref().unwrap();
            let wav_ch = av.decode(&av.denormalize(&audio_latents)?)?.contiguous()?;
            let sent = dist.send(&wav_ch, 0)?;
            sent.eval()?;
        } else if !stereo_split_audio && dist.world() > 1 && rank == 1 {
            let audio_latents = unpack_audio_tokens(&audio_rows, la)?;
            let av = avae.as_ref().unwrap();
            let wav = av.decode(&av.denormalize(&audio_latents)?)?.contiguous()?;
            let sent = dist.send(&wav, 0)?;
            sent.eval()?;
        }

        if rank == 0 {
            let mut out_w = width;
            let mut out_h = height;
            let mut rgb_w = width;
            let mut rgb_h = height;
            let mut sr_s = 0.0;
            let use_ane_sr = use_ane_sr_r0;

            let (sr_backend, rgb_u8) = if let Some(u8_direct) = rgb_u8_opt {
                let backend = if use_ane_sr {
                    out_w = width * 2;
                    out_h = height * 2;
                    "ane_span2x".to_string()
                } else {
                    "none".to_string()
                };
                (backend, u8_direct)
            } else {
                let mut rgb = rgb_f32_opt.unwrap();
                let backend = if use_ane_sr {
                    // Skip Metal GPU 2x SR completely! Write 4x-smaller LR video.rgb and run
                    // Dual-ANE CoreML SPAN-2x Neural SR + VideoToolbox H.264/AAC on H11ANE+H11ANE1
                    // with 0% Metal GPU contention (100% overlapped in mux_async mode!).
                    out_w = width * 2;
                    out_h = height * 2;
                    "ane_span2x".to_string()
                } else if let (Some(uw), Some(uh)) = (req.upscale_w, req.upscale_h) {
                    let tsr = Instant::now();
                    rgb = upscale_rgb_metal(&rgb, uh as i32, uw as i32)?;
                    rgb.eval()?;
                    sr_s = tsr.elapsed().as_secs_f64();
                    out_w = uw;
                    out_h = uh;
                    rgb_w = uw;
                    rgb_h = uh;
                    "metal".to_string()
                } else {
                    "none".to_string()
                };

                let u8_conv = rgb
                    .multiply(Array::from_f32(255.0))?
                    .round(None)?
                    .as_dtype(Dtype::Uint8)?
                    .contiguous()?;
                u8_conv.eval()?;
                (backend, u8_conv)
            };

            // Wait for any previous async mux before starting next write/mux
            if let Some(h) = prev_mux_handle.take() {
                let _ = h.join();
            }

            std::fs::create_dir_all(&req.out_dir).ok();
            let wav_path = PathBuf::from(&req.out_dir).join("audio.wav");
            let rgb_path = PathBuf::from(&req.out_dir).join("video.rgb");
            let mp4_path = PathBuf::from(&req.out_dir).join("output.mp4");

            // Write RGB to SSD BEFORE waiting on Rank-1 AudioVAE recv so Rank-1's entire BF16 AudioVAE
            // overlaps with Rank-0's DWD Step 4 + SR + uint8 + RGB disk write -> avae_s ~ 0.00s!
            let rgb_written = if !(req.mux_async && req.mux_mp4) {
                std::fs::write(&rgb_path, rgb_u8.as_slice::<u8>())
                    .map_err(|e| Exception::custom(format!("write rgb: {e}")))?;
                true
            } else {
                false
            };

            let ta = Instant::now();
            let wav = if stereo_split_audio {
                let n_samples = (la * 800) as i32;
                let wl = dist.recv(&[1, 1, n_samples], Dtype::Float32, 1)?;
                wl.eval()?;
                let wr = dist.recv(&[1, 1, n_samples], Dtype::Float32, 2)?;
                wr.eval()?;
                concatenate_axis(&[&wl, &wr], 0)?
            } else if dist.world() > 1 {
                let r = dist.recv(&[2, 1, (la * 800) as i32], Dtype::Float32, 1)?;
                r.eval()?;
                r
            } else {
                let audio_latents = unpack_audio_tokens(&audio_rows, la)?;
                let av = avae.as_ref().unwrap();
                av.decode(&av.denormalize(&audio_latents)?)?
            };
            let avae_s = ta.elapsed().as_secs_f64();

            let wav_f32 = wav.contiguous()?;
            wav_f32.eval()?;
            let wav_samples = wav_f32.as_slice::<f32>().to_vec();

            let ane_workers_str = req.ane_workers.max(1).to_string();
            let mut mux_s = 0.0;
            let mut out_mp4 = None;
            if req.mux_async && req.mux_mp4 {
                let rgb_bytes = rgb_u8.as_slice::<u8>().to_vec();
                let mp4_str = mp4_path.to_string_lossy().to_string();
                let mux_bin_c = if use_ane_sr { ane_mux_bin.clone() } else { mux_bin.clone() };
                let ane_model_c = ane_model_path.to_string_lossy().to_string();
                let sr_hz = audio_sample_rate;
                prev_mux_handle = Some(std::thread::spawn(move || {
                    let _ = write_wav_stereo_planar_slice(&wav_path, &wav_samples, sr_hz);
                    let _ = std::fs::write(&rgb_path, &rgb_bytes);
                    let mut cmd = Command::new(&mux_bin_c);
                    cmd.args([
                        rgb_path.to_str().unwrap(),
                        wav_path.to_str().unwrap(),
                        mp4_path.to_str().unwrap(),
                        &rgb_w.to_string(),
                        &rgb_h.to_string(),
                        "24",
                    ]);
                    if use_ane_sr {
                        cmd.args([ane_model_c.as_str(), ane_workers_str.as_str()]);
                    }
                    let _ = cmd.status();
                }));
                out_mp4 = Some(mp4_str);
            } else {
                write_wav_stereo_planar_slice(&wav_path, &wav_samples, audio_sample_rate)?;
                if !rgb_written {
                    std::fs::write(&rgb_path, rgb_u8.as_slice::<u8>())
                        .map_err(|e| Exception::custom(format!("write rgb: {e}")))?;
                }
                if req.mux_mp4 {
                    let tm = Instant::now();
                    let bin = if use_ane_sr { &ane_mux_bin } else { &mux_bin };
                    let mut cmd = Command::new(bin);
                    cmd.args([
                        rgb_path.to_str().unwrap(),
                        wav_path.to_str().unwrap(),
                        mp4_path.to_str().unwrap(),
                        &rgb_w.to_string(),
                        &rgb_h.to_string(),
                        "24",
                    ]);
                    if use_ane_sr {
                        cmd.args([ane_model_path.to_str().unwrap(), ane_workers_str.as_str()]);
                    }
                    let st = cmd.status();
                    mux_s = tm.elapsed().as_secs_f64();
                    if matches!(st, Ok(s) if s.success()) {
                        out_mp4 = Some(mp4_path.to_string_lossy().to_string());
                    }
                }
            }

            let total_s = t0.elapsed().as_secs_f64();
            let gen_s = te_s + dit_s + vdec_s + sr_s + avae_s;
            let resp = GenResponse {
                ok: true,
                error: None,
                mp4_path: out_mp4,
                preview_paths: None,
                resumed_step0,
                sr_backend,
                work_res: format!("{width}x{height}"),
                out_res: format!("{out_w}x{out_h}"),
                frames,
                clip_s,
                total_s,
                effective_fps: (frames as f64) / gen_s,
                realtime_factor: clip_s / gen_s,
                te_s,
                dit_s,
                yield_s,
                vdec_s,
                sr_s,
                avae_s,
                mux_s,
            };
            let body = format!("{}\n", serde_json::to_string(&resp).unwrap());
            println!("[h3-daemon] {body}");
            if let Some(mut s) = client_opt {
                if is_http {
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                } else {
                    let _ = s.write_all(body.as_bytes());
                }
            }
        }
        unsafe { mlx_sys::mlx_clear_cache() };
        dist.barrier()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_oasp_state_busy;

    #[test]
    fn h3_parse_oasp_state_counts() {
        let busy = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"active_slots\":1,\"waiting_count\":2}";
        assert_eq!(parse_oasp_state_busy(busy), Some((1, 2)));
        let idle = "HTTP/1.1 200 OK\r\n\r\n{\"active_slots\":0,\"waiting_count\":0}";
        assert_eq!(parse_oasp_state_busy(idle), Some((0, 0)));
        assert_eq!(parse_oasp_state_busy("HTTP/1.1 500 Err\r\n\r\nfail"), None);
    }
}
