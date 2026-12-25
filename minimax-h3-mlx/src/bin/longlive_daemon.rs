//! Persistent 4-Mac Resident Interactive Real-Time Streaming Daemon (`longlive-daemon`).
//!
//! Track 2 — Sub-Second TTFF (`<400 ms`), `24-50+ FPS` Live Prompt-Steerable Video Streaming:
//!   - Keeps `umT5-XXL` (rank 0), 4-Mac TP=4 `LongLive-1.3B` (`~700 MB/Mac`!), and 22 MB
//!     `StreamingTAEW21` resident on `:8022` alongside `h3-daemon` (`:8021`) and `dsv41-serve` (`:8013`).
//!   - Streams causal 3-latent-frame chunks (= 12 frames) with rolling KV cache + 3-frame attention sink,
//!     supports live multi-segment prompt switching via KV-Recache, upscales via `<8 ms` Metal 2x SR,
//!     and reports exact TTFF (ms), per-chunk latency, and sustained FPS!

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use mlx_rs::{error::Exception, ops::concatenate_axis, Array, Dtype};
use serde::{Deserialize, Serialize};

use minimax_h3_mlx::{
    dist::Dist,
    longlive::{CausalWan13B, CausalWan13BPP, LongLiveScheduler},
    taew2_1::{StreamingTAEW21, TaeStreamState},
    umt5::UmT5Encoder,
    upscaler::upscale_rgb_metal,
};

const CTRL_BUF_LEN: usize = 8192;

#[derive(Debug, Deserialize, Serialize)]
struct StreamRequest {
    /// One or more prompts (for interactive live steering mid-stream!)
    prompts: Vec<String>,
    /// Latent chunk indices at which to switch prompts (length = prompts.len() - 1; each chunk = 3 latent frames = 12 video frames)
    #[serde(default)]
    switch_chunks: Vec<usize>,
    /// Total 3-latent-frame chunks to generate (e.g. 10 chunks = ~117 frames = ~5s @ 24fps or ~7.3s @ 16fps)
    #[serde(default = "d_chunks")]
    num_chunks: usize,
    #[serde(default = "d_width")]
    width: usize,
    #[serde(default = "d_height")]
    height: usize,
    #[serde(default)]
    upscale_w: Option<usize>,
    #[serde(default)]
    upscale_h: Option<usize>,
    #[serde(default = "d_seed")]
    seed: u64,
    #[serde(default = "d_fps")]
    fps: u32,
    #[serde(default = "d_out_dir")]
    out_dir: String,
    #[serde(default = "d_mux")]
    mux_mp4: bool,
    #[serde(default = "d_local_win")]
    local_window_frames: usize,
    #[serde(default)]
    past_keep: Option<f32>,
    #[serde(default = "d_sr_mode")]
    sr_mode: String, // "metal" (Lanczos+CAS on GPU) | "ane" (Dual-ANE CoreML SPAN-2x Neural SR)
    #[serde(default = "d_ane_workers")]
    ane_workers: usize,
    #[serde(default)]
    shutdown: bool,
}

fn d_chunks() -> usize { 10 }
fn d_width() -> usize { 832 }
fn d_height() -> usize { 480 }
fn d_seed() -> u64 { 42 }
fn d_fps() -> u32 { 24 }
fn d_out_dir() -> String { "/Users/Shared/h3-agy/out/longlive_last".to_string() }
fn d_mux() -> bool { true }
fn d_local_win() -> usize { 12 }
fn d_sr_mode() -> String { "metal".to_string() }
fn d_ane_workers() -> usize { 4 }

#[derive(Debug, Serialize)]
struct StreamResponse {
    ok: bool,
    error: Option<String>,
    mp4_path: Option<String>,
    work_res: String,
    out_res: String,
    chunks: usize,
    frames: usize,
    t5_encode_ms: f64,
    ttff_ms: f64,
    avg_chunk_ms: f64,
    sustained_fps: f64,
    total_gen_s: f64,
    mux_s: f64,
    chunk_ms: Vec<f64>,
}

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

fn broadcast_context(dist: &Dist, ctx_rank0: Option<&Array>) -> Result<Array, Exception> {
    let arr = if dist.rank() == 0 {
        ctx_rank0.unwrap().as_dtype(Dtype::Bfloat16)?.contiguous()?
    } else {
        mlx_rs::ops::zeros::<f32>(&[512, 1536])?.as_dtype(Dtype::Bfloat16)?
    };
    let synced = if dist.world() > 1 { dist.all_sum(&arr)? } else { arr };
    synced.eval()?;
    Ok(synced)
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
        let body = "{\"status\":\"ok\",\"service\":\"longlive-daemon\"}\n";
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

fn write_silent_wav(path: &std::path::Path, num_frames: usize, fps: u32) {
    let sample_rate: u32 = 32000;
    let samples = ((num_frames as f64 / fps as f64) * sample_rate as f64).ceil() as u32;
    let data_bytes = samples * 4;
    let riff_size = 36 + data_bytes;
    let mut f = std::fs::File::create(path).unwrap();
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
    let zeros = vec![0u8; data_bytes as usize];
    f.write_all(&zeros).unwrap();
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/LongLive-1.3B".to_string();
    let mut mux_bin = "/Users/Shared/h3-agy/bin/mux_mp4".to_string();
    let mut ane_mux_bin = "/Users/Shared/h3-agy/bin/ane_sr_mux".to_string();
    let mut ane_model_dir = "/Users/Shared/models/SR-2x/coreml".to_string();
    let mut port: u16 = 8022;
    let mut nax_group: Option<i32> = None; // BF16 default (can pass --nax-group 0 for W8A8 NAX!)
    let mut mode = "sp".to_string(); // "sp" (4-Mac SP=4) | "pp" (4-Mac 4-stage zero-bubble ring pipeline!)

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--mux-bin" => { i += 1; mux_bin = args[i].clone(); }
            "--ane-mux-bin" => { i += 1; ane_mux_bin = args[i].clone(); }
            "--ane-model-dir" => { i += 1; ane_model_dir = args[i].clone(); }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--nax-group" => { i += 1; nax_group = Some(args[i].parse().unwrap()); }
            "--mode" => { i += 1; mode = args[i].clone(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let use_pp = mode == "pp" && dist.world() == 4;
    let t_boot = Instant::now();
    if rank == 0 {
        println!(
            "[longlive-daemon] Loading Track-2 causal stack (world={}, mode={}, nax_group={:?})...",
            dist.world(),
            if use_pp { "pp4" } else { "sp4" },
            nax_group
        );
    }

    let umt5 = if rank == 0 {
        Some(UmT5Encoder::load(
            format!("{model_dir}/umt5_xxl_bf16.safetensors"),
            format!("{model_dir}/tokenizer/tokenizer.json"),
        )?)
    } else {
        None
    };
    let model_sp = if !use_pp {
        Some(CausalWan13B::load(format!("{model_dir}/longlive_1.3b_merged.safetensors"), &dist, nax_group)?)
    } else {
        None
    };
    let model_pp = if use_pp {
        Some(CausalWan13BPP::load(format!("{model_dir}/longlive_1.3b_merged.safetensors"), &dist, nax_group)?)
    } else {
        None
    };
    let tae = if rank == 0 {
        Some(StreamingTAEW21::load(format!("{model_dir}/taew2_1.safetensors"), Dtype::Float16)?)
    } else {
        None
    };
    let sched = LongLiveScheduler::new_default(5.0, &[1000, 750, 500, 250]);
    dist.barrier()?;

    let listener = if rank == 0 {
        let l = TcpListener::bind(format!("127.0.0.1:{port}"))
            .map_err(|e| Exception::custom(format!("bind port {port}: {e}")))?;
        println!(
            "[longlive-daemon] READY in {:.2}s on http://127.0.0.1:{port} (POST /stream)",
            t_boot.elapsed().as_secs_f64()
        );
        Some(l)
    } else {
        None
    };

    loop {
        let mut client_opt = None;
        let mut is_http = false;
        let req_json = if rank == 0 {
            let l = listener.as_ref().unwrap();
            let (mut stream, _) = l.accept().map_err(|e| Exception::custom(format!("accept: {e}")))?;
            let Some((body, http)) = read_http_or_json(&mut stream) else {
                continue;
            };
            client_opt = Some(stream);
            is_http = http;
            broadcast_json(&dist, Some(&body))?
        } else {
            broadcast_json(&dist, None)?
        };

        let req: StreamRequest = match serde_json::from_str(&req_json) {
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

        let width = (req.width / 16).max(4) * 16;
        let height = (req.height / 16).max(4) * 16;
        let hl = height / 8;
        let wl = width / 8;
        let out_w = req.upscale_w.unwrap_or(width);
        let out_h = req.upscale_h.unwrap_or(height);

        // Encode all prompts on rank 0 via umT5-XXL + Wan text_embedding, then broadcast [512, 1536] BF16!
        let t_t5 = Instant::now();
        let n_prompts = req.prompts.len().max(1);
        let mut contexts: Vec<Array> = Vec::with_capacity(n_prompts);
        for p in &req.prompts {
            let local_ctx = if rank == 0 {
                let emb = umt5.as_ref().unwrap().encode(p)?;
                let ctx = if let Some(ref m) = model_pp {
                    m.project_context(&emb)?
                } else {
                    model_sp.as_ref().unwrap().project_context(&emb)?
                };
                Some(ctx)
            } else {
                None
            };
            contexts.push(broadcast_context(&dist, local_ctx.as_ref())?);
        }
        let t5_encode_ms = t_t5.elapsed().as_secs_f64() * 1000.0;

        let mut tae_state = TaeStreamState::new();
        let sink_frames = 3usize;
        let local_window_frames = req.local_window_frames.max(6);
        let frames_per_chunk = 3usize;

        let mut all_rgb_chunks: Vec<Array> = Vec::with_capacity(req.num_chunks);
        let mut chunk_ms: Vec<f64> = Vec::with_capacity(req.num_chunks);
        let mut ttff_ms = 0.0f64;
        let mut total_frames = 0usize;
        let t_stream_start = Instant::now();

        let ane_model_path = PathBuf::from(&ane_model_dir).join(format!("sr2x_span_{width}x{height}.mlmodelc"));
        let use_ane_sr = req.sr_mode.eq_ignore_ascii_case("ane")
            && out_w == width * 2
            && out_h == height * 2
            && ane_model_path.exists()
            && std::path::Path::new(&ane_mux_bin).exists();

        if let Some(ref m_pp) = model_pp {
            let (emitted_ms, first_ms) = m_pp.stream_chunks_pp4(
                req.num_chunks,
                hl,
                wl,
                &contexts,
                &req.switch_chunks,
                &sched,
                sink_frames,
                local_window_frames,
                req.seed,
                req.past_keep,
                &dist,
                |_c, clean| {
                    let mut rgb = tae.as_ref().unwrap().decode_chunk(clean, &mut tae_state)?;
                    if !use_ane_sr && (out_w != width || out_h != height) {
                        rgb = upscale_rgb_metal(&rgb, out_h as i32, out_w as i32)?;
                    }
                    // Immediately quantize to Uint8 to cut accumulated GPU RAM 4x (prevents late-chunk drift!)
                    let rgb_u8 = rgb
                        .multiply(Array::from_f32(255.0))?
                        .round(None)?
                        .as_dtype(Dtype::Uint8)?;
                    mlx_rs::transforms::async_eval([&rgb_u8])?;
                    total_frames += rgb_u8.shape()[0] as usize;
                    all_rgb_chunks.push(rgb_u8);
                    Ok(())
                },
            )?;
            chunk_ms = emitted_ms;
            ttff_ms = t5_encode_ms + first_ms;
        } else {
            let model = model_sp.as_ref().unwrap();
            mlx_rs::random::seed(req.seed)?;
            let mut caches = model.new_caches();
            let mut all_clean_latents: Vec<Array> = Vec::with_capacity(req.num_chunks);
            let mut seg_idx = 0usize;

            for c in 0..req.num_chunks {
                let start_frame = c * frames_per_chunk;
                if seg_idx < req.switch_chunks.len() && c >= req.switch_chunks[seg_idx] {
                    seg_idx += 1;
                    if !all_clean_latents.is_empty() {
                        let keep_c = (local_window_frames / frames_per_chunk).min(all_clean_latents.len());
                        let start_c = all_clean_latents.len() - keep_c;
                        let refs: Vec<&Array> = all_clean_latents[start_c..].iter().collect();
                        let recent = concatenate_axis(&refs, 0)?;
                        model.recache_prompt_switch(
                            &recent,
                            start_c * frames_per_chunk,
                            &contexts[seg_idx.min(contexts.len() - 1)],
                            &mut caches,
                            sink_frames,
                            local_window_frames,
                            &dist,
                        )?;
                    }
                }

                let tc0 = Instant::now();
                let noise = mlx_rs::random::normal::<f32>(
                    &[frames_per_chunk as i32, 16, hl as i32, wl as i32],
                    None,
                    None,
                    None,
                )?;
                let clean = model.generate_chunk(
                    &noise,
                    &contexts[seg_idx.min(contexts.len() - 1)],
                    start_frame,
                    &sched,
                    &mut caches,
                    sink_frames,
                    local_window_frames,
                    &dist,
                )?;
                all_clean_latents.push(clean.clone());

                if rank == 0 {
                    let mut rgb = tae.as_ref().unwrap().decode_chunk(&clean, &mut tae_state)?;
                    if !use_ane_sr && (out_w != width || out_h != height) {
                        rgb = upscale_rgb_metal(&rgb, out_h as i32, out_w as i32)?;
                    }
                    let rgb_u8 = rgb
                        .multiply(Array::from_f32(255.0))?
                        .round(None)?
                        .as_dtype(Dtype::Uint8)?;
                    rgb_u8.eval()?;
                    total_frames += rgb_u8.shape()[0] as usize;
                    all_rgb_chunks.push(rgb_u8);
                }
                let dt_ms = tc0.elapsed().as_secs_f64() * 1000.0;
                chunk_ms.push(dt_ms);
                if c == 0 {
                    ttff_ms = t5_encode_ms + dt_ms;
                }
            }
        }
        let total_gen_s = t_stream_start.elapsed().as_secs_f64();

        if rank == 0 {
            let avg_chunk_ms = chunk_ms.iter().sum::<f64>() / (chunk_ms.len().max(1) as f64);
            let sustained_fps = (total_frames as f64) / total_gen_s.max(1e-6);

            std::fs::create_dir_all(&req.out_dir).ok();
            let rgb_path = PathBuf::from(&req.out_dir).join("video.rgb");
            let wav_path = PathBuf::from(&req.out_dir).join("audio.wav");
            let mp4_path = PathBuf::from(&req.out_dir).join("output.mp4");

            let refs: Vec<&Array> = all_rgb_chunks.iter().collect();
            let full_rgb = concatenate_axis(&refs, 0)?.contiguous()?;
            full_rgb.eval()?;
            std::fs::write(&rgb_path, full_rgb.as_slice::<u8>())
                .map_err(|e| Exception::custom(format!("write video.rgb: {e}")))?;

            let mut mux_s = 0.0;
            let mut out_mp4 = None;
            if req.mux_mp4 {
                write_silent_wav(&wav_path, total_frames, req.fps);
                let tm = Instant::now();
                let st = if use_ane_sr {
                    Command::new(&ane_mux_bin)
                        .args([
                            rgb_path.to_str().unwrap(),
                            wav_path.to_str().unwrap(),
                            mp4_path.to_str().unwrap(),
                            &width.to_string(),
                            &height.to_string(),
                            &req.fps.to_string(),
                            ane_model_path.to_str().unwrap(),
                            &req.ane_workers.max(1).to_string(),
                        ])
                        .status()
                } else {
                    Command::new(&mux_bin)
                        .args([
                            rgb_path.to_str().unwrap(),
                            wav_path.to_str().unwrap(),
                            mp4_path.to_str().unwrap(),
                            &out_w.to_string(),
                            &out_h.to_string(),
                            &req.fps.to_string(),
                        ])
                        .status()
                };
                mux_s = tm.elapsed().as_secs_f64();
                if matches!(st, Ok(s) if s.success()) {
                    out_mp4 = Some(mp4_path.to_string_lossy().to_string());
                }
            }

            let resp = StreamResponse {
                ok: true,
                error: None,
                mp4_path: out_mp4,
                work_res: format!("{width}x{height}"),
                out_res: format!("{out_w}x{out_h}"),
                chunks: req.num_chunks,
                frames: total_frames,
                t5_encode_ms,
                ttff_ms,
                avg_chunk_ms,
                sustained_fps,
                total_gen_s,
                mux_s,
                chunk_ms,
            };
            let body = format!("{}\n", serde_json::to_string(&resp).unwrap());
            println!("[longlive-daemon] {body}");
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
