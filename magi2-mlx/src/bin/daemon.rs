//! Persistent 4-Mac Resident HTTP Daemon for Sand.ai MAGI-2 (`magi2-daemon`, default `:8026`).
//!
//! Keeps the full 40-layer 482B NVFP4 Multi-Head MoE DiT hot across `ms001–ms004` (0s reload per request!),
//! plus resident `TurboVAED`, `EAR_VAE` (decoder + encoder), and `Wan22VaeEncoder` on Rank 0.
//!
//! Endpoints on Rank 0:
//!   - `GET /health`    -> JSON cluster status (instant, does not wake workers)
//!   - `POST /generate` -> JSON request for T2V / I2V (`image_path`) / R2V (`reference_groups`)
//!                         with NAX SageAttention-2 & 4-Mac synchronized TeaCache
//!   - `POST /shutdown` -> clean synchronized shutdown across all 4 Macs.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use mlx_rs::{error::Exception, Array, Dtype};
use serde::{Deserialize, Serialize};

use magi2_mlx::{
    config::Magi2Config,
    dist::Dist,
    dit::Magi2Transformer,
    ear_vae::{EarVaeDecoder, EarVaeEncoder},
    pipeline::{
        broadcast_references, broadcast_utf8_json, decode_and_mux_dist_with_opts,
        decode_and_mux_with_opts, encode_references, run_denoise_loop_with_opts, DenoiseSolver,
        MuxPostOptions, RefGroupSpec, StepYieldConfig,
    },
    sequence::{latent_lengths, resolve_size, Magi2Sequence, References},
    turbo_vaed::TurboVAED,
    wan_vae_enc::Wan22VaeEncoder,
};

#[derive(Debug, Clone, Deserialize)]
struct GenerateRequest {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    cond_path: Option<String>,
    #[serde(default)]
    image_path: Option<String>,
    #[serde(default)]
    reference_groups: Vec<RefGroupSpec>,
    #[serde(default = "default_out_mp4")]
    out_mp4: String,
    #[serde(default)]
    out_wav: Option<String>,
    #[serde(default)]
    out_latents: Option<String>,
    #[serde(default = "default_seconds")]
    seconds: f64,
    #[serde(default = "default_resolution")]
    resolution: String,
    #[serde(default = "default_aspect")]
    aspect_ratio: String,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    teacache: Option<f32>,
    #[serde(default)]
    sage_attn: Option<bool>,
    /// Sol-Sage2 block-sparse keep fraction (`"auto"`, `"0"` for dense, or e.g. `"0.16"`, `"0.20"`).
    #[serde(default)]
    sol_keep: Option<String>,
    /// Flow-matching ODE solver (`"auto"`, `"euler"`, `"ab2"`).
    #[serde(default)]
    solver: Option<String>,
    /// Enable Dual-ANE CoreML `SPAN-2x` 2x neural super-resolution (`896x512 -> 1792x1024`, 0% GPU!).
    #[serde(default)]
    upscale_ane: bool,
    /// Hardware optical-flow frame-rate multiplier (`1` = native, `2` = `12.5fps -> 25fps` via `VTFrameProcessor`).
    #[serde(default)]
    interp_fps: Option<usize>,
    /// Optional target output resolution after ANE 2x SR (e.g. `1280` x `720`).
    #[serde(default)]
    out_width: Option<usize>,
    #[serde(default)]
    out_height: Option<usize>,
    /// OASP cooperative step-level GPU yield when primary LLM (`MAGI2_YIELD_STATE_ADDR`) is busy.
    /// Defaults to `true` when `MAGI2_YIELD_STATE_ADDR` is configured; set `false` for non-preemptible requests.
    #[serde(default)]
    yield_on_llm: Option<bool>,
    /// Optional total yield budget in seconds for this request (overrides `MAGI2_YIELD_MAX_S`).
    #[serde(default)]
    yield_max_s: Option<u64>,
}

fn default_out_mp4() -> String {
    "/Users/Shared/models/MAGI-2-NVFP4/out_daemon.mp4".to_string()
}
fn default_seconds() -> f64 { 5.0 }
fn default_resolution() -> String { "540p".to_string() }
fn default_aspect() -> String { "16:9".to_string() }
fn default_fps() -> f64 { 25.0 }
fn default_seed() -> u64 { 42 }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum ControlMsg {
    Shutdown,
    Generate {
        seconds: f64,
        resolution: String,
        aspect_ratio: String,
        fps: f64,
        steps: usize,
        seed: u64,
        teacache: f32,
        sage_attn: bool,
        sol_keep: String,
        #[serde(default)]
        solver: String,
        text_len: i32,
        has_ff: bool,
        has_vn: bool,
        has_an: bool,
        #[serde(default)]
        yield_on_llm: bool,
        #[serde(default)]
        yield_max_s: u64,
    },
}

#[derive(Debug, Serialize)]
struct GenerateResponse {
    ok: bool,
    mp4_path: String,
    wav_path: Option<String>,
    latents_path: Option<String>,
    frames: usize,
    width: usize,
    height: usize,
    clip_s: f64,
    steps: usize,
    skipped_steps: usize,
    te_s: f64,
    ref_enc_s: f64,
    dit_s: f64,
    yield_s: f64,
    vdec_s: f64,
    avae_s: f64,
    mux_s: f64,
    total_s: f64,
}

enum HttpAction {
    Health,
    Shutdown,
    Generate(String),
    NotFound(String),
}

fn send_http(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn read_http_request(stream: &mut TcpStream) -> Option<HttpAction> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).ok()? == 0 {
        return None;
    }
    let req_line = first_line.trim().to_string();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_len = 0usize;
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
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    let body_str = String::from_utf8_lossy(&body).to_string();

    match (method, path) {
        ("GET", "/health") | ("GET", "/") => Some(HttpAction::Health),
        ("POST", "/shutdown") => Some(HttpAction::Shutdown),
        ("POST", "/generate") => Some(HttpAction::Generate(body_str)),
        _ => Some(HttpAction::NotFound(format!("{method} {path}"))),
    }
}

fn run_qwen_prompt_encoder(
    encode_script: &Path,
    qwen_python: &str,
    qwen_dir: &str,
    prompt: &str,
    ref_groups: &[RefGroupSpec],
    out_cond: &Path,
) -> Result<(), Exception> {
    let mut cmd = Command::new(qwen_python);
    cmd.env_remove("DYLD_LIBRARY_PATH")
        .arg(encode_script)
        .arg("--model-path")
        .arg(qwen_dir)
        .arg("--prompt")
        .arg(prompt)
        .arg("--out")
        .arg(out_cond);
    if !ref_groups.is_empty() {
        let json = serde_json::to_string(ref_groups)
            .map_err(|e| Exception::custom(format!("serialize ref_groups: {e}")))?;
        cmd.arg("--ref-groups").arg(json);
    }
    let out = cmd
        .output()
        .map_err(|e| Exception::custom(format!("spawn encode_qwen35_prompt.py: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(Exception::custom(format!(
            "encode_qwen35_prompt.py failed ({}): {stdout}\n{stderr}",
            out.status
        )));
    }
    Ok(())
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/Users/Shared/models/MAGI-2-NVFP4".to_string();
    let mut qwen_dir = "/Users/Shared/models/Qwen3.5-27B-8bit".to_string();
    let mut qwen_python = "/Users/Shared/h3-agy/venv/bin/python".to_string();
    let mut encode_script =
        "/Users/Shared/src/OminiX-MLX-monorepo/magi2-mlx/scripts/encode_qwen35_prompt.py".to_string();
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = 8026;
    let mut max_layers: Option<usize> = None;
    let mut default_teacache = 0.0f32;
    let mut vae_dtype = Dtype::Bfloat16;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = args[i].clone(); }
            "--qwen-dir" => { i += 1; qwen_dir = args[i].clone(); }
            "--qwen-python" => { i += 1; qwen_python = args[i].clone(); }
            "--encode-script" => { i += 1; encode_script = args[i].clone(); }
            "--host" => { i += 1; host = args[i].clone(); }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--max-layers" => { i += 1; max_layers = Some(args[i].parse().unwrap()); }
            "--teacache" => { i += 1; default_teacache = args[i].parse().unwrap(); }
            "--sage-attn" => {
                i += 1;
                std::env::set_var("MAGI2_SAGE_ATTN", &args[i]);
            }
            "--sol-keep" => {
                i += 1;
                std::env::set_var("MAGI2_SOL_KEEP", &args[i]);
            }
            "--vae-dtype" => {
                i += 1;
                vae_dtype = match args[i].as_str() {
                    "f32" | "fp32" => Dtype::Float32,
                    _ => Dtype::Bfloat16,
                };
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

    let t_boot = Instant::now();
    let dist = Dist::from_env()?;
    let mdir = PathBuf::from(&model_dir);
    let cfg = Magi2Config::load(mdir.join("config.json"))?;
    let ec = &cfg.evaluation_config;

    let dense_bits: i32 = std::env::var("MAGI2_DENSE_BITS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let default_sage = std::env::var("MAGI2_SAGE_ATTN")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let default_sol_keep = std::env::var("MAGI2_SOL_KEEP").unwrap_or_else(|_| "auto".to_string());
    let default_steps: usize = std::env::var("MAGI2_DEFAULT_STEPS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(12);
    let a2a_int8 = magi2_mlx::dist::a2a_int8_enabled();
    let yield_state_addr = std::env::var("MAGI2_YIELD_STATE_ADDR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let default_yield_max_s: u64 = std::env::var("MAGI2_YIELD_MAX_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);

    if dist.is_main() {
        eprintln!(
            "[magi2-daemon] Booting 4-Mac resident MAGI-2 NVFP4 daemon (world={}, dense_bits={dense_bits}, sage_attn={default_sage}, a2a_int8={a2a_int8}, default_steps={default_steps}, default_teacache={default_teacache}, cache_gb={cache_limit_gb}, yield_addr={:?})...",
            dist.world(),
            yield_state_addr
        );
    }

    // 1. Resident 40-layer 482B NVFP4 DiT on all 4 Macs
    let model = Magi2Transformer::load(&mdir, cfg.arch_config.clone(), &dist, max_layers)?;

    // 2. Resident VAEs: load TurboVAED (409 MB, ~0.08s) on ALL ranks that have weights on disk
    //    for 100% bit-exact 4-Mac parallel video decode; load EAR_VAE + Wan22VaeEncoder on Rank 0 only.
    let tv = Instant::now();
    let turbo_dir = mdir.join("turbo_vae");
    let turbo_vae = if turbo_dir.join("model.safetensors").exists() {
        Some(TurboVAED::load(&turbo_dir, vae_dtype)?)
    } else if dist.is_main() {
        return Err(Exception::custom(format!(
            "missing Rank-0 TurboVAED weights at {}",
            turbo_dir.display()
        )));
    } else {
        None
    };
    let turbo_count = dist.all_sum_f32(&[if turbo_vae.is_some() { 1.0 } else { 0.0 }])?[0];
    let dist_turbo_enabled = dist.world() > 1 && (turbo_count.round() as usize) == dist.world();

    let (ear_dec, ear_enc, wan_enc) = if dist.is_main() {
        let edec = EarVaeDecoder::load(
            mdir.join("ear_vae/ear_vae_44k.safetensors"),
            mdir.join("audio_latent_stats.safetensors"),
        )?;
        let eenc = EarVaeEncoder::load(
            mdir.join("ear_vae/ear_vae_44k.safetensors"),
            mdir.join("audio_latent_stats.safetensors"),
        )?;
        let wan_path = mdir.join("vae/wan22_vae_enc.safetensors");
        let wenc = if wan_path.exists() {
            Some(Wan22VaeEncoder::load(&wan_path, Dtype::Float32)?)
        } else {
            eprintln!("[magi2-daemon] note: {} missing; I2V/R2V image encoding disabled", wan_path.display());
            None
        };
        eprintln!(
            "[magi2-daemon] Resident VAEs loaded in {:.2}s (wan22_enc={}, dist_turbo_vae={})",
            tv.elapsed().as_secs_f64(),
            wenc.is_some(),
            dist_turbo_enabled
        );
        (Some(edec), Some(eenc), wenc)
    } else {
        (None, None, None)
    };
    dist.barrier()?;

    let listener = if dist.is_main() {
        let l = TcpListener::bind(format!("{host}:{port}"))
            .map_err(|e| Exception::custom(format!("bind {host}:{port}: {e}")))?;
        eprintln!(
            "[magi2-daemon] READY in {:.2}s on http://{host}:{port} (GET /health, POST /generate, POST /shutdown)",
            t_boot.elapsed().as_secs_f64()
        );
        Some(l)
    } else {
        None
    };

    let mut req_counter = 0u64;
    loop {
        // Phase 1: Rank 0 receives HTTP requests; /health is answered inline without waking ranks 1..3.
        let mut active_stream: Option<TcpStream> = None;
        let mut active_req: Option<GenerateRequest> = None;
        let mut cond_r0: Option<HashMap<String, Array>> = None;
        let mut refs_r0: Option<References> = None;
        let mut te_s = 0.0f64;
        let mut ref_enc_s = 0.0f64;
        let mut t_req_start = Instant::now();
        let mut ctrl_r0: Option<ControlMsg> = None;

        if dist.is_main() {
            let l = listener.as_ref().unwrap();
            loop {
                let (mut stream, peer) = match l.accept() {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("[magi2-daemon] accept error: {e}");
                        continue;
                    }
                };
                match read_http_request(&mut stream) {
                    None => continue,
                    Some(HttpAction::Health) => {
                        let body = serde_json::json!({
                            "status": "ok",
                            "service": "magi2-daemon",
                            "model": "MAGI-2-NVFP4",
                            "world": dist.world(),
                            "layers": max_layers.unwrap_or(cfg.arch_config.num_layers),
                            "dense_bits": dense_bits,
                            "sage_attn": default_sage,
                            "sol_keep": default_sol_keep,
                            "a2a_int8": a2a_int8,
                            "default_steps": default_steps,
                            "default_teacache": default_teacache,
                            "i2v_r2v_ready": wan_enc.is_some(),
                            "ane_sr_ready": mdir.join("bin/ane_sr_mux_44k").exists(),
                            "yield_state_addr": yield_state_addr,
                            "requests_served": req_counter,
                            "ready": true
                        })
                        .to_string();
                        send_http(&mut stream, "200 OK", &format!("{body}\n"));
                        continue;
                    }
                    Some(HttpAction::NotFound(what)) => {
                        let body = serde_json::json!({"ok": false, "error": format!("not found: {what}")}).to_string();
                        send_http(&mut stream, "404 Not Found", &format!("{body}\n"));
                        continue;
                    }
                    Some(HttpAction::Shutdown) => {
                        eprintln!("[magi2-daemon] shutdown requested by {peer}");
                        send_http(&mut stream, "200 OK", "{\"ok\":true,\"status\":\"shutting_down\"}\n");
                        ctrl_r0 = Some(ControlMsg::Shutdown);
                        break;
                    }
                    Some(HttpAction::Generate(body_str)) => {
                        t_req_start = Instant::now();
                        req_counter += 1;
                        let req: GenerateRequest = match serde_json::from_str(&body_str) {
                            Ok(r) => r,
                            Err(e) => {
                                let err = serde_json::json!({"ok": false, "error": format!("invalid JSON: {e}")}).to_string();
                                send_http(&mut stream, "400 Bad Request", &format!("{err}\n"));
                                continue;
                            }
                        };
                        let (width, height) = match resolve_size(&req.resolution, &req.aspect_ratio) {
                            Ok(sz) => sz,
                            Err(e) => {
                                let err = serde_json::json!({"ok": false, "error": e.to_string()}).to_string();
                                send_http(&mut stream, "400 Bad Request", &format!("{err}\n"));
                                continue;
                            }
                        };
                        if req.cond_path.is_none() && req.prompt.trim().is_empty() {
                            send_http(
                                &mut stream,
                                "400 Bad Request",
                                "{\"ok\":false,\"error\":\"either prompt or cond_path is required\"}\n",
                            );
                            continue;
                        }

                        // Step 1a: Prompt encoding (or load pre-encoded cond_path)
                        let t_te = Instant::now();
                        let cond_load_res: Result<HashMap<String, Array>, Exception> = (|| {
                            if let Some(ref cp) = req.cond_path {
                                Array::load_safetensors(cp)
                                    .map_err(|e| Exception::custom(format!("load cond_path {cp}: {e:?}")))
                            } else {
                                let tmp_cond = PathBuf::from(format!(
                                    "/tmp/magi2_daemon_cond_{}_{}.safetensors",
                                    std::process::id(),
                                    req_counter
                                ));
                                run_qwen_prompt_encoder(
                                    Path::new(&encode_script),
                                    &qwen_python,
                                    &qwen_dir,
                                    &req.prompt,
                                    &req.reference_groups,
                                    &tmp_cond,
                                )?;
                                let m = Array::load_safetensors(&tmp_cond)
                                    .map_err(|e| Exception::custom(format!("load tmp cond: {e:?}")))?;
                                let _ = std::fs::remove_file(&tmp_cond);
                                Ok(m)
                            }
                        })();
                        let mut cond_map = match cond_load_res {
                            Ok(m) => m,
                            Err(e) => {
                                let err = serde_json::json!({"ok": false, "error": e.to_string()}).to_string();
                                send_http(&mut stream, "500 Internal Server Error", &format!("{err}\n"));
                                continue;
                            }
                        };
                        te_s = t_te.elapsed().as_secs_f64();

                        // Step 1b: Optional I2V first_frame + R2V references encoding using resident VAEs
                        let t_re = Instant::now();
                        let enc_res: Result<References, Exception> = (|| {
                            if let Some(ref img_p) = req.image_path {
                                let wenc = wan_enc.as_ref().ok_or_else(|| {
                                    Exception::custom("Wan22VaeEncoder not loaded (missing wan22_vae_enc.safetensors)")
                                })?;
                                let ff = wenc.encode_first_frame(img_p, width, height)?;
                                cond_map.insert("first_frame".to_string(), ff);
                            }
                            if !req.reference_groups.is_empty() {
                                let wenc = wan_enc.as_ref().ok_or_else(|| {
                                    Exception::custom("Wan22VaeEncoder not loaded")
                                })?;
                                let eenc = ear_enc.as_ref().unwrap();
                                encode_references(&req.reference_groups, wenc, eenc)
                            } else {
                                Ok(References::default())
                            }
                        })();
                        let refs = match enc_res {
                            Ok(r) => r,
                            Err(e) => {
                                let err = serde_json::json!({"ok": false, "error": e.to_string()}).to_string();
                                send_http(&mut stream, "400 Bad Request", &format!("{err}\n"));
                                continue;
                            }
                        };
                        ref_enc_s = t_re.elapsed().as_secs_f64();

                        let text_len = cond_map["text"].shape()[0];
                        let has_ff = cond_map.contains_key("first_frame");
                        let has_vn = cond_map.contains_key("video_noise");
                        let has_an = cond_map.contains_key("audio_noise");
                        let steps = req.steps.unwrap_or(default_steps);
                        let teacache = req.teacache.unwrap_or(default_teacache);
                        let sage_attn = req.sage_attn.unwrap_or(default_sage);
                        let sol_keep = req.sol_keep.clone().unwrap_or_else(|| default_sol_keep.clone());
                        let solver_str = DenoiseSolver::parse_opt(req.solver.as_deref(), steps)
                            .as_str()
                            .to_string();
                        let yield_on_llm = req.yield_on_llm.unwrap_or(yield_state_addr.is_some())
                            && yield_state_addr.is_some();
                        let yield_max_s = req.yield_max_s.unwrap_or(default_yield_max_s);

                        eprintln!(
                            "[magi2-daemon] req#{req_counter} from {peer}: {} {} @ {}fps {}s steps={steps} solver={solver_str} seed={} tc={teacache} sage={sage_attn} sol={sol_keep} ane={} interp={}x yield={yield_on_llm} i2v={has_ff} refs=(a:{},i:{},v:{}) (te={te_s:.2}s, ref_enc={ref_enc_s:.2}s)",
                            req.resolution, req.aspect_ratio, req.fps, req.seconds, req.seed,
                            req.upscale_ane, req.interp_fps.unwrap_or(1),
                            refs.audios.len(), refs.images.len(), refs.videos.len()
                        );

                        ctrl_r0 = Some(ControlMsg::Generate {
                            seconds: req.seconds,
                            resolution: req.resolution.clone(),
                            aspect_ratio: req.aspect_ratio.clone(),
                            fps: req.fps,
                            steps,
                            seed: req.seed,
                            teacache,
                            sage_attn,
                            sol_keep,
                            solver: solver_str,
                            text_len,
                            has_ff,
                            has_vn,
                            has_an,
                            yield_on_llm,
                            yield_max_s,
                        });
                        cond_r0 = Some(cond_map);
                        refs_r0 = Some(refs);
                        active_req = Some(req);
                        active_stream = Some(stream);
                        break;
                    }
                }
            }
        }

        // Phase 2: Synchronized 4-Mac control message broadcast
        let ctrl_json_r0 = ctrl_r0
            .as_ref()
            .map(|c| serde_json::to_string(c).unwrap());
        let ctrl_json = broadcast_utf8_json(&dist, ctrl_json_r0.as_deref())?;
        let ctrl: ControlMsg = serde_json::from_str(&ctrl_json)
            .map_err(|e| Exception::custom(format!("parse broadcasted ControlMsg: {e}")))?;

        match ctrl {
            ControlMsg::Shutdown => {
                dist.barrier()?;
                if dist.is_main() {
                    eprintln!("[magi2-daemon] all {} ranks cleanly shut down.", dist.world());
                }
                break;
            }
            ControlMsg::Generate {
                seconds,
                resolution,
                aspect_ratio,
                fps,
                steps,
                seed,
                teacache,
                sage_attn,
                sol_keep,
                solver,
                text_len,
                has_ff,
                has_vn,
                has_an,
                yield_on_llm,
                yield_max_s,
            } => {
                std::env::set_var("MAGI2_SAGE_ATTN", if sage_attn { "1" } else { "0" });
                std::env::set_var("MAGI2_SOL_KEEP", &sol_keep);
                let (width, height) = resolve_size(&resolution, &aspect_ratio)?;
                let (t_lat, a_lat) = latent_lengths(seconds, fps, ec.vae_stride[0]);
                let h_lat = height / ec.vae_stride[1];
                let w_lat = width / ec.vae_stride[2];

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

                let yield_cfg = if yield_on_llm {
                    let addr = yield_state_addr.clone().unwrap_or_default();
                    Some(StepYieldConfig::new(addr, yield_max_s.saturating_mul(1000)))
                } else {
                    None
                };

                let t_dit = Instant::now();
                let denoise_solver = DenoiseSolver::parse_opt(
                    if solver.is_empty() { None } else { Some(solver.as_str()) },
                    steps,
                );
                let (video, audio, skipped_steps, yield_ms) = run_denoise_loop_with_opts(
                    &model,
                    &cfg,
                    &dist,
                    &seq,
                    video_init,
                    audio_init,
                    first_frame.as_ref(),
                    steps,
                    teacache,
                    denoise_solver,
                    yield_cfg.as_ref(),
                )?;
                let yield_s = (yield_ms as f64) / 1000.0;
                let dit_s = (t_dit.elapsed().as_secs_f64() - yield_s).max(0.0);
                dist.barrier()?;

                // Phase 3: 4-Mac parallel TurboVAED (when all ranks have weights) or Rank-0 fallback,
                // followed by Rank-0 EAR_VAE audio decode, Dual-ANE SPAN-2x mux, and HTTP response.
                let post_opts = if dist.is_main() {
                    let req = active_req.as_ref().unwrap();
                    if let Some(ref lp) = req.out_latents {
                        let mut out_map = HashMap::new();
                        out_map.insert("video_latent".to_string(), video.contiguous()?);
                        out_map.insert("audio_latent".to_string(), audio.contiguous()?);
                        if let Err(e) = Array::save_safetensors(out_map, None, lp) {
                            eprintln!("[magi2-daemon] warn: failed saving latents {lp}: {e:?}");
                        }
                    }
                    MuxPostOptions {
                        upscale_ane: req.upscale_ane,
                        interp_fps: req.interp_fps.unwrap_or(1),
                        out_width: req.out_width,
                        out_height: req.out_height,
                    }
                } else {
                    MuxPostOptions::default()
                };

                let dm_opt_res = if dist_turbo_enabled {
                    decode_and_mux_dist_with_opts(
                        turbo_vae.as_ref().unwrap(),
                        ear_dec.as_ref(),
                        &dist,
                        &mdir,
                        &video,
                        &audio,
                        active_req.as_ref().map(|r| r.out_mp4.as_str()),
                        active_req.as_ref().and_then(|r| r.out_wav.as_deref()),
                        fps,
                        &post_opts,
                    )
                } else if dist.is_main() {
                    let req = active_req.as_ref().unwrap();
                    decode_and_mux_with_opts(
                        turbo_vae.as_ref().unwrap(),
                        ear_dec.as_ref().unwrap(),
                        &mdir,
                        &video,
                        &audio,
                        &req.out_mp4,
                        req.out_wav.as_deref(),
                        fps,
                        &post_opts,
                    )
                    .map(Some)
                } else {
                    Ok(None)
                };

                if dist.is_main() {
                    let req = active_req.unwrap();
                    let mut stream = active_stream.unwrap();
                    match dm_opt_res.map(|opt| opt.expect("rank 0 decode metrics missing")) {
                        Ok(dm) => {
                            let total_s = t_req_start.elapsed().as_secs_f64();
                            eprintln!(
                                "[magi2-daemon] req#{req_counter} DONE -> {} ({}x{} {}f {:.2}s clip) | te={te_s:.2}s ref={ref_enc_s:.2}s dit={dit_s:.2}s (skip={skipped_steps}/{steps}, yield={yield_s:.1}s) vdec={:.2}s (dist={dist_turbo_enabled}) avae={:.2}s mux={:.2}s total={total_s:.2}s",
                                req.out_mp4, dm.width, dm.height, dm.frames, dm.clip_s,
                                dm.vdec_s, dm.avae_s, dm.mux_s
                            );
                            let resp = GenerateResponse {
                                ok: true,
                                mp4_path: req.out_mp4,
                                wav_path: req.out_wav,
                                latents_path: req.out_latents,
                                frames: dm.frames,
                                width: dm.width,
                                height: dm.height,
                                clip_s: dm.clip_s,
                                steps,
                                skipped_steps,
                                te_s,
                                ref_enc_s,
                                dit_s,
                                yield_s,
                                vdec_s: dm.vdec_s,
                                avae_s: dm.avae_s,
                                mux_s: dm.mux_s,
                                total_s,
                            };
                            let body = serde_json::to_string(&resp).unwrap();
                            send_http(&mut stream, "200 OK", &format!("{body}\n"));
                        }
                        Err(e) => {
                            let err = serde_json::json!({"ok": false, "error": e.to_string()}).to_string();
                            send_http(&mut stream, "500 Internal Server Error", &format!("{err}\n"));
                        }
                    }
                } else if let Err(e) = dm_opt_res {
                    eprintln!("[magi2-daemon] rank {} distributed decode error: {e}", dist.rank());
                }
                // Release ephemeral per-request GPU buffers cleanly on all 4 Macs
                unsafe { mlx_sys::mlx_clear_cache(); }
            }
        }
    }
    Ok(())
}
