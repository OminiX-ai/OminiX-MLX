//! Resident 4-Mac Apple Silicon `Qwen-Image-2.1` HTTP Daemon (`:8023`).
//!
//! - Rank 0 holds 8-bit `Qwen3-VL-8B` (~8 GB) + W8A8 NAX 32L DiT (~7.2 GB) + VAE (~0.7 GB) = ~16 GB
//! - Ranks 1..3 hold W8A8 NAX 32L DiT (~7.2 GB) + VAE up_blocks (~0.6 GB) = ~8 GB (never touch SSD!)
//! - Idle CPU usage: 0.00% on all 4 Macs via blocking TCP_NODELAY control channel (zero RDMA spin!)
//! - Exposes OpenAI-compatible `POST /v1/images/generations`, `GET /health`, `GET /v1/models`.

use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, zeros},
    Array, Dtype,
};
use serde::{Deserialize, Serialize};

use qwen_image21_mlx::{
    dist::Dist,
    dit::{QwenImage21DiT, StepModulation, IN_CH},
    text_encoder::Qwen3VLTextEncoder,
    vae::QwenImage21VAE,
};

#[derive(Debug, Deserialize)]
struct GenHttpReq {
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default = "default_n")]
    n: usize,
    #[serde(default = "default_size")]
    size: String,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    vae_halo: Option<i32>,
    #[serde(default)]
    cache_stride: Option<usize>,
}

fn default_n() -> usize {
    1
}
fn default_size() -> String {
    "1024x1024".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterJob {
    op: String, // "gen" | "shutdown"
    width: i32,
    height: i32,
    steps: usize,
    seed: u64,
    vae_halo: i32,
    cache_stride: usize,
    l_txt: i32,
    sigmas: Vec<f32>,
}

struct PendingReq {
    req: GenHttpReq,
    reply_tx: mpsc::SyncSender<Result<String, String>>,
}

fn parse_size(s: &str) -> (i32, i32) {
    let parts: Vec<&str> = s.split(|c| c == 'x' || c == 'X').collect();
    if parts.len() == 2 {
        if let (Ok(w), Ok(h)) = (parts[0].trim().parse::<i32>(), parts[1].trim().parse::<i32>()) {
            // Align to multiples of 64 pixels (latent multiples of 4 -> S_img multiple of 16)
            let wa = ((w.clamp(256, 2048) + 63) / 64) * 64;
            let ha = ((h.clamp(256, 2048) + 63) / 64) * 64;
            return (wa, ha);
        }
    }
    (1024, 1024)
}

fn build_flowmatch_sigmas(model_dir: &Path, req_steps: Option<usize>, seq_len: usize) -> Vec<f32> {
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("model_index.json")) {
        if let Ok(j) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(arr) = j.get("sample_sigmas").and_then(|v| v.as_array()) {
                if !arr.is_empty() && (req_steps.is_none() || req_steps == Some(arr.len())) {
                    let mut sigs: Vec<f32> = arr
                        .iter()
                        .filter_map(|v| v.as_f64().map(|x| x as f32))
                        .collect();
                    sigs.push(0.0);
                    return sigs;
                }
            }
        }
    }
    let n = req_steps.unwrap_or(8).clamp(1, 60);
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
            *v = if *v >= 1.0 { 1.0 } else { emu / (emu + (1.0 / *v - 1.0)) };
        }
        if shift_term > 0.0 {
            let scale_f = (1.0 - *s.last().unwrap()) / (1.0 - shift_term);
            for v in &mut s {
                *v = 1.0 - (1.0 - *v) / scale_f;
            }
        }
    }
    let mut out: Vec<f32> = s.into_iter().map(|v| v as f32).collect();
    out.push(0.0);
    out
}

fn deterministic_randn(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos()) as f32);
        if out.len() < n {
            out.push((r * th.sin()) as f32);
        }
    }
    out
}

fn base64_encode(input: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let v = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((v >> 18) & 63) as usize] as char);
        out.push(TBL[((v >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TBL[((v >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TBL[(v & 63) as usize] as char } else { '=' });
    }
    out
}

fn encode_png_b64(rgb: Vec<u8>, width: u32, height: u32) -> Result<String, String> {
    let img = image::RgbImage::from_raw(width, height, rgb)
        .ok_or_else(|| "invalid RGB buffer size".to_string())?;
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(base64_encode(&png_bytes))
}

fn write_http(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_http_conn(
    mut stream: TcpStream,
    job_tx: &mpsc::Sender<PendingReq>,
    ready: &AtomicBool,
    world: usize,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http(&mut stream, "400 Bad Request", r#"{"error":"bad request"}"#);
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("expect")
                && v.trim().eq_ignore_ascii_case("100-continue")
            {
                expect_continue = true;
            }
        }
    }
    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    if method == "GET" && (path == "/health" || path == "/v1/health") {
        let is_ready = ready.load(Ordering::Acquire);
        let body = serde_json::json!({
            "status": if is_ready { "ok" } else { "loading" },
            "service": "qwen-image21-daemon",
            "model": "qwen-image-2.1-turbo",
            "world": world,
            "ready": is_ready,
        })
        .to_string();
        write_http(&mut stream, if is_ready { "200 OK" } else { "503 Service Unavailable" }, &body);
        return;
    }

    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let body = serde_json::json!({
            "object": "list",
            "data": [{
                "id": "qwen-image-2.1-turbo",
                "object": "model",
                "created": now,
                "owned_by": "ominix",
                "aliases": ["qwen-image-2.1", "Qwen-Image-2.1-Turbo"],
                "type": "image",
                "endpoints": ["/v1/images/generations"]
            }]
        })
        .to_string();
        write_http(&mut stream, "200 OK", &body);
        return;
    }

    if method == "POST" && (path == "/v1/images/generations" || path == "/images/generations") {
        if !ready.load(Ordering::Acquire) {
            write_http(&mut stream, "503 Service Unavailable", r#"{"error":"daemon still loading"}"#);
            return;
        }
        if content_len > 10 * 1024 * 1024 {
            write_http(&mut stream, "413 Payload Too Large", r#"{"error":"body too large"}"#);
            return;
        }
        let mut body_buf = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
            write_http(&mut stream, "400 Bad Request", r#"{"error":"incomplete body"}"#);
            return;
        }
        let req: GenHttpReq = match serde_json::from_slice(&body_buf) {
            Ok(r) => r,
            Err(e) => {
                let msg = serde_json::json!({"error": format!("invalid json: {e}")}).to_string();
                write_http(&mut stream, "400 Bad Request", &msg);
                return;
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if job_tx.send(PendingReq { req, reply_tx }).is_err() {
            write_http(&mut stream, "503 Service Unavailable", r#"{"error":"scheduler closed"}"#);
            return;
        }
        match reply_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(Ok(json_body)) => write_http(&mut stream, "200 OK", &json_body),
            Ok(Err(e)) => {
                let msg = serde_json::json!({"error": e}).to_string();
                write_http(&mut stream, "500 Internal Server Error", &msg);
            }
            Err(_) => {
                write_http(&mut stream, "504 Gateway Timeout", r#"{"error":"generation timeout"}"#);
            }
        }
        return;
    }

    write_http(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
}

/// Zero-CPU-idle blocking TCP control channel between Rank 0 and Ranks 1..world-1.
enum CtrlChan {
    Master(Vec<TcpStream>),
    Worker(TcpStream),
    Single,
}

impl CtrlChan {
    fn connect(rank: usize, world: usize, coord_host: &str, ctrl_port: u16) -> Result<Self, Exception> {
        if world <= 1 {
            return Ok(Self::Single);
        }
        if rank == 0 {
            let listener = TcpListener::bind(("0.0.0.0", ctrl_port))
                .map_err(|e| Exception::custom(format!("bind ctrl :{ctrl_port}: {e}")))?;
            let mut peers = Vec::with_capacity(world - 1);
            for _ in 1..world {
                let (s, _) = listener
                    .accept()
                    .map_err(|e| Exception::custom(format!("accept ctrl peer: {e}")))?;
                let _ = s.set_nodelay(true);
                peers.push(s);
            }
            Ok(Self::Master(peers))
        } else {
            for attempt in 0..200 {
                match TcpStream::connect((coord_host, ctrl_port)) {
                    Ok(s) => {
                        let _ = s.set_nodelay(true);
                        return Ok(Self::Worker(s));
                    }
                    Err(_) if attempt < 199 => std::thread::sleep(Duration::from_millis(50)),
                    Err(e) => {
                        return Err(Exception::custom(format!(
                            "connect ctrl {coord_host}:{ctrl_port}: {e}"
                        )))
                    }
                }
            }
            unreachable!()
        }
    }

    fn send_job(&mut self, job: &ClusterJob) -> Result<(), Exception> {
        if let Self::Master(peers) = self {
            let bytes = serde_json::to_vec(job)
                .map_err(|e| Exception::custom(format!("serialize job: {e}")))?;
            let len_b = (bytes.len() as u32).to_le_bytes();
            for p in peers.iter_mut() {
                p.write_all(&len_b)
                    .and_then(|_| p.write_all(&bytes))
                    .and_then(|_| p.flush())
                    .map_err(|e| Exception::custom(format!("send ctrl job: {e}")))?;
            }
        }
        Ok(())
    }

    fn recv_job(&mut self) -> Result<ClusterJob, Exception> {
        match self {
            Self::Worker(s) => {
                let mut len_b = [0u8; 4];
                s.read_exact(&mut len_b)
                    .map_err(|e| Exception::custom(format!("recv ctrl len: {e}")))?;
                let len = u32::from_le_bytes(len_b) as usize;
                let mut buf = vec![0u8; len];
                s.read_exact(&mut buf)
                    .map_err(|e| Exception::custom(format!("recv ctrl payload: {e}")))?;
                serde_json::from_slice(&buf)
                    .map_err(|e| Exception::custom(format!("parse ctrl job: {e}")))
            }
            _ => unreachable!(),
        }
    }
}

fn run_single_image(
    dit: &QwenImage21DiT,
    vae: &QwenImage21VAE,
    txt_hidden: &Array,
    job: &ClusterJob,
    cached_turbo_sigmas: &[f32],
    cached_turbo_mods: &[StepModulation],
    dist: &Dist,
) -> Result<(Vec<u8>, f64, f64), Exception> {
    let rank = dist.rank();
    let world = dist.world();
    let lat_h = job.height / 16;
    let lat_w = job.width / 16;
    let s_img = (lat_h * lat_w) as usize;

    let t_dit0 = Instant::now();
    let mut prep = dit.prepare_generation(txt_hidden, lat_h, lat_w, dist)?;

    // Reuse precomputed modulation tables if sigmas match cached Turbo schedule
    let owned_mods;
    let mods: &[StepModulation] = if job.sigmas == cached_turbo_sigmas {
        cached_turbo_mods
    } else {
        let mut m = Vec::with_capacity(job.steps);
        for si in 0..job.steps {
            m.push(dit.compute_modulation(job.sigmas[si])?);
        }
        owned_mods = m;
        &owned_mods
    };

    let noise = deterministic_randn(s_img * (IN_CH as usize), job.seed);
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

    let pred0_loc = dit.forward_step0(&lat_full_bf16, &mods[0], &mut prep, dist)?;
    let dt0 = job.sigmas[1] - job.sigmas[0];
    lat_loc_f32 = lat_loc_f32
        .add(&pred0_loc.as_dtype(Dtype::Float32)?.multiply(Array::from_f32(dt0))?)?;
    lat_loc_f32.eval()?;

    let mut last_pred = pred0_loc;
    for si in 1..job.steps {
        let skip = job.cache_stride > 1
            && job.steps >= 16
            && si >= 4
            && si < job.steps - 4
            && ((si - 4) % job.cache_stride != 0);
        if !skip {
            let lat_loc_bf16 = lat_loc_f32.as_dtype(Dtype::Bfloat16)?;
            last_pred = dit.forward_step_cached(&lat_loc_bf16, &mods[si], &prep, dist)?;
        }
        let dti = job.sigmas[si + 1] - job.sigmas[si];
        lat_loc_f32 = lat_loc_f32
            .add(&last_pred.as_dtype(Dtype::Float32)?.multiply(Array::from_f32(dti))?)?;
        lat_loc_f32.eval()?;
    }

    let final_lat = if world > 1 {
        dist.all_gather(&lat_loc_f32)?.index((..prep.s_img, ..)).contiguous()?
    } else {
        lat_loc_f32.index((..prep.s_img, ..)).contiguous()?
    };
    final_lat.eval()?;
    let dit_ms = t_dit0.elapsed().as_secs_f64() * 1000.0;

    let (rgb, vae_mid_ms, vae_strip_ms) = vae.decode_parallel(
        if rank == 0 { Some(&final_lat) } else { None },
        lat_h,
        lat_w,
        job.vae_halo,
        dist,
    )?;
    let vae_ms = vae_mid_ms + vae_strip_ms;
    unsafe { mlx_sys::mlx_clear_cache() };
    Ok((rgb, dit_ms, vae_ms))
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/Qwen-Image-2.1-Turbo");
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8023;
    let mut default_halo: i32 = 4;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--host" => { i += 1; host = args[i].clone(); }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--vae-halo" => { i += 1; default_halo = args[i].parse().unwrap(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    // Strict co-resident GPU safety limits (safe alongside live dsv41-serve on ms001-ms004!)
    let _ = mlx_rs_core::memory::set_cache_limit(2 * 1024 * 1024 * 1024);
    let _ = mlx_rs_core::memory::set_wired_limit(24 * 1024 * 1024 * 1024);

    let dist = Dist::from_env()?;
    let rank = dist.rank();
    let world = dist.world();

    // Parse coordinator IP + ctrl_port = coord_port + 2
    let coord_env = std::env::var("JACCL_COORDINATOR")
        .or_else(|_| std::env::var("MLX_JACCL_COORDINATOR"))
        .unwrap_or_else(|_| "127.0.0.1:61700".to_string());
    let (coord_host, coord_port) = coord_env
        .rsplit_once(':')
        .map(|(h, p)| (h.to_string(), p.parse::<u16>().unwrap_or(61700)))
        .unwrap_or(("127.0.0.1".to_string(), 61700));
    let mut ctrl = CtrlChan::connect(rank, world, &coord_host, coord_port + 2)?;

    // Start HTTP listener early on Rank 0 so /health immediately responds "loading"
    let ready = Arc::new(AtomicBool::new(false));
    let (job_tx, job_rx) = mpsc::channel::<PendingReq>();
    if rank == 0 {
        let ready_c = Arc::clone(&ready);
        let host_c = host.clone();
        std::thread::spawn(move || {
            let listener = TcpListener::bind((host_c.as_str(), port))
                .unwrap_or_else(|e| panic!("failed to bind {host_c}:{port}: {e}"));
            eprintln!("[qimg21-daemon] HTTP listening on http://{host_c}:{port} (world={world})");
            for conn in listener.incoming().flatten() {
                let tx = job_tx.clone();
                let r = Arc::clone(&ready_c);
                std::thread::spawn(move || handle_http_conn(conn, &tx, &r, world));
            }
        });
    }

    // Load models (Q8 TE only on Rank 0; W8A8 DiT + VAE broadcast over TB5 RDMA to all ranks)
    let te_opt = if rank == 0 {
        Some(Qwen3VLTextEncoder::load(&model_dir)?)
    } else {
        None
    };
    let dit = QwenImage21DiT::load(&model_dir, &dist)?;
    let vae = QwenImage21VAE::load(&model_dir, &dist)?;

    // Precompute default Turbo 8-step sigmas & modulation tables once
    let turbo_sigmas = if rank == 0 {
        let s = build_flowmatch_sigmas(&model_dir, None, 4096);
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
        (0..n)
            .map(|idx| f32::from_le_bytes(sb[idx * 4..(idx + 1) * 4].try_into().unwrap()))
            .collect()
    };
    let mut turbo_mods = Vec::with_capacity(turbo_sigmas.len() - 1);
    for si in 0..turbo_sigmas.len() - 1 {
        turbo_mods.push(dit.compute_modulation(turbo_sigmas[si])?);
    }

    // Warmup 1024x1024 pass so all Metal shaders are compiled before reporting ready=true!
    {
        let tw0 = Instant::now();
        let warm_emb = if rank == 0 {
            let e = te_opt.as_ref().unwrap().encode_prompt("warmup")?.as_dtype(Dtype::Bfloat16)?;
            let mut lbuf = (e.shape()[0] as u32).to_le_bytes();
            dist.broadcast_bytes_from_rank0(&mut lbuf)?;
            dist.broadcast_from_rank0(Some(&e), &[e.shape()[0], 4096], Dtype::Bfloat16)?
        } else {
            let mut lbuf = [0u8; 4];
            dist.broadcast_bytes_from_rank0(&mut lbuf)?;
            let lt = u32::from_le_bytes(lbuf) as i32;
            dist.broadcast_from_rank0(None, &[lt, 4096], Dtype::Bfloat16)?
        };
        let warm_job = ClusterJob {
            op: "gen".to_string(),
            width: 1024,
            height: 1024,
            steps: turbo_sigmas.len() - 1,
            seed: 42,
            vae_halo: default_halo,
            cache_stride: 1,
            l_txt: warm_emb.shape()[0],
            sigmas: turbo_sigmas.clone(),
        };
        let _ = run_single_image(&dit, &vae, &warm_emb, &warm_job, &turbo_sigmas, &turbo_mods, &dist)?;
        dist.barrier()?;
        if rank == 0 {
            eprintln!(
                "[qimg21-daemon] warmup 1024x1024 complete in {:.2}s — READY!",
                tw0.elapsed().as_secs_f64()
            );
            ready.store(true, Ordering::Release);
        }
    }

    // Main lockstep serving loop (0.00% idle CPU on all 4 Macs!)
    if rank == 0 {
        let te = te_opt.as_ref().unwrap();
        let mut seed_counter: u64 = 1000;
        while let Ok(pending) = job_rx.recv() {
            let t_req = Instant::now();
            let req = pending.req;
            let (width, height) = parse_size(&req.size);
            let n = req.n.clamp(1, 4);
            let base_seed = req.seed.unwrap_or_else(|| {
                seed_counter += 1;
                seed_counter
            });
            let halo = req.vae_halo.unwrap_or(default_halo);
            let cache_stride = req.cache_stride.unwrap_or(1);
            let seq_len = ((height / 16) * (width / 16)) as usize;
            let sigmas = build_flowmatch_sigmas(&model_dir, req.steps, seq_len);
            let steps = sigmas.len() - 1;

            let res: Result<String, String> = (|| {
                let t_te = Instant::now();
                let txt_emb = te
                    .encode_prompt(&req.prompt)
                    .and_then(|e| e.as_dtype(Dtype::Bfloat16))
                    .map_err(|e| format!("text encode failed: {e}"))?;
                let te_ms = t_te.elapsed().as_secs_f64() * 1000.0;
                let l_txt = txt_emb.shape()[0];

                let mut data_entries = Vec::with_capacity(n);
                let mut total_dit_ms = 0.0;
                let mut total_vae_ms = 0.0;

                for img_idx in 0..n {
                    let job = ClusterJob {
                        op: "gen".to_string(),
                        width,
                        height,
                        steps,
                        seed: base_seed.wrapping_add(img_idx as u64),
                        vae_halo: halo,
                        cache_stride,
                        l_txt,
                        sigmas: sigmas.clone(),
                    };
                    ctrl.send_job(&job).map_err(|e| format!("ctrl send: {e}"))?;
                    let txt_bcast = dist
                        .broadcast_from_rank0(Some(&txt_emb), &[l_txt, 4096], Dtype::Bfloat16)
                        .map_err(|e| format!("bcast txt: {e}"))?;
                    let (rgb, dit_ms, vae_ms) = run_single_image(
                        &dit,
                        &vae,
                        &txt_bcast,
                        &job,
                        &turbo_sigmas,
                        &turbo_mods,
                        &dist,
                    )
                    .map_err(|e| format!("generate failed: {e}"))?;
                    total_dit_ms += dit_ms;
                    total_vae_ms += vae_ms;
                    let b64 = encode_png_b64(rgb, width as u32, height as u32)?;
                    data_entries.push(serde_json::json!({
                        "b64_json": b64,
                        "revised_prompt": req.prompt,
                    }));
                }

                let total_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs() as i64;
                eprintln!(
                    "[qimg21-daemon] model={} {}x{} n={} steps={} halo={} | te={:.1}ms dit={:.1}ms vae={:.1}ms total={:.3}s",
                    req.model.as_deref().unwrap_or("qwen-image-2.1-turbo"),
                    width,
                    height,
                    n,
                    steps,
                    halo,
                    te_ms,
                    total_dit_ms,
                    total_vae_ms,
                    total_ms / 1000.0
                );
                Ok(serde_json::json!({
                    "created": now,
                    "data": data_entries,
                    "timings": {
                        "te_ms": te_ms,
                        "dit_ms": total_dit_ms,
                        "vae_ms": total_vae_ms,
                        "total_ms": total_ms,
                        "world": world,
                    }
                })
                .to_string())
            })();

            let _ = pending.reply_tx.send(res);
        }
    } else {
        loop {
            let job = match ctrl.recv_job() {
                Ok(j) => j,
                Err(e) => {
                    eprintln!("[qimg21-daemon r{rank}] ctrl closed ({e}); exiting");
                    break;
                }
            };
            if job.op == "shutdown" {
                break;
            }
            let txt_bcast = dist.broadcast_from_rank0(None, &[job.l_txt, 4096], Dtype::Bfloat16)?;
            let _ = run_single_image(&dit, &vae, &txt_bcast, &job, &turbo_sigmas, &turbo_mods, &dist)?;
        }
    }

    Ok(())
}
