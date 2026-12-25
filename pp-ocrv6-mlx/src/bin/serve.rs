//! Resident single-threaded Metal MLX HTTP server for PP-OCRv6 Medium (`pp-ocrv6-serve`).
//!
//! Endpoints:
//!   - `GET  /health`       (public)
//!   - `GET  /openapi.json` (public, OpenAPI 3.1.0 schema)
//!   - `POST /v1/ocr`       (Bearer auth via `--key-file`, aliases `/ocr`)

use anyhow::{bail, Context, Result};
use clap::Parser;
use mlx_rs::Device;
use pp_ocrv6_mlx::{DetOptions, PpOcrV6Pipeline};
use serde::Deserialize;
use std::{
    ffi::c_int,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    time::{Duration, Instant},
};

extern "C" {
    fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_clear_cache() -> c_int;
}

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Parser)]
struct Args {
    /// Directory containing `det/` and `rec/` subdirectories.
    #[arg(long)]
    model_dir: PathBuf,

    /// Bind host (default `0.0.0.0` for LAN/Tailscale).
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Bind port (default `8023`).
    #[arg(long, default_value_t = 8023)]
    port: u16,

    /// Optional path to Bearer API key file (e.g. `~/.omlx/api-key`).
    #[arg(long)]
    key_file: Option<PathBuf>,
}

#[derive(Deserialize)]
struct OcrRequest {
    image_base64: Option<String>,
    image: Option<String>,
    image_url: Option<String>,
    #[serde(default = "d_batch")]
    batch_size: usize,
    thresh: Option<f32>,
    box_thresh: Option<f32>,
    unclip_ratio: Option<f32>,
    limit_side_len: Option<u32>,
    limit_type: Option<String>,
}

fn d_batch() -> usize {
    16
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let s = input.trim();
    let payload = if let Some(rest) = s.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(',')
            .context("malformed data URI (missing comma)")?;
        b64
    } else {
        s
    };

    let mut out = Vec::with_capacity((payload.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in payload.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("invalid base64 byte: 0x{b:02x}"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn send_json(stream: &mut TcpStream, status: &str, body: &str, extra_headers: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn openapi_spec(host: &str) -> serde_json::Value {
    serde_json::json!({
        "openapi": "3.1.0",
        "info": {
            "title": "OminiX PP-OCRv6 Medium Native MLX OCR Service",
            "version": "1.0.0",
            "description": "Native Apple Silicon Rust MLX server for PP-OCRv6 Medium (34.5M params: PPLCNetV4 + RepLKFPN + DBHead + EncoderWithLightSVTR, 48 languages, 18,710-char vocab)."
        },
        "servers": [{ "url": format!("http://{host}") }],
        "components": {
            "securitySchemes": {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "API key stored on ms001 at ~/.omlx/api-key."
                }
            },
            "schemas": {
                "OcrRequest": {
                    "type": "object",
                    "required": ["image_base64"],
                    "properties": {
                        "image_base64": {
                            "type": "string",
                            "description": "PNG/JPEG/WebP image as raw base64 or data URI (`data:image/png;base64,...`). Aliases accepted: `image`, `image_url`."
                        },
                        "image": { "type": "string", "description": "Alias for `image_base64`." },
                        "batch_size": { "type": "integer", "default": 16, "minimum": 1, "maximum": 64 },
                        "thresh": { "type": "number", "default": 0.2, "description": "DBNet binarization threshold." },
                        "box_thresh": { "type": "number", "default": 0.45, "description": "Minimum mean polygon probability." },
                        "unclip_ratio": { "type": "number", "default": 1.4, "description": "Polygon outward expansion ratio." },
                        "limit_side_len": { "type": "integer", "default": 736 },
                        "limit_type": { "type": "string", "enum": ["min", "max", "resize_long"], "default": "min" }
                    }
                },
                "OcrLine": {
                    "type": "object",
                    "properties": {
                        "quad": {
                            "type": "array",
                            "description": "4 clockwise corner points [TL, TR, BR, BL] in original image pixels.",
                            "items": { "type": "array", "items": { "type": "number" } }
                        },
                        "text": { "type": "string" },
                        "det_score": { "type": "number" },
                        "rec_score": { "type": "number" }
                    }
                },
                "OcrResponse": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "model": { "type": "string", "example": "PP-OCRv6-medium" },
                        "width": { "type": "integer" },
                        "height": { "type": "integer" },
                        "det_ms": { "type": "number" },
                        "rec_ms": { "type": "number" },
                        "total_ms": { "type": "number" },
                        "full_text": { "type": "string" },
                        "lines": { "type": "array", "items": { "$ref": "#/components/schemas/OcrLine" } }
                    }
                }
            }
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Service health check (no auth required)",
                    "responses": { "200": { "description": "Healthy status JSON" } }
                }
            },
            "/openapi.json": {
                "get": {
                    "summary": "OpenAPI 3.1 specification (no auth required)",
                    "responses": { "200": { "description": "OpenAPI JSON schema" } }
                }
            },
            "/v1/ocr": {
                "post": {
                    "summary": "Detect text quads and recognize 48-language text lines with PP-OCRv6 Medium",
                    "security": [{ "BearerAuth": [] }],
                    "requestBody": {
                        "required": true,
                        "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OcrRequest" } } }
                    },
                    "responses": {
                        "200": {
                            "description": "OCR lines, bounding quadrilaterals, full_text, and timings",
                            "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OcrResponse" } } }
                        },
                        "400": { "description": "Invalid image or JSON body" },
                        "401": { "description": "Missing or invalid Bearer API key" }
                    }
                }
            }
        }
    })
}

fn handle_client(
    mut stream: TcpStream,
    pipe: &PpOcrV6Pipeline,
    api_key: Option<&str>,
    default_host: &str,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        send_json(&mut stream, "400 Bad Request", "{\"error\":\"bad request\"}\n", "");
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    let mut auth_header = String::new();
    let mut host_header = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_len = val.parse().unwrap_or(0);
            } else if kl == "authorization" {
                auth_header = val.to_string();
            } else if kl == "host" {
                host_header = val.to_string();
            }
        }
    }

    let host_for_spec = if host_header.is_empty() {
        default_host
    } else {
        host_header.as_str()
    };

    if method == "GET" && path == "/health" {
        let body = serde_json::json!({
            "service": "pp-ocrv6-serve",
            "status": "ok",
            "model": "PP-OCRv6-medium",
            "engine": "ominix-mlx-rust",
            "auth_required": api_key.is_some(),
            "openapi_url": "/openapi.json",
            "endpoints": ["/health", "/openapi.json", "/v1/ocr"]
        })
        .to_string()
            + "\n";
        send_json(&mut stream, "200 OK", &body, "");
        return;
    }

    if method == "GET" && (path == "/openapi.json" || path == "/v1/openapi.json") {
        let body = openapi_spec(host_for_spec).to_string() + "\n";
        send_json(&mut stream, "200 OK", &body, "");
        return;
    }

    if method != "POST" || (path != "/v1/ocr" && path != "/ocr") {
        send_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}\n", "");
        return;
    }

    if let Some(expected) = api_key {
        let ok = auth_header
            .strip_prefix("Bearer ")
            .map(|tok| ct_eq(tok.trim().as_bytes(), expected.as_bytes()))
            .unwrap_or(false);
        if !ok {
            send_json(
                &mut stream,
                "401 Unauthorized",
                "{\"error\":{\"message\":\"missing or invalid API key\",\"type\":\"authentication_error\"}}\n",
                "WWW-Authenticate: Bearer\r\n",
            );
            return;
        }
    }

    if content_len == 0 || content_len > MAX_BODY_BYTES {
        send_json(
            &mut stream,
            "400 Bad Request",
            &format!("{{\"ok\":false,\"error\":\"invalid content-length: {content_len}\"}}\n"),
            "",
        );
        return;
    }

    let mut raw_body = vec![0u8; content_len];
    if let Err(e) = reader.read_exact(&mut raw_body) {
        send_json(
            &mut stream,
            "400 Bad Request",
            &format!("{{\"ok\":false,\"error\":\"read body failed: {e}\"}}\n"),
            "",
        );
        return;
    }

    let req: OcrRequest = match serde_json::from_slice(&raw_body) {
        Ok(r) => r,
        Err(e) => {
            send_json(
                &mut stream,
                "400 Bad Request",
                &format!("{{\"ok\":false,\"error\":\"invalid json: {e}\"}}\n"),
                "",
            );
            return;
        }
    };

    let b64 = match req.image_base64.or(req.image).or(req.image_url) {
        Some(s) if !s.trim().is_empty() => s,
        _ => {
            send_json(
                &mut stream,
                "400 Bad Request",
                "{\"ok\":false,\"error\":\"missing image_base64 (or alias image / image_url)\"}\n",
                "",
            );
            return;
        }
    };

    let img_bytes = match decode_base64(&b64) {
        Ok(b) => b,
        Err(e) => {
            send_json(
                &mut stream,
                "400 Bad Request",
                &format!("{{\"ok\":false,\"error\":\"base64 decode failed: {e}\"}}\n"),
                "",
            );
            return;
        }
    };

    let img = match image::load_from_memory(&img_bytes) {
        Ok(i) => i,
        Err(e) => {
            send_json(
                &mut stream,
                "400 Bad Request",
                &format!("{{\"ok\":false,\"error\":\"image decode failed: {e}\"}}\n"),
                "",
            );
            return;
        }
    };

    let mut det_opts: DetOptions = pipe.detector.default_options();
    if let Some(v) = req.thresh {
        det_opts.thresh = v;
    }
    if let Some(v) = req.box_thresh {
        det_opts.box_thresh = v;
    }
    if let Some(v) = req.unclip_ratio {
        det_opts.unclip_ratio = v;
    }
    if let Some(v) = req.limit_side_len {
        det_opts.limit_side_len = v;
    }
    if let Some(v) = req.limit_type {
        det_opts.limit_type = v;
    }

    match pipe.ocr(&img, Some(&det_opts), req.batch_size.clamp(1, 64)) {
        Ok(res) => {
            let full_text = res.full_text();
            let resp = serde_json::json!({
                "ok": true,
                "model": "PP-OCRv6-medium",
                "width": res.width,
                "height": res.height,
                "det_ms": (res.det_ms * 10.0).round() / 10.0,
                "rec_ms": (res.rec_ms * 10.0).round() / 10.0,
                "total_ms": (res.total_ms * 10.0).round() / 10.0,
                "full_text": full_text,
                "lines": res.lines,
            });
            eprintln!(
                "[pp-ocrv6-serve] POST {} {}x{} -> {} lines ({:.1}ms det + {:.1}ms rec = {:.1}ms)",
                path, res.width, res.height, res.lines.len(), res.det_ms, res.rec_ms, res.total_ms
            );
            send_json(&mut stream, "200 OK", &(resp.to_string() + "\n"), "");
            unsafe {
                mlx_clear_cache();
            }
        }
        Err(e) => {
            eprintln!("[pp-ocrv6-serve] OCR error: {e:#}");
            let body = serde_json::json!({ "ok": false, "error": e.to_string() }).to_string() + "\n";
            send_json(&mut stream, "500 Internal Server Error", &body, "");
            unsafe {
                mlx_clear_cache();
            }
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    Device::set_default(&Device::gpu());
    let cache_limit_mb: usize = std::env::var("PPOCRV6_MLX_CACHE_LIMIT_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    unsafe {
        let mut prev: usize = 0;
        let _ = mlx_set_cache_limit(&mut prev, cache_limit_mb * 1024 * 1024);
    }

    let api_key = match &args.key_file {
        Some(p) => {
            let s = fs::read_to_string(p)
                .with_context(|| format!("reading key file {}", p.display()))?
                .trim()
                .to_string();
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
        None => None,
    };

    let t0 = Instant::now();
    let pipe = PpOcrV6Pipeline::load_from_root(&args.model_dir)?;
    let bind_addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("binding {bind_addr}"))?;
    let default_host = format!("100.103.17.117:{}", args.port);
    eprintln!(
        "[pp-ocrv6-serve] READY in {:.3}s on http://{bind_addr} (model=PP-OCRv6-medium, auth={})",
        t0.elapsed().as_secs_f64(),
        if api_key.is_some() { "on" } else { "off" }
    );

    // Strictly single-threaded Metal GPU dispatch loop (zero MLX stream contention)
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => handle_client(stream, &pipe, api_key.as_deref(), &default_host),
            Err(e) => eprintln!("[pp-ocrv6-serve] accept error: {e}"),
        }
    }
    Ok(())
}
