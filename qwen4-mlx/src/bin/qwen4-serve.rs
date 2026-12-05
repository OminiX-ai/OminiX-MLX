//! Standalone OpenAI-compatible HTTP worker for Qwen4-35B-A3B (`qwen4-serve`).
//! Designed for ADR 0005 elastic placement via `ominix-node`:
//! - Strictly single-threaded MLX Metal GPU execution on a dedicated worker thread.
//! - SSD PLE offload (`PleMode::Ssd`) + 1-layer MTP speculative decoding by default (~21 GiB RSS).
//! - Dynamic context_window read from `<model_dir>/config.json` (never hardcoded).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use mlx_rs::{ops::indexing::IndexOp, transforms::eval, Array};
use mlx_rs_core::memory::clear_cache;
use qwen4_mlx::{
    load_model_with_options, load_qwen4_tokenizer, parse_assistant_response_ids, sample,
    stop_token_ids, ChatMessage, ChatOptions, ContentPart, MessageContent, MtpSpeculativeDecoder,
    PleMode, Qwen4ChatEncoder, Qwen4LoadOptions, Qwen4TokenizerProtocol, ReasoningEffort,
    SpeculativeConfig, IMAGE_PAD_ID,
};
use serde_json::{json, Value};

struct Config {
    model_dir: PathBuf,
    host: String,
    port: u16,
    name: String,
    ple_mode: PleMode,
    use_mtp: bool,
    mtp_drafts: usize,
    load_vision: bool,
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        model_dir: PathBuf::from("/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp"),
        host: "0.0.0.0".to_string(),
        port: 8031,
        name: "Qwen4-35B-A3B-oQ4e-mtp".to_string(),
        ple_mode: PleMode::Ssd,
        use_mtp: true,
        mtp_drafts: 2,
        load_vision: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model-dir" => cfg.model_dir = PathBuf::from(it.next().ok_or("--model-dir requires path")?),
            "--host" => cfg.host = it.next().ok_or("--host requires value")?,
            "--port" => {
                let v = it.next().ok_or("--port requires value")?;
                cfg.port = v.parse().map_err(|_| format!("invalid --port {v}"))?;
            }
            "--name" => cfg.name = it.next().ok_or("--name requires value")?,
            "--ple-mode" => {
                let v = it.next().ok_or("--ple-mode requires value")?;
                cfg.ple_mode = match v.as_str() {
                    "ssd" => PleMode::Ssd,
                    "ram" => PleMode::InRam,
                    "off" => PleMode::Off,
                    _ => return Err(format!("invalid --ple-mode {v}")),
                };
            }
            "--no-mtp" => cfg.use_mtp = false,
            "--mtp" => cfg.use_mtp = true,
            "--mtp-drafts" => {
                let v = it.next().ok_or("--mtp-drafts requires value")?;
                cfg.mtp_drafts = v.parse().map_err(|_| format!("invalid --mtp-drafts {v}"))?;
            }
            "--no-vision" => cfg.load_vision = false,
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(cfg)
}

fn read_context_window(model_dir: &Path) -> Option<u64> {
    let raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    for key in ["text_config", "llm_config", "language_config"] {
        if let Some(n) = v
            .get(key)
            .and_then(|c| c.get("max_position_embeddings"))
            .and_then(|x| x.as_u64())
        {
            return Some(n);
        }
    }
    v.get("max_position_embeddings").and_then(|x| x.as_u64())
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn decode_b64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err("invalid base64 byte".into()),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn decode_data_url_image(url: &str) -> Result<Vec<u8>, String> {
    if let Some(idx) = url.find("base64,") {
        decode_b64(&url[idx + 7..])
    } else {
        Err("only data:...;base64,... images are supported directly by qwen4-serve".into())
    }
}

fn expand_image_pad_tokens(tokens: &[u32], counts: &[usize]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len() + counts.iter().sum::<usize>());
    let mut img_idx = 0usize;
    for &t in tokens {
        if t == IMAGE_PAD_ID && img_idx < counts.len() {
            out.extend(std::iter::repeat_n(IMAGE_PAD_ID, counts[img_idx]));
            img_idx += 1;
        } else {
            out.push(t);
        }
    }
    out
}

struct InferJob {
    messages: Vec<ChatMessage>,
    images: Vec<Vec<u8>>,
    max_tokens: usize,
    temperature: f32,
    reasoning_effort: ReasoningEffort,
    reply: mpsc::Sender<Result<InferOutput, String>>,
}

struct InferOutput {
    content: String,
    reasoning_content: Option<String>,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: &'static str,
}

fn parse_chat_messages(raw_msgs: &[Value]) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let mut out = Vec::with_capacity(raw_msgs.len());
    let mut images = Vec::new();
    for m in raw_msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content_val = m.get("content").unwrap_or(&Value::Null);
        let msg_content = match content_val {
            Value::String(s) => MessageContent::Text(s.clone()),
            Value::Array(parts) => {
                let mut cp = Vec::new();
                for p in parts {
                    let ptype = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ptype {
                        "text" | "input_text" => {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                cp.push(ContentPart::Text { text: t.to_string() });
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = p
                                .get("image_url")
                                .and_then(|u| {
                                    u.as_str()
                                        .or_else(|| u.get("url").and_then(|x| x.as_str()))
                                })
                                .unwrap_or("");
                            if !url.is_empty() {
                                images.push(decode_data_url_image(url)?);
                                cp.push(ContentPart::Image);
                            }
                        }
                        _ => {}
                    }
                }
                MessageContent::Parts(cp)
            }
            _ => MessageContent::Text(String::new()),
        };
        let cm = match role {
            "system" => ChatMessage::system(msg_content),
            "developer" => ChatMessage::developer(msg_content),
            "assistant" => {
                if let Some(r) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    ChatMessage::assistant_with_thinking(r.to_string(), msg_content)
                } else {
                    ChatMessage::assistant(msg_content)
                }
            }
            "tool" => ChatMessage::tool(
                m.get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                msg_content,
            ),
            _ => ChatMessage::user(msg_content),
        };
        out.push(cm);
    }
    Ok((out, images))
}

fn parse_reasoning_effort(body: &Value) -> ReasoningEffort {
    if let Some(t) = body
        .get("thinking")
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
    {
        if t.eq_ignore_ascii_case("disabled") {
            return ReasoningEffort::Off;
        }
    }
    if let Some(false) = body.get("enable_thinking").and_then(|v| v.as_bool()) {
        return ReasoningEffort::Off;
    }
    if let Some(eff) = body.get("reasoning_effort").and_then(|v| v.as_str()) {
        if let Ok(r) = ReasoningEffort::from_str(eff) {
            return r;
        }
    }
    ReasoningEffort::Low
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Err("eof".into());
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or("/").to_string();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, body))
}

fn write_json(stream: &mut TcpStream, status: u16, reason: &str, body: &Value) {
    let data = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        data.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(&data);
}

fn write_sse_chat(stream: &mut TcpStream, id: &str, created: u64, model: &str, out: &InferOutput) {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let _ = stream.write_all(hdr.as_bytes());
    if let Some(ref r) = out.reasoning_content {
        if !r.is_empty() {
            let chunk = json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": r}, "finish_reason": null}]
            });
            let _ = write!(stream, "data: {}\n\n", chunk);
        }
    }
    let chunk = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": out.content}, "finish_reason": null}]
    });
    let _ = write!(stream, "data: {}\n\n", chunk);
    let fin = json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": out.finish_reason}],
        "usage": {
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": out.prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": 0}
        }
    });
    let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", fin);
}

struct SharedMeta {
    name: String,
    context_window: Option<u64>,
    has_mtp: bool,
    has_vision: bool,
    tx: mpsc::Sender<InferJob>,
}

fn handle_client(mut stream: TcpStream, meta: Arc<SharedMeta>) {
    let Ok((method, path, body_bytes)) = read_http_request(&mut stream) else {
        return;
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            write_json(
                &mut stream,
                200,
                "OK",
                &json!({
                    "status": "healthy",
                    "model": meta.name,
                    "mtp": meta.has_mtp,
                    "vision": meta.has_vision
                }),
            );
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let mut m = json!({
                "id": meta.name,
                "name": meta.name,
                "object": "model",
                "created": now_s(),
                "owned_by": "ominix",
                "input_modalities": if meta.has_vision { json!(["text", "image"]) } else { json!(["text"]) },
                "output_modalities": ["text"]
            });
            if let Some(cw) = meta.context_window {
                m["context_window"] = json!(cw);
                m["max_model_len"] = json!(cw);
            }
            write_json(&mut stream, 200, "OK", &json!({"object": "list", "data": [m]}));
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": e.to_string()}}));
                    return;
                }
            };
            let raw_msgs = match body.get("messages").and_then(|v| v.as_array()) {
                Some(a) if !a.is_empty() => a,
                _ => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": "messages array required"}}));
                    return;
                }
            };
            let (messages, images) = match parse_chat_messages(raw_msgs) {
                Ok(x) => x,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": e}}));
                    return;
                }
            };
            let max_tokens = body
                .get("max_completion_tokens")
                .or_else(|| body.get("max_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(512) as usize;
            let temperature = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let reasoning_effort = parse_reasoning_effort(&body);

            let (rtx, rrx) = mpsc::channel();
            if meta
                .tx
                .send(InferJob {
                    messages,
                    images,
                    max_tokens: max_tokens.max(1),
                    temperature,
                    reasoning_effort,
                    reply: rtx,
                })
                .is_err()
            {
                write_json(&mut stream, 503, "Service Unavailable", &json!({"error": {"message": "worker stopped"}}));
                return;
            }
            match rrx.recv() {
                Ok(Ok(out)) => {
                    let created = now_s();
                    let id = format!("chatcmpl-qwen4-{created}");
                    if stream_mode {
                        write_sse_chat(&mut stream, &id, created, &meta.name, &out);
                    } else {
                        let mut msg = json!({"role": "assistant", "content": out.content});
                        if let Some(ref r) = out.reasoning_content {
                            if !r.is_empty() {
                                msg["reasoning_content"] = json!(r);
                            }
                        }
                        write_json(
                            &mut stream,
                            200,
                            "OK",
                            &json!({
                                "id": id,
                                "object": "chat.completion",
                                "created": created,
                                "model": meta.name,
                                "choices": [{"index": 0, "message": msg, "finish_reason": out.finish_reason}],
                                "usage": {
                                    "prompt_tokens": out.prompt_tokens,
                                    "completion_tokens": out.completion_tokens,
                                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                                    "prompt_cache_hit_tokens": 0,
                                    "prompt_cache_miss_tokens": out.prompt_tokens,
                                    "prompt_tokens_details": {"cached_tokens": 0}
                                }
                            }),
                        );
                    }
                }
                Ok(Err(e)) => {
                    write_json(&mut stream, 500, "Internal Server Error", &json!({"error": {"message": e}}));
                }
                Err(_) => {
                    write_json(&mut stream, 500, "Internal Server Error", &json!({"error": {"message": "inference channel dropped"}}));
                }
            }
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": e.to_string()}}));
                    return;
                }
            };
            let mut raw_msgs = Vec::new();
            if let Some(instr) = body.get("instructions").and_then(|v| v.as_str()) {
                raw_msgs.push(json!({"role": "system", "content": instr}));
            }
            match body.get("input") {
                Some(Value::String(s)) => raw_msgs.push(json!({"role": "user", "content": s})),
                Some(Value::Array(arr)) => raw_msgs.extend(arr.iter().cloned()),
                _ => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": "input required"}}));
                    return;
                }
            }
            let (messages, images) = match parse_chat_messages(&raw_msgs) {
                Ok(x) => x,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": e}}));
                    return;
                }
            };
            let max_tokens = body.get("max_output_tokens").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
            let temperature = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let reasoning_effort = parse_reasoning_effort(&body);
            let (rtx, rrx) = mpsc::channel();
            if meta
                .tx
                .send(InferJob {
                    messages,
                    images,
                    max_tokens: max_tokens.max(1),
                    temperature,
                    reasoning_effort,
                    reply: rtx,
                })
                .is_err()
            {
                write_json(&mut stream, 503, "Service Unavailable", &json!({"error": {"message": "worker stopped"}}));
                return;
            }
            match rrx.recv() {
                Ok(Ok(out)) => {
                    let created = now_s();
                    let rid = format!("resp_qwen4_{created}");
                    write_json(
                        &mut stream,
                        200,
                        "OK",
                        &json!({
                            "id": rid,
                            "object": "response",
                            "created_at": created,
                            "status": "completed",
                            "model": meta.name,
                            "output": [{
                                "type": "message",
                                "id": format!("msg_{created}"),
                                "status": "completed",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": out.content}]
                            }],
                            "usage": {
                                "input_tokens": out.prompt_tokens,
                                "output_tokens": out.completion_tokens,
                                "total_tokens": out.prompt_tokens + out.completion_tokens,
                                "input_tokens_details": {"cached_tokens": 0}
                            }
                        }),
                    );
                }
                Ok(Err(e)) => write_json(&mut stream, 500, "Internal Server Error", &json!({"error": {"message": e}})),
                Err(_) => write_json(&mut stream, 500, "Internal Server Error", &json!({"error": {"message": "inference dropped"}})),
            }
        }
        _ => write_json(&mut stream, 404, "Not Found", &json!({"error": {"message": "not found"}})),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_args()?;
    let context_window = read_context_window(&cfg.model_dir);
    let t0 = Instant::now();
    eprintln!(
        "[qwen4-serve] loading {} (ple={}, mtp={}, vision={}, ctx={:?})...",
        cfg.model_dir.display(),
        cfg.ple_mode.as_str(),
        cfg.use_mtp,
        cfg.load_vision,
        context_window
    );
    let tokenizer = load_qwen4_tokenizer(&cfg.model_dir)?;
    let mut model = load_model_with_options(
        &cfg.model_dir,
        Qwen4LoadOptions {
            ple_mode: cfg.ple_mode,
            load_mtp: cfg.use_mtp,
            load_vision: cfg.load_vision,
        },
    )?;
    let has_mtp = model.has_mtp();
    let has_vision = model.has_vision();
    let stop_ids = stop_token_ids();
    let mut mtp_decoder = if cfg.use_mtp {
        model.take_mtp_module().map(|mtp| {
            MtpSpeculativeDecoder::new(
                mtp,
                SpeculativeConfig {
                    num_draft_tokens: cfg.mtp_drafts.max(1),
                    temperature: 0.0,
                    stop_token_ids: stop_ids.clone(),
                    ..SpeculativeConfig::default()
                },
            )
        })
    } else {
        None
    };
    eprintln!(
        "[qwen4-serve] loaded in {:.2}s (ple={}, mtp={}, vision={})",
        t0.elapsed().as_secs_f64(),
        model.has_ple(),
        mtp_decoder.is_some(),
        has_vision
    );

    let (tx, rx) = mpsc::channel::<InferJob>();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!("[qwen4-serve] listening on {bind_addr} as {}", cfg.name);

    let meta = Arc::new(SharedMeta {
        name: cfg.name,
        context_window,
        has_mtp,
        has_vision,
        tx,
    });
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let m = meta.clone();
            std::thread::spawn(move || handle_client(conn, m));
        }
    });

    // Dedicated single-threaded MLX Metal GPU inference loop.
    let encoder = Qwen4ChatEncoder::new();
    for job in rx {
        let res = (|| -> Result<InferOutput, String> {
            let mut image_embeds_parts: Vec<Array> = Vec::new();
            let mut image_grids: Vec<[i32; 3]> = Vec::new();
            let mut vis_counts: Vec<usize> = Vec::new();
            for img_bytes in &job.images {
                let (emb, grid) = model.encode_image_bytes(img_bytes).map_err(|e| e.to_string())?;
                eval([&emb]).map_err(|e| e.to_string())?;
                vis_counts.push(emb.shape()[0] as usize);
                image_embeds_parts.push(emb);
                image_grids.push(grid);
            }
            let thinking_enabled = job.reasoning_effort != ReasoningEffort::Off;
            let chat_opts = ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(thinking_enabled),
                reasoning_effort: Some(job.reasoning_effort),
                ..ChatOptions::default()
            };
            let base_ids = encoder
                .render_tokens(&job.messages, &[], &chat_opts, &tokenizer)
                .map_err(|e| e.to_string())?;
            let prompt_ids = if vis_counts.is_empty() {
                base_ids
            } else {
                expand_image_pad_tokens(&base_ids, &vis_counts)
            };
            let prompt_tokens = prompt_ids.len();
            let mut cache = model.make_cache();
            let mut generated: Vec<u32> = Vec::with_capacity(job.max_tokens);
            let mut finish_reason: &'static str = "length";

            if image_embeds_parts.is_empty() {
                if let Some(ref mut dec) = mtp_decoder {
                    dec.config.temperature = job.temperature;
                    let first = dec
                        .prefill(&mut model, &mut cache, &prompt_ids)
                        .map_err(|e| e.to_string())?;
                    if stop_ids.contains(&first) {
                        finish_reason = "stop";
                    } else {
                        generated.push(first);
                        while generated.len() < job.max_tokens {
                            let round = dec
                                .step_round(&mut model, &mut cache)
                                .map_err(|e| e.to_string())?;
                            let mut hit_stop = false;
                            for tok in round.tokens {
                                if stop_ids.contains(&tok) {
                                    finish_reason = "stop";
                                    hit_stop = true;
                                    break;
                                }
                                generated.push(tok);
                                if generated.len() >= job.max_tokens {
                                    break;
                                }
                            }
                            if hit_stop {
                                break;
                            }
                        }
                    }
                } else {
                    let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&x| x as i32).collect();
                    let prompt_arr = Array::from_slice(&prompt_i32, &[1, prompt_i32.len() as i32]);
                    let logits = model.forward(&prompt_arr, &mut cache).map_err(|e| e.to_string())?;
                    let first_arr =
                        sample(&logits.index((.., -1, ..)), job.temperature).map_err(|e| e.to_string())?;
                    eval([&first_arr]).map_err(|e| e.to_string())?;
                    let mut cur = first_arr.item::<i32>() as u32;
                    if stop_ids.contains(&cur) {
                        finish_reason = "stop";
                    } else {
                        generated.push(cur);
                        while generated.len() < job.max_tokens {
                            let step = Array::from_slice(&[cur as i32], &[1, 1]);
                            let lg = model.forward(&step, &mut cache).map_err(|e| e.to_string())?;
                            let na = sample(&lg.index((.., -1, ..)), job.temperature)
                                .map_err(|e| e.to_string())?;
                            eval([&na]).map_err(|e| e.to_string())?;
                            cur = na.item::<i32>() as u32;
                            if stop_ids.contains(&cur) {
                                finish_reason = "stop";
                                break;
                            }
                            generated.push(cur);
                        }
                    }
                }
            } else {
                let img_emb = if image_embeds_parts.len() == 1 {
                    image_embeds_parts.remove(0)
                } else {
                    let refs: Vec<&Array> = image_embeds_parts.iter().collect();
                    mlx_rs::ops::concatenate_axis(&refs, 0).map_err(|e| e.to_string())?
                };
                let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&x| x as i32).collect();
                let prompt_arr = Array::from_slice(&prompt_i32, &[1, prompt_i32.len() as i32]);
                let logits = model
                    .forward_multimodal(
                        &prompt_arr,
                        Some(&img_emb),
                        &image_grids,
                        None,
                        &[],
                        &mut cache,
                    )
                    .map_err(|e| e.to_string())?
                    .logits;
                let first_arr =
                    sample(&logits.index((.., -1, ..)), job.temperature).map_err(|e| e.to_string())?;
                eval([&first_arr]).map_err(|e| e.to_string())?;
                let mut cur = first_arr.item::<i32>() as u32;
                if stop_ids.contains(&cur) {
                    finish_reason = "stop";
                } else {
                    generated.push(cur);
                    while generated.len() < job.max_tokens {
                        let step = Array::from_slice(&[cur as i32], &[1, 1]);
                        let lg = model.forward(&step, &mut cache).map_err(|e| e.to_string())?;
                        let na =
                            sample(&lg.index((.., -1, ..)), job.temperature).map_err(|e| e.to_string())?;
                        eval([&na]).map_err(|e| e.to_string())?;
                        cur = na.item::<i32>() as u32;
                        if stop_ids.contains(&cur) {
                            finish_reason = "stop";
                            break;
                        }
                        generated.push(cur);
                    }
                }
            }

            let completion_tokens = generated.len();
            clear_cache();
            let (content, reasoning_content) = if thinking_enabled {
                match parse_assistant_response_ids(&generated, &tokenizer, None, true) {
                    Ok(p) => (
                        p.content.unwrap_or_default().trim().to_string(),
                        p.reasoning_content.map(|s| s.trim().to_string()),
                    ),
                    Err(_) => (tokenizer.decode(&generated).unwrap_or_default(), None),
                }
            } else {
                (tokenizer.decode(&generated).unwrap_or_default(), None)
            };
            Ok(InferOutput {
                content,
                reasoning_content,
                prompt_tokens,
                completion_tokens,
                finish_reason,
            })
        })();
        let _ = job.reply.send(res);
    }
    Ok(())
}
