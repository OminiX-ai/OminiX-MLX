//! OpenAI & official DeepSeek/GLM-compatible HTTP server (`glm53-serve`) for 4-Mac TP=4 GLM-5.3.
//!
//! Architecture:
//! - Rank 0 runs an HTTP listener (`GET /models`, `GET /v1/models`, `POST /chat/completions`,
//!   `POST /v1/chat/completions`, `GET /health`) on a background thread and dispatches inference
//!   jobs strictly single-threaded to the MLX Metal GPU scheduler thread (User Rule 3!).
//! - Ranks 1..3 connect over TCP control channel (`GLM53_CTL`) and stay in lockstep with rank 0's
//!   `JACCL` TB5 RDMA forward/MTP collectives.
//! - All limits (`context_window`, `max_model_len`, `max_output_tokens`) are derived strictly
//!   from `<model_dir>/config.json` & `generation_config.json` (User Rule 1!).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use mlx_rs::error::Exception;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use glm53_mlx::chat::{ChatMessage, Glm53Chat};
use glm53_mlx::dist::Group;
use glm53_mlx::weights::load_model;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkCmd {
    prompt_ids: Vec<i32>,
    max_tokens: usize,
    spec_k: usize,
}

struct PendingReq {
    cmd: WorkCmd,
    reply: mpsc::Sender<Result<(Vec<i32>, f64, f64, f64), String>>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn send_cmd_to_workers(streams: &mut [TcpStream], cmd: &WorkCmd) -> Result<(), String> {
    let payload = serde_json::to_vec(cmd).map_err(|e| e.to_string())?;
    let len_bytes = (payload.len() as u32).to_le_bytes();
    for s in streams.iter_mut() {
        s.write_all(&len_bytes).map_err(|e| e.to_string())?;
        s.write_all(&payload).map_err(|e| e.to_string())?;
        s.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn recv_cmd_from_rank0(stream: &mut TcpStream) -> Result<Option<WorkCmd>, String> {
    let mut len_buf = [0u8; 4];
    match stream.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let n = u32::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; n];
    stream.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let cmd: WorkCmd = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    Ok(Some(cmd))
}

fn write_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_http_client(
    mut stream: TcpStream,
    model_id: &str,
    context_window: usize,
    max_output_tokens: Option<usize>,
    default_spec_k: usize,
    chat: &Glm53Chat,
    tx: &mpsc::Sender<PendingReq>,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_http(&mut stream, "400 Bad Request", "application/json", r#"{"error":"incomplete body"}"#);
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            write_http(&mut stream, "200 OK", "application/json", r#"{"status":"ok"}"#);
        }
        ("GET", "/models") | ("GET", "/v1/models") => {
            let mut item = json!({
                "id": model_id,
                "object": "model",
                "created": unix_secs(),
                "owned_by": "zai-org",
                "name": model_id,
                "context_window": context_window,
                "max_model_len": context_window,
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            });
            if let Some(mot) = max_output_tokens {
                item["max_output_tokens"] = json!(mot);
            }
            let payload = json!({ "object": "list", "data": [item] }).to_string();
            write_http(&mut stream, "200 OK", "application/json", &payload);
        }
        ("POST", "/chat/completions") | ("POST", "/v1/chat/completions") => {
            let v: Value = match serde_json::from_slice(&body_bytes) {
                Ok(val) => val,
                Err(e) => {
                    write_http(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &json!({"error": format!("invalid json: {e}")}).to_string(),
                    );
                    return;
                }
            };
            let messages: Vec<ChatMessage> = match v.get("messages") {
                Some(m) => serde_json::from_value(m.clone()).unwrap_or_default(),
                None => {
                    write_http(&mut stream, "400 Bad Request", "application/json", r#"{"error":"missing messages"}"#);
                    return;
                }
            };
            let max_tokens = v
                .get("max_tokens")
                .or_else(|| v.get("max_completion_tokens"))
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or_else(|| max_output_tokens.unwrap_or(1024));
            let enable_thinking = v
                .get("enable_thinking")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let spec_k = v
                .get("spec_k")
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(default_spec_k);

            let rendered = match chat.render_prompt(&messages, enable_thinking) {
                Ok(s) => s,
                Err(e) => {
                    write_http(&mut stream, "500 Internal Server Error", "application/json", &json!({"error": e}).to_string());
                    return;
                }
            };
            let prompt_ids = match chat.encode(&rendered, false) {
                Ok(ids) => ids,
                Err(e) => {
                    write_http(&mut stream, "500 Internal Server Error", "application/json", &json!({"error": e}).to_string());
                    return;
                }
            };
            let prompt_len = prompt_ids.len();
            let (rtx, rrx) = mpsc::channel();
            if tx
                .send(PendingReq {
                    cmd: WorkCmd {
                        prompt_ids,
                        max_tokens,
                        spec_k,
                    },
                    reply: rtx,
                })
                .is_err()
            {
                write_http(&mut stream, "503 Service Unavailable", "application/json", r#"{"error":"scheduler closed"}"#);
                return;
            }
            match rrx.recv() {
                Ok(Ok((toks, pp_tps, tg_tps, accept_len))) => {
                    let content = chat.decode(&toks, true).unwrap_or_default();
                    let resp = json!({
                        "id": format!("chatcmpl-glm53-{}", unix_secs()),
                        "object": "chat.completion",
                        "created": unix_secs(),
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": content },
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": prompt_len,
                            "completion_tokens": toks.len(),
                            "total_tokens": prompt_len + toks.len()
                        },
                        "timings": {
                            "prefill_tok_per_sec": pp_tps,
                            "decode_tok_per_sec": tg_tps,
                            "mtp_mean_accept_len": accept_len
                        }
                    })
                    .to_string();
                    write_http(&mut stream, "200 OK", "application/json", &resp);
                }
                Ok(Err(e)) => {
                    write_http(&mut stream, "500 Internal Server Error", "application/json", &json!({"error": e}).to_string());
                }
                Err(_) => {
                    write_http(&mut stream, "500 Internal Server Error", "application/json", r#"{"error":"worker dropped"}"#);
                }
            }
        }
        _ => {
            write_http(&mut stream, "404 Not Found", "application/json", r#"{"error":"not found"}"#);
        }
    }
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/GLM-5.3-FP8-TP4");
    let mut port: u16 = 8053;
    let mut bind_host = String::from("127.0.0.1");
    let mut model_id = String::from("GLM-5.3-FP8");
    let mut default_spec_k: usize = 2;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--port" => { i += 1; port = args[i].parse().expect("valid port"); }
            "--bind" => { i += 1; bind_host = args[i].clone(); }
            "--name" => { i += 1; model_id = args[i].clone(); }
            "--spec-k" => { i += 1; default_spec_k = args[i].parse().expect("valid spec_k"); }
            _ => {}
        }
        i += 1;
    }

    let group = Group::init_if_distributed()?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => (0, 1),
    };
    let ctl_addr = std::env::var("GLM53_CTL").unwrap_or_else(|_| "10.145.201.210:59553".to_string());

    let model = load_model(&model_dir, rank, world_size, true)?;

    if rank > 0 {
        // Worker rank connects to rank 0 control channel and runs GPU forward in lockstep
        let mut stream = loop {
            match TcpStream::connect(&ctl_addr) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    break s;
                }
                Err(_) => thread::sleep(std::time::Duration::from_millis(100)),
            }
        };
        while let Ok(Some(cmd)) = recv_cmd_from_rank0(&mut stream) {
            let _ = model.generate_greedy(&cmd.prompt_ids, cmd.max_tokens, cmd.spec_k, 1024, false, group.as_ref());
        }
        return Ok(());
    }

    // Rank 0: accept worker control sockets first
    let mut workers: Vec<TcpStream> = Vec::new();
    if world_size > 1 {
        let ctl_listener = TcpListener::bind(&ctl_addr)
            .map_err(|e| Exception::custom(format!("bind ctl {ctl_addr}: {e}")))?;
        for _ in 1..world_size {
            let (s, _) = ctl_listener.accept().map_err(|e| Exception::custom(e.to_string()))?;
            let _ = s.set_nodelay(true);
            workers.push(s);
        }
    }

    let chat = Arc::new(Glm53Chat::load_from_dir(&model_dir).map_err(Exception::custom)?);
    let context_window = model.config.context_window();
    let max_output_tokens = model.config.max_output_tokens;
    let (tx, rx) = mpsc::channel::<PendingReq>();

    let listen_addr = format!("{bind_host}:{port}");
    let http_listener = TcpListener::bind(&listen_addr)
        .map_err(|e| Exception::custom(format!("bind http {listen_addr}: {e}")))?;
    eprintln!("glm53-serve listening on http://{listen_addr} (model={model_id}, ctx={context_window}, TP={world_size}, spec_k={default_spec_k})");

    let chat_http = Arc::clone(&chat);
    let model_id_http = model_id.clone();
    thread::spawn(move || {
        for incoming in http_listener.incoming().flatten() {
            let tx_c = tx.clone();
            let chat_c = Arc::clone(&chat_http);
            let mid = model_id_http.clone();
            thread::spawn(move || {
                handle_http_client(
                    incoming,
                    &mid,
                    context_window,
                    max_output_tokens,
                    default_spec_k,
                    &chat_c,
                    &tx_c,
                );
            });
        }
    });

    // Main thread = single-threaded Metal GPU scheduler loop!
    while let Ok(req) = rx.recv() {
        if !workers.is_empty() {
            if let Err(e) = send_cmd_to_workers(&mut workers, &req.cmd) {
                let _ = req.reply.send(Err(e));
                continue;
            }
        }
        let res = model
            .generate_greedy(
                &req.cmd.prompt_ids,
                req.cmd.max_tokens,
                req.cmd.spec_k,
                1024,
                false,
                group.as_ref(),
            )
            .map(|st| (st.tokens.clone(), st.prefill_tps(), st.decode_tps(), st.mean_accept_len()))
            .map_err(|e| e.to_string());
        let _ = req.reply.send(res);
    }

    Ok(())
}
