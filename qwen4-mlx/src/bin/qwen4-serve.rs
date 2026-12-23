//! Standalone OpenAI-compatible HTTP worker for Qwen4-35B-A3B (`qwen4-serve`).
//! Designed for ADR 0005 elastic placement via `ominix-node`:
//! - Strictly single-threaded MLX Metal GPU execution on a dedicated worker thread.
//! - Metal 4 fused DeltaNet / Chunkwise WY / HC / MoE kernels + bit-exact weight super-fusion.
//! - SSD PLE offload (`PleMode::Ssd`, direct CPU mmap affine dequant) + GPU-resident MTP drafting (~21 GiB RSS).
//! - Real token-by-token SSE streaming via `StreamingResponseParser`.
//! - Multi-turn hybrid prefix cache (DeltaNet + QSA KV + PLE + MTP KV snapshots).
//! - Bounded MLX allocator cache (`QWEN4_MLX_CACHE_LIMIT_GB`, default 2 GiB).
//! - Dynamic context_window read from `<model_dir>/config.json` (never hardcoded).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use mlx_rs::{ops::indexing::IndexOp, transforms::eval, Array};
use mlx_rs_core::memory::{
    clear_cache, memory_snapshot, set_cache_limit, set_memory_limit, set_wired_limit,
};
use qwen4_mlx::{
    load_model_with_options, load_qwen4_tokenizer, parse_assistant_response_ids, sample,
    stop_token_ids, ChatMessage, ChatOptions, ContentPart, MessageContent, MtpDecoderSnapshot,
    MtpSpeculativeDecoder, PleMode, Qwen4Cache, Qwen4ChatEncoder, Qwen4LoadOptions,
    Qwen4TokenizerProtocol, ReasoningEffort, SpeculativeConfig, StreamingResponseParser,
    IMAGE_PAD_ID,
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
    cache_limit_gb: usize,
    memory_limit_gb: usize,
    wired_limit_gb: usize,
    prefix_cache_slots: usize,
    prefix_cache_max_tokens: usize,
}

fn parse_args() -> Result<Config, String> {
    let cache_limit_gb = std::env::var("QWEN4_MLX_CACHE_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let memory_limit_gb = std::env::var("QWEN4_MLX_MEMORY_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(28);
    let wired_limit_gb = std::env::var("QWEN4_MLX_WIRED_LIMIT_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(memory_limit_gb);
    let prefix_cache_slots = std::env::var("QWEN4_PREFIX_CACHE_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3);
    let prefix_cache_max_tokens = std::env::var("QWEN4_PREFIX_CACHE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(12_288);
    let mut cfg = Config {
        model_dir: PathBuf::from("/Users/Shared/models/Qwen4-35B-A3B-oQ4e-mtp"),
        host: "0.0.0.0".to_string(),
        port: 8031,
        name: "Qwen4-35B-A3B-oQ4e-mtp".to_string(),
        ple_mode: PleMode::Ssd,
        use_mtp: true,
        mtp_drafts: 2,
        load_vision: true,
        cache_limit_gb,
        memory_limit_gb,
        wired_limit_gb,
        prefix_cache_slots,
        prefix_cache_max_tokens,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model-dir" => {
                cfg.model_dir = PathBuf::from(it.next().ok_or("--model-dir requires path")?)
            }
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
            "--prefix-cache-slots" => {
                let v = it.next().ok_or("--prefix-cache-slots requires value")?;
                cfg.prefix_cache_slots = v
                    .parse()
                    .map_err(|_| format!("invalid --prefix-cache-slots {v}"))?;
            }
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

fn read_default_max_output_tokens(model_dir: &Path) -> usize {
    if let Ok(env_val) = std::env::var("QWEN4_DEFAULT_MAX_TOKENS") {
        if let Ok(n) = env_val.trim().parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    for fname in ["generation_config.json", "config.json"] {
        if let Ok(raw) = std::fs::read_to_string(model_dir.join(fname)) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                for key in ["max_output_tokens", "max_new_tokens"] {
                    if let Some(n) = v.get(key).and_then(|x| x.as_u64()) {
                        if n > 0 {
                            return n as usize;
                        }
                    }
                }
            }
        }
    }
    8192
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_req_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Bounded in-memory Responses API `previous_response_id` history store so OASP `ctx_id`
/// multi-turn chains preserve full conversation context and hit the hybrid prefix cache.
struct ResponseHistoryStore {
    max_entries: usize,
    order: VecDeque<String>,
    map: HashMap<String, Vec<ChatMessage>>,
}

impl ResponseHistoryStore {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            order: VecDeque::with_capacity(max_entries),
            map: HashMap::with_capacity(max_entries),
        }
    }

    fn get(&self, id: &str) -> Option<Vec<ChatMessage>> {
        self.map.get(id).cloned()
    }

    fn insert(&mut self, id: String, msgs: Vec<ChatMessage>) {
        if self.map.contains_key(&id) {
            self.map.insert(id, msgs);
            return;
        }
        if self.order.len() >= self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(id.clone());
        self.map.insert(id, msgs);
    }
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

// ============================================================================
// Multi-Turn Hybrid Prefix Cache (DeltaNet + QSA KV + PLE + MTP Snapshots)
// ============================================================================

struct PrefixEntry {
    tokens: Vec<u32>,
    cache: Qwen4Cache,
    mtp_snap: Option<MtpDecoderSnapshot>,
    first_token: Option<u32>,
    last_used: u64,
}

struct PrefixCache {
    max_slots: usize,
    max_total_tokens: usize,
    tick: u64,
    entries: Vec<PrefixEntry>,
}

impl PrefixCache {
    fn new(max_slots: usize, max_total_tokens: usize) -> Self {
        Self {
            max_slots,
            max_total_tokens: max_total_tokens.max(1024),
            tick: 0,
            entries: Vec::with_capacity(max_slots),
        }
    }

    /// Find the longest saved snapshot matching a prefix of `prompt_ids`.
    /// When `allow_exact` is true (greedy `temperature <= 0`), also matches an exact
    /// prompt hit (`elen == prompt_ids.len()`) if `first_token` was cached.
    fn find_longest_prefix(
        &mut self,
        prompt_ids: &[u32],
        require_mtp: bool,
        allow_exact: bool,
    ) -> Option<(usize, Qwen4Cache, Option<MtpDecoderSnapshot>, Option<u32>)> {
        if self.max_slots == 0 || prompt_ids.len() <= 1 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;
        let mut best_exact_first: Option<u32> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if require_mtp && e.mtp_snap.is_none() {
                continue;
            }
            let elen = e.tokens.len();
            if elen == prompt_ids.len()
                && allow_exact
                && e.first_token.is_some()
                && prompt_ids == e.tokens.as_slice()
            {
                best_len = elen;
                best_idx = Some(i);
                best_exact_first = e.first_token;
                break;
            }
            if elen > best_len && elen < prompt_ids.len() && prompt_ids[..elen] == e.tokens[..] {
                best_len = elen;
                best_idx = Some(i);
                best_exact_first = None;
            }
        }
        let idx = best_idx?;
        self.tick += 1;
        self.entries[idx].last_used = self.tick;
        let e = &self.entries[idx];
        Some((best_len, e.cache.clone(), e.mtp_snap.clone(), best_exact_first))
    }

    fn insert(
        &mut self,
        tokens: Vec<u32>,
        mut cache: Qwen4Cache,
        mut mtp_snap: Option<MtpDecoderSnapshot>,
        first_token: Option<u32>,
    ) {
        let max_total = self.max_total_tokens;
        if self.max_slots == 0 || tokens.len() < 16 || tokens.len() > max_total {
            return;
        }
        if cache.materialize_for_snapshot().is_err() {
            return;
        }
        if let Some(ref mut snap) = mtp_snap {
            if snap.materialize_for_snapshot().is_err() {
                return;
            }
        }
        self.tick += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.cache = cache;
            existing.mtp_snap = mtp_snap;
            if first_token.is_some() {
                existing.first_token = first_token;
            }
            existing.last_used = self.tick;
            return;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_slots
                || self.entries.iter().map(|e| e.tokens.len()).sum::<usize>() + tokens.len()
                    > max_total)
        {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            } else {
                break;
            }
        }
        self.entries.push(PrefixEntry {
            tokens,
            cache,
            mtp_snap,
            first_token,
            last_used: self.tick,
        });
    }
}

// ============================================================================
// Streaming Job Protocol
// ============================================================================

struct InferJob {
    messages: Vec<ChatMessage>,
    sys_msg_count: usize,
    images: Vec<Vec<u8>>,
    max_tokens: usize,
    temperature: f32,
    reasoning_effort: ReasoningEffort,
    stream: bool,
    events: mpsc::Sender<StreamEvent>,
}

enum StreamEvent {
    Delta {
        reasoning: String,
        content: String,
    },
    Done(InferOutput),
    Err(String),
}

struct InferOutput {
    content: String,
    reasoning_content: Option<String>,
    prompt_tokens: usize,
    prompt_cache_hit_tokens: usize,
    completion_tokens: usize,
    finish_reason: &'static str,
}

/// Safe incremental UTF-8 decoder helper: decodes `generated` and returns only newly
/// completed UTF-8 text (holding back trailing incomplete multi-byte replacement chars).
struct IncrementalTokenDecoder {
    emitted_bytes: usize,
}

impl IncrementalTokenDecoder {
    fn new() -> Self {
        Self { emitted_bytes: 0 }
    }

    fn decode_new<T: Qwen4TokenizerProtocol>(
        &mut self,
        generated: &[u32],
        tokenizer: &T,
        is_final: bool,
    ) -> String {
        let Ok(full) = tokenizer.decode(generated) else {
            return String::new();
        };
        if full.len() <= self.emitted_bytes {
            return String::new();
        }
        if !is_final && full.ends_with('\u{FFFD}') {
            return String::new();
        }
        if !full.is_char_boundary(self.emitted_bytes) {
            return String::new();
        }
        let delta = full[self.emitted_bytes..].to_string();
        self.emitted_bytes = full.len();
        delta
    }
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
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                cp.push(ContentPart::Text {
                                    text: t.to_string(),
                                });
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
    if let Some(eff) = body
        .get("reasoning")
        .and_then(|v| v.get("effort"))
        .and_then(|v| v.as_str())
        .or_else(|| body.get("reasoning_effort").and_then(|v| v.as_str()))
    {
        if eff.eq_ignore_ascii_case("none")
            || eff.eq_ignore_ascii_case("off")
            || eff.eq_ignore_ascii_case("disabled")
        {
            return ReasoningEffort::Off;
        }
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

fn usage_json(out: &InferOutput) -> Value {
    let hit = out.prompt_cache_hit_tokens.min(out.prompt_tokens);
    let miss = out.prompt_tokens.saturating_sub(hit);
    json!({
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "total_tokens": out.prompt_tokens + out.completion_tokens,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": miss,
        "prompt_tokens_details": {"cached_tokens": hit}
    })
}

fn stream_sse_chat(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    rx: mpsc::Receiver<StreamEvent>,
) {
    let mut headers_sent = false;
    let mut role_sent = false;
    let send_headers = |s: &mut TcpStream| -> bool {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
        s.write_all(hdr.as_bytes()).is_ok() && s.flush().is_ok()
    };

    for ev in rx {
        match ev {
            StreamEvent::Delta { reasoning, content } => {
                if reasoning.is_empty() && content.is_empty() {
                    continue;
                }
                if !headers_sent {
                    if !send_headers(stream) {
                        return;
                    }
                    headers_sent = true;
                }
                let mut delta = serde_json::Map::new();
                if !role_sent {
                    delta.insert("role".into(), json!("assistant"));
                    role_sent = true;
                }
                if !reasoning.is_empty() {
                    delta.insert("reasoning_content".into(), json!(reasoning));
                }
                if !content.is_empty() {
                    delta.insert("content".into(), json!(content));
                }
                let chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": null}]
                });
                if write!(stream, "data: {}\n\n", chunk).is_err() || stream.flush().is_err() {
                    return;
                }
            }
            StreamEvent::Done(out) => {
                if !headers_sent && !send_headers(stream) {
                    return;
                }
                let fin = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": out.finish_reason}],
                    "usage": usage_json(&out)
                });
                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", fin);
                let _ = stream.flush();
                return;
            }
            StreamEvent::Err(e) => {
                if !headers_sent {
                    write_json(
                        stream,
                        500,
                        "Internal Server Error",
                        &json!({"error": {"message": e}}),
                    );
                } else {
                    let err_chunk = json!({"error": {"message": e}});
                    let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", err_chunk);
                    let _ = stream.flush();
                }
                return;
            }
        }
    }
}

fn build_response_object(rid: &str, created: u64, model: &str, out: &InferOutput) -> Value {
    let status = if out.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let mut output_items = Vec::new();
    if let Some(ref r) = out.reasoning_content {
        if !r.is_empty() {
            output_items.push(json!({
                "type": "reasoning",
                "id": format!("rs_{rid}"),
                "status": status,
                "summary": [{"type": "summary_text", "text": r}]
            }));
        }
    }
    output_items.push(json!({
        "type": "message",
        "id": format!("msg_{rid}"),
        "status": status,
        "role": "assistant",
        "content": [{"type": "output_text", "text": out.content}]
    }));
    let hit = out.prompt_cache_hit_tokens.min(out.prompt_tokens);
    let mut obj = json!({
        "id": rid,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output_items,
        "usage": {
            "input_tokens": out.prompt_tokens,
            "output_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens,
            "input_tokens_details": {"cached_tokens": hit}
        }
    });
    if status == "incomplete" {
        obj["incomplete_details"] = json!({"reason": "max_output_tokens"});
    }
    obj
}

fn stream_sse_responses(
    stream: &mut TcpStream,
    rid: &str,
    created: u64,
    model: &str,
    rx: mpsc::Receiver<StreamEvent>,
    save_ctx: Option<(Arc<Mutex<ResponseHistoryStore>>, Vec<ChatMessage>)>,
) {
    let mut headers_sent = false;
    let send_headers = |s: &mut TcpStream| -> bool {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
        if s.write_all(hdr.as_bytes()).is_err() {
            return false;
        }
        let created_ev = json!({
            "type": "response.created",
            "response": {
                "id": rid,
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": model
            }
        });
        write!(s, "event: response.created\ndata: {}\n\n", created_ev).is_ok() && s.flush().is_ok()
    };

    for ev in rx {
        match ev {
            StreamEvent::Delta { reasoning, content } => {
                if reasoning.is_empty() && content.is_empty() {
                    continue;
                }
                if !headers_sent {
                    if !send_headers(stream) {
                        return;
                    }
                    headers_sent = true;
                }
                if !reasoning.is_empty() {
                    let ev_json = json!({
                        "type": "response.reasoning_text.delta",
                        "item_id": format!("rs_{rid}"),
                        "output_index": 0,
                        "content_index": 0,
                        "delta": reasoning
                    });
                    if write!(
                        stream,
                        "event: response.reasoning_text.delta\ndata: {}\n\n",
                        ev_json
                    )
                    .is_err()
                        || stream.flush().is_err()
                    {
                        return;
                    }
                }
                if !content.is_empty() {
                    let ev_json = json!({
                        "type": "response.output_text.delta",
                        "item_id": format!("msg_{rid}"),
                        "output_index": 0,
                        "content_index": 0,
                        "delta": content
                    });
                    if write!(
                        stream,
                        "event: response.output_text.delta\ndata: {}\n\n",
                        ev_json
                    )
                    .is_err()
                        || stream.flush().is_err()
                    {
                        return;
                    }
                }
            }
            StreamEvent::Done(out) => {
                if let Some((store, mut msgs)) = save_ctx {
                    let assistant_msg = if let Some(ref r) = out.reasoning_content {
                        ChatMessage::assistant_with_thinking(
                            r.clone(),
                            MessageContent::Text(out.content.clone()),
                        )
                    } else {
                        ChatMessage::assistant(MessageContent::Text(out.content.clone()))
                    };
                    msgs.push(assistant_msg);
                    if let Ok(mut g) = store.lock() {
                        g.insert(rid.to_string(), msgs);
                    }
                }
                if !headers_sent && !send_headers(stream) {
                    return;
                }
                let resp_obj = build_response_object(rid, created, model, &out);
                let ev_type = if out.finish_reason == "length" {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                let term_ev = json!({
                    "type": ev_type,
                    "response": resp_obj
                });
                let _ = write!(
                    stream,
                    "event: {ev_type}\ndata: {}\n\ndata: [DONE]\n\n",
                    term_ev
                );
                let _ = stream.flush();
                return;
            }
            StreamEvent::Err(e) => {
                if !headers_sent {
                    write_json(
                        stream,
                        500,
                        "Internal Server Error",
                        &json!({"error": {"message": e}}),
                    );
                } else {
                    let fail_ev = json!({
                        "type": "response.failed",
                        "error": {"code": "server_error", "message": e}
                    });
                    let _ = write!(
                        stream,
                        "event: response.failed\ndata: {}\n\ndata: [DONE]\n\n",
                        fail_ev
                    );
                    let _ = stream.flush();
                }
                return;
            }
        }
    }
}

struct SharedMeta {
    name: String,
    context_window: Option<u64>,
    default_max_tokens: usize,
    has_mtp: bool,
    has_vision: bool,
    tx: mpsc::Sender<InferJob>,
    resp_history: Arc<Mutex<ResponseHistoryStore>>,
}

fn handle_client(mut stream: TcpStream, meta: Arc<SharedMeta>) {
    let _ = stream.set_nodelay(true);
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
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({"error": {"message": e.to_string()}}),
                    );
                    return;
                }
            };
            let raw_msgs = match body.get("messages").and_then(|v| v.as_array()) {
                Some(a) if !a.is_empty() => a,
                _ => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({"error": {"message": "messages array required"}}),
                    );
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
            let sys_msg_count = raw_msgs
                .iter()
                .take_while(|m| {
                    matches!(
                        m.get("role").and_then(|v| v.as_str()).unwrap_or(""),
                        "system" | "developer"
                    )
                })
                .count();
            let max_tokens = body
                .get("max_completion_tokens")
                .or_else(|| body.get("max_tokens"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(meta.default_max_tokens);
            let temperature = body
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let stream_mode = body
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let reasoning_effort = parse_reasoning_effort(&body);

            let (rtx, rrx) = mpsc::channel();
            if meta
                .tx
                .send(InferJob {
                    messages,
                    sys_msg_count,
                    images,
                    max_tokens: max_tokens.max(1),
                    temperature,
                    reasoning_effort,
                    stream: stream_mode,
                    events: rtx,
                })
                .is_err()
            {
                write_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({"error": {"message": "worker stopped"}}),
                );
                return;
            }

            let created = now_s();
            let id = format!("chatcmpl-qwen4-{created}");
            if stream_mode {
                stream_sse_chat(&mut stream, &id, created, &meta.name, rrx);
            } else {
                for ev in rrx {
                    match ev {
                        StreamEvent::Delta { .. } => {}
                        StreamEvent::Done(out) => {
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
                                    "usage": usage_json(&out)
                                }),
                            );
                            return;
                        }
                        StreamEvent::Err(e) => {
                            write_json(
                                &mut stream,
                                500,
                                "Internal Server Error",
                                &json!({"error": {"message": e}}),
                            );
                            return;
                        }
                    }
                }
                write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({"error": {"message": "inference channel dropped"}}),
                );
            }
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({"error": {"message": e.to_string()}}),
                    );
                    return;
                }
            };
            let mut raw_msgs = Vec::new();
            let prev_msgs = body
                .get("previous_response_id")
                .and_then(|v| v.as_str())
                .and_then(|pid| meta.resp_history.lock().ok().and_then(|g| g.get(pid)));
            if prev_msgs.is_none() {
                if let Some(instr) = body.get("instructions").and_then(|v| v.as_str()) {
                    if !instr.is_empty() {
                        raw_msgs.push(json!({"role": "system", "content": instr}));
                    }
                }
            }
            match body.get("input") {
                Some(Value::String(s)) => raw_msgs.push(json!({"role": "user", "content": s})),
                Some(Value::Array(arr)) => raw_msgs.extend(arr.iter().cloned()),
                _ => {
                    write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({"error": {"message": "input required"}}),
                    );
                    return;
                }
            }
            let (new_messages, images) = match parse_chat_messages(&raw_msgs) {
                Ok(x) => x,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({"error": {"message": e}}));
                    return;
                }
            };
            let sys_msg_count = match prev_msgs {
                Some(_) => 0,
                None => raw_msgs
                    .iter()
                    .take_while(|m| {
                        matches!(
                            m.get("role").and_then(|v| v.as_str()).unwrap_or(""),
                            "system" | "developer"
                        )
                    })
                    .count(),
            };
            let messages = match prev_msgs {
                Some(mut prev) => {
                    prev.extend(new_messages);
                    prev
                }
                None => new_messages,
            };
            let max_tokens = body
                .get("max_output_tokens")
                .or_else(|| body.get("max_tokens"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(meta.default_max_tokens);
            let temperature = body
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let stream_mode = body
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let store_resp = body.get("store").and_then(|v| v.as_bool()).unwrap_or(true);
            let reasoning_effort = parse_reasoning_effort(&body);
            let saved_msgs = if store_resp {
                Some((Arc::clone(&meta.resp_history), messages.clone()))
            } else {
                None
            };
            let (rtx, rrx) = mpsc::channel();
            if meta
                .tx
                .send(InferJob {
                    messages,
                    sys_msg_count,
                    images,
                    max_tokens: max_tokens.max(1),
                    temperature,
                    reasoning_effort,
                    stream: stream_mode,
                    events: rtx,
                })
                .is_err()
            {
                write_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    &json!({"error": {"message": "worker stopped"}}),
                );
                return;
            }
            let created = now_s();
            let rid = format!("resp_qwen4_{}_{}", created, next_req_seq());
            if stream_mode {
                stream_sse_responses(&mut stream, &rid, created, &meta.name, rrx, saved_msgs);
            } else {
                for ev in rrx {
                    match ev {
                        StreamEvent::Delta { .. } => {}
                        StreamEvent::Done(out) => {
                            if let Some((store, mut msgs)) = saved_msgs {
                                let assistant_msg = if let Some(ref r) = out.reasoning_content {
                                    ChatMessage::assistant_with_thinking(
                                        r.clone(),
                                        MessageContent::Text(out.content.clone()),
                                    )
                                } else {
                                    ChatMessage::assistant(MessageContent::Text(out.content.clone()))
                                };
                                msgs.push(assistant_msg);
                                if let Ok(mut g) = store.lock() {
                                    g.insert(rid.clone(), msgs);
                                }
                            }
                            let resp_obj = build_response_object(&rid, created, &meta.name, &out);
                            write_json(&mut stream, 200, "OK", &resp_obj);
                            return;
                        }
                        StreamEvent::Err(e) => {
                            write_json(
                                &mut stream,
                                500,
                                "Internal Server Error",
                                &json!({"error": {"message": e}}),
                            );
                            return;
                        }
                    }
                }
                write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({"error": {"message": "inference dropped"}}),
                );
            }
        }
        _ => write_json(
            &mut stream,
            404,
            "Not Found",
            &json!({"error": {"message": "not found"}}),
        ),
    }
}

fn emit_stream_tokens<T: Qwen4TokenizerProtocol>(
    stream_enabled: bool,
    generated: &[u32],
    tokenizer: &T,
    inc_dec: &mut IncrementalTokenDecoder,
    parser: &mut StreamingResponseParser,
    tx: &mpsc::Sender<StreamEvent>,
    is_final: bool,
) -> bool {
    if !stream_enabled {
        return true;
    }
    let chunk = inc_dec.decode_new(generated, tokenizer, is_final);
    let mut delta = if chunk.is_empty() {
        Default::default()
    } else {
        parser.push(&chunk)
    };
    if is_final {
        let fin = parser.finish();
        delta.reasoning_delta.push_str(&fin.reasoning_delta);
        delta.content_delta.push_str(&fin.content_delta);
    }
    if !delta.reasoning_delta.is_empty() || !delta.content_delta.is_empty() {
        return tx
            .send(StreamEvent::Delta {
                reasoning: delta.reasoning_delta,
                content: delta.content_delta,
            })
            .is_ok();
    }
    true
}

/// Prefill `tokens` into `model` / `cache` / `dec` in bounded chunks (`<= chunk_size`, default 512)
/// so long prompts never allocate >~3 GiB of transient prefill activations (prevents >100 GiB wired spikes
/// when co-hosted on `ms004` alongside 2x TP=2 DeepSeek-V4.1-Flash).
fn prefill_mtp_chunked(
    dec: &mut MtpSpeculativeDecoder,
    model: &mut qwen4_mlx::Qwen4Model,
    cache: &mut Qwen4Cache,
    initial_snap: Option<&MtpDecoderSnapshot>,
    tokens: &[u32],
    chunk_size: usize,
) -> Result<u32, String> {
    let cs = chunk_size.max(64);
    if tokens.len() <= cs {
        return match initial_snap {
            Some(snap) => dec
                .prefill_from_snapshot(model, cache, snap, tokens)
                .map_err(|e| e.to_string()),
            None => dec.prefill(model, cache, tokens).map_err(|e| e.to_string()),
        };
    }
    let mut cur_snap = initial_snap.cloned();
    let mut offset = 0usize;
    let mut last_tok = 0u32;
    while offset < tokens.len() {
        let end = (offset + cs).min(tokens.len());
        let slice = &tokens[offset..end];
        last_tok = match cur_snap.as_ref() {
            Some(snap) => dec
                .prefill_from_snapshot(model, cache, snap, slice)
                .map_err(|e| e.to_string())?,
            None => dec.prefill(model, cache, slice).map_err(|e| e.to_string())?,
        };
        offset = end;
        if offset < tokens.len() {
            cache.materialize_for_snapshot().map_err(|e| e.to_string())?;
            let mut snap = dec.snapshot_state();
            snap.materialize_for_snapshot().map_err(|e| e.to_string())?;
            clear_cache();
            cur_snap = Some(snap);
        }
    }
    Ok(last_tok)
}

fn prefill_chunk_size() -> usize {
    std::env::var("QWEN4_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512)
        .max(64)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_args()?;
    if cfg.memory_limit_gb > 0 {
        let bytes = cfg.memory_limit_gb.saturating_mul(1024 * 1024 * 1024);
        let prev = set_memory_limit(bytes);
        eprintln!(
            "[qwen4-serve] MLX memory limit set to {} GiB (prev {:.1} GiB)",
            cfg.memory_limit_gb,
            prev as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    if cfg.wired_limit_gb > 0 {
        let bytes = cfg.wired_limit_gb.saturating_mul(1024 * 1024 * 1024);
        let prev = set_wired_limit(bytes);
        eprintln!(
            "[qwen4-serve] MLX wired limit set to {} GiB (prev {:.1} GiB)",
            cfg.wired_limit_gb,
            prev as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    if cfg.cache_limit_gb > 0 {
        let bytes = cfg.cache_limit_gb.saturating_mul(1024 * 1024 * 1024);
        let prev = set_cache_limit(bytes);
        eprintln!(
            "[qwen4-serve] MLX cache limit set to {} GiB (prev {:.1} GiB)",
            cfg.cache_limit_gb,
            prev as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    let context_window = read_context_window(&cfg.model_dir);
    let default_max_tokens = read_default_max_output_tokens(&cfg.model_dir);
    let t0 = Instant::now();
    eprintln!(
        "[qwen4-serve] loading {} (ple={}, mtp={} drafts={}, vision={}, prefix_slots={}, ctx={:?}, default_max_tokens={})...",
        cfg.model_dir.display(),
        cfg.ple_mode.as_str(),
        cfg.use_mtp,
        cfg.mtp_drafts,
        cfg.load_vision,
        cfg.prefix_cache_slots,
        context_window,
        default_max_tokens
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
    let load_mem = memory_snapshot();
    eprintln!(
        "[qwen4-serve] loaded in {:.2}s (ple={}, mtp={}, vision={}, metal4=on, superfused=on, mlx_active={:.2}GB, mlx_cache={:.2}GB, mlx_peak={:.2}GB)",
        t0.elapsed().as_secs_f64(),
        model.has_ple(),
        mtp_decoder.is_some(),
        has_vision,
        load_mem.active as f64 / 1e9,
        load_mem.cache as f64 / 1e9,
        load_mem.peak as f64 / 1e9,
    );

    let (tx, rx) = mpsc::channel::<InferJob>();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!("[qwen4-serve] listening on {bind_addr} as {}", cfg.name);

    let meta = Arc::new(SharedMeta {
        name: cfg.name,
        context_window,
        default_max_tokens,
        has_mtp,
        has_vision,
        tx,
        resp_history: Arc::new(Mutex::new(ResponseHistoryStore::new(64))),
    });
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let m = meta.clone();
            std::thread::spawn(move || handle_client(conn, m));
        }
    });

    // Dedicated single-threaded MLX Metal GPU inference loop.
    let encoder = Qwen4ChatEncoder::new();
    let mut prefix_cache = PrefixCache::new(cfg.prefix_cache_slots, cfg.prefix_cache_max_tokens);
    let clear_each_req = std::env::var("QWEN4_CLEAR_CACHE_EACH_REQ").as_deref() != Ok("0");

    for job in rx {
        let t_req = Instant::now();
        let res = (|| -> Result<InferOutput, String> {
            let mut image_embeds_parts: Vec<Array> = Vec::new();
            let mut image_grids: Vec<[i32; 3]> = Vec::new();
            let mut vis_counts: Vec<usize> = Vec::new();
            for img_bytes in &job.images {
                let (emb, grid) = model
                    .encode_image_bytes(img_bytes)
                    .map_err(|e| e.to_string())?;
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
            let mut prompt_cache_hit_tokens = 0usize;
            let mut generated: Vec<u32> = Vec::with_capacity(job.max_tokens);
            let mut finish_reason: &'static str = "length";
            let mut inc_dec = IncrementalTokenDecoder::new();
            let mut stream_parser = StreamingResponseParser::new(thinking_enabled, Vec::new());
            let mut client_alive = true;

            if image_embeds_parts.is_empty() {
                // Compute reusable message-boundary checkpoints (system prompt + prior turns)
                // so HTTP requests sharing a long system prompt or multi-turn history always hit
                // the hybrid DeltaNet+QSA prefix cache even when user turns or stripped `<think>` differ.
                let mut checkpoints: Vec<usize> = Vec::new();
                let prefix_opts = ChatOptions {
                    add_generation_prompt: false,
                    enable_thinking: Some(thinking_enabled),
                    reasoning_effort: Some(job.reasoning_effort),
                    ..ChatOptions::default()
                };
                if job.sys_msg_count > 0 && job.sys_msg_count < job.messages.len() {
                    if let Ok(sys_ids) = encoder.render_tokens(
                        &job.messages[..job.sys_msg_count],
                        &[],
                        &prefix_opts,
                        &tokenizer,
                    ) {
                        if sys_ids.len() >= 64
                            && sys_ids.len() < prompt_ids.len()
                            && prompt_ids.starts_with(&sys_ids)
                        {
                            checkpoints.push(sys_ids.len());
                        }
                    }
                }
                if job.messages.len() >= 3 && job.messages.len() - 1 > job.sys_msg_count {
                    if let Ok(prior_ids) = encoder.render_tokens(
                        &job.messages[..job.messages.len() - 1],
                        &[],
                        &prefix_opts,
                        &tokenizer,
                    ) {
                        let last_cp = checkpoints.last().copied().unwrap_or(0);
                        if prior_ids.len() >= 64
                            && prior_ids.len() > last_cp
                            && prior_ids.len() < prompt_ids.len()
                            && prompt_ids.starts_with(&prior_ids)
                        {
                            checkpoints.push(prior_ids.len());
                        }
                    }
                }

                if let Some(ref mut dec) = mtp_decoder {
                    dec.config.temperature = job.temperature;
                    let allow_exact = job.temperature <= 0.0;
                    let (mut cache, first) =
                        if let Some((hit_len, cached_c, Some(mtp_snap), exact_first)) =
                            prefix_cache.find_longest_prefix(&prompt_ids, true, allow_exact)
                        {
                            let mut c = cached_c;
                            prompt_cache_hit_tokens = hit_len;
                            if let Some(tok) = exact_first {
                                dec.restore_snapshot(&mtp_snap, tok);
                                (c, tok)
                            } else {
                                let mut cur_pos = hit_len;
                                let mut cur_snap = mtp_snap;
                                for &cp in &checkpoints {
                                    if cp > cur_pos {
                                        let _ = prefill_mtp_chunked(
                                            dec,
                                            &mut model,
                                            &mut c,
                                            Some(&cur_snap),
                                            &prompt_ids[cur_pos..cp],
                                            prefill_chunk_size(),
                                        )?;
                                        cur_snap = dec.snapshot_state();
                                        prefix_cache.insert(
                                            prompt_ids[..cp].to_vec(),
                                            c.clone(),
                                            Some(cur_snap.clone()),
                                            None,
                                        );
                                        cur_pos = cp;
                                    }
                                }
                                let tok = prefill_mtp_chunked(
                                    dec,
                                    &mut model,
                                    &mut c,
                                    Some(&cur_snap),
                                    &prompt_ids[cur_pos..],
                                    prefill_chunk_size(),
                                )?;
                                (c, tok)
                            }
                        } else {
                            let mut c = model.make_cache();
                            let mut cur_pos = 0usize;
                            let mut cur_snap: Option<MtpDecoderSnapshot> = None;
                            for &cp in &checkpoints {
                                if cp > cur_pos {
                                    let _ = prefill_mtp_chunked(
                                        dec,
                                        &mut model,
                                        &mut c,
                                        cur_snap.as_ref(),
                                        &prompt_ids[cur_pos..cp],
                                        prefill_chunk_size(),
                                    )?;
                                    let snap = dec.snapshot_state();
                                    prefix_cache.insert(
                                        prompt_ids[..cp].to_vec(),
                                        c.clone(),
                                        Some(snap.clone()),
                                        None,
                                    );
                                    cur_snap = Some(snap);
                                    cur_pos = cp;
                                }
                            }
                            let tok = prefill_mtp_chunked(
                                dec,
                                &mut model,
                                &mut c,
                                cur_snap.as_ref(),
                                &prompt_ids[cur_pos..],
                                prefill_chunk_size(),
                            )?;
                            (c, tok)
                        };

                    let t_prefill_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    // Save post-prefill snapshot (with exact first_token when greedy) for instant repeat/prefix reuse
                    if prompt_cache_hit_tokens < prompt_ids.len() {
                        prefix_cache.insert(
                            prompt_ids.clone(),
                            cache.clone(),
                            Some(dec.snapshot_state()),
                            if allow_exact { Some(first) } else { None },
                        );
                    }

                    // Track full token stream matching target_cache's committed prefix
                    let mut all_tokens = prompt_ids.clone();
                    all_tokens.push(first);

                    if stop_ids.contains(&first) {
                        finish_reason = "stop";
                    } else {
                        generated.push(first);
                        client_alive = emit_stream_tokens(
                            job.stream,
                            &generated,
                            &tokenizer,
                            &mut inc_dec,
                            &mut stream_parser,
                            &job.events,
                            false,
                        );
                        let mut decode_rounds = 0usize;
                        while client_alive && generated.len() < job.max_tokens {
                            let round = dec
                                .step_round(&mut model, &mut cache)
                                .map_err(|e| e.to_string())?;
                            decode_rounds += 1;
                            if decode_rounds % 64 == 0 {
                                let _ = cache.materialize_for_snapshot();
                                let mut snap = dec.snapshot_state();
                                let _ = snap.materialize_for_snapshot();
                                clear_cache();
                            }
                            all_tokens.extend_from_slice(&round.tokens);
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
                            client_alive = emit_stream_tokens(
                                job.stream,
                                &generated,
                                &tokenizer,
                                &mut inc_dec,
                                &mut stream_parser,
                                &job.events,
                                false,
                            );
                            if hit_stop {
                                break;
                            }
                        }
                    }

                    // Save post-generation snapshot matching exact committed cache offset
                    let committed = cache.offset() as usize;
                    if committed > prompt_tokens && committed <= all_tokens.len() {
                        prefix_cache.insert(
                            all_tokens[..committed].to_vec(),
                            cache,
                            Some(dec.snapshot_state()),
                            None,
                        );
                    }
                    let mtp_acc_pct = dec.stats.acceptance_rate() * 100.0;
                    let mtp_tpr = dec.stats.tokens_per_round();
                    // Release live MTP decoder buffers immediately once snapshot is materialized.
                    dec.reset();

                    let total_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    let dec_ms = (total_ms - t_prefill_ms).max(0.001);
                    clear_cache();
                    let mem = memory_snapshot();
                    eprintln!(
                        "[qwen4-serve] prompt={} (hit={}) gen={} ttft={:.1}ms dec={:.1}tok/s mtp_acc={:.1}% ({:.2}tok/rnd) mlx={:.2}/{:.2}/{:.2}GB",
                        prompt_tokens,
                        prompt_cache_hit_tokens,
                        generated.len(),
                        t_prefill_ms,
                        (generated.len().saturating_sub(1)) as f64 / (dec_ms / 1000.0),
                        mtp_acc_pct,
                        mtp_tpr,
                        mem.active as f64 / 1e9,
                        mem.cache as f64 / 1e9,
                        mem.peak as f64 / 1e9,
                    );
                } else {
                    let (mut cache, suffix_slice) = if let Some((hit_len, cached_c, _, _)) =
                        prefix_cache.find_longest_prefix(&prompt_ids, false, false)
                    {
                        prompt_cache_hit_tokens = hit_len;
                        (cached_c, &prompt_ids[hit_len..])
                    } else {
                        (model.make_cache(), &prompt_ids[..])
                    };

                    let cs = prefill_chunk_size();
                    let mut first_arr = None;
                    let chunks: Vec<&[u32]> = suffix_slice.chunks(cs).collect();
                    for (ci, chunk) in chunks.iter().enumerate() {
                        let prompt_i32: Vec<i32> = chunk.iter().map(|&x| x as i32).collect();
                        let prompt_arr = Array::from_slice(&prompt_i32, &[1, prompt_i32.len() as i32]);
                        let logits = model
                            .forward(&prompt_arr, &mut cache)
                            .map_err(|e| e.to_string())?;
                        if ci + 1 == chunks.len() {
                            let fa = sample(&logits.index((.., -1, ..)), job.temperature)
                                .map_err(|e| e.to_string())?;
                            eval([&fa]).map_err(|e| e.to_string())?;
                            first_arr = Some(fa);
                        } else {
                            cache.materialize_for_snapshot().map_err(|e| e.to_string())?;
                            clear_cache();
                        }
                    }
                    let first_arr = first_arr.ok_or_else(|| "empty prompt".to_string())?;

                    prefix_cache.insert(prompt_ids.clone(), cache.clone(), None, None);

                    let mut cur = first_arr.item::<i32>() as u32;
                    if stop_ids.contains(&cur) {
                        finish_reason = "stop";
                    } else {
                        generated.push(cur);
                        client_alive = emit_stream_tokens(
                            job.stream,
                            &generated,
                            &tokenizer,
                            &mut inc_dec,
                            &mut stream_parser,
                            &job.events,
                            false,
                        );
                        let mut steps = 0usize;
                        while client_alive && generated.len() < job.max_tokens {
                            let step = Array::from_slice(&[cur as i32], &[1, 1]);
                            let lg = model
                                .forward(&step, &mut cache)
                                .map_err(|e| e.to_string())?;
                            let na = sample(&lg.index((.., -1, ..)), job.temperature)
                                .map_err(|e| e.to_string())?;
                            eval([&na]).map_err(|e| e.to_string())?;
                            steps += 1;
                            if steps % 64 == 0 {
                                let _ = cache.materialize_for_snapshot();
                                clear_cache();
                            }
                            cur = na.item::<i32>() as u32;
                            if stop_ids.contains(&cur) {
                                finish_reason = "stop";
                                break;
                            }
                            generated.push(cur);
                            client_alive = emit_stream_tokens(
                                job.stream,
                                &generated,
                                &tokenizer,
                                &mut inc_dec,
                                &mut stream_parser,
                                &job.events,
                                false,
                            );
                        }
                    }
                }
            } else {
                let mut cache = model.make_cache();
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
                let first_arr = sample(&logits.index((.., -1, ..)), job.temperature)
                    .map_err(|e| e.to_string())?;
                eval([&first_arr]).map_err(|e| e.to_string())?;
                let mut cur = first_arr.item::<i32>() as u32;
                if stop_ids.contains(&cur) {
                    finish_reason = "stop";
                } else {
                    generated.push(cur);
                    client_alive = emit_stream_tokens(
                        job.stream,
                        &generated,
                        &tokenizer,
                        &mut inc_dec,
                        &mut stream_parser,
                        &job.events,
                        false,
                    );
                    let mut mm_steps = 0usize;
                    while client_alive && generated.len() < job.max_tokens {
                        let step = Array::from_slice(&[cur as i32], &[1, 1]);
                        let lg = model
                            .forward(&step, &mut cache)
                            .map_err(|e| e.to_string())?;
                        let na = sample(&lg.index((.., -1, ..)), job.temperature)
                            .map_err(|e| e.to_string())?;
                        eval([&na]).map_err(|e| e.to_string())?;
                        mm_steps += 1;
                        if mm_steps % 64 == 0 {
                            let _ = cache.materialize_for_snapshot();
                            clear_cache();
                        }
                        cur = na.item::<i32>() as u32;
                        if stop_ids.contains(&cur) {
                            finish_reason = "stop";
                            break;
                        }
                        generated.push(cur);
                        client_alive = emit_stream_tokens(
                            job.stream,
                            &generated,
                            &tokenizer,
                            &mut inc_dec,
                            &mut stream_parser,
                            &job.events,
                            false,
                        );
                    }
                }
                // Free temporary ViT activation buffers immediately after multimodal requests
                clear_cache();
            }

            if client_alive {
                let _ = emit_stream_tokens(
                    job.stream,
                    &generated,
                    &tokenizer,
                    &mut inc_dec,
                    &mut stream_parser,
                    &job.events,
                    true,
                );
            }

            let completion_tokens = generated.len();
            if clear_each_req {
                clear_cache();
            }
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
                prompt_cache_hit_tokens,
                completion_tokens,
                finish_reason,
            })
        })();
        match res {
            Ok(out) => {
                let _ = job.events.send(StreamEvent::Done(out));
            }
            Err(e) => {
                let _ = job.events.send(StreamEvent::Err(e));
            }
        }
    }
    Ok(())
}
