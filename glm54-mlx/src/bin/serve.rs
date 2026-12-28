//! Production Native `OASP/1.0-draft` + OpenAI HTTP/WebSocket server (`glm54-serve`)
//! for 4-Mac TP=4 Native FP8 GLM-5.4 (753B + Layer 78 MTP).
//!
//! Architecture highlights:
//! - **Native OASP/1.0-draft WebSocket** (`GET /v1/oasp/ws`, `/oasp/ws`, `GET /v1/oasp/state`):
//!   `oasp/hello`, stateful `ctx_id + delta` continuation (`-32010` miss recovery), `ctx.hint(tool_wait)`,
//!   real-time `reasoning`/`text`/`tool_call_start`/`tool_call_args`/`task.completed` streaming,
//!   and true `task.cancel` + client-disconnect cancellation.
//! - **Preemptive 4-Slot Round-Robin Quantum Scheduler** (`QUANTUM_STEPS = 24` ≈ `1.2s` / `~65 tok`):
//!   All 4 ranks stay in lockstep via `CtrlMsg::{Start, Step, Cancel}` over `GLM54_CTL`, eliminating
//!   head-of-line blocking during 6,000-token generations and keeping TTFT < 5-10s under `N=4`.
//! - **Zero-Stealing `ctx_id`-Affinity + LRU-Donor Prefix KV Cache** (`PrefixCachePool`):
//!   Active concurrent sessions retain dedicated warm KV+MTP caches (`98-99.8%` hits on Turns 2..40),
//!   while LRU finished slots donate their shared `8,195`-token system prompt (`95%` hit on Turn 1).
//! - **Real-Time Incremental `<tool_call>` Streaming**:
//!   Streams JSON-escaped `tool_call_args` live during large `write_file`/`exec_command` calls.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use mlx_rs::error::Exception;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use glm54_mlx::cache::ModelCache;
use glm54_mlx::chat::{
    extract_image_bytes, extract_tool_arg_types, parse_glm54_output, tool_call_to_openai_json,
    ChatMessage, Glm54Chat, Glm54StreamParser, ParsedToolCall, StreamDelta, ToolArgTypes,
};
use glm54_mlx::config::ImageProcessorConfig;
use glm54_mlx::dist::Group;
use glm54_mlx::model::{DecodeSession, EncodedImageBatch, GenStats, Glm54Model};
use glm54_mlx::oasp_ws::{
    read_ws_message, write_ws_close, write_ws_pong, write_ws_text, ws_accept_key, WsFrame,
};
use glm54_mlx::vision::{decode_and_resize_image_cpu, pack_rgb_to_patches, PreprocessedRgb};
use glm54_mlx::weights::load_model;

const OASP_PROTOCOL_VERSION: &str = "oasp/1.0-draft";
const MAX_OASP_CONTEXTS: usize = 256;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static SLOT_COUNTER: AtomicU64 = AtomicU64::new(1);
static CTX_COUNTER: AtomicU64 = AtomicU64::new(1);
static TASK_COUNTER: AtomicU64 = AtomicU64::new(1);

/// 4-rank lockstep control protocol over `GLM54_CTL`.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum CtrlMsg {
    Start {
        slot_id: u64,
        prompt_ids: Vec<i32>,
        images: Vec<PreprocessedRgb>,
        max_tokens: usize,
        spec_k: usize,
        prefill_quantum: usize,
        parent_ctx_id: Option<String>,
        out_ctx_id: Option<String>,
    },
    Step {
        slot_id: u64,
        quantum_steps: usize,
        prefill_quantum: usize,
    },
    Cancel {
        slot_id: u64,
    },
}

enum StreamEvent {
    Tokens(Vec<i32>),
    Done(Result<GenStats, String>),
    Cancelled,
}

struct PendingReq {
    prompt_ids: Vec<i32>,
    images: Vec<PreprocessedRgb>,
    max_tokens: usize,
    spec_k: usize,
    parent_ctx_id: Option<String>,
    out_ctx_id: Option<String>,
    tx: mpsc::Sender<StreamEvent>,
    cancelled: Arc<AtomicBool>,
}

struct ActiveSlot {
    prompt_ids: Vec<i32>,
    out_ctx_id: Option<String>,
    session: DecodeSession,
    tx: Option<mpsc::Sender<StreamEvent>>,
    cancelled: Option<Arc<AtomicBool>>,
}

struct CachedSession {
    ctx_id: Option<String>,
    tokens: Vec<i32>,
    mtp_valid_len: usize,
    cache: ModelCache,
    last_used: u64,
}

/// Deterministic multi-slot LRU prefix KV cache pool (identical across all 4 ranks).
/// - Priority 1: exact `parent_ctx_id` match (`98-99.8%` KV hit on Turns 2..40).
/// - Priority 2: when pool is NOT full, allocate a fresh slot (never steal an active sibling!).
/// - Priority 3: when pool IS full (or over token budget), take the oldest (LRU) finished slot
///   and reuse its longest common prefix (`8,195`-tok shared system prompt -> `95%` hit on Turn 1!).
struct PrefixCachePool {
    slots: Vec<CachedSession>,
    max_slots: usize,
    max_total_tokens: usize,
    tick: u64,
    cold_store: Option<Arc<ominix_ops::kv_store::ColdKvDiskStore>>,
    model_tag: String,
}

impl PrefixCachePool {
    fn new(
        max_slots: usize,
        max_total_tokens: usize,
        cold_store: Option<Arc<ominix_ops::kv_store::ColdKvDiskStore>>,
        model_tag: String,
    ) -> Self {
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
            max_total_tokens,
            tick: 0,
            cold_store,
            model_tag,
        }
    }

    fn total_tokens(&self) -> usize {
        self.slots.iter().map(|s| s.tokens.len()).sum()
    }

    fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
        let n = a.len().min(b.len());
        let mut i = 0;
        while i < n && a[i] == b[i] {
            i += 1;
        }
        i
    }

    fn compute_keep(s: &CachedSession, prompt: &[i32], use_mtp: bool) -> usize {
        let lcp = Self::longest_common_prefix(&s.tokens, prompt);
        let cand = if use_mtp {
            lcp.saturating_sub(1)
                .min(s.mtp_valid_len)
                .min(prompt.len().saturating_sub(1))
        } else {
            lcp.min(s.tokens.len()).min(prompt.len().saturating_sub(1))
        };
        if s.cache.can_reuse_prefix(cand, use_mtp) {
            cand
        } else {
            0
        }
    }

    fn oldest_index(&self) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_used)
            .map(|(i, _)| i)
    }

    fn evict_lru_one(&mut self) -> bool {
        let Some(idx) = self.oldest_index() else {
            return false;
        };
        let mut evicted = self.slots.remove(idx);
        if let Some(ref store) = self.cold_store {
            if evicted.tokens.len() >= 1024 {
                if let Ok(snap) = evicted
                    .cache
                    .to_cold_snapshot(&self.model_tag, evicted.tokens.clone())
                {
                    store.enqueue_save(snap);
                }
            }
        }
        evicted.cache.reset();
        drop(evicted);
        unsafe {
            mlx_sys::mlx_clear_cache();
        }
        true
    }

    fn checkout(
        &mut self,
        model: &Glm54Model,
        prompt: &[i32],
        use_mtp: bool,
        parent_ctx_id: Option<&str>,
        active: &HashMap<u64, ActiveSlot>,
        active_tokens: usize,
    ) -> (ModelCache, usize) {
        if self.max_slots == 0 || prompt.len() < 2 {
            return (model.new_cache(), 0);
        }

        // 1. Exact OASP parent_ctx_id match (guaranteed zero sibling interference!)
        if let Some(pid) = parent_ctx_id {
            if let Some(idx) = self
                .slots
                .iter()
                .position(|s| s.ctx_id.as_deref() == Some(pid))
            {
                let keep = Self::compute_keep(&self.slots[idx], prompt, use_mtp);
                let mut slot = self.slots.remove(idx);
                if keep >= 16 {
                    slot.cache.truncate_main(keep as i32);
                    if use_mtp {
                        slot.cache.truncate_mtp(keep as i32);
                    } else {
                        slot.cache.truncate_mtp(0);
                    }
                    while self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens
                    {
                        if !self.evict_lru_one() {
                            break;
                        }
                    }
                    return (slot.cache, keep);
                } else {
                    slot.cache.reset();
                    drop(slot);
                }
            }
        }

        // 2. Untagged HTTP continuation fallback (only match untagged slots with >= 90% overlap)
        if parent_ctx_id.is_none() {
            let mut best_untagged: Option<(usize, usize)> = None;
            for (idx, s) in self.slots.iter().enumerate() {
                if s.ctx_id.is_some() {
                    continue;
                }
                let keep = Self::compute_keep(s, prompt, use_mtp);
                if keep >= 16 && !s.tokens.is_empty() && keep * 10 >= s.tokens.len() * 9 {
                    if best_untagged.map_or(true, |(_, bk)| keep > bk) {
                        best_untagged = Some((idx, keep));
                    }
                }
            }
            if let Some((idx, keep)) = best_untagged {
                let mut slot = self.slots.remove(idx);
                slot.cache.truncate_main(keep as i32);
                if use_mtp {
                    slot.cache.truncate_mtp(keep as i32);
                } else {
                    slot.cache.truncate_mtp(0);
                }
                return (slot.cache, keep);
            }
        }

        // 3. When pool + active slots are at capacity (or over token budget), take the OLDEST
        //    (LRU) idle slot and donate its shared prefix (zero copy!) — unless another idle slot
        //    has a substantially deeper prefix match (e.g. a sibling/retry continuation), in which
        //    case we evict the LRU slot and let step 4 clone the deeper prefix.
        let need_reclaim = self.slots.len() + active.len() >= self.max_slots
            || self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens;
        if need_reclaim {
            if let Some(lru_idx) = self.oldest_index() {
                let lru_keep = Self::compute_keep(&self.slots[lru_idx], prompt, use_mtp);
                let best_other_keep = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != lru_idx)
                    .map(|(_, s)| Self::compute_keep(s, prompt, use_mtp))
                    .max()
                    .unwrap_or(0);
                let mut donor = self.slots.remove(lru_idx);
                while self.slots.len() + active.len() >= self.max_slots
                    || self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens
                {
                    if !self.evict_lru_one() {
                        break;
                    }
                }
                if lru_keep >= 16 && best_other_keep <= lru_keep + 256 {
                    donor.cache.truncate_main(lru_keep as i32);
                    if use_mtp {
                        donor.cache.truncate_mtp(lru_keep as i32);
                    } else {
                        donor.cache.truncate_mtp(0);
                    }
                    return (donor.cache, lru_keep);
                } else {
                    donor.cache.reset();
                    drop(donor);
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                }
            }
        }

        // 4. Zero-eviction shared prefix clone (e.g. 8,195-token system prompt + tool definitions):
        //    copy only the shared prefix [..keep] into a fresh owned cache (~1 ms vs ~8.4 s prefill)
        //    without stealing or evicting any sibling slot! Break ties deterministically across all
        //    4 TP ranks so every rank picks the identical donor and `keep`.
        let mut best_idle: Option<(usize, usize)> = None;
        for (idx, s) in self.slots.iter().enumerate() {
            let keep = Self::compute_keep(s, prompt, use_mtp);
            if keep >= 256 && best_idle.map_or(true, |(_, bk)| keep > bk) {
                best_idle = Some((idx, keep));
            }
        }
        let mut best_active: Option<(u64, usize)> = None;
        for (&sid, s) in active {
            let lcp = Self::longest_common_prefix(&s.prompt_ids, prompt);
            let main_off = s.session.cache.offset().max(0) as usize;
            let keep = if use_mtp {
                lcp.saturating_sub(1)
                    .min(s.session.mtp_valid_len)
                    .min(main_off)
                    .min(prompt.len().saturating_sub(1))
            } else {
                lcp.min(main_off).min(prompt.len().saturating_sub(1))
            };
            if keep >= 256 && s.session.cache.can_reuse_prefix(keep, use_mtp) {
                let better = match best_active {
                    None => true,
                    Some((bsid, bk)) => keep > bk || (keep == bk && sid < bsid),
                };
                if better {
                    best_active = Some((sid, keep));
                }
            }
        }

        let idle_keep = best_idle.map_or(0, |(_, k)| k);
        let active_keep = best_active.map_or(0, |(_, k)| k);
        let cloned_res = if idle_keep >= active_keep && idle_keep >= 256 {
            let (idx, keep) = best_idle.unwrap();
            self.slots[idx]
                .cache
                .clone_prefix(keep, use_mtp)
                .ok()
                .flatten()
                .map(|c| (c, keep))
        } else if active_keep >= 256 {
            let (sid, keep) = best_active.unwrap();
            active[&sid]
                .session
                .cache
                .clone_prefix(keep, use_mtp)
                .ok()
                .flatten()
                .map(|c| (c, keep))
        } else {
            None
        };

        if let Some((cloned_cache, keep)) = cloned_res {
            while self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens {
                if !self.evict_lru_one() {
                    break;
                }
            }
            return (cloned_cache, keep);
        }

        // 5. ADR 0007 Phase 2: Cold L2 NVMe Prefix Restore (restart-persistent, ~50-150ms vs 10-60s prefill!)
        if let Some(ref store) = self.cold_store {
            if let Some((hash, matched_len)) = store.best_match(prompt, 512) {
                let keep = if use_mtp {
                    matched_len
                        .saturating_sub(1)
                        .min(prompt.len().saturating_sub(1))
                } else {
                    matched_len.min(prompt.len().saturating_sub(1))
                };
                if keep >= 256 {
                    if let Ok(snap) = store.load(&hash) {
                        let mut restored = model.new_cache();
                        if restored.from_cold_snapshot(&snap).is_ok()
                            && restored.can_reuse_prefix(keep, use_mtp)
                        {
                            restored.truncate_main(keep as i32);
                            if use_mtp {
                                restored.truncate_mtp(keep as i32);
                            } else {
                                restored.truncate_mtp(0);
                            }
                            while self.total_tokens() + active_tokens + prompt.len()
                                > self.max_total_tokens
                            {
                                if !self.evict_lru_one() {
                                    break;
                                }
                            }
                            return (restored, keep);
                        }
                    }
                }
            }
        }

        (model.new_cache(), 0)
    }

    fn checkin(
        &mut self,
        mut cache: ModelCache,
        ctx_id: Option<String>,
        full_tokens: Vec<i32>,
        mtp_valid_len: usize,
        active_tokens: usize,
    ) {
        if self.max_slots == 0 || full_tokens.len() > self.max_total_tokens {
            cache.reset();
            drop(cache);
            unsafe {
                mlx_sys::mlx_clear_cache();
            }
            return;
        }
        while self.slots.len() >= self.max_slots
            || self.total_tokens() + active_tokens + full_tokens.len() > self.max_total_tokens
        {
            if !self.evict_lru_one() {
                break;
            }
        }
        self.tick += 1;
        let main_valid = (cache.offset().max(0) as usize).min(full_tokens.len());
        let mut stored_tokens = full_tokens;
        stored_tokens.truncate(main_valid);
        self.slots.push(CachedSession {
            ctx_id,
            tokens: stored_tokens,
            mtp_valid_len: mtp_valid_len.min(main_valid),
            cache,
            last_used: self.tick,
        });
    }
}

#[derive(Clone)]
struct OaspStoredCtx {
    ctx_id: String,
    parent_ctx_id: Option<String>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    reasoning_effort: Option<String>,
    token_count: usize,
    pinned_until_ms: Option<u64>,
    last_used_ms: u64,
}

struct OaspContextStore {
    entries: HashMap<String, OaspStoredCtx>,
}

impl OaspContextStore {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, ctx_id: &str) -> Option<OaspStoredCtx> {
        let now = unix_ms();
        if let Some(e) = self.entries.get_mut(ctx_id) {
            e.last_used_ms = now;
            return Some(e.clone());
        }
        None
    }

    fn insert(&mut self, ctx: OaspStoredCtx) {
        let now = unix_ms();
        while self.entries.len() >= MAX_OASP_CONTEXTS {
            let evict_key = self
                .entries
                .iter()
                .min_by_key(|(_, v)| {
                    let pinned = v.pinned_until_ms.map(|u| u > now).unwrap_or(false);
                    (pinned, v.last_used_ms)
                })
                .map(|(k, _)| k.clone());
            if let Some(k) = evict_key {
                self.entries.remove(&k);
            } else {
                break;
            }
        }
        self.entries.insert(ctx.ctx_id.clone(), ctx);
    }

    fn set_pin(&mut self, ctx_id: &str, ttl_ms: Option<u64>) -> Option<u64> {
        let now = unix_ms();
        if let Some(e) = self.entries.get_mut(ctx_id) {
            e.last_used_ms = now;
            e.pinned_until_ms = ttl_ms.map(|t| now.saturating_add(t));
            return e.pinned_until_ms;
        }
        None
    }

    fn remove(&mut self, ctx_id: &str) -> bool {
        self.entries.remove(ctx_id).is_some()
    }
}

struct ServerShared {
    model_id: String,
    engine_epoch_id: String,
    context_window: usize,
    max_output_tokens: Option<usize>,
    default_spec_k: usize,
    max_active_slots: usize,
    has_vision: bool,
    image_token_id: i32,
    image_processor: ImageProcessorConfig,
    chat: Arc<Glm54Chat>,
    tx: mpsc::Sender<PendingReq>,
    oasp_ctxs: Mutex<OaspContextStore>,
    task_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    active_slots: AtomicUsize,
    waiting_count: AtomicUsize,
    cold_store: Option<Arc<ominix_ops::kv_store::ColdKvDiskStore>>,
    semantic_vocab: Arc<oasp_semantic::SemanticTokenVocab>,
    anchor_registry: Arc<oasp_semantic::AnchorRegistry>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn send_ctrl_to_workers(streams: &mut [TcpStream], msg: &CtrlMsg) -> Result<(), String> {
    let payload = serde_json::to_vec(msg).map_err(|e| e.to_string())?;
    let len_bytes = (payload.len() as u32).to_le_bytes();
    for s in streams.iter_mut() {
        s.write_all(&len_bytes).map_err(|e| e.to_string())?;
        s.write_all(&payload).map_err(|e| e.to_string())?;
        s.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn recv_ctrl_from_rank0(stream: &mut TcpStream) -> Result<Option<CtrlMsg>, String> {
    let mut len_buf = [0u8; 4];
    match stream.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let n = u32::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; n];
    stream.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let msg: CtrlMsg = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    Ok(Some(msg))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line).map_err(|e| e.to_string())?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk length: {size_hex:?}"))?;
        if chunk_len == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut body[start..start + chunk_len])
            .map_err(|e| e.to_string())?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(body)
}

fn write_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream) -> bool {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_sse_json(stream: &mut TcpStream, payload: &Value) -> bool {
    let line = format!("data: {}\n\n", payload);
    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_sse_done(stream: &mut TcpStream) {
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
}

fn usage_json(prompt_len: usize, cache_hit: usize, completion_len: usize) -> Value {
    let cache_miss = prompt_len.saturating_sub(cache_hit);
    json!({
        "prompt_tokens": prompt_len,
        "completion_tokens": completion_len,
        "total_tokens": prompt_len + completion_len,
        "prompt_cache_hit_tokens": cache_hit,
        "prompt_cache_miss_tokens": cache_miss,
        "prompt_tokens_details": {
            "cached_tokens": cache_hit
        }
    })
}

fn oasp_usage_json(prompt_len: usize, cache_hit: usize, completion_len: usize) -> Value {
    json!({
        "input_tokens": prompt_len,
        "output_tokens": completion_len,
        "total_tokens": prompt_len + completion_len,
        "input_tokens_details": {
            "cached_tokens": cache_hit,
            "cache_write_tokens": 0
        },
        "output_tokens_details": {
            "reasoning_tokens": 0
        }
    })
}

fn emit_sse_deltas(
    stream: &mut TcpStream,
    alive: &mut bool,
    cmpl_id: &str,
    created: u64,
    resp_model: &str,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        if !*alive {
            break;
        }
        let delta_obj = match d {
            StreamDelta::Reasoning(s) => json!({ "reasoning_content": s }),
            StreamDelta::Content(s) => json!({ "content": s }),
            StreamDelta::ToolCallStart { index, id, name } => json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": "" }
                }]
            }),
            StreamDelta::ToolCallArgs { index, delta, .. } => json!({
                "tool_calls": [{
                    "index": index,
                    "function": { "arguments": delta }
                }]
            }),
            StreamDelta::ToolCallComplete { .. } => continue,
        };
        let chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": resp_model,
            "choices": [{
                "index": 0,
                "delta": delta_obj,
                "finish_reason": null
            }]
        });
        if !write_sse_json(stream, &chunk) {
            *alive = false;
        }
    }
}

fn append_oasp_delta_items(msgs: &mut Vec<ChatMessage>, delta: Option<&Value>) {
    let Some(val) = delta else {
        return;
    };
    if let Some(s) = val.as_str() {
        if !s.is_empty() {
            msgs.push(ChatMessage::text("user", s));
        }
        return;
    }
    let Some(items) = val.as_array() else {
        return;
    };

    for item in items {
        let Some(obj) = item.as_object() else {
            if let Some(s) = item.as_str() {
                msgs.push(ChatMessage::text("user", s));
            }
            continue;
        };
        let item_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match item_type {
            "function_call_output" => {
                let call_id = obj
                    .get("call_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let output = obj
                    .get("output")
                    .cloned()
                    .unwrap_or(Value::String(String::new()));
                msgs.push(ChatMessage {
                    role: "tool".into(),
                    content: Some(output),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: Some(call_id),
                    name: None,
                });
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = obj
                    .get("arguments")
                    .cloned()
                    .unwrap_or(Value::String("{}".into()));
                let tc_val = json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments
                    }
                });
                if let Some(last) = msgs.last_mut() {
                    if last.role == "assistant" {
                        last.tool_calls.get_or_insert_with(Vec::new).push(tc_val);
                        continue;
                    }
                }
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: None,
                    tool_calls: Some(vec![tc_val]),
                    tool_call_id: None,
                    name: None,
                });
            }
            "reasoning" => {
                let mut r_text = String::new();
                if let Some(s) = obj.get("text").and_then(Value::as_str) {
                    r_text.push_str(s);
                } else if let Some(arr) = obj.get("content").and_then(Value::as_array) {
                    for part in arr {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            r_text.push_str(t);
                        }
                    }
                } else if let Some(s) = obj.get("content").and_then(Value::as_str) {
                    r_text.push_str(s);
                }
                if !r_text.is_empty() {
                    if let Some(last) = msgs.last_mut() {
                        if last.role == "assistant"
                            && last.content.is_none()
                            && last.tool_calls.is_none()
                        {
                            let entry = last.reasoning_content.get_or_insert_with(String::new);
                            entry.push_str(&r_text);
                            continue;
                        }
                    }
                    msgs.push(ChatMessage {
                        role: "assistant".into(),
                        content: None,
                        reasoning_content: Some(r_text),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            _ => {
                let role = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_string();
                let content = obj.get("content").cloned();
                let reasoning_content = obj
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(|s| s.to_string());
                let tool_calls = obj.get("tool_calls").and_then(Value::as_array).cloned();
                if role == "assistant" {
                    if let Some(last) = msgs.last_mut() {
                        if last.role == "assistant"
                            && last.content.is_none()
                            && last.tool_calls.is_none()
                        {
                            last.content = content;
                            if reasoning_content.is_some() {
                                last.reasoning_content = reasoning_content;
                            }
                            if tool_calls.is_some() {
                                last.tool_calls = tool_calls;
                            }
                            continue;
                        }
                    }
                }
                msgs.push(ChatMessage {
                    role,
                    content,
                    reasoning_content,
                    tool_calls,
                    tool_call_id: obj
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .map(|s| s.to_string()),
                    name: obj.get("name").and_then(Value::as_str).map(|s| s.to_string()),
                });
            }
        }
    }
}

fn oasp_state_json(shared: &ServerShared) -> Value {
    let stored = shared
        .oasp_ctxs
        .lock()
        .map(|g| g.entries.len())
        .unwrap_or(0);
    let active = shared.active_slots.load(Ordering::Relaxed);
    let waiting = shared.waiting_count.load(Ordering::Relaxed);
    json!({
        "protocol": OASP_PROTOCOL_VERSION,
        "engine_epoch_id": shared.engine_epoch_id,
        "ts_ms": unix_ms(),
        "model": shared.model_id,
        "active_slots": active,
        "max_slots": shared.max_active_slots,
        "waiting_count": waiting,
        "stored_contexts": stored,
        "context_window": shared.context_window,
        "replicas": [{
            "id": "glm53-tp4-0",
            "models": [shared.model_id],
            "active_slots": active,
            "max_slots": shared.max_active_slots,
            "waiting_count": waiting,
            "stored_contexts": stored,
            "overload": false
        }]
    })
}

fn ws_send_json(writer: &Arc<Mutex<TcpStream>>, v: &Value) -> bool {
    let txt = v.to_string();
    match writer.lock() {
        Ok(mut w) => write_ws_text(&mut *w, &txt).is_ok(),
        Err(_) => false,
    }
}

fn ws_send_oasp_deltas(
    writer: &Arc<Mutex<TcpStream>>,
    task_id: &str,
    seq: &mut u64,
    deltas: Vec<StreamDelta>,
    acc_reasoning: &mut String,
    acc_text: &mut String,
    acc_calls: &mut Vec<ParsedToolCall>,
) -> bool {
    for d in deltas {
        match d {
            StreamDelta::Reasoning(s) => {
                acc_reasoning.push_str(&s);
                *seq += 1;
                let frame = json!({
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "type": "task.delta",
                        "task_id": task_id,
                        "kind": "reasoning",
                        "delta": s,
                        "seq": *seq
                    }
                });
                if !ws_send_json(writer, &frame) {
                    return false;
                }
            }
            StreamDelta::Content(s) => {
                acc_text.push_str(&s);
                *seq += 1;
                let frame = json!({
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "type": "task.delta",
                        "task_id": task_id,
                        "kind": "text",
                        "delta": s,
                        "seq": *seq
                    }
                });
                if !ws_send_json(writer, &frame) {
                    return false;
                }
            }
            StreamDelta::ToolCallStart { index, id, name } => {
                let item_id = format!("fc_{task_id}_{index}");
                *seq += 1;
                let start_frame = json!({
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "type": "task.delta",
                        "task_id": task_id,
                        "kind": "tool_call_start",
                        "item": {
                            "type": "function_call",
                            "id": item_id,
                            "call_id": id,
                            "name": name,
                            "arguments": ""
                        },
                        "seq": *seq
                    }
                });
                if !ws_send_json(writer, &start_frame) {
                    return false;
                }
            }
            StreamDelta::ToolCallArgs { index, delta, .. } => {
                let item_id = format!("fc_{task_id}_{index}");
                *seq += 1;
                let args_frame = json!({
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "type": "task.delta",
                        "task_id": task_id,
                        "kind": "tool_call_args",
                        "item_id": item_id,
                        "delta": delta,
                        "seq": *seq
                    }
                });
                if !ws_send_json(writer, &args_frame) {
                    return false;
                }
            }
            StreamDelta::ToolCallComplete { call, .. } => {
                acc_calls.push(call);
            }
        }
    }
    true
}

fn handle_oasp_ws_connection(
    mut reader: BufReader<TcpStream>,
    raw_writer: TcpStream,
    shared: Arc<ServerShared>,
) {
    let writer = Arc::new(Mutex::new(raw_writer));
    let conn_cancels: Arc<Mutex<Vec<Arc<AtomicBool>>>> = Arc::new(Mutex::new(Vec::new()));
    // Per-connection dedup map: `(parent_ctx_id, prompt_hash) -> active cancel_flag`.
    // If a client times out and retries the exact same turn over the same persistent WS
    // before the previous attempt finished, immediately cancel the superseded duplicate!
    let conn_dedup: Arc<Mutex<HashMap<(Option<String>, u64), Arc<AtomicBool>>>> =
        Arc::new(Mutex::new(HashMap::new()));

    loop {
        let frame = match read_ws_message(&mut reader) {
            Ok(Some(f)) => f,
            Ok(None) | Err(_) => break,
        };
        match frame {
            WsFrame::Close => {
                if let Ok(mut w) = writer.lock() {
                    let _ = write_ws_close(&mut *w);
                }
                break;
            }
            WsFrame::Ping(payload) => {
                if let Ok(mut w) = writer.lock() {
                    let _ = write_ws_pong(&mut *w, &payload);
                }
            }
            WsFrame::Pong(_) => {}
            WsFrame::Text(txt) => {
                let v: Value = match serde_json::from_str(&txt) {
                    Ok(val) => val,
                    Err(e) => {
                        let _ = ws_send_json(
                            &writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": Value::Null,
                                "error": { "code": -32700, "message": format!("parse error: {e}") }
                            }),
                        );
                        continue;
                    }
                };
                let id_opt = v.get("id").cloned();
                let method = v.get("method").and_then(Value::as_str).unwrap_or("");
                let params = v.get("params").cloned().unwrap_or_else(|| json!({}));

                match method {
                    "oasp/hello" => {
                        if let Some(id) = id_opt {
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocol": OASP_PROTOCOL_VERSION,
                                    "engine_epoch_id": shared.engine_epoch_id,
                                    "principal_id": "local-default",
                                    "accepted_profiles": ["oasp.core.v1", "oasp.sched.v1"],
                                    "limits": {
                                        "replay_capacity_events": 128,
                                        "replay_ttl_ms": 300000,
                                        "idempotency_ttl_ms": 900000,
                                        "max_class": "interactive",
                                        "max_priority": 255
                                    },
                                    "models": [{
                                        "id": shared.model_id,
                                        "modality": "llm",
                                        "context_window": shared.context_window,
                                        "max_output_tokens": shared.max_output_tokens
                                    }]
                                }
                            });
                            let _ = ws_send_json(&writer, &resp);
                        }
                    }
                    "engine/state.get" => {
                        if let Some(id) = id_opt {
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": oasp_state_json(&shared)
                            });
                            let _ = ws_send_json(&writer, &resp);
                        }
                    }
                    "ctx.hint" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        let eta = params
                            .get("eta_ms")
                            .and_then(Value::as_u64)
                            .unwrap_or(60_000);
                        let state_str = params.get("state").and_then(Value::as_str).unwrap_or("");
                        let ttl = if state_str == "tool_wait" {
                            Some(eta.max(30_000))
                        } else {
                            None
                        };
                        if let Ok(mut store) = shared.oasp_ctxs.lock() {
                            let _ = store.set_pin(cid, ttl);
                        }
                        if let Some(id) = id_opt {
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "ok": true, "ctx_id": cid, "current_tier": "l1" }
                                }),
                            );
                        }
                    }
                    "ctx.pin" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        let ttl = params
                            .get("ttl_ms")
                            .and_then(Value::as_u64)
                            .unwrap_or(120_000);
                        let until = shared
                            .oasp_ctxs
                            .lock()
                            .ok()
                            .and_then(|mut s| s.set_pin(cid, Some(ttl)));
                        if let Some(id) = id_opt {
                            if let Some(u) = until {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": { "ok": true, "ctx_id": cid, "pinned_until_ms": u, "tier": "l1" }
                                    }),
                                );
                            } else {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": { "code": -32010, "message": format!("context '{cid}' not found") }
                                    }),
                                );
                            }
                        }
                    }
                    "ctx.unpin" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        if let Ok(mut store) = shared.oasp_ctxs.lock() {
                            let _ = store.set_pin(cid, None);
                        }
                        if let Some(id) = id_opt {
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "ok": true, "ctx_id": cid }
                                }),
                            );
                        }
                    }
                    "ctx.drop" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        let removed = shared
                            .oasp_ctxs
                            .lock()
                            .map(|mut s| s.remove(cid))
                            .unwrap_or(false);
                        if let Some(id) = id_opt {
                            let dropped_ids: Vec<&str> = if removed { vec![cid] } else { vec![] };
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "deleted": removed,
                                        "dropped_ids": dropped_ids,
                                        "freed_tokens_est": 0
                                    }
                                }),
                            );
                        }
                    }
                    "ctx.inspect" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        let found = shared.oasp_ctxs.lock().ok().and_then(|mut s| s.get(cid));
                        if let Some(id) = id_opt {
                            if let Some(c) = found {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "ctx_id": c.ctx_id,
                                            "parent_ctx_id": c.parent_ctx_id,
                                            "token_count": c.token_count,
                                            "tier": "l1",
                                            "pinned_until_ms": c.pinned_until_ms
                                        }
                                    }),
                                );
                            } else {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": { "code": -32010, "message": format!("context '{cid}' not found") }
                                    }),
                                );
                            }
                        }
                    }
                    "ctx.fork" => {
                        let pid = params
                            .get("parent_ctx_id")
                            .or_else(|| params.get("ctx_id"))
                            .and_then(Value::as_str);
                        let new_cid = format!("ctx_{}", CTX_COUNTER.fetch_add(1, Ordering::Relaxed));
                        let base = if let Some(p) = pid {
                            match shared.oasp_ctxs.lock().ok().and_then(|mut s| s.get(p)) {
                                Some(c) => Some(c),
                                None => {
                                    if let Some(id) = id_opt {
                                        let _ = ws_send_json(
                                            &writer,
                                            &json!({
                                                "jsonrpc": "2.0",
                                                "id": id,
                                                "error": { "code": -32010, "message": format!("parent context '{p}' not found") }
                                            }),
                                        );
                                    }
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        let mut msgs = base.as_ref().map(|b| b.messages.clone()).unwrap_or_default();
                        if msgs.is_empty() {
                            if let Some(inst) = params.get("instructions").and_then(Value::as_str) {
                                if !inst.is_empty() {
                                    msgs.push(ChatMessage::text("system", inst));
                                }
                            }
                        }
                        append_oasp_delta_items(&mut msgs, params.get("delta"));
                        let stored = OaspStoredCtx {
                            ctx_id: new_cid.clone(),
                            parent_ctx_id: pid.map(|s| s.to_string()),
                            messages: msgs,
                            tools: base.as_ref().and_then(|b| b.tools.clone()),
                            reasoning_effort: base.as_ref().and_then(|b| b.reasoning_effort.clone()),
                            token_count: base.as_ref().map(|b| b.token_count).unwrap_or(0),
                            pinned_until_ms: None,
                            last_used_ms: unix_ms(),
                        };
                        if let Ok(mut store) = shared.oasp_ctxs.lock() {
                            store.insert(stored);
                        }
                        if let Some(id) = id_opt {
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "ctx_id": new_cid, "tier": "l1" }
                                }),
                            );
                        }
                    }
                    "task.cancel" => {
                        let tid = params.get("task_id").and_then(Value::as_str).unwrap_or("");
                        let mut found = false;
                        if let Ok(map) = shared.task_cancels.lock() {
                            if let Some(flag) = map.get(tid) {
                                flag.store(true, Ordering::Relaxed);
                                found = true;
                            }
                        }
                        if let Some(id) = id_opt {
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "task_id": tid, "cancelled": found }
                                }),
                            );
                        }
                    }
                    "task.submit" => {
                        let parent_ctx_id = params
                            .get("ctx_id")
                            .and_then(Value::as_str)
                            .map(|s| s.to_string());
                        let gen_obj = params.get("generation");
                        let tools_from_req: Option<Vec<Value>> = gen_obj
                            .and_then(|g| g.get("tools"))
                            .and_then(Value::as_array)
                            .filter(|a| !a.is_empty())
                            .cloned();
                        let effort_from_req: Option<String> = gen_obj
                            .and_then(|g| g.get("reasoning_effort"))
                            .and_then(Value::as_str)
                            .map(|s| s.to_string());

                        let (mut messages, tools_opt, reasoning_effort) = if let Some(ref pid) =
                            parent_ctx_id
                        {
                            match shared.oasp_ctxs.lock().ok().and_then(|mut s| s.get(pid)) {
                                Some(parent) => (
                                    parent.messages,
                                    tools_from_req.or(parent.tools),
                                    effort_from_req.or(parent.reasoning_effort),
                                ),
                                None => {
                                    if let Some(id) = id_opt {
                                        let _ = ws_send_json(
                                            &writer,
                                            &json!({
                                                "jsonrpc": "2.0",
                                                "id": id,
                                                "error": { "code": -32010, "message": format!("context '{pid}' not found") }
                                            }),
                                        );
                                    }
                                    continue;
                                }
                            }
                        } else {
                            let mut ms = Vec::new();
                            if let Some(inst) = params.get("instructions").and_then(Value::as_str) {
                                if !inst.is_empty() {
                                    ms.push(ChatMessage::text("system", inst));
                                }
                            }
                            (ms, tools_from_req, effort_from_req)
                        };

                        append_oasp_delta_items(&mut messages, params.get("delta"));

                        let rendered = shared.chat.render_chat(
                            &messages,
                            tools_opt.as_deref(),
                            reasoning_effort.as_deref(),
                            false,
                        );
                        let starts_in_think = !matches!(
                            reasoning_effort
                                .as_deref()
                                .map(|s| s.to_ascii_lowercase())
                                .as_deref(),
                            Some("none") | Some("off")
                        );
                        // Pure-CPU multimodal image decode & resize on WS handler thread (zero Metal ops!)
                        let raw_images = match extract_image_bytes(&messages) {
                            Ok(v) => v,
                            Err(e) => {
                                if let Some(id) = id_opt {
                                    let _ = ws_send_json(
                                        &writer,
                                        &json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "error": { "code": -32602, "message": e }
                                        }),
                                    );
                                }
                                continue;
                            }
                        };
                        if !raw_images.is_empty() && !shared.has_vision {
                            if let Some(id) = id_opt {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": { "code": -32602, "message": "vision tower not loaded on this server instance" }
                                    }),
                                );
                            }
                            continue;
                        }
                        let mut preprocessed_images = Vec::with_capacity(raw_images.len());
                        let mut vis_tok_counts = Vec::with_capacity(raw_images.len());
                        let mut img_err: Option<String> = None;
                        for img_bytes in &raw_images {
                            match decode_and_resize_image_cpu(img_bytes, &shared.image_processor) {
                                Ok(pre) => {
                                    vis_tok_counts.push(
                                        pre.merged_token_count(shared.image_processor.merge_size),
                                    );
                                    preprocessed_images.push(pre);
                                }
                                Err(e) => {
                                    img_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(e) = img_err {
                            if let Some(id) = id_opt {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": { "code": -32602, "message": e }
                                    }),
                                );
                            }
                            continue;
                        }

                        let raw_prompt_ids = match shared.chat.encode(&rendered, false) {
                            Ok(ids) => ids,
                            Err(e) => {
                                if let Some(id) = id_opt {
                                    let _ = ws_send_json(
                                        &writer,
                                        &json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "error": { "code": -32603, "message": e }
                                        }),
                                    );
                                }
                                continue;
                            }
                        };
                        let prompt_ids = if vis_tok_counts.is_empty() {
                            raw_prompt_ids
                        } else {
                            shared.chat.expand_image_tokens(
                                &raw_prompt_ids,
                                shared.image_token_id,
                                &vis_tok_counts,
                            )
                        };
                        let prompt_len = prompt_ids.len();
                        if prompt_len == 0 || prompt_len >= shared.context_window {
                            if let Some(id) = id_opt {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": {
                                            "code": -32022,
                                            "message": format!("context_window_exceeded: prompt_len={prompt_len} >= {}", shared.context_window)
                                        }
                                    }),
                                );
                            }
                            continue;
                        }

                        let req_max_tokens = gen_obj
                            .and_then(|g| g.get("max_output_tokens"))
                            .and_then(Value::as_u64)
                            .map(|x| x as usize)
                            .unwrap_or_else(|| shared.max_output_tokens.unwrap_or(16384));
                        let max_tokens = req_max_tokens
                            .min(shared.context_window - prompt_len)
                            .max(1);

                        let sched_class = params
                            .pointer("/schedule/class")
                            .and_then(Value::as_str)
                            .unwrap_or("agent")
                            .to_string();
                        let sched_prio = params
                            .pointer("/schedule/priority")
                            .and_then(Value::as_u64)
                            .unwrap_or(140)
                            .min(255) as u8;

                        let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
                        let task_id = format!("tsk_{}", TASK_COUNTER.fetch_add(1, Ordering::Relaxed));
                        let out_ctx_id =
                            format!("ctx_{}", CTX_COUNTER.fetch_add(1, Ordering::Relaxed));
                        let arg_types = extract_tool_arg_types(tools_opt.as_deref());
                        let cancel_flag = Arc::new(AtomicBool::new(false));
                        let mut hasher = DefaultHasher::new();
                        prompt_ids.hash(&mut hasher);
                        let dedup_key = (parent_ctx_id.clone(), hasher.finish());
                        if let Ok(mut dmap) = conn_dedup.lock() {
                            if let Some(prev_flag) =
                                dmap.insert(dedup_key.clone(), Arc::clone(&cancel_flag))
                            {
                                prev_flag.store(true, Ordering::Relaxed);
                                eprintln!(
                                    "[oasp #{req_num} {task_id}] SUPERSEDED duplicate retry on same WS (prompt={prompt_len})"
                                );
                            }
                        }
                        if let Ok(mut map) = shared.task_cancels.lock() {
                            map.insert(task_id.clone(), Arc::clone(&cancel_flag));
                        }
                        if let Ok(mut vec) = conn_cancels.lock() {
                            vec.push(Arc::clone(&cancel_flag));
                        }

                        let (etx, erx) = mpsc::channel::<StreamEvent>();
                        shared.waiting_count.fetch_add(1, Ordering::Relaxed);
                        if shared
                            .tx
                            .send(PendingReq {
                                prompt_ids,
                                images: preprocessed_images,
                                max_tokens,
                                spec_k: shared.default_spec_k,
                                parent_ctx_id: parent_ctx_id.clone(),
                                out_ctx_id: Some(out_ctx_id.clone()),
                                tx: etx,
                                cancelled: Arc::clone(&cancel_flag),
                            })
                            .is_err()
                        {
                            shared.waiting_count.fetch_sub(1, Ordering::Relaxed);
                            if let Ok(mut map) = shared.task_cancels.lock() {
                                map.remove(&task_id);
                            }
                            if let Some(id) = id_opt {
                                let _ = ws_send_json(
                                    &writer,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": { "code": -32603, "message": "scheduler closed" }
                                    }),
                                );
                            }
                            continue;
                        }

                        if let Some(id) = id_opt {
                            let ack = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "task_id": task_id,
                                    "state": "queued",
                                    "deduplicated": false,
                                    "effective_schedule": {
                                        "class": sched_class,
                                        "priority": sched_prio,
                                        "preemptible": false,
                                        "clamped": false
                                    }
                                }
                            });
                            if !ws_send_json(&writer, &ack) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                break;
                            }
                        }

                        let writer_c = Arc::clone(&writer);
                        let shared_c = Arc::clone(&shared);
                        let cancel_c = Arc::clone(&cancel_flag);
                        let dedup_c = Arc::clone(&conn_dedup);
                        let dedup_key_c = dedup_key;
                        let parent_label = parent_ctx_id
                            .clone()
                            .unwrap_or_else(|| "root".to_string());
                        thread::spawn(move || {
                            let mut parser = Glm54StreamParser::new(
                                starts_in_think,
                                arg_types,
                                format!("oasp_{req_num}"),
                            );
                            let mut all_ids: Vec<i32> = Vec::with_capacity(max_tokens.min(4096));
                            let mut emitted_bytes = 0usize;
                            let mut seq: u64 = 0;
                            let mut acc_reasoning = String::new();
                            let mut acc_text = String::new();
                            let mut acc_calls: Vec<ParsedToolCall> = Vec::new();
                            let mut ws_alive = true;

                            while let Ok(ev) = erx.recv() {
                                match ev {
                                    StreamEvent::Tokens(batch) => {
                                        all_ids.extend_from_slice(&batch);
                                        if !ws_alive {
                                            continue;
                                        }
                                        if let Ok(full) = shared_c.chat.decode(&all_ids, true) {
                                            if !full.ends_with('\u{FFFD}')
                                                && full.len() > emitted_bytes
                                            {
                                                let piece = &full[emitted_bytes..];
                                                emitted_bytes = full.len();
                                                let deltas = parser.push(piece);
                                                if !ws_send_oasp_deltas(
                                                    &writer_c,
                                                    &task_id,
                                                    &mut seq,
                                                    deltas,
                                                    &mut acc_reasoning,
                                                    &mut acc_text,
                                                    &mut acc_calls,
                                                ) {
                                                    ws_alive = false;
                                                    cancel_c.store(true, Ordering::Relaxed);
                                                }
                                            }
                                        }
                                    }
                                    StreamEvent::Cancelled => {
                                        if ws_alive {
                                            seq += 1;
                                            let cancel_frame = json!({
                                                "jsonrpc": "2.0",
                                                "method": "task/event",
                                                "params": {
                                                    "type": "task.cancelled",
                                                    "task_id": task_id,
                                                    "seq": seq,
                                                    "reason": "cancelled"
                                                }
                                            });
                                            let _ = ws_send_json(&writer_c, &cancel_frame);
                                        }
                                        eprintln!("[oasp #{req_num} {task_id}] CANCELLED ({parent_label})");
                                        break;
                                    }
                                    StreamEvent::Done(res) => {
                                        match res {
                                            Ok(st) => {
                                                if let Ok(full) =
                                                    shared_c.chat.decode(&all_ids, true)
                                                {
                                                    if full.len() > emitted_bytes {
                                                        let deltas =
                                                            parser.push(&full[emitted_bytes..]);
                                                        if ws_alive {
                                                            ws_alive = ws_send_oasp_deltas(
                                                                &writer_c,
                                                                &task_id,
                                                                &mut seq,
                                                                deltas,
                                                                &mut acc_reasoning,
                                                                &mut acc_text,
                                                                &mut acc_calls,
                                                            );
                                                        }
                                                    }
                                                }
                                                let tail = parser.finish();
                                                if ws_alive {
                                                    ws_alive = ws_send_oasp_deltas(
                                                        &writer_c,
                                                        &task_id,
                                                        &mut seq,
                                                        tail,
                                                        &mut acc_reasoning,
                                                        &mut acc_text,
                                                        &mut acc_calls,
                                                    );
                                                }

                                                let hit_max_tokens = !st.hit_eos
                                                    && st.generated_tokens >= max_tokens
                                                    && acc_calls.is_empty();
                                                let status_str = if hit_max_tokens {
                                                    "incomplete"
                                                } else {
                                                    "completed"
                                                };

                                                let emitted_ctx = if hit_max_tokens {
                                                    Value::Null
                                                } else {
                                                    let mut next_msgs = messages;
                                                    let tc_values: Option<Vec<Value>> =
                                                        if acc_calls.is_empty() {
                                                            None
                                                        } else {
                                                            Some(
                                                                acc_calls
                                                                    .iter()
                                                                    .map(tool_call_to_openai_json)
                                                                    .collect(),
                                                            )
                                                        };
                                                    next_msgs.push(ChatMessage {
                                                        role: "assistant".into(),
                                                        content: Some(Value::String(
                                                            acc_text.clone(),
                                                        )),
                                                        reasoning_content: if acc_reasoning
                                                            .is_empty()
                                                        {
                                                            None
                                                        } else {
                                                            Some(acc_reasoning.clone())
                                                        },
                                                        tool_calls: tc_values,
                                                        tool_call_id: None,
                                                        name: None,
                                                    });
                                                    if let Ok(mut store) =
                                                        shared_c.oasp_ctxs.lock()
                                                    {
                                                        store.insert(OaspStoredCtx {
                                                            ctx_id: out_ctx_id.clone(),
                                                            parent_ctx_id: parent_ctx_id.clone(),
                                                            messages: next_msgs,
                                                            tools: tools_opt.clone(),
                                                            reasoning_effort: reasoning_effort
                                                                .clone(),
                                                            token_count: prompt_len
                                                                + st.generated_tokens,
                                                            pinned_until_ms: None,
                                                            last_used_ms: unix_ms(),
                                                        });
                                                    }
                                                    Value::String(out_ctx_id.clone())
                                                };

                                                let mut output_items: Vec<Value> = Vec::new();
                                                if !acc_text.is_empty() {
                                                    output_items.push(json!({
                                                        "type": "message",
                                                        "role": "assistant",
                                                        "content": [{
                                                            "type": "output_text",
                                                            "text": acc_text
                                                        }]
                                                    }));
                                                }
                                                for (idx, tc) in acc_calls.iter().enumerate() {
                                                    output_items.push(json!({
                                                        "type": "function_call",
                                                        "id": format!("fc_{task_id}_{idx}"),
                                                        "call_id": tc.id,
                                                        "name": tc.name,
                                                        "arguments": tc.arguments
                                                    }));
                                                }

                                                if ws_alive {
                                                    seq += 1;
                                                    let mut done_params = json!({
                                                        "type": "task.completed",
                                                        "task_id": task_id,
                                                        "seq": seq,
                                                        "status": status_str,
                                                        "output_ctx_id": emitted_ctx,
                                                        "output": output_items,
                                                        "usage": oasp_usage_json(
                                                            prompt_len,
                                                            st.cached_prompt_tokens,
                                                            st.generated_tokens
                                                        )
                                                    });
                                                    if hit_max_tokens {
                                                        done_params["incomplete_details"] = json!({
                                                            "reason": "max_output_tokens"
                                                        });
                                                    }
                                                    let done_frame = json!({
                                                        "jsonrpc": "2.0",
                                                        "method": "task/event",
                                                        "params": done_params
                                                    });
                                                    let _ = ws_send_json(&writer_c, &done_frame);
                                                }

                                                let inc_tag = if hit_max_tokens {
                                                    " [INCOMPLETE:max_tokens]"
                                                } else {
                                                    ""
                                                };
                                                eprintln!(
                                                    "[oasp #{req_num} {task_id}] {parent_label}->{out_ctx_id} prompt={prompt_len} (hit={}, {:.0}%) gen={} (tools={}){inc_tag} pp={:.0}t/s tg={:.1}t/s accept={:.2}",
                                                    st.cached_prompt_tokens,
                                                    (st.cached_prompt_tokens as f64 * 100.0)
                                                        / (prompt_len as f64),
                                                    st.generated_tokens,
                                                    acc_calls.len(),
                                                    st.prefill_tps(),
                                                    st.decode_tps(),
                                                    st.mean_accept_len()
                                                );
                                            }
                                            Err(e) => {
                                                if ws_alive {
                                                    seq += 1;
                                                    let fail_frame = json!({
                                                        "jsonrpc": "2.0",
                                                        "method": "task/event",
                                                        "params": {
                                                            "type": "task.failed",
                                                            "task_id": task_id,
                                                            "seq": seq,
                                                            "message": e
                                                        }
                                                    });
                                                    let _ = ws_send_json(&writer_c, &fail_frame);
                                                }
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                            if let Ok(mut map) = shared_c.task_cancels.lock() {
                                map.remove(&task_id);
                            }
                            if let Ok(mut dmap) = dedup_c.lock() {
                                if dmap
                                    .get(&dedup_key_c)
                                    .map_or(false, |f| Arc::ptr_eq(f, &cancel_c))
                                {
                                    dmap.remove(&dedup_key_c);
                                }
                            }
                        });
                    }
                    other => {
                        if let Some(id) = id_opt {
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": -32601, "message": format!("method not found: {other}") }
                                }),
                            );
                        }
                    }
                }
            }
        }
    }

    // WebSocket closed: cancel any still-queued or in-flight tasks from this connection!
    if let Ok(vec) = conn_cancels.lock() {
        for flag in vec.iter() {
            flag.store(true, Ordering::Relaxed);
        }
    };
}

fn handle_http_client(mut stream: TcpStream, shared: Arc<ServerShared>) {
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
    let (path, query) = match parts[1].split_once('?') {
        Some((p, q)) => (p, (!q.is_empty()).then_some(q)),
        None => (parts[1], None),
    };

    let mut content_len: usize = 0;
    let mut is_chunked = false;
    let mut expect_100 = false;
    let mut ws_key: Option<String> = None;
    let mut is_ws_upgrade = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line == "\r\n" || line == "\n" || line.is_empty()
        {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("expect")
                && v.to_ascii_lowercase().contains("100-continue")
            {
                expect_100 = true;
            } else if k.eq_ignore_ascii_case("upgrade")
                && v.to_ascii_lowercase().contains("websocket")
            {
                is_ws_upgrade = true;
            } else if k.eq_ignore_ascii_case("sec-websocket-key") {
                ws_key = Some(v.trim().to_string());
            }
        }
    }

    if method == "GET" && (path == "/v1/oasp/ws" || path == "/oasp/ws") {
        if let (true, Some(key)) = (is_ws_upgrade, ws_key) {
            let accept = ws_accept_key(&key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            );
            if stream.write_all(resp.as_bytes()).is_ok() && stream.flush().is_ok() {
                handle_oasp_ws_connection(reader, stream, shared);
            }
            return;
        }
        write_http(
            &mut stream,
            "426 Upgrade Required",
            "application/json",
            r#"{"error":{"message":"expected WebSocket upgrade for /v1/oasp/ws"}}"#,
        );
        return;
    }

    if expect_100 {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let body_bytes = if is_chunked {
        match read_chunked_body(&mut reader) {
            Ok(b) => b,
            Err(e) => {
                write_http(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    &json!({"error": format!("chunked read failed: {e}")}).to_string(),
                );
                return;
            }
        }
    } else {
        let mut buf = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut buf).is_err() {
            write_http(
                &mut stream,
                "400 Bad Request",
                "application/json",
                r#"{"error":"incomplete body"}"#,
            );
            return;
        }
        buf
    };

    match (method, path) {
        ("GET", "/health") => {
            write_http(&mut stream, "200 OK", "application/json", r#"{"status":"ok"}"#);
        }
        ("GET", "/readyz") => {
            write_http(
                &mut stream,
                "200 OK",
                "application/json",
                r#"{"status":"ready","loaded":true}"#,
            );
        }
        ("GET", "/v1/oasp/state") | ("GET", "/oasp/state") => {
            let payload = oasp_state_json(&shared).to_string();
            write_http(&mut stream, "200 OK", "application/json", &payload);
        }
        ("GET", "/v1/oasp/kv/stats") | ("GET", "/oasp/kv/stats") => {
            let payload = json!({
                "model": shared.model_id,
                "context_window": shared.context_window,
                "active_kv": ominix_ops::active_kv::active_kv_stats_json(),
                "l2_nvme": shared.cold_store.as_ref().map(|s| s.stats_json()),
                "anchors_count": shared.anchor_registry.len(),
            })
            .to_string();
            write_http(&mut stream, "200 OK", "application/json", &payload);
        }
        ("GET", "/v1/oasp/anchors") | ("GET", "/oasp/anchors") => {
            let ctx_filter = query.and_then(|q| {
                q.split('&')
                    .find_map(|p| p.split_once('=').filter(|(k, v)| *k == "ctx_id" && !v.is_empty()).map(|(_, v)| v))
            });
            let payload = json!({ "anchors": shared.anchor_registry.list(ctx_filter) }).to_string();
            write_http(&mut stream, "200 OK", "application/json", &payload);
        }
        ("POST", "/v1/oasp/anchor/prefetch") | ("POST", "/oasp/anchor/prefetch") => {
            let t0 = std::time::Instant::now();
            let v: Value = match serde_json::from_slice(&body_bytes) {
                Ok(val) => val,
                Err(e) => {
                    write_http(&mut stream, "400 Bad Request", "application/json", &json!({"ok": false, "error": {"message": format!("invalid json: {e}")}}).to_string());
                    return;
                }
            };
            let Some(bid) = v.get("boundary_id").or_else(|| v.get("anchor_id")).and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                write_http(&mut stream, "400 Bad Request", "application/json", r#"{"ok":false,"error":{"message":"Provide 'boundary_id'"}}"#);
                return;
            };
            let Some(entry) = shared.anchor_registry.get(bid) else {
                write_http(&mut stream, "404 Not Found", "application/json", &json!({"ok": false, "error": {"message": format!("anchor '{bid}' not found")}}).to_string());
                return;
            };
            let cid = entry.record.ctx_id.clone().unwrap_or_else(|| bid.to_string());
            let (hydrated_tokens, tier) = if let Some(ref cs) = shared.cold_store {
                if let Some((_h, matched)) = cs.best_match(&entry.token_ids, 128) {
                    (matched, "ssd")
                } else {
                    (entry.record.aligned_tokens as usize, "l1")
                }
            } else {
                (entry.record.aligned_tokens as usize, "l1")
            };
            let payload = json!({
                "ok": true,
                "boundary_id": bid,
                "ctx_id": cid,
                "hydrated_chunks": hydrated_tokens / 128,
                "hydrated_tokens": hydrated_tokens,
                "tier": tier,
                "elapsed_ms": t0.elapsed().as_millis() as u64
            })
            .to_string();
            write_http(&mut stream, "200 OK", "application/json", &payload);
        }
        ("POST", "/v1/oasp/anchor/drop") | ("POST", "/oasp/anchor/drop") => {
            let v: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
            let bid = v.get("boundary_id").or_else(|| v.get("anchor_id")).and_then(Value::as_str).unwrap_or("");
            let deleted = !bid.is_empty() && shared.anchor_registry.remove(bid).is_some();
            write_http(&mut stream, "200 OK", "application/json", &json!({"ok": true, "deleted": deleted, "boundary_id": bid}).to_string());
        }
        ("DELETE", p) if p.starts_with("/v1/oasp/anchor/") || p.starts_with("/oasp/anchor/") => {
            let bid = p.strip_prefix("/v1/oasp/anchor/").or_else(|| p.strip_prefix("/oasp/anchor/")).unwrap_or("");
            let deleted = !bid.is_empty() && shared.anchor_registry.remove(bid).is_some();
            write_http(&mut stream, "200 OK", "application/json", &json!({"ok": true, "deleted": deleted, "boundary_id": bid}).to_string());
        }
        ("GET", "/models") | ("GET", "/v1/models") => {
            let in_mods = if shared.has_vision {
                json!(["text", "image"])
            } else {
                json!(["text"])
            };
            let mut item = json!({
                "id": shared.model_id,
                "object": "model",
                "created": unix_secs(),
                "owned_by": "zai-org",
                "name": shared.model_id,
                "loaded": true,
                "context_window": shared.context_window,
                "max_model_len": shared.context_window,
                "input_modalities": in_mods,
                "output_modalities": ["text"],
            });
            if let Some(mot) = shared.max_output_tokens {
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
                        &json!({"error": {"message": format!("invalid json: {e}"), "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            };
            let messages: Vec<ChatMessage> = match v.get("messages") {
                Some(m) => match serde_json::from_value(m.clone()) {
                    Ok(ms) => ms,
                    Err(e) => {
                        write_http(
                            &mut stream,
                            "400 Bad Request",
                            "application/json",
                            &json!({"error": {"message": format!("invalid messages: {e}"), "type": "invalid_request_error"}}).to_string(),
                        );
                        return;
                    }
                },
                None => {
                    write_http(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        r#"{"error":{"message":"missing messages","type":"invalid_request_error"}}"#,
                    );
                    return;
                }
            };
            let resp_model = v
                .get("model")
                .and_then(|x| x.as_str())
                .unwrap_or(&shared.model_id)
                .to_string();
            let tools_opt: Option<Vec<Value>> = v
                .get("tools")
                .and_then(|x| x.as_array())
                .filter(|a| !a.is_empty())
                .cloned();
            let arg_types: ToolArgTypes = extract_tool_arg_types(tools_opt.as_deref());

            let reasoning_effort: Option<String> = v
                .get("reasoning_effort")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .or_else(|| {
                    if v.get("enable_thinking").and_then(|x| x.as_bool()) == Some(false) {
                        Some("none".to_string())
                    } else {
                        None
                    }
                });
            let clear_thinking = v
                .get("clear_thinking")
                .and_then(|x| x.as_bool())
                .or_else(|| {
                    v.get("chat_template_kwargs")
                        .and_then(|k| k.get("clear_thinking"))
                        .and_then(|x| x.as_bool())
                })
                .unwrap_or(false);
            let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
            let spec_k = v
                .get("spec_k")
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(shared.default_spec_k);

            let rendered = shared.chat.render_chat(
                &messages,
                tools_opt.as_deref(),
                reasoning_effort.as_deref(),
                clear_thinking,
            );
            let starts_in_think = !matches!(
                reasoning_effort
                    .as_deref()
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref(),
                Some("none") | Some("off")
            );
            // Pure-CPU multimodal image decode & resize on HTTP handler thread (zero MLX Metal ops!)
            let raw_images = match extract_image_bytes(&messages) {
                Ok(v) => v,
                Err(e) => {
                    write_http(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            };
            if !raw_images.is_empty() && !shared.has_vision {
                write_http(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    r#"{"error":{"message":"vision tower not loaded on this server instance","type":"invalid_request_error"}}"#,
                );
                return;
            }
            let mut preprocessed_images = Vec::with_capacity(raw_images.len());
            let mut vis_tok_counts = Vec::with_capacity(raw_images.len());
            for img_bytes in &raw_images {
                match decode_and_resize_image_cpu(img_bytes, &shared.image_processor) {
                    Ok(pre) => {
                        vis_tok_counts.push(pre.merged_token_count(shared.image_processor.merge_size));
                        preprocessed_images.push(pre);
                    }
                    Err(e) => {
                        write_http(
                            &mut stream,
                            "400 Bad Request",
                            "application/json",
                            &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                        );
                        return;
                    }
                }
            }

            let raw_prompt_ids = match shared.chat.encode(&rendered, false) {
                Ok(ids) => ids,
                Err(e) => {
                    write_http(
                        &mut stream,
                        "500 Internal Server Error",
                        "application/json",
                        &json!({"error": {"message": e}}).to_string(),
                    );
                    return;
                }
            };
            let prompt_ids = if vis_tok_counts.is_empty() {
                raw_prompt_ids
            } else {
                shared
                    .chat
                    .expand_image_tokens(&raw_prompt_ids, shared.image_token_id, &vis_tok_counts)
            };
            let prompt_len = prompt_ids.len();
            if prompt_len == 0 || prompt_len >= shared.context_window {
                write_http(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    &json!({"error": {"message": format!("prompt length {prompt_len} exceeds context_window {}", shared.context_window), "type": "invalid_request_error"}}).to_string(),
                );
                return;
            }
            let req_max_tokens = v
                .get("max_completion_tokens")
                .or_else(|| v.get("max_tokens"))
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or_else(|| shared.max_output_tokens.unwrap_or(16384));
            let max_tokens = req_max_tokens
                .min(shared.context_window - prompt_len)
                .max(1);

            let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let created = unix_secs();
            let cmpl_id = format!("chatcmpl-glm54-{created}-{req_num}");
            let req_tag = format!("glm54_{req_num}");
            let (explicit_specs, semantic_auto) = oasp_semantic::parse_request_semantics(&v);
            let sem_plan = oasp_semantic::plan_request_semantics(
                Some(&cmpl_id),
                &prompt_ids,
                128,
                16,
                None,
                &explicit_specs,
                &semantic_auto,
                &shared.semantic_vocab,
                0,
            );
            let prompt_for_sem = prompt_ids.clone();
            let cancel_flag = Arc::new(AtomicBool::new(false));

            let (etx, erx) = mpsc::channel::<StreamEvent>();
            shared.waiting_count.fetch_add(1, Ordering::Relaxed);
            if shared
                .tx
                .send(PendingReq {
                    prompt_ids,
                    images: preprocessed_images,
                    max_tokens,
                    spec_k,
                    parent_ctx_id: None,
                    out_ctx_id: None,
                    tx: etx,
                    cancelled: Arc::clone(&cancel_flag),
                })
                .is_err()
            {
                shared.waiting_count.fetch_sub(1, Ordering::Relaxed);
                write_http(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    r#"{"error":{"message":"scheduler closed"}}"#,
                );
                return;
            }

            if is_stream {
                let mut alive = write_sse_headers(&mut stream);
                if alive {
                    let init_chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": resp_model,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant" },
                            "finish_reason": null
                        }]
                    });
                    if !write_sse_json(&mut stream, &init_chunk) {
                        alive = false;
                        cancel_flag.store(true, Ordering::Relaxed);
                    }
                }
                let mut parser = Glm54StreamParser::new(starts_in_think, arg_types, req_tag);
                let mut all_ids: Vec<i32> = Vec::with_capacity(max_tokens.min(4096));
                let mut emitted_bytes = 0usize;

                while let Ok(ev) = erx.recv() {
                    match ev {
                        StreamEvent::Tokens(batch) => {
                            all_ids.extend_from_slice(&batch);
                            if !alive {
                                continue;
                            }
                            if let Ok(full) = shared.chat.decode(&all_ids, true) {
                                if !full.ends_with('\u{FFFD}') && full.len() > emitted_bytes {
                                    let piece = &full[emitted_bytes..];
                                    emitted_bytes = full.len();
                                    let deltas = parser.push(piece);
                                    emit_sse_deltas(
                                        &mut stream,
                                        &mut alive,
                                        &cmpl_id,
                                        created,
                                        &resp_model,
                                        deltas,
                                    );
                                    if !alive {
                                        cancel_flag.store(true, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        StreamEvent::Cancelled => break,
                        StreamEvent::Done(res) => {
                            if let Ok(st) = res {
                                if alive {
                                    if let Ok(full) = shared.chat.decode(&all_ids, true) {
                                        if full.len() > emitted_bytes {
                                            let deltas = parser.push(&full[emitted_bytes..]);
                                            emit_sse_deltas(
                                                &mut stream,
                                                &mut alive,
                                                &cmpl_id,
                                                created,
                                                &resp_model,
                                                deltas,
                                            );
                                        }
                                    }
                                    let tail = parser.finish();
                                    emit_sse_deltas(
                                        &mut stream,
                                        &mut alive,
                                        &cmpl_id,
                                        created,
                                        &resp_model,
                                        tail,
                                    );
                                }
                                let finish_reason = if parser.tool_call_count() > 0 {
                                    "tool_calls"
                                } else if !st.hit_eos && st.generated_tokens >= max_tokens {
                                    "length"
                                } else {
                                    "stop"
                                };
                                if alive {
                                    let stop_chunk = json!({
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": resp_model,
                                        "choices": [{
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": finish_reason
                                        }]
                                    });
                                    let _ = write_sse_json(&mut stream, &stop_chunk);
                                    let mut u = usage_json(
                                        prompt_len,
                                        st.cached_prompt_tokens,
                                        st.generated_tokens
                                    );
                                    let cp = oasp_semantic::build_checkpoint_report(
                                        prompt_len,
                                        st.cached_prompt_tokens,
                                        &sem_plan.anchors,
                                    );
                                    if !cp.anchors.is_empty() || cp.restored_boundary_id.is_some() {
                                        u["semantic_checkpoint"] = serde_json::to_value(&cp).unwrap_or(Value::Null);
                                    }
                                    shared.anchor_registry.record_anchors(&cmpl_id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                                    let usage_chunk = json!({
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": resp_model,
                                        "choices": [],
                                        "usage": u
                                    });
                                    let _ = write_sse_json(&mut stream, &usage_chunk);
                                    write_sse_done(&mut stream);
                                }
                            } else if alive {
                                write_sse_done(&mut stream);
                            }
                            break;
                        }
                    }
                }
            } else {
                let mut final_res: Option<Result<GenStats, String>> = None;
                while let Ok(ev) = erx.recv() {
                    match ev {
                        StreamEvent::Done(res) => {
                            final_res = Some(res);
                            break;
                        }
                        StreamEvent::Cancelled => break,
                        StreamEvent::Tokens(_) => {}
                    }
                }
                match final_res {
                    Some(Ok(st)) => {
                        let raw = shared.chat.decode(&st.tokens, true).unwrap_or_default();
                        let parsed = parse_glm54_output(&raw, starts_in_think, &arg_types, &req_tag);
                        let finish_reason = if !parsed.tool_calls.is_empty() {
                            "tool_calls"
                        } else if !st.hit_eos && st.generated_tokens >= max_tokens {
                            "length"
                        } else {
                            "stop"
                        };
                        let mut msg = json!({
                            "role": "assistant",
                            "content": if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
                                Value::Null
                            } else {
                                Value::String(parsed.content.clone())
                            }
                        });
                        if let Some(ref rc) = parsed.reasoning_content {
                            msg["reasoning_content"] = json!(rc);
                        }
                        if !parsed.tool_calls.is_empty() {
                            let tc_json: Vec<Value> = parsed
                                .tool_calls
                                .iter()
                                .map(tool_call_to_openai_json)
                                .collect();
                            msg["tool_calls"] = Value::Array(tc_json);
                        }
                        let mut u = usage_json(
                            prompt_len,
                            st.cached_prompt_tokens,
                            st.generated_tokens
                        );
                        let cp = oasp_semantic::build_checkpoint_report(
                            prompt_len,
                            st.cached_prompt_tokens,
                            &sem_plan.anchors,
                        );
                        if !cp.anchors.is_empty() || cp.restored_boundary_id.is_some() {
                            u["semantic_checkpoint"] = serde_json::to_value(&cp).unwrap_or(Value::Null);
                        }
                        shared.anchor_registry.record_anchors(&cmpl_id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                        let resp = json!({
                            "id": cmpl_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": resp_model,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "finish_reason": finish_reason
                            }],
                            "usage": u,
                            "timings": {
                                "prefill_tok_per_sec": st.prefill_tps(),
                                "decode_tok_per_sec": st.decode_tps(),
                                "mtp_mean_accept_len": st.mean_accept_len(),
                                "cached_prompt_tokens": st.cached_prompt_tokens
                            }
                        })
                        .to_string();
                        write_http(&mut stream, "200 OK", "application/json", &resp);
                    }
                    Some(Err(e)) => {
                        write_http(
                            &mut stream,
                            "500 Internal Server Error",
                            "application/json",
                            &json!({"error": {"message": e}}).to_string(),
                        );
                    }
                    None => {
                        write_http(
                            &mut stream,
                            "500 Internal Server Error",
                            "application/json",
                            r#"{"error":{"message":"worker dropped"}}"#,
                        );
                    }
                }
            }
        }
        _ => {
            write_http(
                &mut stream,
                "404 Not Found",
                "application/json",
                r#"{"error":{"message":"not found"}}"#,
            );
        }
    }
}

fn active_token_sum(active: &HashMap<u64, ActiveSlot>) -> usize {
    active
        .values()
        .map(|s| s.session.cache.offset().max(0) as usize)
        .sum()
}

/// Execute a single 4-rank lockstep `CtrlMsg` identically on rank 0 and ranks 1..3.
fn exec_ctrl_msg(
    msg: CtrlMsg,
    model: &Glm54Model,
    pool: &mut PrefixCachePool,
    active: &mut HashMap<u64, ActiveSlot>,
    group: Option<&Group>,
    rank0_tx: Option<mpsc::Sender<StreamEvent>>,
    rank0_cancel: Option<Arc<AtomicBool>>,
) -> Option<u64> {
    match msg {
        CtrlMsg::Start {
            slot_id,
            prompt_ids,
            images,
            max_tokens,
            spec_k,
            prefill_quantum,
            parent_ctx_id,
            out_ctx_id,
        } => {
            let use_mtp = spec_k > 0 && model.mtp.is_some();
            let img_tok = model.config.image_token_id;
            let act_toks = active_token_sum(active);
            let (mut cache, mut keep) = pool.checkout(
                model,
                &prompt_ids,
                use_mtp,
                parent_ctx_id.as_deref(),
                active,
                act_toks,
            );
            // Guard against cloning a text-only prefix [0..keep) from a multimodal donor slot
            // whose `rope_delta` was non-zero due to images appearing AFTER `keep`.
            if keep > 0 && !prompt_ids[..keep].contains(&img_tok) {
                cache.rope_delta = 0;
            }
            // If all image tokens are already baked into the cached prefix [0..keep), skip ViT
            // completely and continue suffix prefill with `cache.rope_delta` preserved!
            let need_vision_prefill =
                !images.is_empty() && (keep == 0 || prompt_ids[keep..].contains(&img_tok));
            let encoded_images = if need_vision_prefill {
                cache.reset();
                keep = 0;
                let Some(ref vis) = model.vision else {
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err("vision tower not loaded".into())));
                    }
                    return None;
                };
                let mut pv_parts = Vec::with_capacity(images.len());
                let mut grids = Vec::with_capacity(images.len());
                for pre in &images {
                    match pack_rgb_to_patches(pre, &model.config.image_processor) {
                        Ok(arr) => {
                            pv_parts.push(arr);
                            grids.push(pre.grid_thw);
                        }
                        Err(e) => {
                            if let Some(tx) = rank0_tx {
                                let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                            }
                            return None;
                        }
                    }
                }
                let pv_all = if pv_parts.len() == 1 {
                    pv_parts.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&mlx_rs::Array> = pv_parts.iter().collect();
                    match mlx_rs::ops::concatenate_axis(&refs, 0) {
                        Ok(c) => c,
                        Err(e) => {
                            if let Some(tx) = rank0_tx {
                                let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                            }
                            return None;
                        }
                    }
                };
                match vis.forward(&pv_all, &grids) {
                    Ok(embeds) => Some(EncodedImageBatch {
                        embeds,
                        grid_thw: grids,
                    }),
                    Err(e) => {
                        if let Some(tx) = rank0_tx {
                            let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                        }
                        return None;
                    }
                }
            } else {
                None
            };
            match model.start_preemptible_session(
                &prompt_ids,
                encoded_images.as_ref(),
                cache,
                keep,
                max_tokens,
                spec_k,
                1024,
                prefill_quantum,
                false,
                group,
            ) {
                Ok((sess, first_tokens)) => {
                    if let Some(ref tx) = rank0_tx {
                        if !first_tokens.is_empty() {
                            let _ = tx.send(StreamEvent::Tokens(first_tokens));
                        }
                    }
                    if sess.finished {
                        let (ret_cache, stats) = sess.finish_into_stats(model.rank);
                        let mut full = Vec::with_capacity(prompt_ids.len() + stats.tokens.len());
                        full.extend_from_slice(&prompt_ids);
                        full.extend_from_slice(&stats.tokens);
                        let act_after = active_token_sum(active);
                        pool.checkin(ret_cache, out_ctx_id, full, stats.mtp_valid_len, act_after);
                        if let Some(tx) = rank0_tx {
                            let _ = tx.send(StreamEvent::Done(Ok(stats)));
                        }
                        None
                    } else {
                        active.insert(
                            slot_id,
                            ActiveSlot {
                                prompt_ids,
                                out_ctx_id,
                                session: sess,
                                tx: rank0_tx,
                                cancelled: rank0_cancel,
                            },
                        );
                        Some(slot_id)
                    }
                }
                Err(e) => {
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                    None
                }
            }
        }
        CtrlMsg::Step {
            slot_id,
            quantum_steps,
            prefill_quantum,
        } => {
            let Some(mut slot) = active.remove(&slot_id) else {
                return None;
            };
            let tx_ref = slot.tx.clone();
            let step_res = slot.session.step_quantum_with_prefill(
                model,
                quantum_steps,
                prefill_quantum,
                group,
                |batch| {
                    if let Some(ref tx) = tx_ref {
                        let _ = tx.send(StreamEvent::Tokens(batch.to_vec()));
                    }
                },
            );
            match step_res {
                Ok(true) => {
                    let (ret_cache, stats) = slot.session.finish_into_stats(model.rank);
                    let mut full = Vec::with_capacity(slot.prompt_ids.len() + stats.tokens.len());
                    full.extend_from_slice(&slot.prompt_ids);
                    full.extend_from_slice(&stats.tokens);
                    let act_after = active_token_sum(active);
                    pool.checkin(
                        ret_cache,
                        slot.out_ctx_id,
                        full,
                        stats.mtp_valid_len,
                        act_after,
                    );
                    if let Some(tx) = slot.tx {
                        let _ = tx.send(StreamEvent::Done(Ok(stats)));
                    }
                    None
                }
                Ok(false) => {
                    active.insert(slot_id, slot);
                    Some(slot_id)
                }
                Err(e) => {
                    let (mut ret_cache, _) = slot.session.finish_into_stats(model.rank);
                    ret_cache.reset();
                    drop(ret_cache);
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                    if let Some(tx) = slot.tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    None
                }
            }
        }
        CtrlMsg::Cancel { slot_id } => {
            if let Some(slot) = active.remove(&slot_id) {
                let (mut ret_cache, _) = slot.session.finish_into_stats(model.rank);
                ret_cache.reset();
                drop(ret_cache);
                unsafe {
                    mlx_sys::mlx_clear_cache();
                }
                if let Some(tx) = slot.tx {
                    let _ = tx.send(StreamEvent::Cancelled);
                }
            }
            None
        }
    }
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/GLM-5.4-FP8-TP4");
    let mut port: u16 = 8054;
    let mut bind_host = String::from("0.0.0.0");
    let mut model_id = String::from("glm-5.4");
    let mut default_spec_k: usize = 2;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--port" => {
                i += 1;
                port = args[i].parse().expect("valid port");
            }
            "--bind" => {
                i += 1;
                bind_host = args[i].clone();
            }
            "--name" => {
                i += 1;
                model_id = args[i].clone();
            }
            "--spec-k" => {
                i += 1;
                default_spec_k = args[i].parse().expect("valid spec_k");
            }
            _ => {}
        }
        i += 1;
    }

    let cache_slots: usize = std::env::var("GLM54_CACHE_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let cache_max_tokens: usize = std::env::var("GLM54_CACHE_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(180_000);
    let max_active_slots: usize = std::env::var("GLM54_MAX_ACTIVE_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let quantum_steps: usize = std::env::var("GLM54_QUANTUM_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let prefill_quantum: usize = std::env::var("GLM54_PREFILL_QUANTUM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);

    let group = Group::init_if_distributed("GLM54_DIST_BACKEND")?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => (0, 1),
    };
    let ctl_addr =
        std::env::var("GLM54_CTL").unwrap_or_else(|_| "10.145.201.210:59554".to_string());

    let model = load_model(&model_dir, rank, world_size, true, true)?;
    let cold_store = std::env::var("GLM54_KV_DISK_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("GLM54_KV_DISK")
                .ok()
                .filter(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .map(|_| "/Users/Shared/glm54-kvcache".to_string())
        })
        .and_then(|dir| {
            let gb: u64 = std::env::var("GLM54_KV_DISK_GB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512);
            match ominix_ops::kv_store::ColdKvDiskStore::open(&dir, &model_id, gb << 30) {
                Ok(s) => {
                    if rank == 0 {
                        eprintln!(
                            "glm54-serve L2 NVMe cold KV ready: dir={dir}, hydrated={} entries, budget={gb} GiB",
                            s.entry_count()
                        );
                    }
                    Some(s)
                }
                Err(e) => {
                    eprintln!("glm54-serve L2 NVMe cold KV disabled: {e}");
                    None
                }
            }
        });
    let mut pool = PrefixCachePool::new(
        cache_slots,
        cache_max_tokens,
        cold_store.clone(),
        model_id.clone(),
    );
    let mut active: HashMap<u64, ActiveSlot> = HashMap::new();

    if rank > 0 {
        let mut stream = loop {
            match TcpStream::connect(&ctl_addr) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    break s;
                }
                Err(_) => thread::sleep(std::time::Duration::from_millis(100)),
            }
        };
        while let Ok(Some(msg)) = recv_ctrl_from_rank0(&mut stream) {
            exec_ctrl_msg(msg, &model, &mut pool, &mut active, group.as_ref(), None, None);
        }
        return Ok(());
    }

    let mut workers: Vec<TcpStream> = Vec::new();
    if world_size > 1 {
        let ctl_listener = TcpListener::bind(&ctl_addr)
            .map_err(|e| Exception::custom(format!("bind ctl {ctl_addr}: {e}")))?;
        for _ in 1..world_size {
            let (s, _) = ctl_listener
                .accept()
                .map_err(|e| Exception::custom(e.to_string()))?;
            let _ = s.set_nodelay(true);
            workers.push(s);
        }
    }

    let chat = Arc::new(Glm54Chat::load_from_dir(&model_dir).map_err(Exception::custom)?);
    let context_window = model.config.context_window();
    let max_output_tokens = model.config.max_output_tokens;
    let (tx, rx) = mpsc::channel::<PendingReq>();
    let engine_epoch_id = format!("ep_glm54_{}_{}", unix_secs(), std::process::id());

    let semantic_vocab = Arc::new(oasp_semantic::SemanticTokenVocab::from_lookup(|s| {
        chat.tokenizer.token_to_id(s).map(|id| id as i32)
    }));
    let shared = Arc::new(ServerShared {
        model_id: model_id.clone(),
        engine_epoch_id: engine_epoch_id.clone(),
        context_window,
        max_output_tokens,
        default_spec_k,
        max_active_slots,
        has_vision: model.vision.is_some(),
        image_token_id: model.config.image_token_id,
        image_processor: model.config.image_processor.clone(),
        chat,
        tx,
        oasp_ctxs: Mutex::new(OaspContextStore::new()),
        task_cancels: Mutex::new(HashMap::new()),
        active_slots: AtomicUsize::new(0),
        waiting_count: AtomicUsize::new(0),
        cold_store,
        semantic_vocab,
        anchor_registry: Arc::new(oasp_semantic::AnchorRegistry::new(4096)),
    });

    let listen_addr = format!("{bind_host}:{port}");
    let http_listener = TcpListener::bind(&listen_addr)
        .map_err(|e| Exception::custom(format!("bind http {listen_addr}: {e}")))?;
    eprintln!(
        "glm54-serve listening on http://{listen_addr} + ws://{listen_addr}/v1/oasp/ws (OASP/1.0-draft, epoch={engine_epoch_id}, model={model_id}, ctx={context_window}, TP={world_size}, spec_k={default_spec_k}, active_slots={max_active_slots}, quantum={quantum_steps}, prefill_quantum={prefill_quantum}, prefix_cache={cache_slots} slots / {cache_max_tokens} toks)"
    );

    let shared_http = Arc::clone(&shared);
    thread::spawn(move || {
        for incoming in http_listener.incoming().flatten() {
            let _ = incoming.set_nodelay(true);
            let sc = Arc::clone(&shared_http);
            thread::spawn(move || {
                handle_http_client(incoming, sc);
            });
        }
    });

    // Main thread = strictly single-threaded Metal GPU preemptive round-robin scheduler loop!
    let mut rr_queue: VecDeque<u64> = VecDeque::new();
    let mut pending_overflow: VecDeque<PendingReq> = VecDeque::new();

    loop {
        // 1. Pull incoming requests (blocking if completely idle, non-blocking otherwise)
        if rr_queue.is_empty() && pending_overflow.is_empty() {
            match rx.recv() {
                Ok(req) => pending_overflow.push_back(req),
                Err(_) => break,
            }
        }
        while let Ok(req) = rx.try_recv() {
            pending_overflow.push_back(req);
        }

        // 2. Admit at most 1 new queued request per scheduler tick (skipping cancelled entries)
        //    so a burst of cold prefills interleaves with active decode slots instead of stalling!
        while rr_queue.len() < max_active_slots {
            let Some(req) = pending_overflow.pop_front() else {
                break;
            };
            shared.waiting_count.fetch_sub(1, Ordering::Relaxed);
            if req.cancelled.load(Ordering::Relaxed) {
                let _ = req.tx.send(StreamEvent::Cancelled);
                continue;
            }
            let slot_id = SLOT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let ctrl = CtrlMsg::Start {
                slot_id,
                prompt_ids: req.prompt_ids,
                images: req.images,
                max_tokens: req.max_tokens,
                spec_k: req.spec_k,
                prefill_quantum,
                parent_ctx_id: req.parent_ctx_id,
                out_ctx_id: req.out_ctx_id,
            };
            if !workers.is_empty() {
                if let Err(e) = send_ctrl_to_workers(&mut workers, &ctrl) {
                    let _ = req.tx.send(StreamEvent::Done(Err(e)));
                    continue;
                }
            }
            if let Some(active_id) = exec_ctrl_msg(
                ctrl,
                &model,
                &mut pool,
                &mut active,
                group.as_ref(),
                Some(req.tx),
                Some(req.cancelled),
            ) {
                rr_queue.push_back(active_id);
            }
            shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
            break;
        }

        // 3. Step 1 fair quantum on the front active slot (or cancel it immediately if client disconnected!)
        if let Some(slot_id) = rr_queue.pop_front() {
            let is_cancelled = active
                .get(&slot_id)
                .and_then(|s| s.cancelled.as_ref())
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false);
            if is_cancelled {
                let ctrl = CtrlMsg::Cancel { slot_id };
                if !workers.is_empty() {
                    let _ = send_ctrl_to_workers(&mut workers, &ctrl);
                }
                exec_ctrl_msg(ctrl, &model, &mut pool, &mut active, group.as_ref(), None, None);
            } else {
                let ctrl = CtrlMsg::Step {
                    slot_id,
                    quantum_steps,
                    prefill_quantum,
                };
                if !workers.is_empty() {
                    if let Err(e) = send_ctrl_to_workers(&mut workers, &ctrl) {
                        if let Some(slot) = active.remove(&slot_id) {
                            if let Some(tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Done(Err(e)));
                            }
                        }
                        shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
                        continue;
                    }
                }
                if let Some(still_active) =
                    exec_ctrl_msg(ctrl, &model, &mut pool, &mut active, group.as_ref(), None, None)
                {
                    rr_queue.push_back(still_active);
                }
            }
            shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
        }
    }

    Ok(())
}
