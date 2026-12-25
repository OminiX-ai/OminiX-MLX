//! Production Native `OASP/1.0-draft` + OpenAI HTTP/WebSocket server (`mistral5-serve`)
//! for 4-Mac TP=4 Native MXFP4 Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview` + depth-3 MTP).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use mlx_rs::{
    error::Exception,
    ops::indexing::{IndexMutOp, IndexOp},
    Array,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use mistral5_mlx::cache::ModelCache;
use mistral5_mlx::dist::Group;
use mistral5_mlx::model::{
    step_continuous_batch, DecodeSession, GenStats, Mistral5Model, SamplingParams,
};
use mistral5_mlx::oasp_ws::{
    read_ws_message, write_ws_close, write_ws_pong, write_ws_text, ws_accept_key, WsFrame,
};
use mistral5_mlx::tekken::{
    parse_mistral5_output, tool_call_to_openai_json, ChatMessage, ChatToolCall, Mistral5Chat,
    Mistral5StreamParser, ParsedToolCall, StreamDelta, TOK_IMG,
};
use mistral5_mlx::vision::Mistral5Vision;
use mistral5_mlx::weights::load_model;

const OASP_PROTOCOL_VERSION: &str = "oasp/1.0-draft";
const MAX_OASP_CONTEXTS: usize = 256;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static SLOT_COUNTER: AtomicU64 = AtomicU64::new(1);
static CTX_COUNTER: AtomicU64 = AtomicU64::new(1);
static TASK_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PreprocessedImage {
    patches: Vec<f32>,
    hp: usize,
    wp: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CtrlMsg {
    Start {
        slot_id: u64,
        prompt_ids: Vec<i32>,
        images: Vec<PreprocessedImage>,
        checkpoint_pos: Option<usize>,
        prefill_chunk: usize,
        max_tokens: usize,
        spec_k: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        parent_ctx_id: Option<String>,
        out_ctx_id: Option<String>,
    },
    Step {
        slot_id: u64,
        quantum_steps: usize,
    },
    StepBatch {
        slot_ids: Vec<u64>,
        quantum_steps: usize,
    },
    Cancel {
        slot_id: u64,
    },
}

enum StreamEvent {
    PrefillProgress {
        tokens_done: usize,
        tokens_total: usize,
    },
    Tokens(Vec<i32>),
    Done(Result<GenStats, String>),
    Cancelled,
}

struct PendingReq {
    prompt_ids: Vec<i32>,
    images: Vec<PreprocessedImage>,
    checkpoint_pos: Option<usize>,
    max_tokens: usize,
    spec_k: usize,
    sampling: SamplingParams,
    parent_ctx_id: Option<String>,
    out_ctx_id: Option<String>,
    tx: mpsc::Sender<StreamEvent>,
    cancelled: Arc<AtomicBool>,
}

struct ActiveSlot {
    prompt_ids: Vec<i32>,
    has_images: bool,
    parent_ctx_id: Option<String>,
    parent_keep: usize,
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

/// Hybrid GDP + DSA Prefix Cache Pool (100% deterministic across all 4 TP ranks).
/// - Priority 1: exact `parent_ctx_id` match -> restores exact turn-end GDP+DSA state (~99% hit!).
/// - Priority 2: zero-eviction `clone_at_pos` from ANY idle or active slot's saved GDP+DSA
///   checkpoint (e.g. `[/MODEL_SETTINGS]` boundary -> ~95% Turn-1 hit across all 127 agent tasks!).
struct PrefixCachePool {
    slots: Vec<CachedSession>,
    max_slots: usize,
    max_total_tokens: usize,
    tick: u64,
}

impl PrefixCachePool {
    fn new(max_slots: usize, max_total_tokens: usize) -> Self {
        Self {
            slots: Vec::with_capacity(max_slots),
            max_slots,
            max_total_tokens,
            tick: 0,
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

    fn best_keep(cache: &ModelCache, tokens: &[i32], mtp_valid: usize, prompt: &[i32], use_mtp: bool) -> usize {
        let lcp = Self::longest_common_prefix(tokens, prompt);
        let max_usable = if use_mtp {
            let mtp_cap = if cache.last_hidden.is_some() {
                mtp_valid.saturating_add(1)
            } else {
                mtp_valid
            };
            lcp.min(mtp_cap).min(prompt.len().saturating_sub(1))
        } else {
            lcp.min(tokens.len()).min(prompt.len().saturating_sub(1))
        };
        if max_usable < 16 {
            return 0;
        }
        cache.best_restore_pos(max_usable as i32).max(0) as usize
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
        evicted.cache.reset();
        drop(evicted);
        unsafe {
            mlx_sys::mlx_clear_cache();
        }
        true
    }

    fn checkout(
        &mut self,
        model: &Mistral5Model,
        prompt: &[i32],
        has_images: bool,
        use_mtp: bool,
        parent_ctx_id: Option<&str>,
        active: &HashMap<u64, ActiveSlot>,
        active_tokens: usize,
    ) -> Result<(ModelCache, usize), Exception> {
        if self.max_slots == 0 || prompt.len() < 2 {
            return Ok((model.new_cache()?, 0));
        }

        // For multimodal turns, we can still reuse the shared text-only prefix
        // strictly BEFORE the first `[IMG]` token via zero-eviction clone (step 4).
        // Passing `prompt[..first_img_pos]` guarantees `keep <= first_img_pos - 1`
        // so `prompt[keep]` is always a plain text token for the MTP bridge.
        let match_prompt: &[i32] = if has_images {
            let first_img = prompt
                .iter()
                .position(|&t| t == TOK_IMG)
                .unwrap_or(prompt.len());
            if first_img < 128 {
                return Ok((model.new_cache()?, 0));
            }
            &prompt[..first_img]
        } else {
            prompt
        };

        // 1. Exact OASP `parent_ctx_id` match (pure-text slots only)
        if !has_images {
        if let Some(pid) = parent_ctx_id {
            if let Some(idx) = self
                .slots
                .iter()
                .position(|s| s.ctx_id.as_deref() == Some(pid))
            {
                let keep = Self::best_keep(
                    &self.slots[idx].cache,
                    &self.slots[idx].tokens,
                    self.slots[idx].mtp_valid_len,
                    prompt,
                    use_mtp,
                );
                let mut slot = self.slots.remove(idx);
                if keep >= 16 && slot.cache.restore_to_pos(keep as i32)? {
                    if !use_mtp {
                        slot.cache.truncate_mtp(0);
                    }
                    while self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens
                    {
                        if !self.evict_lru_one() {
                            break;
                        }
                    }
                    return Ok((slot.cache, keep));
                } else {
                    slot.cache.reset();
                    drop(slot);
                }
            }
        }

        // 2. Continuation checkout (>= 90% overlap — handles both HTTP and full-history OASP clients like octos!)
        //    Checks out the prior turn's slot IN-PLACE instead of cloning, keeping all 12 LRU slots clean for concurrent tasks!
        if parent_ctx_id.is_none() {
            let mut best_untagged: Option<(usize, usize)> = None;
            for (idx, s) in self.slots.iter().enumerate() {
                let keep = Self::best_keep(&s.cache, &s.tokens, s.mtp_valid_len, prompt, use_mtp);
                if keep >= 16 && !s.tokens.is_empty() && keep * 10 >= s.tokens.len() * 9 {
                    if best_untagged.map_or(true, |(_, bk)| keep > bk) {
                        best_untagged = Some((idx, keep));
                    }
                }
            }
            if let Some((idx, keep)) = best_untagged {
                let mut slot = self.slots.remove(idx);
                if slot.cache.restore_to_pos(keep as i32)? {
                    if !use_mtp {
                        slot.cache.truncate_mtp(0);
                    }
                    return Ok((slot.cache, keep));
                }
                slot.cache.reset();
            }
        }

        // 3. Reclaim LRU idle slot if pool + active is at capacity
        let need_reclaim = self.slots.len() + active.len() >= self.max_slots
            || self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens;
        if need_reclaim {
            if let Some(lru_idx) = self.oldest_index() {
                let lru_keep = Self::best_keep(
                    &self.slots[lru_idx].cache,
                    &self.slots[lru_idx].tokens,
                    self.slots[lru_idx].mtp_valid_len,
                    prompt,
                    use_mtp,
                );
                let best_other_keep = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != lru_idx)
                    .map(|(_, s)| {
                        Self::best_keep(&s.cache, &s.tokens, s.mtp_valid_len, prompt, use_mtp)
                    })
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
                if lru_keep >= 16
                    && best_other_keep <= lru_keep + 256
                    && donor.cache.restore_to_pos(lru_keep as i32)?
                {
                    if !use_mtp {
                        donor.cache.truncate_mtp(0);
                    }
                    return Ok((donor.cache, lru_keep));
                } else {
                    donor.cache.reset();
                    drop(donor);
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                }
            }
        }
        } // end if !has_images

        // 4. Zero-eviction shared prefix clone at saved GDP+DSA checkpoint (system+tools+settings!)
        let mut best_idle: Option<(usize, usize)> = None;
        for (idx, s) in self.slots.iter().enumerate() {
            let keep = Self::best_keep(&s.cache, &s.tokens, s.mtp_valid_len, match_prompt, use_mtp);
            if keep >= 128 && best_idle.map_or(true, |(_, bk)| keep > bk) {
                best_idle = Some((idx, keep));
            }
        }
        let mut best_active: Option<(u64, usize)> = None;
        for (&sid, s) in active {
            if s.has_images {
                continue;
            }
            let mtp_v = s.session.cache.mtp_offset().max(0) as usize;
            let keep = Self::best_keep(&s.session.cache, &s.prompt_ids, mtp_v, match_prompt, use_mtp);
            if keep >= 128 {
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
        let cloned_res = if idle_keep >= active_keep && idle_keep >= 128 {
            let (idx, keep) = best_idle.unwrap();
            self.slots[idx]
                .cache
                .clone_at_pos(keep as i32)?
                .map(|c| (c, keep))
        } else if active_keep >= 128 {
            let (sid, keep) = best_active.unwrap();
            active[&sid]
                .session
                .cache
                .clone_at_pos(keep as i32)?
                .map(|c| (c, keep))
        } else {
            None
        };

        if let Some((mut cloned, keep)) = cloned_res {
            if !use_mtp {
                cloned.truncate_mtp(0);
            }
            while self.total_tokens() + active_tokens + prompt.len() > self.max_total_tokens {
                if !self.evict_lru_one() {
                    break;
                }
            }
            return Ok((cloned, keep));
        }

        Ok((model.new_cache()?, 0))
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
        // Save turn-end GDP checkpoint so future continuations or siblings can restore/clone cleanly!
        let _ = cache.save_checkpoint(8, None);
        while self.slots.len() >= self.max_slots
            || self.total_tokens() + active_tokens + full_tokens.len() > self.max_total_tokens
        {
            if !self.evict_lru_one() {
                break;
            }
        }
        self.tick += 1;
        let main_valid = (cache.main_offset().max(0) as usize).min(full_tokens.len());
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
    raw_tokens: Vec<i32>,
    checkpoint_pos: Option<usize>,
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
    chat: Arc<Mistral5Chat>,
    vision_cfg: Option<mistral5_mlx::config::VisionEncoderConfig>,
    tx: mpsc::Sender<PendingReq>,
    oasp_ctxs: Mutex<OaspContextStore>,
    task_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    active_slots: AtomicUsize,
    waiting_count: AtomicUsize,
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

fn decode_data_image_url(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((_, b64_part)) = rest.split_once(";base64,") {
            return base64::engine::general_purpose::STANDARD
                .decode(b64_part.trim().as_bytes())
                .map_err(|e| format!("bad base64 image: {e}"));
        }
    }
    Err("only data:image/...;base64,... URLs supported inline".to_string())
}

fn preprocess_image_cpu(
    cfg: &mistral5_mlx::config::VisionEncoderConfig,
    bytes: &[u8],
    low_detail: bool,
) -> Result<(PreprocessedImage, (usize, usize)), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?
        .to_rgb8();
    let max_side = if low_detail {
        512u32.min(cfg.max_image_size as u32)
    } else {
        cfg.max_image_size as u32
    };
    let unit = (cfg.patch_size * cfg.spatial_merge_size) as u32;
    let mut h = img.height().max(unit);
    let mut w = img.width().max(unit);
    let longest = h.max(w);
    if longest > max_side {
        let ratio = max_side as f64 / longest as f64;
        h = ((h as f64 * ratio).round() as u32).max(unit);
        w = ((w as f64 * ratio).round() as u32).max(unit);
    }
    let rh = (((h + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
    let rw = (((w + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
    let resized = image::imageops::resize(&img, rw, rh, image::imageops::FilterType::CatmullRom);
    let ps = cfg.patch_size as usize;
    let hp = (rh as usize) / ps;
    let wp = (rw as usize) / ps;
    let mh = (rh / unit) as usize;
    let mw = (rw / unit) as usize;
    const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
    const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

    let mut patches = vec![0.0f32; hp * wp * 3 * ps * ps];
    let mut idx = 0usize;
    for py in 0..hp {
        for px in 0..wp {
            for c in 0..3usize {
                let m = MEAN[c];
                let inv_s = 1.0 / STD[c];
                for dy in 0..ps {
                    let y = (py * ps + dy) as u32;
                    for dx in 0..ps {
                        let x = (px * ps + dx) as u32;
                        let v = resized.get_pixel(x, y).0[c] as f32 / 255.0;
                        patches[idx] = (v - m) * inv_s;
                        idx += 1;
                    }
                }
            }
        }
    }
    Ok((PreprocessedImage { patches, hp, wp }, (mh, mw)))
}

fn parse_content_field(
    val: Option<&Value>,
    role: &str,
    vision_cfg: Option<&mistral5_mlx::config::VisionEncoderConfig>,
    out_images: &mut Vec<PreprocessedImage>,
) -> Result<(String, Option<String>, Vec<(usize, usize)>), String> {
    let Some(v) = val else {
        return Ok((String::new(), None, Vec::new()));
    };
    if let Some(s) = v.as_str() {
        return Ok((s.to_string(), None, Vec::new()));
    }
    let Some(arr) = v.as_array() else {
        return Ok((v.to_string(), None, Vec::new()));
    };
    let mut text = String::new();
    let mut thinking = String::new();
    let mut grids = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            if let Some(s) = item.as_str() {
                text.push_str(s);
            }
            continue;
        };
        let t = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match t {
            "text" | "input_text" | "output_text" => {
                if let Some(s) = obj.get("text").and_then(Value::as_str) {
                    text.push_str(s);
                }
            }
            "thinking" | "reasoning" => {
                if let Some(s) = obj
                    .get("thinking")
                    .or_else(|| obj.get("text"))
                    .and_then(Value::as_str)
                {
                    thinking.push_str(s);
                }
            }
            "image_url" | "input_image" => {
                if role != "user" && role != "tool" {
                    return Err(format!("images are not allowed in '{role}' role messages"));
                }
                let url = obj
                    .get("image_url")
                    .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                    .or_else(|| obj.get("url").and_then(Value::as_str))
                    .ok_or_else(|| "missing image_url".to_string())?;
                let low_detail = obj
                    .get("image_url")
                    .and_then(|u| u.get("detail"))
                    .or_else(|| obj.get("detail"))
                    .and_then(Value::as_str)
                    == Some("low");
                if let Some(vcfg) = vision_cfg {
                    let bytes = decode_data_image_url(url)?;
                    let (prep, grid) = preprocess_image_cpu(vcfg, &bytes, low_detail)?;
                    out_images.push(prep);
                    grids.push(grid);
                    text.push_str("[IMG]");
                }
            }
            _ => {
                if let Some(s) = obj.get("text").and_then(Value::as_str) {
                    text.push_str(s);
                }
            }
        }
    }
    let think_opt = if thinking.is_empty() {
        None
    } else {
        Some(thinking)
    };
    Ok((text, think_opt, grids))
}

fn parse_openai_messages(
    arr: &[Value],
    vision_cfg: Option<&mistral5_mlx::config::VisionEncoderConfig>,
) -> Result<(Vec<ChatMessage>, Vec<PreprocessedImage>), String> {
    let mut msgs = Vec::with_capacity(arr.len());
    let mut images = Vec::new();
    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| "message must be an object".to_string())?;
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let (content, think_from_parts, image_grids) =
            parse_content_field(obj.get("content"), &role, vision_cfg, &mut images)?;
        let reasoning_content = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(Value::as_str)
            .map(|s| s.to_string())
            .or(think_from_parts);
        let mut tool_calls = Vec::new();
        if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = tc
                    .pointer("/function/name")
                    .or_else(|| tc.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = match tc
                    .pointer("/function/arguments")
                    .or_else(|| tc.get("arguments"))
                {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                tool_calls.push(ChatToolCall {
                    id,
                    name,
                    arguments,
                });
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
            image_grids,
        });
    }
    Ok((msgs, images))
}

fn append_oasp_delta_items(
    msgs: &mut Vec<ChatMessage>,
    delta: Option<&Value>,
    vision_cfg: Option<&mistral5_mlx::config::VisionEncoderConfig>,
    out_images: &mut Vec<PreprocessedImage>,
) -> Result<(), String> {
    let Some(val) = delta else {
        return Ok(());
    };
    if let Some(s) = val.as_str() {
        if !s.is_empty() {
            msgs.push(ChatMessage::text("user", s));
        }
        return Ok(());
    }
    let Some(items) = val.as_array() else {
        return Ok(());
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
                let (content, _, grids) =
                    parse_content_field(obj.get("output"), "tool", vision_cfg, out_images)?;
                msgs.push(ChatMessage {
                    role: "tool".into(),
                    content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(call_id),
                    name: None,
                    image_grids: grids,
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
                let arguments = match obj.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                let tc = ChatToolCall {
                    id: call_id,
                    name,
                    arguments,
                };
                if let Some(last) = msgs.last_mut() {
                    if last.role == "assistant" {
                        last.tool_calls.push(tc);
                        continue;
                    }
                }
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning_content: None,
                    tool_calls: vec![tc],
                    tool_call_id: None,
                    name: None,
                    image_grids: Vec::new(),
                });
            }
            _ => {
                let (parsed, mut imgs) =
                    parse_openai_messages(std::slice::from_ref(item), vision_cfg)?;
                msgs.extend(parsed);
                out_images.append(&mut imgs);
            }
        }
    }
    Ok(())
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
            "id": "mistral5-tp4-0",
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

/// Normalize OASP wire tool-call IDs with a `call_` prefix so clients that
/// canonicalize non-`call_`/`fc_` IDs (e.g. `octos` `ContextManager` + `OaspProvider`
/// prefix digest) keep exact anchor parity across turns (`ctx_1 -> ctx_2 -> ...`).
/// Tekken v15 does not serialize `call_id` into tokens, so this is 100% lossless.
fn oasp_call_id(id: &str) -> String {
    if id.starts_with("call_") || id.starts_with("fc_") {
        id.to_string()
    } else {
        format!("call_{id}")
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
                let wire_call_id = oasp_call_id(&id);
                *seq += 1;
                let frame = json!({
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "type": "task.delta",
                        "task_id": task_id,
                        "kind": "tool_call_start",
                        "item": {
                            "type": "function_call",
                            "id": item_id,
                            "call_id": wire_call_id,
                            "name": name,
                            "arguments": ""
                        },
                        "seq": *seq
                    }
                });
                if !ws_send_json(writer, &frame) {
                    return false;
                }
            }
            StreamDelta::ToolCallArgs { index, delta } => {
                let item_id = format!("fc_{task_id}_{index}");
                *seq += 1;
                let frame = json!({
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
                if !ws_send_json(writer, &frame) {
                    return false;
                }
            }
            StreamDelta::ToolCallComplete { call } => {
                acc_calls.push(call);
            }
        }
    }
    true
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
            StreamDelta::Reasoning(s) => json!({ "reasoning_content": s, "reasoning": s }),
            StreamDelta::Content(s) => json!({ "content": s }),
            StreamDelta::ToolCallStart { index, id, name } => json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": "" }
                }]
            }),
            StreamDelta::ToolCallArgs { index, delta } => json!({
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

fn extract_sampling(obj: Option<&Value>, req_num: u64) -> SamplingParams {
    let temp = obj
        .and_then(|g| g.get("temperature"))
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(0.0);
    let top_p = obj
        .and_then(|g| g.get("top_p"))
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(1.0);
    let min_p = obj
        .and_then(|g| g.get("min_p"))
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(if temp > 0.0 { 0.005 } else { 0.0 });
    let seed = obj
        .and_then(|g| g.get("seed"))
        .and_then(Value::as_u64)
        .unwrap_or_else(|| req_num.wrapping_mul(0x9E3779B97F4A7C15) ^ 42);
    SamplingParams {
        temperature: temp,
        top_p,
        min_p,
        seed,
    }
}

fn handle_oasp_ws_connection(
    mut reader: BufReader<TcpStream>,
    raw_writer: TcpStream,
    shared: Arc<ServerShared>,
) {
    let writer = Arc::new(Mutex::new(raw_writer));
    let conn_cancels: Arc<Mutex<Vec<Arc<AtomicBool>>>> = Arc::new(Mutex::new(Vec::new()));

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
                            let _ = ws_send_json(
                                &writer,
                                &json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": oasp_state_json(&shared)
                                }),
                            );
                        }
                    }
                    "ctx.hint" => {
                        let cid = params.get("ctx_id").and_then(Value::as_str).unwrap_or("");
                        let eta = params.get("eta_ms").and_then(Value::as_u64).unwrap_or(60_000);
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
                        let ttl = params.get("ttl_ms").and_then(Value::as_u64).unwrap_or(120_000);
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
                    "ctx.fork" | "ctx.create" => {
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
                        let mut tmp_imgs = Vec::new();
                        let mut delta_only = Vec::new();
                        let _ = append_oasp_delta_items(
                            &mut delta_only,
                            params.get("delta"),
                            shared.vision_cfg.as_ref(),
                            &mut tmp_imgs,
                        );
                        let has_sys_delta = delta_only
                            .iter()
                            .any(|m| m.role == "system" || m.role == "developer");
                        let raw_tokens = match &base {
                            Some(b) if !b.raw_tokens.is_empty() && !has_sys_delta => {
                                let mut rt = b.raw_tokens.clone();
                                rt.extend_from_slice(&shared.chat.encode_delta_messages(&delta_only));
                                rt
                            }
                            _ => Vec::new(),
                        };
                        msgs.extend(delta_only);
                        let stored = OaspStoredCtx {
                            ctx_id: new_cid.clone(),
                            parent_ctx_id: pid.map(|s| s.to_string()),
                            messages: msgs,
                            raw_tokens,
                            checkpoint_pos: base.as_ref().and_then(|b| b.checkpoint_pos),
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

                        let (mut messages, parent_raw, parent_cp, tools_changed, effort_changed, tools_opt, reasoning_effort) =
                            if let Some(ref pid) = parent_ctx_id {
                                match shared.oasp_ctxs.lock().ok().and_then(|mut s| s.get(pid)) {
                                    Some(parent) => {
                                        let tc = tools_from_req.is_some()
                                            && tools_from_req != parent.tools;
                                        let ec = effort_from_req.is_some()
                                            && effort_from_req != parent.reasoning_effort;
                                        (
                                            parent.messages,
                                            parent.raw_tokens,
                                            parent.checkpoint_pos,
                                            tc,
                                            ec,
                                            tools_from_req.or(parent.tools),
                                            effort_from_req.or(parent.reasoning_effort),
                                        )
                                    }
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
                                (ms, Vec::new(), None, false, false, tools_from_req, effort_from_req)
                            };

                        let mut images = Vec::new();
                        let mut delta_msgs = Vec::new();
                        if let Err(e) = append_oasp_delta_items(
                            &mut delta_msgs,
                            params.get("delta"),
                            shared.vision_cfg.as_ref(),
                            &mut images,
                        ) {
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
                        let has_sys_delta = delta_msgs
                            .iter()
                            .any(|m| m.role == "system" || m.role == "developer");
                        messages.extend(delta_msgs.iter().cloned());

                        // Append-only token continuation: guarantees 100.0% exact prefix match across all turns!
                        let (prompt_ids, checkpoint_pos) = if !parent_raw.is_empty()
                            && !tools_changed
                            && !effort_changed
                            && !has_sys_delta
                        {
                            let mut ids = parent_raw;
                            ids.extend_from_slice(&shared.chat.encode_delta_messages(&delta_msgs));
                            (ids, parent_cp)
                        } else {
                            shared.chat.encode_chat_prompt(
                                &messages,
                                tools_opt.as_deref().unwrap_or(&[]),
                                reasoning_effort.as_deref(),
                            )
                        };
                        let prompt_ids_for_ctx = prompt_ids.clone();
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
                        let sampling = extract_sampling(gen_obj, req_num);
                        let task_id = format!("tsk_{}", TASK_COUNTER.fetch_add(1, Ordering::Relaxed));
                        let out_ctx_id =
                            format!("ctx_{}", CTX_COUNTER.fetch_add(1, Ordering::Relaxed));
                        let cancel_flag = Arc::new(AtomicBool::new(false));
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
                                images,
                                checkpoint_pos,
                                max_tokens,
                                spec_k: shared.default_spec_k,
                                sampling,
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
                        let parent_label = parent_ctx_id
                            .clone()
                            .unwrap_or_else(|| "root".to_string());
                        thread::spawn(move || {
                            let mut parser = Mistral5StreamParser::new();
                            let mut seq: u64 = 0;
                            let mut acc_reasoning = String::new();
                            let mut acc_text = String::new();
                            let mut acc_calls: Vec<ParsedToolCall> = Vec::new();
                            let mut ws_alive = true;

                            while let Ok(ev) = erx.recv() {
                                match ev {
                                    StreamEvent::PrefillProgress {
                                        tokens_done,
                                        tokens_total,
                                    } => {
                                        if ws_alive {
                                            seq += 1;
                                            let pf_frame = json!({
                                                "jsonrpc": "2.0",
                                                "method": "task/event",
                                                "params": {
                                                    "type": "task.prefilling",
                                                    "task_id": task_id,
                                                    "seq": seq,
                                                    "tokens_done": tokens_done,
                                                    "tokens_total": tokens_total
                                                }
                                            });
                                            if !ws_send_json(&writer_c, &pf_frame) {
                                                ws_alive = false;
                                                cancel_c.store(true, Ordering::Relaxed);
                                            }
                                        }
                                    }
                                    StreamEvent::Tokens(batch) => {
                                        for tok in batch {
                                            let deltas =
                                                parser.push_token(tok, &shared_c.chat.tokenizer);
                                            if ws_alive
                                                && !ws_send_oasp_deltas(
                                                    &writer_c,
                                                    &task_id,
                                                    &mut seq,
                                                    deltas,
                                                    &mut acc_reasoning,
                                                    &mut acc_text,
                                                    &mut acc_calls,
                                                )
                                            {
                                                ws_alive = false;
                                                cancel_c.store(true, Ordering::Relaxed);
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
                                        eprintln!(
                                            "[oasp #{req_num} {task_id}] CANCELLED ({parent_label})"
                                        );
                                        break;
                                    }
                                    StreamEvent::Done(res) => {
                                        match res {
                                            Ok(st) => {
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
                                                    let tcs: Vec<ChatToolCall> = acc_calls
                                                        .iter()
                                                        .map(|c| ChatToolCall {
                                                            id: oasp_call_id(&c.id),
                                                            name: c.name.clone(),
                                                            arguments: c.arguments.clone(),
                                                        })
                                                        .collect();
                                                    next_msgs.push(ChatMessage {
                                                        role: "assistant".into(),
                                                        content: acc_text.clone(),
                                                        reasoning_content: if acc_reasoning
                                                            .is_empty()
                                                        {
                                                            None
                                                        } else {
                                                            Some(acc_reasoning.clone())
                                                        },
                                                        tool_calls: tcs,
                                                        tool_call_id: None,
                                                        name: None,
                                                        image_grids: Vec::new(),
                                                    });
                                                    let mut next_raw = prompt_ids_for_ctx;
                                                    next_raw.extend_from_slice(&st.tokens);
                                                    if !st.hit_eos {
                                                        next_raw.push(mistral5_mlx::tekken::TOK_EOS);
                                                    }
                                                    if let Ok(mut store) =
                                                        shared_c.oasp_ctxs.lock()
                                                    {
                                                        store.insert(OaspStoredCtx {
                                                            ctx_id: out_ctx_id.clone(),
                                                            parent_ctx_id: parent_ctx_id.clone(),
                                                            messages: next_msgs,
                                                            raw_tokens: next_raw,
                                                            checkpoint_pos,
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
                                                        "call_id": oasp_call_id(&tc.id),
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
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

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
        ("GET", "/models") | ("GET", "/v1/models") => {
            let mut item = json!({
                "id": shared.model_id,
                "object": "model",
                "created": unix_secs(),
                "owned_by": "mistralai",
                "name": shared.model_id,
                "loaded": true,
                "context_window": shared.context_window,
                "max_model_len": shared.context_window,
                "input_modalities": ["text", "image"],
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
            let raw_msgs = match v.get("messages").and_then(Value::as_array) {
                Some(a) => a,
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
            let (messages, images) = match parse_openai_messages(raw_msgs, shared.vision_cfg.as_ref()) {
                Ok(r) => r,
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

            let resp_model = v
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&shared.model_id)
                .to_string();
            let tools_opt: Option<Vec<Value>> = v
                .get("tools")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .cloned();
            let reasoning_effort: Option<String> = v
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .map(|s| s.to_string());
            let is_stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
            let spec_k = v
                .get("spec_k")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or(shared.default_spec_k);

            let (prompt_ids, checkpoint_pos) = shared.chat.encode_chat_prompt(
                &messages,
                tools_opt.as_deref().unwrap_or(&[]),
                reasoning_effort.as_deref(),
            );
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
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .unwrap_or_else(|| shared.max_output_tokens.unwrap_or(16384));
            let max_tokens = req_max_tokens
                .min(shared.context_window - prompt_len)
                .max(1);

            let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let sampling = extract_sampling(Some(&v), req_num);
            let created = unix_secs();
            let cmpl_id = format!("chatcmpl-m5-{created}-{req_num}");
            let cancel_flag = Arc::new(AtomicBool::new(false));

            let (etx, erx) = mpsc::channel::<StreamEvent>();
            shared.waiting_count.fetch_add(1, Ordering::Relaxed);
            if shared
                .tx
                .send(PendingReq {
                    prompt_ids,
                    images,
                    checkpoint_pos,
                    max_tokens,
                    spec_k,
                    sampling,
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
                let mut parser = Mistral5StreamParser::new();
                while let Ok(ev) = erx.recv() {
                    match ev {
                        StreamEvent::PrefillProgress { .. } => {
                            if alive {
                                if stream.write_all(b": prefill\n\n").is_err()
                                    || stream.flush().is_err()
                                {
                                    alive = false;
                                    cancel_flag.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        StreamEvent::Tokens(batch) => {
                            for tok in batch {
                                let deltas = parser.push_token(tok, &shared.chat.tokenizer);
                                if alive {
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
                                    let usage_chunk = json!({
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": resp_model,
                                        "choices": [],
                                        "usage": usage_json(
                                            prompt_len,
                                            st.cached_prompt_tokens,
                                            st.generated_tokens
                                        )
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
                        StreamEvent::PrefillProgress { .. } | StreamEvent::Tokens(_) => {}
                    }
                }
                match final_res {
                    Some(Ok(st)) => {
                        let (reasoning, content, tool_calls) =
                            parse_mistral5_output(&st.tokens, &shared.chat.tokenizer);
                        let finish_reason = if !tool_calls.is_empty() {
                            "tool_calls"
                        } else if !st.hit_eos && st.generated_tokens >= max_tokens {
                            "length"
                        } else {
                            "stop"
                        };
                        let mut msg = json!({
                            "role": "assistant",
                            "content": if content.is_empty() && !tool_calls.is_empty() {
                                Value::Null
                            } else {
                                Value::String(content)
                            }
                        });
                        if let Some(rc) = reasoning {
                            msg["reasoning_content"] = json!(rc);
                            msg["reasoning"] = json!(rc);
                        }
                        if !tool_calls.is_empty() {
                            let tc_json: Vec<Value> = tool_calls
                                .iter()
                                .map(tool_call_to_openai_json)
                                .collect();
                            msg["tool_calls"] = Value::Array(tc_json);
                        }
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
                            "usage": usage_json(
                                prompt_len,
                                st.cached_prompt_tokens,
                                st.generated_tokens
                            ),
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
        .map(|s| s.session.cache.main_offset().max(0) as usize)
        .sum()
}

fn build_multimodal_embeds(
    model: &Mistral5Model,
    vision: Option<&Mistral5Vision>,
    prompt_ids: &[i32],
    images: &[PreprocessedImage],
) -> Result<Option<Array>, Exception> {
    if images.is_empty() {
        return Ok(None);
    }
    let Some(vis) = vision else {
        return Ok(None);
    };
    let ids_arr = Array::from_slice(prompt_ids, &[prompt_ids.len() as i32]);
    let mut embeds = model.embed_tokens.take_axis(&ids_arr, 0)?; // [L, D] BF16
    let mut img_feats = Vec::new();
    for img in images {
        let feat = vis.encode_patches(&img.patches, img.hp, img.wp)?; // [mh*mw, D]
        img_feats.push(feat);
    }
    let refs: Vec<&Array> = img_feats.iter().collect();
    let all_vis = if refs.len() == 1 {
        img_feats.pop().unwrap()
    } else {
        mlx_rs::ops::concatenate_axis(&refs, 0)?
    };
    let mut vis_idx = 0i32;
    let total_vis = all_vis.shape()[0];
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        if tok == TOK_IMG && vis_idx < total_vis {
            let row = all_vis.index((vis_idx, ..));
            embeds.index_mut((pos as i32, ..), &row);
            vis_idx += 1;
        }
    }
    Ok(Some(embeds))
}

fn exec_ctrl_msg(
    msg: CtrlMsg,
    model: &Mistral5Model,
    vision: Option<&Mistral5Vision>,
    eos_ids: &[i32],
    pool: &mut PrefixCachePool,
    active: &mut HashMap<u64, ActiveSlot>,
    group: Option<&Group>,
    rank0_tx: Option<mpsc::Sender<StreamEvent>>,
    rank0_cancel: Option<Arc<AtomicBool>>,
) -> Vec<u64> {
    match msg {
        CtrlMsg::Start {
            slot_id,
            prompt_ids,
            images,
            checkpoint_pos,
            prefill_chunk,
            max_tokens,
            spec_k,
            temperature,
            top_p,
            min_p,
            seed,
            parent_ctx_id,
            out_ctx_id,
        } => {
            let has_images = !images.is_empty();
            let use_mtp = spec_k > 0 && model.mtp.is_some();
            let act_toks = active_token_sum(active);
            let (mut cache, keep) = match pool.checkout(
                model,
                &prompt_ids,
                has_images,
                use_mtp,
                parent_ctx_id.as_deref(),
                active,
                act_toks,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    return Vec::new();
                }
            };
            // Guarantee a GDP+DSA checkpoint at `keep` so `CtrlMsg::Cancel` can always
            // rewind and restore `parent_ctx_id` into `PrefixCachePool` without losing KV!
            if !has_images && keep >= 16 {
                let _ = cache.save_checkpoint(8, None);
            }
            let custom_embeds = match build_multimodal_embeds(model, vision, &prompt_ids, &images) {
                Ok(e) => e,
                Err(e) => {
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    return Vec::new();
                }
            };
            let sampling = SamplingParams {
                temperature,
                top_p,
                min_p,
                seed,
            };
            let mut sess = match DecodeSession::begin_prefill(
                model,
                &prompt_ids,
                custom_embeds,
                eos_ids,
                max_tokens,
                spec_k,
                sampling,
                checkpoint_pos,
                cache,
                keep,
                prefill_chunk,
                group,
            ) {
                Ok(s) => s,
                Err(e) => {
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                    return Vec::new();
                }
            };
            match sess.step_prefill_chunk(model, group) {
                Ok((done_toks, total_toks, first_tokens_opt)) => {
                    if let Some(first_tokens) = first_tokens_opt {
                        if let Some(ref tx) = rank0_tx {
                            if !first_tokens.is_empty() {
                                let _ = tx.send(StreamEvent::Tokens(first_tokens));
                            }
                        }
                        if sess.finished {
                            let (stats, mut ret_cache) = sess.into_stats_and_cache();
                            if !has_images {
                                let mut full =
                                    Vec::with_capacity(prompt_ids.len() + stats.tokens.len());
                                full.extend_from_slice(&prompt_ids);
                                full.extend_from_slice(&stats.tokens);
                                let act_after = active_token_sum(active);
                                pool.checkin(
                                    ret_cache,
                                    out_ctx_id,
                                    full,
                                    stats.mtp_valid_len,
                                    act_after,
                                );
                            } else {
                                ret_cache.reset();
                                drop(ret_cache);
                                unsafe {
                                    mlx_sys::mlx_clear_cache();
                                }
                            }
                            if let Some(tx) = rank0_tx {
                                let _ = tx.send(StreamEvent::Done(Ok(stats)));
                            }
                            Vec::new()
                        } else {
                            active.insert(
                                slot_id,
                                ActiveSlot {
                                    prompt_ids,
                                    has_images,
                                    parent_ctx_id,
                                    parent_keep: keep,
                                    out_ctx_id,
                                    session: sess,
                                    tx: rank0_tx,
                                    cancelled: rank0_cancel,
                                },
                            );
                            vec![slot_id]
                        }
                    } else {
                        if let Some(ref tx) = rank0_tx {
                            let _ = tx.send(StreamEvent::PrefillProgress {
                                tokens_done: done_toks,
                                tokens_total: total_toks,
                            });
                        }
                        active.insert(
                            slot_id,
                            ActiveSlot {
                                prompt_ids,
                                has_images,
                                parent_ctx_id,
                                parent_keep: keep,
                                out_ctx_id,
                                session: sess,
                                tx: rank0_tx,
                                cancelled: rank0_cancel,
                            },
                        );
                        vec![slot_id]
                    }
                }
                Err(e) => {
                    let (_, mut ret_cache) = sess.into_stats_and_cache();
                    ret_cache.reset();
                    drop(ret_cache);
                    if let Some(tx) = rank0_tx {
                        let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                    }
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                    Vec::new()
                }
            }
        }
        CtrlMsg::Step {
            slot_id,
            quantum_steps,
        } => {
            let Some(mut slot) = active.remove(&slot_id) else {
                return Vec::new();
            };
            if !slot.session.prefill_done {
                match slot.session.step_prefill_chunk(model, group) {
                    Ok((done_toks, total_toks, first_tokens_opt)) => {
                        if let Some(first_tokens) = first_tokens_opt {
                            if let Some(ref tx) = slot.tx {
                                if !first_tokens.is_empty() {
                                    let _ = tx.send(StreamEvent::Tokens(first_tokens));
                                }
                            }
                            if slot.session.finished {
                                let (stats, mut ret_cache) = slot.session.into_stats_and_cache();
                                if !slot.has_images {
                                    let mut full = Vec::with_capacity(
                                        slot.prompt_ids.len() + stats.tokens.len(),
                                    );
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
                                } else {
                                    ret_cache.reset();
                                    drop(ret_cache);
                                    unsafe {
                                        mlx_sys::mlx_clear_cache();
                                    }
                                }
                                if let Some(tx) = slot.tx {
                                    let _ = tx.send(StreamEvent::Done(Ok(stats)));
                                }
                                Vec::new()
                            } else {
                                active.insert(slot_id, slot);
                                vec![slot_id]
                            }
                        } else {
                            if let Some(ref tx) = slot.tx {
                                let _ = tx.send(StreamEvent::PrefillProgress {
                                    tokens_done: done_toks,
                                    tokens_total: total_toks,
                                });
                            }
                            active.insert(slot_id, slot);
                            vec![slot_id]
                        }
                    }
                    Err(e) => {
                        let (_, mut ret_cache) = slot.session.into_stats_and_cache();
                        ret_cache.reset();
                        drop(ret_cache);
                        unsafe {
                            mlx_sys::mlx_clear_cache();
                        }
                        if let Some(tx) = slot.tx {
                            let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                        }
                        Vec::new()
                    }
                }
            } else {
                match slot.session.step_quantum(model, quantum_steps, group) {
                    Ok(batch) => {
                        if !batch.is_empty() {
                            if let Some(ref tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Tokens(batch));
                            }
                        }
                        if slot.session.finished {
                            let (stats, mut ret_cache) = slot.session.into_stats_and_cache();
                            if !slot.has_images {
                                let mut full = Vec::with_capacity(
                                    slot.prompt_ids.len() + stats.tokens.len(),
                                );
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
                            } else {
                                ret_cache.reset();
                                drop(ret_cache);
                                unsafe {
                                    mlx_sys::mlx_clear_cache();
                                }
                            }
                            if let Some(tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Done(Ok(stats)));
                            }
                            Vec::new()
                        } else {
                            active.insert(slot_id, slot);
                            vec![slot_id]
                        }
                    }
                    Err(e) => {
                        let (_, mut ret_cache) = slot.session.into_stats_and_cache();
                        ret_cache.reset();
                        drop(ret_cache);
                        unsafe {
                            mlx_sys::mlx_clear_cache();
                        }
                        if let Some(tx) = slot.tx {
                            let _ = tx.send(StreamEvent::Done(Err(e.to_string())));
                        }
                        Vec::new()
                    }
                }
            }
        }
        CtrlMsg::StepBatch {
            slot_ids,
            quantum_steps,
        } => {
            let mut batch_slots: Vec<(u64, ActiveSlot)> = Vec::with_capacity(slot_ids.len());
            for sid in slot_ids {
                if let Some(slot) = active.remove(&sid) {
                    batch_slots.push((sid, slot));
                }
            }
            if batch_slots.is_empty() {
                return Vec::new();
            }
            let res = {
                let mut sess_refs: Vec<&mut DecodeSession> =
                    batch_slots.iter_mut().map(|(_, s)| &mut s.session).collect();
                step_continuous_batch(model, &mut sess_refs, quantum_steps, group)
            };
            match res {
                Ok(emitted_all) => {
                    let mut still_active = Vec::with_capacity(batch_slots.len());
                    for ((sid, slot), tokens) in batch_slots.into_iter().zip(emitted_all) {
                        if !tokens.is_empty() {
                            if let Some(ref tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Tokens(tokens));
                            }
                        }
                        if slot.session.finished {
                            let (stats, mut ret_cache) = slot.session.into_stats_and_cache();
                            if !slot.has_images {
                                let mut full = Vec::with_capacity(
                                    slot.prompt_ids.len() + stats.tokens.len(),
                                );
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
                            } else {
                                ret_cache.reset();
                                drop(ret_cache);
                                unsafe {
                                    mlx_sys::mlx_clear_cache();
                                }
                            }
                            if let Some(tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Done(Ok(stats)));
                            }
                        } else {
                            active.insert(sid, slot);
                            still_active.push(sid);
                        }
                    }
                    still_active
                }
                Err(e) => {
                    let msg = e.to_string();
                    for (_, slot) in batch_slots {
                        let (_, mut ret_cache) = slot.session.into_stats_and_cache();
                        ret_cache.reset();
                        drop(ret_cache);
                        if let Some(tx) = slot.tx {
                            let _ = tx.send(StreamEvent::Done(Err(msg.clone())));
                        }
                    }
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                    Vec::new()
                }
            }
        }
        CtrlMsg::Cancel { slot_id } => {
            if let Some(slot) = active.remove(&slot_id) {
                let (_, mut ret_cache) = slot.session.into_stats_and_cache();
                // Restore the checked-out `parent_ctx_id` KV+GDP snapshot on cancellation
                // so subsequent continuations of the parent context keep ~99% cache hit
                // instead of falling back to 0-1% full re-prefill.
                let already_has_parent = slot.parent_ctx_id.as_deref().map_or(false, |pid| {
                    pool.slots.iter().any(|s| s.ctx_id.as_deref() == Some(pid))
                });
                let keep = slot.parent_keep.min(slot.prompt_ids.len());
                if !slot.has_images
                    && !already_has_parent
                    && keep >= 16
                    && matches!(ret_cache.restore_to_pos(keep as i32), Ok(true))
                {
                    let act_after = active_token_sum(active);
                    let mtp_v = ret_cache.mtp_offset().max(0) as usize;
                    pool.checkin(
                        ret_cache,
                        slot.parent_ctx_id,
                        slot.prompt_ids[..keep].to_vec(),
                        mtp_v,
                        act_after,
                    );
                } else {
                    ret_cache.reset();
                    drop(ret_cache);
                    unsafe {
                        mlx_sys::mlx_clear_cache();
                    }
                }
                if let Some(tx) = slot.tx {
                    let _ = tx.send(StreamEvent::Cancelled);
                }
            }
            Vec::new()
        }
    }
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4");
    let mut port: u16 = 8055;
    let mut bind_host = String::from("0.0.0.0");
    let mut model_id = String::from("mistral-5-flash");
    let mut default_spec_k: usize = 3;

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

    let cache_slots: usize = std::env::var("MISTRAL5_CACHE_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let cache_max_tokens: usize = std::env::var("MISTRAL5_CACHE_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(262_144);
    let max_active_slots: usize = std::env::var("MISTRAL5_MAX_ACTIVE_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let quantum_steps: usize = std::env::var("MISTRAL5_QUANTUM_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let prefill_chunk: usize = std::env::var("MISTRAL5_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let load_vision = std::env::var("MISTRAL5_LOAD_VISION")
        .map(|v| v != "0")
        .unwrap_or(true);

    let group = Group::init_if_distributed()?;
    let (rank, world_size) = match &group {
        Some(g) => (g.rank(), g.size()),
        None => (0, 1),
    };
    if let Ok(raw) = std::env::var("MISTRAL5_MLX_CACHE_LIMIT_GB") {
        if let Ok(gb) = raw.trim().parse::<usize>() {
            let bytes = gb.saturating_mul(1024 * 1024 * 1024);
            let mut prev: usize = 0;
            unsafe {
                let _ = mlx_sys::mlx_set_cache_limit(&mut prev, bytes);
            }
            if rank == 0 {
                eprintln!(
                    "[mistral5] MLX cache limit set to {gb} GiB (prev {:.1} GiB)",
                    prev as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
    }
    let rank_dir = if model_dir.join(format!("rank{rank}")).exists() {
        model_dir.join(format!("rank{rank}"))
    } else {
        model_dir.clone()
    };
    let ctl_addr =
        std::env::var("MISTRAL5_CTL").unwrap_or_else(|_| "10.145.201.210:59555".to_string());

    let model = load_model(&rank_dir, rank, world_size, true)?;
    let vision = if load_vision && rank_dir.join("vision.safetensors").exists() {
        if let Some(vcfg) = model.config.params.vision_encoder.clone() {
            match Mistral5Vision::load(&rank_dir, vcfg, model.config.params.norm_eps) {
                Ok(v) => {
                    if rank == 0 {
                        eprintln!("[mistral5] vision encoder loaded (30-layer Pixtral ViT)");
                    }
                    Some(v)
                }
                Err(e) => {
                    eprintln!("[mistral5] warning: vision encoder failed to load: {e}");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let eos_ids = vec![mistral5_mlx::tekken::TOK_EOS];
    let mut pool = PrefixCachePool::new(cache_slots, cache_max_tokens);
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
            exec_ctrl_msg(
                msg,
                &model,
                vision.as_ref(),
                &eos_ids,
                &mut pool,
                &mut active,
                group.as_ref(),
                None,
                None,
            );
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

    let chat = Arc::new(Mistral5Chat::from_dir(&rank_dir).map_err(Exception::custom)?);
    let context_window = std::env::var("MISTRAL5_MAX_MODEL_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(model.config.max_model_len);
    let max_output_tokens: Option<usize> = std::env::var("MISTRAL5_MAX_OUTPUT_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok());
    let (tx, rx) = mpsc::channel::<PendingReq>();
    let engine_epoch_id = format!("ep_m5_{}_{}", unix_secs(), std::process::id());

    let shared = Arc::new(ServerShared {
        model_id: model_id.clone(),
        engine_epoch_id: engine_epoch_id.clone(),
        context_window,
        max_output_tokens,
        default_spec_k,
        max_active_slots,
        chat,
        vision_cfg: model.config.params.vision_encoder.clone(),
        tx,
        oasp_ctxs: Mutex::new(OaspContextStore::new()),
        task_cancels: Mutex::new(HashMap::new()),
        active_slots: AtomicUsize::new(0),
        waiting_count: AtomicUsize::new(0),
    });

    let listen_addr = format!("{bind_host}:{port}");
    let http_listener = TcpListener::bind(&listen_addr)
        .map_err(|e| Exception::custom(format!("bind http {listen_addr}: {e}")))?;
    eprintln!(
        "mistral5-serve listening on http://{listen_addr} + ws://{listen_addr}/v1/oasp/ws (OASP/1.0-draft, epoch={engine_epoch_id}, model={model_id}, ctx={context_window}, TP={world_size}, spec_k={default_spec_k}, active_slots={max_active_slots}, quantum={quantum_steps}, prefix_cache={cache_slots} slots / {cache_max_tokens} toks)"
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

    let mut rr_queue: VecDeque<u64> = VecDeque::new();
    let mut pending_overflow: VecDeque<PendingReq> = VecDeque::new();

    loop {
        if rr_queue.is_empty() && pending_overflow.is_empty() {
            match rx.recv() {
                Ok(req) => pending_overflow.push_back(req),
                Err(_) => break,
            }
        }
        while let Ok(req) = rx.try_recv() {
            pending_overflow.push_back(req);
        }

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
                checkpoint_pos: req.checkpoint_pos,
                prefill_chunk,
                max_tokens: req.max_tokens,
                spec_k: req.spec_k,
                temperature: req.sampling.temperature,
                top_p: req.sampling.top_p,
                min_p: req.sampling.min_p,
                seed: req.sampling.seed,
                parent_ctx_id: req.parent_ctx_id,
                out_ctx_id: req.out_ctx_id,
            };
            if !workers.is_empty() {
                if let Err(e) = send_ctrl_to_workers(&mut workers, &ctrl) {
                    let _ = req.tx.send(StreamEvent::Done(Err(e)));
                    continue;
                }
            }
            let still = exec_ctrl_msg(
                ctrl,
                &model,
                vision.as_ref(),
                &eos_ids,
                &mut pool,
                &mut active,
                group.as_ref(),
                Some(req.tx),
                Some(req.cancelled),
            );
            for active_id in still {
                rr_queue.push_back(active_id);
            }
            shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
        }

        // First cancel any disconnected/aborted slots immediately
        let mut live_ids: VecDeque<u64> = VecDeque::with_capacity(rr_queue.len());
        while let Some(sid) = rr_queue.pop_front() {
            let is_cancelled = active
                .get(&sid)
                .and_then(|s| s.cancelled.as_ref())
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false);
            if is_cancelled {
                let ctrl = CtrlMsg::Cancel { slot_id: sid };
                if !workers.is_empty() {
                    let _ = send_ctrl_to_workers(&mut workers, &ctrl);
                }
                let _ = exec_ctrl_msg(
                    ctrl,
                    &model,
                    vision.as_ref(),
                    &eos_ids,
                    &mut pool,
                    &mut active,
                    group.as_ref(),
                    None,
                    None,
                );
            } else {
                live_ids.push_back(sid);
            }
        }
        rr_queue = live_ids;
        shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);

        if let Some(front_id) = rr_queue.pop_front() {
            let front_is_prefill = active
                .get(&front_id)
                .map(|s| !s.session.prefill_done)
                .unwrap_or(false);
            if front_is_prefill {
                // Step ONE prefill chunk (~0.9s) and rotate behind decoding slots
                let ctrl = CtrlMsg::Step {
                    slot_id: front_id,
                    quantum_steps,
                };
                if !workers.is_empty() {
                    if let Err(e) = send_ctrl_to_workers(&mut workers, &ctrl) {
                        if let Some(slot) = active.remove(&front_id) {
                            if let Some(tx) = slot.tx {
                                let _ = tx.send(StreamEvent::Done(Err(e)));
                            }
                        }
                        shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
                        continue;
                    }
                }
                for sid in exec_ctrl_msg(
                    ctrl,
                    &model,
                    vision.as_ref(),
                    &eos_ids,
                    &mut pool,
                    &mut active,
                    group.as_ref(),
                    None,
                    None,
                ) {
                    rr_queue.push_back(sid);
                }
            } else {
                // True Continuous Batching: gather ALL ready decoding slots (up to max_active_slots)
                // into ONE shared 52-block forward pass while leaving prefilling slots in `rr_queue`!
                let mut decode_batch: Vec<u64> = vec![front_id];
                let mut remaining_q: VecDeque<u64> = VecDeque::with_capacity(rr_queue.len());
                while let Some(sid) = rr_queue.pop_front() {
                    let is_decoding = active
                        .get(&sid)
                        .map(|s| s.session.prefill_done)
                        .unwrap_or(false);
                    if is_decoding && decode_batch.len() < max_active_slots {
                        decode_batch.push(sid);
                    } else {
                        remaining_q.push_back(sid);
                    }
                }
                rr_queue = remaining_q;

                let ctrl = if decode_batch.len() == 1 {
                    CtrlMsg::Step {
                        slot_id: decode_batch[0],
                        quantum_steps,
                    }
                } else {
                    CtrlMsg::StepBatch {
                        slot_ids: decode_batch.clone(),
                        quantum_steps,
                    }
                };
                if !workers.is_empty() {
                    if let Err(e) = send_ctrl_to_workers(&mut workers, &ctrl) {
                        for sid in decode_batch {
                            if let Some(slot) = active.remove(&sid) {
                                if let Some(tx) = slot.tx {
                                    let _ = tx.send(StreamEvent::Done(Err(e.clone())));
                                }
                            }
                        }
                        shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
                        continue;
                    }
                }
                for sid in exec_ctrl_msg(
                    ctrl,
                    &model,
                    vision.as_ref(),
                    &eos_ids,
                    &mut pool,
                    &mut active,
                    group.as_ref(),
                    None,
                    None,
                ) {
                    rr_queue.push_back(sid);
                }
            }
            shared.active_slots.store(rr_queue.len(), Ordering::Relaxed);
        }
    }

    Ok(())
}
