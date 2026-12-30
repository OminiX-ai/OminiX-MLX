//! `dsv41-serve <model_dir> <engram_consts> [--port 8013] [--key-file F] [--slots 8] [--layers 40] [--name N]
//! [--alone [--shard-of N]]`: DeepSeek V4.1 behind an OpenAI-compatible API (`/v1/chat/completions`,
//! `/v1/completions`, `/v1/models`, streaming as mlx-serve streams).
//!
//! Every rank runs this binary (launched as `dsv41-rank` is, with JACCL's environment). Rank 0 serves HTTP, renders
//! chats (mlx-serve's DeepSeek V4.1 template), schedules, and sends each serving operation (`serve::Op`) to the other
//! ranks over a TCP control channel (`DSV41_CTL`, default 127.0.0.1:59500: rank 0 listens, the others connect)
//! before applying it itself; the others apply the same operations in the same order.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deepseek_v41_mlx::{
    chat::{
        expand_image_tokens, normalize_chat_messages_multimodal, parse_dsml_tool_calls,
        responses_input_to_messages_multimodal, thinking_of, ChatRequest, Detok, DsmlStream,
        ParsedToolCall, Template, ThinkSplit, Tokens,
    },
    dist::Group,
    kdn_bridge::{
        build_health_payload, build_kdn_directory_payload, parse_kdn_export_body,
        parse_kdn_import_body, MlxKdnBridge,
    },
    model::{RankModel, Sampling},
    serve::{Engine, Op, SliceAt},
    tiered_kdn::TieredKdnStore,
    vision::{
        preprocess_image_source, PreprocessedImage, VisionConfig, VisionEmbeds,
        VisionEncoder, IMAGE_TOKEN_ID,
    },
};
use lmkdn::dsv41::DSV41_DEFAULT_BLOCK_TOKENS;
use lmkdn::{
    ChunkId, DSV41_PROFILE_ID, KvDeviceBridge, MemoryKvStore, PrefixChainHasher, SwaRecomputeHint,
    TcpKvServer, TcpTransportConfig, TransferPolicy,
};
use mlx_rs::error::Exception;
use oasp_semantic::{
    build_checkpoint_report, parse_request_semantics, plan_request_semantics, AnchorRegistry,
    SemanticScanPlan, SemanticTokenVocab, SpillTierDirective,
};
use rayon::prelude::*;
use serde_json::{json, Value};

extern "C" {
    fn _exit(code: i32) -> !;
}

fn now_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn log(msg: &str) {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    eprintln!("[serve {:.3}] {msg}", t);
}

// ---------------------------------------------------------------------------------------------------------------
// what the HTTP side hands the scheduler, and what comes back

enum Event {
    /// Text of the answer so far: reasoning and content parts.
    Delta { reasoning: String, content: String },
    /// OASP chunked prefill progress notification.
    PrefillProgress { tokens_done: usize, tokens_total: usize },
    /// OASP preemption notification when a higher-priority task pauses this prefill at a chunk boundary.
    Preempted { tokens_done: usize, tokens_total: usize },
    Done { finish: &'static str, prompt: usize, cached: usize, completion: usize, reasoning: usize, kv_tier: &'static str },
    Failed(String),
}

/// OASP/1.0-draft scheduling metadata attached to every `Job` (ADR 0003).
#[derive(Clone)]
struct ScheduleMeta {
    class: &'static str,
    /// Dynamic priority (0..=255), atomically mutable live via `POST /v1/oasp/reprioritize` / `straggler_boost`.
    priority: Arc<AtomicU8>,
    /// Target first-token deadline (clock starts at server receipt `enqueued_at`).
    ttft_deadline_at: Option<Instant>,
    /// Target completion deadline (checked pre-admission and post-admission under `abort_if_missed`).
    completion_deadline_at: Option<Instant>,
    drop_if_missed: bool,
    abort_if_missed: bool,
    /// True when this request's decode slot can yield/be paused or evicted for higher-priority traffic
    /// (`batch` / `background` by default, or explicit `preemptible: true`).
    preemptible: bool,
    /// True when this request's long prefill (>4K uncached tokens) can be 4K-chunked and paused-in-slot
    /// for higher-priority traffic (`agent`, `batch`, `background` by default unless `preemptible: false`).
    prefill_preemptible: bool,
    /// Non-None when this job is a seamless continuation of an evicted decode slot (`paused_decode` key).
    resume_id: Option<u64>,
    enqueued_at: Instant,
    /// Cooperative cancel flag checked on admission, chunk boundaries, and every decode step.
    cancel: Arc<AtomicBool>,
}

impl ScheduleMeta {
    fn default_agent() -> Self {
        Self {
            class: "agent",
            priority: Arc::new(AtomicU8::new(140)),
            ttft_deadline_at: None,
            completion_deadline_at: None,
            drop_if_missed: false,
            abort_if_missed: false,
            preemptible: false,
            prefill_preemptible: true,
            resume_id: None,
            enqueued_at: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    fn from_request_body(body: &Value) -> Self {
        let sched = body
            .get("x_ominix_schedule")
            .or_else(|| body.get("schedule"));
        let raw_class = sched
            .and_then(|s| s.get("class"))
            .and_then(Value::as_str)
            .unwrap_or("agent");
        let (class, default_prio, default_preemptible): (&'static str, u8, bool) = match raw_class {
            "interactive" => ("interactive", 220, false),
            "control" => ("control", 190, false),
            "agent" => ("agent", 140, false),
            "batch" => ("batch", 80, true),
            "background" => ("background", 20, true),
            _ => ("agent", 140, false),
        };
        let prio = sched
            .and_then(|s| s.get("priority"))
            .and_then(Value::as_u64)
            .map(|p| p.min(255) as u8)
            .unwrap_or(default_prio);
        let explicit_preemptible = sched
            .and_then(|s| s.get("preemptible"))
            .and_then(Value::as_bool);
        let preemptible = explicit_preemptible.unwrap_or(default_preemptible);
        // Agent (140) and below default to 4K-chunked prefill preemption so 100K agent prefills yield
        // to interactive (220) / control (190) requests at 4K boundaries without yielding to sibling agents.
        let prefill_preemptible = explicit_preemptible.unwrap_or(prio < 170);
        let now = Instant::now();
        let ttft_deadline_at = sched
            .and_then(|s| s.get("ttft_deadline_ms").or_else(|| s.get("deadline_ms")))
            .and_then(Value::as_u64)
            .map(|ms| now + Duration::from_millis(ms));
        let completion_deadline_at = sched
            .and_then(|s| s.get("completion_deadline_ms"))
            .and_then(Value::as_u64)
            .map(|ms| now + Duration::from_millis(ms));
        let policy = sched
            .and_then(|s| s.get("deadline_policy"))
            .and_then(Value::as_str)
            .unwrap_or("best_effort");
        let abort_if_missed = policy == "abort_if_missed";
        let drop_if_missed = policy == "drop_if_missed" || abort_if_missed;
        Self {
            class,
            priority: Arc::new(AtomicU8::new(prio)),
            ttft_deadline_at,
            completion_deadline_at,
            drop_if_missed,
            abort_if_missed,
            preemptible,
            prefill_preemptible,
            resume_id: None,
            enqueued_at: now,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    fn priority_now(&self) -> u8 {
        self.priority.load(Ordering::Relaxed)
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn is_completion_expired(&self, now: Instant) -> bool {
        self.abort_if_missed && self.completion_deadline_at.is_some_and(|dl| now >= dl)
    }

    fn earliest_deadline(&self) -> Option<Instant> {
        match (self.ttft_deadline_at, self.completion_deadline_at) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

/// Live cluster-engine telemetry published by the scheduler loop for `GET /v1/oasp/state`.
#[derive(Clone, Default)]
struct EngineTelemetry {
    engine_epoch_id: String,
    active_slots: usize,
    max_slots: usize,
    waiting_count: usize,
    prefill_queue_tokens: usize,
    reading_active: bool,
    reading_class: &'static str,
    starvation_policy: &'static str,
    preemption_mode: &'static str,
    l1_entries: usize,
    l1_tokens: usize,
    l1_budget: usize,
    l15_entries: usize,
    l2_entries: usize,
    preemptions_total: u64,
    deadlines_dropped_total: u64,
    cancellations_total: u64,
    starvation_promotions_total: u64,
    est_ttft_interactive_ms: u64,
    est_ttft_control_ms: u64,
    est_ttft_agent_ms: u64,
    est_ttft_batch_ms: u64,
    est_ttft_background_ms: u64,
}

struct Job {
    prompt: Vec<i32>,
    /// Tokens of the prompt's stable part (where the prefix cache keeps the session).
    stable: usize,
    sampling: Sampling,
    max_tokens: usize,
    thinking: bool,
    stop: Vec<String>,
    events: Sender<Event>,
    /// `"x_one_call": true` in a request (a lab switch): its prompt read in one call, no cache entry.
    one_call: bool,
    /// Skip writing this request's prefix to L1/L1.5/L2 KV cache (`store: false` or `cache_retention: "none"`).
    /// Prefix cache reads are still honored.
    no_cache: bool,
    /// `POST /v1/responses` with `"generate": false`: prefill & cache prefix without decoding or holding a slot.
    warm_only: bool,
    /// `"ignore_eos": true` (what the AgentX harness sends, as vLLM and mlx-serve take it): end-of-text does not end
    /// the request, which runs to its token limit (stop strings still end it).
    ignore_eos: bool,
    /// `POST /x/set`: no request, a runtime switch (`Op::Set` on every rank; `admit_per_step` is the scheduler's own),
    /// applied when the scheduler next takes jobs.
    set: Option<(String, i64)>,
    /// Short requests first: the tokens this job has to read, and the cache state that was found at (`next_entry`).
    need: Option<(u64, usize)>,
    /// Short requests first: how many times a shorter job behind this one went ahead of it.
    passed: usize,
    /// Pre-built prompt suffix index (constructed on the HTTP handler thread so admission never stalls decode).
    copy_history: Option<CopyHistory>,
    /// OASP/1.0 priority, deadline, preemption, and cancellation metadata.
    sched: ScheduleMeta,
    /// Precomputed BF16 vision embeddings for every `IMAGE_TOKEN_ID` (129264) in `prompt` (None for text-only).
    vision: Option<VisionEmbeds>,
    /// Collision-free cache-key tokens with image SHA-256 sentinels for L1/L1.5/L2/peer KV lookup (None for text-only).
    cache_tokens: Option<Vec<i32>>,
    /// Serialized rank-0 Metal vision encoding request executed on the scheduler thread (keeps all MLX GPU ops single-threaded).
    encode_vision: Option<(Vec<PreprocessedImage>, Sender<Result<Vec<Arc<CachedImage>>, String>>)>,
    /// Serialized rank-0 LMKDN KV cache install/extract operation executed strictly on the scheduler thread.
    kdn_op: Option<KdnSchedulerOp>,
}

enum KdnSchedulerOp {
    InstallSession {
        prompt_tokens: Vec<i32>,
        frames_b64: Vec<String>,
        swa_elided: bool,
        reply: Sender<Result<u64, String>>,
    },
    StageFromCache {
        prompt_tokens: Vec<i32>,
        ctx_id: Option<String>,
        include_swa: bool,
        reply: Sender<Result<Vec<ChunkId>, String>>,
    },
    ProbePrefix {
        prompt_tokens: Vec<i32>,
        stable: usize,
        reply: Sender<usize>,
    },
}

impl Job {
    #[inline]
    fn cache_key(&self) -> &[i32] {
        self.cache_tokens.as_deref().unwrap_or(&self.prompt)
    }
}

/// Slices the exact vision embedding rows corresponding to `IMAGE_TOKEN_ID` positions in `prompt[range]`.
fn slice_vision_for_range(
    prompt: &[i32],
    vision: Option<&VisionEmbeds>,
    range: std::ops::Range<usize>,
) -> Result<Option<VisionEmbeds>, Exception> {
    let Some(v) = vision else {
        return Ok(None);
    };
    let vis_start = prompt[..range.start].iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    let vis_len = prompt[range].iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    if vis_len == 0 {
        return Ok(None);
    }
    Ok(Some(v.slice_rows(vis_start, vis_len)?))
}

// ---------------------------------------------------------------------------------------------------------------
// the control channel

struct Workers {
    conns: Vec<TcpStream>,
}

impl Workers {
    /// Rank 0: listens on `addr` and takes a connection from each of the `n` other ranks (each sends its rank first).
    fn accept(addr: &str, n: usize) -> std::io::Result<Self> {
        let mut conns: Vec<Option<TcpStream>> = (0..n).map(|_| None).collect();
        if n == 0 {
            return Ok(Self { conns: Vec::new() });
        }
        let listener = TcpListener::bind(addr)?;
        log(&format!("control channel on {addr}: waiting for {n} ranks"));
        let mut got = 0;
        while got < n {
            let (c, _) = listener.accept()?;
            c.set_nodelay(true)?;
            let mut line = String::new();
            BufReader::new(c.try_clone()?).read_line(&mut line)?;
            let r: usize = line.trim().parse().map_err(|_| std::io::Error::other("a rank number"))?;
            if r == 0 || r > n || conns[r - 1].is_some() {
                return Err(std::io::Error::other(format!("rank {r} twice or out of range")));
            }
            conns[r - 1] = Some(c);
            got += 1;
            log(&format!("control channel: rank {r} joined ({got} of {n})"));
        }
        Ok(Self { conns: conns.into_iter().map(|c| c.expect("every rank")).collect() })
    }

    fn send(&mut self, op: &Op) -> std::io::Result<()> {
        let line = op.to_line();
        for c in &mut self.conns {
            c.write_all(line.as_bytes())?;
        }
        Ok(())
    }
}

/// Every rank: `op` to the other ranks (rank 0), then applied here.
fn run(eng: &mut Engine, workers: &mut Workers, op: &Op, group: Option<&Group>) -> Result<Vec<(i32, Vec<i32>)>, Exception> {
    workers.send(op).map_err(|e| Exception::custom(format!("the control channel: {e}")))?;
    eng.apply(op, group)
}

/// Like `run`, passing an optional Rank-0 hybrid DSpark -> Copy suffix extender into `apply_with_extender`.
fn run_with_extender(
    eng: &mut Engine,
    workers: &mut Workers,
    op: &Op,
    group: Option<&Group>,
    copy_extender: Option<deepseek_v41_mlx::model::CopyExtendFn<'_>>,
) -> Result<Vec<(i32, Vec<i32>)>, Exception> {
    workers.send(op).map_err(|e| Exception::custom(format!("the control channel: {e}")))?;
    eng.apply_with_extender(op, group, copy_extender)
}

fn worker_loop(eng: &mut Engine, addr: &str, rank: i32, group: Option<&Group>) -> Result<(), Exception> {
    let t = Instant::now();
    let c = loop {
        match TcpStream::connect(addr) {
            Ok(c) => break c,
            Err(_) if t.elapsed().as_secs() < 600 => std::thread::sleep(std::time::Duration::from_millis(500)),
            Err(e) => return Err(Exception::custom(format!("rank {rank}: no control channel at {addr}: {e}"))),
        }
    };
    c.set_nodelay(true).ok();
    let mut w = c.try_clone().map_err(|e| Exception::custom(e.to_string()))?;
    w.write_all(format!("{rank}\n").as_bytes()).map_err(|e| Exception::custom(e.to_string()))?;
    log(&format!("rank {rank}: joined rank 0's control channel at {addr}"));
    let mut r = BufReader::new(c);
    let mut line = String::new();
    // `DSV41_SERVE_TIME=1`: a worker's wait for its next op after a step and the step itself, every 500 steps
    let timed = std::env::var("DSV41_SERVE_TIME").is_ok();
    let (mut waited, mut applied, mut steps) = (0.0f64, 0.0f64, 0u64);
    let mut after_step: Option<Instant> = None;
    loop {
        line.clear();
        let n = r.read_line(&mut line).map_err(|e| Exception::custom(e.to_string()))?;
        let got = Instant::now();
        if n == 0 {
            log(&format!("rank {rank}: rank 0 closed the control channel"));
            return Ok(());
        }
        let op = Op::from_line(&line).map_err(Exception::custom)?;
        if matches!(op, Op::Quit) {
            return Ok(());
        }
        if matches!(op, Op::Warm) {
            log(&format!("rank {rank}: warming"));
        }
        let is_step = matches!(op, Op::Step { .. } | Op::CopyStep { .. } | Op::GroupCopyStep { .. });
        if is_step {
            if let Some(t) = after_step.take() {
                waited += (got - t).as_secs_f64();
            }
        }
        eng.apply(&op, group)?;
        if is_step {
            applied += got.elapsed().as_secs_f64();
            steps += 1;
            after_step = Some(Instant::now());
            if timed && steps % 500 == 0 {
                log(&format!("rank {rank}: {:.3} ms a step waiting for the next op after a step, {:.2} ms applying it (means of the last 500)", waited / 500.0 * 1e3, applied / 500.0 * 1e3));
                waited = 0.0;
                applied = 0.0;
            }
        } else {
            after_step = None;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the scheduler (rank 0)

/// Saved streaming decode state when a preemptible low-priority decode slot is evicted
/// under full-slot contention (`live.len() >= n_slots`) so it resumes seamlessly with zero
/// lost or duplicated tokens once a slot opens.
struct ResumeDecodeState {
    orig_prompt_len: usize,
    detok: Detok,
    split: ThinkSplit,
    generated: usize,
    reasoning_tokens: usize,
    cached: usize,
    held: String,
    generated_tokens: Vec<i32>,
}

struct Request {
    job: Job,
    slot: i32,
    orig_prompt_len: usize,
    detok: Detok,
    split: ThinkSplit,
    generated: usize,
    reasoning_tokens: usize,
    cached: usize,
    kv_tier: &'static str,
    /// Content not yet handed out (held back while it could be the start of a stop string).
    held: String,
    done: Option<&'static str>,
    unindexed: Vec<i32>,
    /// All token IDs generated so far for this request (used for lossless evict-and-resume).
    generated_tokens: Vec<i32>,
    /// Timestamp when this decode request was paused in-slot to yield to higher-priority live turns.
    decode_paused_since: Option<Instant>,
    copy_history: Option<CopyHistory>,
    copy_proposed: usize,
    copy_accepted: usize,
    copy_shared_proposed: usize,
    /// Unlocked after a verified 16-token copy hit (lets `copy_min_match < 16` shorten matches during real edits
    /// without causing false-positive 8-token triggers or extra prompt indexing on prose).
    copy_armed: bool,
    /// Online EMA of per-verified-row copy survival probability and consecutive full-copy hit streak (`copy_v2`).
    copy_ema: f32,
    copy_verified_ema_n: usize,
    copy_streak: usize,
}

const COPY_MATCH: usize = 16;
const COPY_SHORT: usize = 8;
const COPY_POS_CAP: usize = 8;
const SHARED_COPY_SEP: i32 = -1;
const SHARED_COPY_GEN_MAX: usize = 131_072;
const SHARED_COPY_REQ_CAP: usize = 32_768;

/// Fixed-capacity inline ring of the last 4 positions where an n-gram occurred (zero heap allocation per entry).
#[derive(Clone, Copy, Default)]
struct CopyPos {
    len: u8,
    pos: [u32; COPY_POS_CAP],
}

impl CopyPos {
    fn push(&mut self, p: usize) {
        let p = p as u32;
        if (self.len as usize) < COPY_POS_CAP {
            self.pos[self.len as usize] = p;
            self.len += 1;
        } else {
            self.pos.copy_within(1..COPY_POS_CAP, 0);
            self.pos[COPY_POS_CAP - 1] = p;
        }
    }

    fn last(&self) -> usize {
        self.pos[(self.len - 1) as usize] as usize
    }

    fn iter_rev(&self) -> impl Iterator<Item = usize> + '_ {
        self.pos[..self.len as usize].iter().rev().map(|&p| p as usize)
    }
}

/// History contains the original prompt and only the committed output of this request.
#[derive(Default)]
struct CopyHistory {
    tokens: Vec<i32>,
    following: HashMap<[i32; COPY_MATCH], CopyPos>,
    following8: HashMap<[i32; COPY_SHORT], CopyPos>,
    short_indexed: bool,
}

impl CopyHistory {
    fn from_tokens(prompt: &[i32], extra: impl Iterator<Item = i32>) -> Self {
        let cap = prompt.len() + 64;
        let mut h = Self {
            tokens: Vec::with_capacity(cap),
            following: HashMap::with_capacity(prompt.len()),
            following8: HashMap::new(),
            short_indexed: false,
        };
        for &t in prompt {
            h.push(t);
        }
        for t in extra {
            h.push(t);
        }
        h
    }

    fn push(&mut self, token: i32) {
        let pos = self.tokens.len();
        if let Some(suffix) = self.suffix().copied() {
            self.following.entry(suffix).or_default().push(pos);
        }
        if self.short_indexed {
            if let Some(short) = self.suffix8().copied() {
                self.following8.entry(short).or_default().push(pos);
            }
        }
        self.tokens.push(token);
    }

    fn ensure_short_index(&mut self) {
        if self.short_indexed {
            return;
        }
        self.short_indexed = true;
        if self.tokens.len() <= COPY_SHORT {
            return;
        }
        self.following8.reserve(self.tokens.len() - COPY_SHORT);
        for i in COPY_SHORT..self.tokens.len() {
            let key: [i32; COPY_SHORT] = self.tokens[i - COPY_SHORT..i].try_into().expect("8");
            self.following8.entry(key).or_default().push(i);
        }
    }

    fn suffix(&self) -> Option<&[i32; COPY_MATCH]> {
        self.tokens.get(self.tokens.len().checked_sub(COPY_MATCH)?..)?.try_into().ok()
    }

    fn suffix8(&self) -> Option<&[i32; COPY_SHORT]> {
        self.tokens.get(self.tokens.len().checked_sub(COPY_SHORT)?..)?.try_into().ok()
    }

    #[cfg(test)]
    fn draft(&mut self, limit: usize) -> Option<&[i32]> {
        self.draft_min(limit, COPY_MATCH)
    }

    /// Suffix lookup with configurable minimum match length (`COPY_SHORT..=COPY_MATCH`): prefers an exact 16-token
    /// match, then falls back to an 8-token match whose proposal length is scaled to the matched suffix length.
    fn draft_min(&mut self, limit: usize, min_match: usize) -> Option<&[i32]> {
        if let Some(starts) = self.suffix().and_then(|s| self.following.get(s)) {
            let start = starts.last();
            let len = limit.min(self.tokens.len() - start);
            return (len >= 4).then(|| &self.tokens[start..start + len]);
        }
        if min_match < COPY_MATCH {
            self.ensure_short_index();
            let start = self.following8.get(self.suffix8()?)?.last();
            let n = self.tokens.len();
            let mut matched = COPY_SHORT;
            while matched < COPY_MATCH && start > matched && n > matched && self.tokens[start - 1 - matched] == self.tokens[n - 1 - matched] {
                matched += 1;
            }
            if matched >= min_match {
                let len = limit.min(matched).min(n - start);
                return (len >= 4).then(|| &self.tokens[start..start + len]);
            }
        }
        None
    }

    fn tail(&self, max_len: usize) -> &[i32] {
        &self.tokens[self.tokens.len().saturating_sub(max_len)..]
    }

    /// Cross-session exact-16-token lookup against an external `tail` (up to 64 tokens backward match),
    /// stopping at segment separator sentinels (`< 0`) so proposals never cross request boundaries.
    fn draft_v2_for_tail(&self, tail: &[i32], limit: usize) -> Option<(&[i32], usize)> {
        const MAX_BACK: usize = 64;
        if tail.len() < COPY_MATCH || limit < 4 {
            return None;
        }
        let key: [i32; COPY_MATCH] = tail[tail.len() - COPY_MATCH..].try_into().ok()?;
        let starts = self.following.get(&key)?;
        let n = self.tokens.len();
        let mut best: Option<(usize, usize, usize)> = None; // (matched, start, avail)
        for start in starts.iter_rev() {
            let max_avail = limit.min(n - start);
            let avail = self.tokens[start..start + max_avail]
                .iter()
                .position(|&t| t < 0)
                .unwrap_or(max_avail);
            if avail < 4 {
                continue;
            }
            let mut m = COPY_MATCH;
            while m < MAX_BACK
                && start > m
                && tail.len() > m
                && self.tokens[start - 1 - m] >= 0
                && self.tokens[start - 1 - m] == tail[tail.len() - 1 - m]
            {
                m += 1;
            }
            if best.is_none_or(|(bm, _, _)| m > bm) {
                best = Some((m, start, avail));
                if m >= MAX_BACK {
                    break;
                }
            }
        }
        let (matched, start, avail) = best?;
        let cap = if matched >= 32 {
            limit
        } else if matched >= 24 {
            limit.min(10)
        } else {
            limit.min(6)
        };
        let len = cap.min(avail);
        (len >= 4).then(|| (&self.tokens[start..start + len], matched))
    }

    /// Virtual-tail lookup against this session's `CopyHistory` (used by Hybrid DSpark -> Copy Suffix Extension):
    /// checks 16-token exact index first, then falls back to 8-token index requiring `>= min_match` (typically 12)
    /// consecutive matching tokens ending at the end of `tail`.
    fn draft_v2_for_tail_min(&mut self, tail: &[i32], limit: usize, min_match: usize) -> Option<(&[i32], usize)> {
        if self.draft_v2_for_tail(tail, limit).is_some() {
            return self.draft_v2_for_tail(tail, limit);
        }
        const MAX_BACK: usize = 64;
        if min_match >= COPY_MATCH || tail.len() < COPY_SHORT || limit < 2 {
            return None;
        }
        self.ensure_short_index();
        let key8: [i32; COPY_SHORT] = tail[tail.len() - COPY_SHORT..].try_into().ok()?;
        let starts = self.following8.get(&key8)?;
        let n = self.tokens.len();
        let mut best: Option<(usize, usize, usize)> = None;
        for start in starts.iter_rev() {
            let max_avail = limit.min(n - start);
            let avail = self.tokens[start..start + max_avail]
                .iter()
                .position(|&t| t < 0)
                .unwrap_or(max_avail);
            if avail < 2 {
                continue;
            }
            let mut m = COPY_SHORT;
            while m < MAX_BACK
                && start > m
                && tail.len() > m
                && self.tokens[start - 1 - m] >= 0
                && self.tokens[start - 1 - m] == tail[tail.len() - 1 - m]
            {
                m += 1;
            }
            if m >= min_match && best.is_none_or(|(bm, _, _)| m > bm) {
                best = Some((m, start, avail));
            }
        }
        let (matched, start, avail) = best?;
        let cap = limit.min(6);
        let len = cap.min(avail);
        (len >= 2).then(|| (&self.tokens[start..start + len], matched))
    }

    /// `copy_v2` suffix lookup: scans up to 8 recent occurrences per match key and selects the occurrence with the
    /// longest backward match (up to 64 tokens), returning `(draft_tokens, matched_len)` so the caller can calibrate
    /// both draft width and survival probability.
    fn draft_v2(&mut self, limit: usize, min_match: usize) -> Option<(&[i32], usize)> {
        const MAX_BACK: usize = 64;
        fn backward(tokens: &[i32], start: usize, base: usize) -> usize {
            let n = tokens.len();
            let mut m = base;
            while m < MAX_BACK && start > m && n > m && tokens[start - 1 - m] == tokens[n - 1 - m] {
                m += 1;
            }
            m
        }
        let n = self.tokens.len();
        if let Some(starts) = self.suffix().and_then(|s| self.following.get(s)) {
            let mut best: Option<(usize, usize)> = None; // (matched, start)
            for start in starts.iter_rev() {
                if n - start < 4 {
                    continue;
                }
                let m = backward(&self.tokens, start, COPY_MATCH);
                if best.is_none_or(|(bm, _)| m > bm) {
                    best = Some((m, start));
                    if m >= MAX_BACK {
                        break;
                    }
                }
            }
            if let Some((matched, start)) = best {
                let cap = if matched >= 32 {
                    limit
                } else if matched >= 24 {
                    limit.min(10)
                } else {
                    limit.min(6)
                };
                let len = cap.min(n - start);
                return (len >= 4).then(|| (&self.tokens[start..start + len], matched));
            }
        }
        if min_match < COPY_MATCH {
            self.ensure_short_index();
            let starts = self.following8.get(self.suffix8()?)?;
            let mut best: Option<(usize, usize)> = None;
            for start in starts.iter_rev() {
                if n - start < 4 {
                    continue;
                }
                let m = backward(&self.tokens, start, COPY_SHORT);
                if m >= min_match && best.is_none_or(|(bm, _)| m > bm) {
                    best = Some((m, start));
                }
            }
            if let Some((matched, start)) = best {
                let cap = limit.min(4);
                let len = cap.min(matched).min(n - start);
                return (len >= 4).then(|| (&self.tokens[start..start + len], matched));
            }
        }
        None
    }
}

/// Calibrated per-token survival probability for a `copy_v2` proposal based on backward match length, active
/// consecutive hit streak, and the slot's observed per-verified-row acceptance EMA.
fn copy_v2_prob(matched: usize, ema: f32, ema_n: usize, streak: usize) -> f32 {
    let prior = if matched >= 32 {
        if streak >= 2 { 0.97 } else { 0.95 }
    } else if matched >= 24 {
        if streak >= 2 { 0.95 } else { 0.92 }
    } else if matched >= 16 {
        0.86
    } else if matched >= 12 {
        0.74
    } else {
        0.60
    };
    if ema_n >= 8 {
        (0.5 * prior + 0.5 * ema.clamp(0.30, 0.98)).clamp(0.35, 0.98)
    } else {
        prior
    }
}

/// Optimal lone-round copy proposal width `k` in `1..=avail` and its expected committed tokens/ms under geometric
/// survival probability `p`, plain verify cost `plain_ms`, and marginal verify row cost `row_ms`.
fn optimal_lone_copy_len(p: f32, avail: usize, plain_ms: f32, row_ms: f32) -> (usize, f32) {
    let avail = avail.max(1);
    let mut best_k = 1usize;
    let mut best_rate = 0.0f32;
    let mut expected = 1.0f32;
    let mut pow = 1.0f32;
    for k in 1..=avail {
        pow *= p;
        expected += pow;
        let rate = expected / (plain_ms + row_ms * k as f32);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    (best_k, best_rate)
}

/// Bounded 2-generation rotating cross-session copy-drafting index (CPU-only, ~8-14 MB RAM, 0 GPU RAM).
/// Ingests completed requests' prompts and outputs (respecting `no_cache`) so multi-turn coding agents and
/// sibling sessions hit verbatim copy-drafting across turns/sessions without re-sending the entire file.
struct SharedCopyPool {
    active: CopyHistory,
    prev: CopyHistory,
    max_gen_tokens: usize,
}

impl Default for SharedCopyPool {
    fn default() -> Self {
        Self::new(SHARED_COPY_GEN_MAX)
    }
}

impl SharedCopyPool {
    fn new(max_gen_tokens: usize) -> Self {
        Self {
            active: CopyHistory::default(),
            prev: CopyHistory::default(),
            max_gen_tokens: max_gen_tokens.max(COPY_MATCH + 8),
        }
    }

    fn ingest_slice(&mut self, toks: &[i32]) {
        if toks.len() < COPY_MATCH + 4 {
            return;
        }
        let slice = if toks.len() > SHARED_COPY_REQ_CAP {
            &toks[toks.len() - SHARED_COPY_REQ_CAP..]
        } else {
            toks
        };
        if !self.active.tokens.is_empty() && self.active.tokens.len() + slice.len() + 1 > self.max_gen_tokens {
            self.prev = std::mem::take(&mut self.active);
        }
        if !self.active.tokens.is_empty() {
            self.active.push(SHARED_COPY_SEP);
        }
        for &t in slice {
            if t >= 0 {
                self.active.push(t);
            }
        }
    }

    fn draft_v2(&self, tail: &[i32], limit: usize) -> Option<(&[i32], usize)> {
        let a = self.active.draft_v2_for_tail(tail, limit);
        let p = self.prev.draft_v2_for_tail(tail, limit);
        match (a, p) {
            (Some(aa), Some(pp)) => Some(if pp.1 > aa.1 { pp } else { aa }),
            (Some(aa), None) => Some(aa),
            (None, Some(pp)) => Some(pp),
            (None, None) => None,
        }
    }
}

struct Entry {
    tokens: Vec<i32>,
    used: u64,
    /// True once a longer cache entry was inserted from this entry as its parent (linear conversation ancestor).
    superseded: bool,
}

struct DiskEntry {
    tokens: Vec<i32>,
    bytes: u64,
    used: u64,
    /// True once a strictly longer prefix of this conversation is also persisted on NVMe.
    superseded: bool,
}

struct Scheduler {
    entries: HashMap<u64, Entry>,
    /// L1 cache entries hydrated from LMKDN with elided SWA tails: hitting one automatically
    /// slices at `SwaRecomputeHint::tail_start_offset` so MLX recomputes ONLY the 128-token SWA tail.
    swa_elided_entries: HashSet<u64>,
    /// L1.5 4x cluster-striped parked host-RAM index on rank 0: entry id -> metadata + prefix tokens.
    striped_ram: HashMap<u64, DiskEntry>,
    /// O(1) prefix-bucket index over `striped_ram` (keyed by FNV-1a of first 256 tokens).
    striped_buckets: HashMap<u64, Vec<u64>>,
    /// L2 NVMe disk index on rank 0: content hash -> metadata + prefix tokens (rebuilt from `.kv` headers on startup).
    disk_entries: HashMap<String, DiskEntry>,
    /// O(1) prefix-bucket index over `disk_entries` (keyed by FNV-1a of first 256 tokens) for 1,000+ user scaling.
    disk_buckets: HashMap<u64, Vec<String>>,
    next_entry: u64,
    clock: u64,
    /// The cache's budget in tokens summed over its entries.
    budget: usize,
    max_entries: usize,
    /// When true (`cache_prune` switch), evict superseded linear ancestors before live leaves and cap dead ancestor
    /// tokens to `SUPERCEDED_CAP` (reclaiming ~35-40 GB/rank on multi-turn agent workloads).
    prune: bool,
}

const SUPERSEDED_CAP: usize = 2_000_000;

/// Configuration for Partial-Prefix SWA Bounded Replay (`swa_replay`, `swa_replay_window`, `swa_replay_min`).
#[derive(Clone, Copy, Debug)]
struct SwaReplayCfg {
    enabled: bool,
    /// Trailing matched tokens to replay to rebuild all 40 SWA rings (default 128, >= model_window).
    window: usize,
    /// Minimum aligned cut position (tokens reused from global CSA2 KV) to trigger partial-prefix slicing.
    min_cut: usize,
    /// Trunk sliding-window length (`Engine::window()`, 128 on DeepSeek-V4.1-Flash).
    model_window: usize,
    /// Alignment required for empty compressor carry (`Engine::kv_ratio_lcm()`, 2 on DeepSeek-V4.1-Flash).
    align: usize,
}

impl SwaReplayCfg {
    fn effective_window(&self) -> usize {
        let a = self.align.max(1);
        let w = self.window.max(self.model_window).max(a);
        ((w + a - 1) / a) * a
    }

    /// Computes an aligned `cut_pos` given a partial prefix match of length `lcp`, or `None` if too short.
    fn cut_pos(&self, lcp: usize) -> Option<usize> {
        let rw = self.effective_window();
        if lcp <= rw {
            return None;
        }
        let a = self.align.max(1);
        let cut = ((lcp - rw) / a) * a;
        (cut >= self.min_cut && cut > 0).then_some(cut)
    }
}

/// Fast O(1)-filtered partial common-prefix check: returns `Some(lcp)` iff `min_lcp <= lcp < entry_tokens.len()`.
#[inline]
fn partial_lcp_if_ge(prompt: &[i32], entry_tokens: &[i32], min_lcp: usize) -> Option<usize> {
    if min_lcp == 0 || prompt.len() < min_lcp || entry_tokens.len() <= min_lcp {
        return None;
    }
    // O(1) reject probes before linear scan: if start, mid, or min_lcp-1 differ, lcp < min_lcp.
    if prompt[0] != entry_tokens[0]
        || prompt[min_lcp - 1] != entry_tokens[min_lcp - 1]
        || prompt[min_lcp / 2] != entry_tokens[min_lcp / 2]
    {
        return None;
    }
    let lcp = common_prefix_len(prompt, entry_tokens);
    (lcp >= min_lcp && lcp < entry_tokens.len()).then_some(lcp)
}

impl Scheduler {
    /// The cache entry whose tokens are the longest prefix of `prompt[..stable]`.
    fn best(&self, prompt: &[i32], stable: usize) -> Option<(u64, usize)> {
        self.entries.iter().filter(|(_, e)| e.tokens.len() <= stable && prompt[..e.tokens.len()] == e.tokens[..]).max_by_key(|(_, e)| e.tokens.len()).map(|(&id, e)| (id, e.tokens.len()))
    }

    /// Longest partial-prefix match in L1 against a strictly longer cached entry (`min_lcp <= lcp < e.tokens.len()`).
    fn best_partial(&self, prompt: &[i32], stable: usize, min_lcp: usize) -> Option<(u64, usize)> {
        if self.entries.is_empty() || stable < min_lcp {
            return None;
        }
        let p = &prompt[..stable];
        self.entries
            .iter()
            .filter_map(|(&id, e)| partial_lcp_if_ge(p, &e.tokens, min_lcp).map(|lcp| (id, lcp)))
            .max_by_key(|&(_, lcp)| lcp)
    }

    fn insert_striped_ram(&mut self, id: u64, tokens: Vec<i32>, bytes: u64) {
        self.clock += 1;
        let used = self.clock;
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&tokens);
        let mut self_superseded = false;
        if let Some(list) = self.striped_buckets.get(&bk) {
            for &other_id in list {
                if other_id == id {
                    continue;
                }
                if let Some(other) = self.striped_ram.get_mut(&other_id) {
                    if other.tokens.len() < tokens.len() && tokens[..other.tokens.len()] == other.tokens[..] {
                        other.superseded = true;
                    } else if other.tokens.len() > tokens.len() && other.tokens[..tokens.len()] == tokens[..] {
                        self_superseded = true;
                    }
                }
            }
        }
        self.striped_ram.insert(id, DiskEntry { tokens, bytes, used, superseded: self_superseded });
        let list = self.striped_buckets.entry(bk).or_default();
        if !list.contains(&id) {
            list.push(id);
        }
    }

    fn remove_striped_ram(&mut self, id: u64) {
        if let Some(e) = self.striped_ram.remove(&id) {
            let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&e.tokens);
            if let Some(list) = self.striped_buckets.get_mut(&bk) {
                list.retain(|&x| x != id);
                if list.is_empty() {
                    self.striped_buckets.remove(&bk);
                }
            }
        }
    }

    /// Longest matching prefix held in L1.5 4x cluster-striped parked host RAM via O(1) prefix-bucket lookup.
    fn best_striped_ram(&self, prompt: &[i32], stable: usize) -> Option<(u64, usize)> {
        if self.striped_ram.is_empty() || stable == 0 {
            return None;
        }
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&prompt[..stable]);
        let ids = self.striped_buckets.get(&bk)?;
        ids.iter()
            .filter_map(|&id| self.striped_ram.get(&id).map(|e| (id, &e.tokens)))
            .filter(|(_, toks)| toks.len() <= stable && prompt[..toks.len()] == toks[..])
            .max_by_key(|(_, toks)| toks.len())
            .map(|(id, toks)| (id, toks.len()))
    }

    /// Longest partial-prefix match in L1.5 striped host RAM (`min_lcp >= 256` guarantees same prefix bucket).
    fn best_striped_ram_partial(&self, prompt: &[i32], stable: usize, min_lcp: usize) -> Option<(u64, usize)> {
        let min_lcp = min_lcp.max(256);
        if self.striped_ram.is_empty() || stable < min_lcp {
            return None;
        }
        let p = &prompt[..stable];
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(p);
        let ids = self.striped_buckets.get(&bk)?;
        ids.iter()
            .filter_map(|&id| self.striped_ram.get(&id).and_then(|e| partial_lcp_if_ge(p, &e.tokens, min_lcp).map(|lcp| (id, lcp))))
            .max_by_key(|&(_, lcp)| lcp)
    }

    /// True-LRU + superseded-ancestor-first eviction for L1.5 cluster-striped RAM (never evicts `pinned`).
    fn trim_striped_ram_to_budget(&mut self, budget_bytes: u64, pinned: Option<u64>) -> (Vec<u64>, u64) {
        let mut total: u64 = self.striped_ram.values().map(|e| e.bytes).sum();
        if total <= budget_bytes {
            return (Vec::new(), 0);
        }
        let prune = self.prune;
        let mut order: Vec<(bool, u64, u64, u64)> = self
            .striped_ram
            .iter()
            .filter(|(&id, _)| pinned != Some(id))
            .map(|(&id, e)| (if prune { !e.superseded } else { false }, e.used, id, e.bytes))
            .collect();
        order.sort_unstable();
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        for (_, _, id, sz) in order {
            if total <= budget_bytes {
                break;
            }
            self.remove_striped_ram(id);
            total = total.saturating_sub(sz);
            freed = freed.saturating_add(sz);
            evicted.push(id);
        }
        (evicted, freed)
    }

    fn insert_disk_entry(&mut self, hash: String, tokens: Vec<i32>, bytes: u64) {
        self.clock += 1;
        let used = self.clock;
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&tokens);
        let mut self_superseded = false;
        if let Some(list) = self.disk_buckets.get(&bk) {
            for other_h in list {
                if other_h == &hash {
                    continue;
                }
                if let Some(other) = self.disk_entries.get_mut(other_h) {
                    if other.tokens.len() < tokens.len() && tokens[..other.tokens.len()] == other.tokens[..] {
                        other.superseded = true;
                    } else if other.tokens.len() > tokens.len() && other.tokens[..tokens.len()] == tokens[..] {
                        self_superseded = true;
                    }
                }
            }
        }
        self.disk_entries.insert(hash.clone(), DiskEntry { tokens, bytes, used, superseded: self_superseded });
        let list = self.disk_buckets.entry(bk).or_default();
        if !list.iter().any(|h| h == &hash) {
            list.push(hash);
        }
    }

    fn touch_disk_entry(&mut self, hash: &str) {
        self.clock += 1;
        if let Some(e) = self.disk_entries.get_mut(hash) {
            e.used = self.clock;
        }
    }

    fn remove_disk_entry(&mut self, hash: &str) {
        if let Some(e) = self.disk_entries.remove(hash) {
            let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&e.tokens);
            if let Some(list) = self.disk_buckets.get_mut(&bk) {
                list.retain(|h| h != hash);
                if list.is_empty() {
                    self.disk_buckets.remove(&bk);
                }
            }
        }
    }

    /// True cluster-synchronized LRU disk eviction (superseded older turns first when `prune` is enabled,
    /// then active leaves by oldest `used` clock; never evicts `pinned`). Returns `(evicted_hashes, bytes_freed)`.
    fn trim_disk_to_budget(&mut self, budget_bytes: u64, pinned: Option<&str>) -> (Vec<String>, u64) {
        let mut total: u64 = self.disk_entries.values().map(|e| e.bytes).sum();
        if total <= budget_bytes {
            return (Vec::new(), 0);
        }
        let prune = self.prune;
        let mut order: Vec<(bool, u64, String, u64)> = self
            .disk_entries
            .iter()
            .filter(|(h, _)| pinned != Some(h.as_str()))
            .map(|(h, e)| (if prune { !e.superseded } else { false }, e.used, h.clone(), e.bytes))
            .collect();
        order.sort_unstable();
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        for (_, _, h, sz) in order {
            if total <= budget_bytes {
                break;
            }
            self.remove_disk_entry(&h);
            total = total.saturating_sub(sz);
            freed = freed.saturating_add(sz);
            evicted.push(h);
        }
        (evicted, freed)
    }

    /// Longest matching prefix held on local NVMe (`kv_disk`) via O(1) prefix-bucket lookup.
    fn best_disk(&self, prompt: &[i32], stable: usize) -> Option<(String, usize)> {
        if self.disk_entries.is_empty() || stable == 0 {
            return None;
        }
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(&prompt[..stable]);
        let hashes = self.disk_buckets.get(&bk)?;
        hashes
            .iter()
            .filter_map(|h| self.disk_entries.get(h).map(|e| (h, &e.tokens)))
            .filter(|(_, toks)| toks.len() <= stable && prompt[..toks.len()] == toks[..])
            .max_by_key(|(_, toks)| toks.len())
            .map(|(h, toks)| (h.clone(), toks.len()))
    }

    /// Longest partial-prefix match on L2 NVMe (`min_lcp >= 256` guarantees same prefix bucket).
    fn best_disk_partial(&self, prompt: &[i32], stable: usize, min_lcp: usize) -> Option<(String, usize)> {
        let min_lcp = min_lcp.max(256);
        if self.disk_entries.is_empty() || stable < min_lcp {
            return None;
        }
        let p = &prompt[..stable];
        let bk = deepseek_v41_mlx::kv_disk::prefix_bucket_key(p);
        let hashes = self.disk_buckets.get(&bk)?;
        hashes
            .iter()
            .filter_map(|h| self.disk_entries.get(h).and_then(|e| partial_lcp_if_ge(p, &e.tokens, min_lcp).map(|lcp| (h.clone(), lcp))))
            .max_by_key(|(_, lcp)| *lcp)
    }

    /// Rebuilds rank 0's disk prefix index by reading only the small headers of `*.kv` files (sorted by mtime
    /// ascending so true-LRU recency survives restarts), and mirrors entries into `peer_pool` for ADR 0006.
    fn load_disk_index(&mut self, num_blocks: u32, peer_pool: &deepseek_v41_mlx::kv_peer::PeerKvPool) {
        self.disk_entries.clear();
        self.disk_buckets.clear();
        let dir = deepseek_v41_mlx::kv_disk::disk_dir();
        let headers = deepseek_v41_mlx::kv_disk::scan_headers(&dir, num_blocks);
        let mut toks_sum = 0usize;
        let mut bytes_sum = 0u64;
        for h in headers {
            toks_sum += h.tokens.len();
            bytes_sum += h.file_bytes;
            peer_pool.register_disk(h.hash.clone(), h.tokens.clone(), h.file_bytes);
            self.insert_disk_entry(h.hash, h.tokens, h.file_bytes);
        }
        if !self.disk_entries.is_empty() {
            log(&format!(
                "kv-disk index: {} entries ({} tokens, {:.2} GB on disk at {})",
                self.disk_entries.len(),
                toks_sum,
                bytes_sum as f64 / 1e9,
                dir.display()
            ));
        }
    }

    /// Evicts oldest RAM entries until total tokens <= `self.budget` (used when `cache_budget` shrinks at runtime).
    fn trim_to_budget(&mut self) -> Vec<u64> {
        let mut total: usize = self.entries.values().map(|e| e.tokens.len()).sum();
        if total <= self.budget {
            return Vec::new();
        }
        let prune = self.prune;
        let mut order: Vec<(bool, u64, u64, usize)> = self
            .entries
            .iter()
            .map(|(&id, e)| (if prune { !e.superseded } else { false }, e.used, id, e.tokens.len()))
            .collect();
        order.sort_unstable();
        let mut out = Vec::new();
        for (_, _, id, n) in order {
            if total <= self.budget {
                break;
            }
            total -= n;
            self.entries.remove(&id);
            self.swa_elided_entries.remove(&id);
            out.push(id);
        }
        out
    }

    /// Room for a new entry of `incoming` tokens: the entries to drop (least recently used first — or superseded
    /// linear ancestors first when `prune` is enabled — never `pinned`, the entry the request reads from), already
    /// removed here; `None` when it cannot fit within the token budget and the entry limit.
    #[cfg(test)]
    fn make_room(&mut self, incoming: usize, pinned: Option<u64>) -> Option<Vec<u64>> {
        self.make_room_with_entries(incoming, pinned).map(|v| v.into_iter().map(|(id, _)| id).collect())
    }

    /// Like `make_room`, returning `(id, Entry)` for evicted entries so live leaves can be persisted to NVMe first.
    fn make_room_with_entries(&mut self, incoming: usize, pinned: Option<u64>) -> Option<Vec<(u64, Entry)>> {
        if self.max_entries == 0 || incoming > self.budget {
            return None;
        }
        let pinned = pinned.filter(|p| self.entries.contains_key(p));
        let pinned_tokens = pinned.and_then(|p| self.entries.get(&p)).map_or(0, |e| e.tokens.len());
        if pinned_tokens + incoming > self.budget || usize::from(pinned.is_some()) + 1 > self.max_entries {
            return None;
        }
        let prune = self.prune;
        let mut order: Vec<(bool, u64, u64, usize)> = self
            .entries
            .iter()
            .filter(|(id, _)| Some(**id) != pinned)
            .map(|(&id, e)| (if prune { !e.superseded } else { false }, e.used, id, e.tokens.len()))
            .collect();
        order.sort_unstable();
        let (mut total, mut count) = (self.entries.values().map(|e| e.tokens.len()).sum::<usize>(), self.entries.len());
        let mut sup_total: usize = if prune {
            self.entries.iter().filter(|(id, e)| Some(**id) != pinned && e.superseded).map(|(_, e)| e.tokens.len()).sum()
        } else {
            0
        };
        let mut ids = Vec::new();
        for (is_leaf, _, id, n) in order {
            let need_space = total + incoming > self.budget || count >= self.max_entries;
            let trim_sup = prune && !is_leaf && sup_total > SUPERSEDED_CAP;
            if !need_space && !trim_sup {
                break;
            }
            total -= n;
            count -= 1;
            if !is_leaf {
                sup_total = sup_total.saturating_sub(n);
            }
            ids.push(id);
        }
        if total + incoming > self.budget || count >= self.max_entries {
            return None;
        }
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = self.entries.remove(&id) {
                self.swa_elided_entries.remove(&id);
                out.push((id, entry));
            }
        }
        Some(out)
    }
}

fn emit(r: &mut Request, tokens: &Tokens, t: i32) {
    if r.done.is_some() {
        return;
    }
    if t == tokens.eos && !r.job.ignore_eos {
        r.done = Some("stop");
        return;
    }
    r.generated += 1;
    r.generated_tokens.push(t);
    if let Some(history) = &mut r.copy_history {
        history.push(t);
    } else {
        r.unindexed.push(t);
    }
    let piece = r.detok.push(tokens, t);
    let in_reasoning = r.job.thinking && !r.split_done();
    if in_reasoning {
        r.reasoning_tokens += 1;
    }
    let (reasoning, mut content) = r.split.push(&piece);
    if !r.job.stop.is_empty() && !content.is_empty() {
        r.held.push_str(&content);
        content.clear();
        if let Some(at) = r.job.stop.iter().filter_map(|s| r.held.find(s.as_str())).min() {
            content = r.held[..at].to_string();
            r.held.clear();
            r.done = Some("stop");
        } else {
            // hand out all but the longest tail that could start a stop string
            let longest = r.job.stop.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut cut = r.held.len().saturating_sub(longest.saturating_sub(1));
            while cut > 0 && !r.held.is_char_boundary(cut) {
                cut -= 1;
            }
            content = r.held[..cut].to_string();
            r.held = r.held[cut..].to_string();
        }
    }
    if (!reasoning.is_empty() || !content.is_empty()) && r.job.events.send(Event::Delta { reasoning, content }).is_err() {
        r.done = Some("abort");
        return;
    }
    if r.done.is_none() && r.generated >= r.job.max_tokens {
        r.done = Some("length");
    }
}

impl Request {
    fn split_done(&self) -> bool {
        self.split.in_content()
    }
}

/// A long read in progress (boundary admission or OASP preemptible chunked prefill):
/// the job, its slot, the stable tokens to read and their calls.
struct Reading {
    job: Job,
    slot: i32,
    st: Vec<i32>,
    widths: Vec<usize>,
    next: usize,
    off: usize,
    from: Option<u64>,
    slice: Option<SliceAt>,
    start: usize,
    stable: usize,
    kv_tier: &'static str,
    t0: Instant,
    preempted_notified: bool,
}

/// A job's stable part, the cache entry it starts from and how many tokens that holds (the entry's use stamped).
fn plan_read(sch: &mut Scheduler, job: &Job) -> (usize, Option<u64>, usize) {
    let stable = if job.one_call {
        0
    } else if job.warm_only {
        job.stable.min(job.prompt.len())
    } else {
        job.stable.min(job.prompt.len().saturating_sub(1))
    };
    let hit = if job.one_call { None } else { sch.best(job.cache_key(), stable) };
    let (from, start) = hit.map(|(id, n)| (Some(id), n)).unwrap_or((None, 0));
    sch.clock += 1;
    if let Some(id) = from {
        if let Some(e) = sch.entries.get_mut(&id) {
            e.used = sch.clock;
        }
    }
    (stable, from, start)
}

/// Enforces the cluster-wide NVMe disk budget (`DSV41_KV_DISK_GB` / `kv_disk_mb`) via rank-0 true-LRU +
/// superseded-ancestor-first eviction, broadcasting `Op::EvictDisk` in lockstep to all ranks.
fn enforce_disk_budget(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    pinned: Option<&str>,
) -> Result<(), Exception> {
    if !deepseek_v41_mlx::kv_disk::enabled() {
        return Ok(());
    }
    let budget = deepseek_v41_mlx::kv_disk::max_disk_bytes();
    let (evicted, freed) = sch.trim_disk_to_budget(budget, pinned);
    if !evicted.is_empty() {
        log(&format!(
            "kv-disk evict: dropping {} entries ({:.1} MB reclaimed, budget {:.1} MB, {} kept)",
            evicted.len(),
            freed as f64 / 1e6,
            budget as f64 / 1e6,
            sch.disk_entries.len()
        ));
        run(eng, workers, &Op::EvictDisk { hashes: evicted }, group)?;
    }
    Ok(())
}

/// Enforces the cluster-wide L1.5 striped host-RAM budget (`kv_ram_stripe_mb`) via rank-0 true-LRU +
/// superseded-ancestor-first eviction, broadcasting `Op::EvictStripedRam` in lockstep to all ranks.
fn enforce_striped_ram_budget(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    pinned: Option<u64>,
) -> Result<(), Exception> {
    let budget = if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() {
        deepseek_v41_mlx::kv_disk::max_ram_stripe_bytes()
    } else {
        0
    };
    let (evicted, freed) = sch.trim_striped_ram_to_budget(budget, pinned);
    if !evicted.is_empty() {
        log(&format!(
            "kv-ram-stripe evict: dropping {} entries ({:.1} MB/rank reclaimed, budget {:.1} MB/rank, {} kept)",
            evicted.len(),
            freed as f64 / 1e6,
            budget as f64 / 1e6,
            sch.striped_ram.len()
        ));
        run(eng, workers, &Op::EvictStripedRam { entries: evicted }, group)?;
    }
    Ok(())
}

/// Evicts RAM entries:
/// 1. When `kv_disk_evict_save=1`, asynchronously saves live non-superseded leaves to NVMe first.
/// 2. When `kv_ram_stripe=1` on TP>1, demotes live leaves to L1.5 4x cluster-striped host RAM (`Op::DemoteRam`,
///    freeing 75% RAM immediately while keeping ~15-25 ms TB5 RDMA restore), else drops with `Op::Evict`.
fn evict_entries(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    evicted: Vec<(u64, Entry)>,
    pinned_disk: Option<&str>,
    pinned_striped: Option<u64>,
) -> Result<(), Exception> {
    let save_on_evict = deepseek_v41_mlx::kv_disk::enabled() && deepseek_v41_mlx::kv_disk::evict_save_enabled();
    let demote_ram = deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1);
    let min_toks = deepseek_v41_mlx::kv_disk::min_tokens();
    let mut saved_any = false;
    let mut demoted_any = false;
    for (id, entry) in evicted {
        let was_swa_elided = sch.swa_elided_entries.remove(&id);
        if was_swa_elided {
            run(eng, workers, &Op::Evict { entry: id }, group)?;
            continue;
        }
        if save_on_evict && !entry.superseded && entry.tokens.len() >= min_toks {
            let hash = deepseek_v41_mlx::kv_disk::kv_hash(eng.num_blocks(), &entry.tokens);
            if !sch.disk_entries.contains_key(&hash) {
                workers
                    .send(&Op::SaveDisk { entry: id, hash: hash.clone() })
                    .map_err(|e| Exception::custom(format!("the control channel: {e}")))?;
                if let Some(bytes) = eng.save_disk_local(id, hash.clone(), entry.tokens.clone(), group)? {
                    sch.insert_disk_entry(hash, entry.tokens.clone(), bytes);
                    saved_any = true;
                }
            }
        }
        if demote_ram && !entry.superseded && entry.tokens.len() >= min_toks {
            run(eng, workers, &Op::DemoteRam { entry: id }, group)?;
            let sb = eng.striped_ram_bytes(id);
            if sb > 0 {
                sch.insert_striped_ram(id, entry.tokens, sb);
                demoted_any = true;
            }
        } else {
            run(eng, workers, &Op::Evict { entry: id }, group)?;
        }
    }
    if saved_any {
        enforce_disk_budget(eng, workers, group, sch, pinned_disk)?;
    }
    if demoted_any {
        enforce_striped_ram_budget(eng, workers, group, sch, pinned_striped)?;
    }
    Ok(())
}

/// Result of 3-tier prefix lookup (exact L1/L1.5/L2 hit, or partial-prefix SWA Bounded Replay slice).
struct PlanResult {
    stable: usize,
    from: Option<u64>,
    slice: Option<SliceAt>,
    start: usize,
    kv_tier: &'static str,
}

/// Resolves an L1 RAM hit when the matched entry was imported via LMKDN with elided SWA rings:
/// computes the exact `SwaRecomputeHint` tail cut so MLX recomputes ONLY the 128-token SWA tail
/// (instead of prefilling the entire 32K–128K prompt). Returns `None` for normal full entries.
fn plan_kdn_swa_replay_hit(
    sch: &Scheduler,
    stable: usize,
    prompt: &[i32],
    ram_from: Option<u64>,
    ram_start: usize,
    swa: SwaReplayCfg,
) -> Option<PlanResult> {
    let id = ram_from?;
    if !sch.swa_elided_entries.contains(&id) {
        return None;
    }
    let hint = SwaRecomputeHint::for_prefix(ram_start, swa.model_window);
    let align = swa.align.max(1);
    let cut = (hint.tail_start_offset / align) * align;
    if cut > 0 && cut < ram_start && stable >= cut + swa.model_window && cut <= prompt.len() {
        Some(PlanResult {
            stable,
            from: Some(id),
            slice: Some(SliceAt {
                pos: cut as i32,
                prev: prompt[cut.saturating_sub(3)..cut].to_vec(),
            }),
            start: cut,
            kv_tier: "l1_kdn_swa_replay",
        })
    } else {
        // Too short to safely replay SWA window -> fall back to cold prefill.
        Some(PlanResult {
            stable,
            from: None,
            slice: None,
            start: 0,
            kv_tier: "cold",
        })
    }
}

/// 3-tier prefix lookup & restore (with optional Partial-Prefix SWA Bounded Replay):
/// 1. L1 Hot RAM (`sch.best`, 0 ms exact)
/// 2. L1.5 4x Cluster-Striped Parked RAM (`sch.best_striped_ram`, TB5 JACCL `all_gather`, zero SSD I/O)
/// 3. L2 Local/4x-Striped NVMe SSD (`sch.best_disk`, prefetched `Op::LoadDisk`)
/// 4. Partial-Prefix SWA Bounded Replay (`swa.enabled`): when a longer cached entry shares a partial prefix
///    whose aligned `cut_pos = align(lcp - replay_window)` beats the best exact hit by >256 tokens, checks out
///    that entry with `slice = Some(SliceAt { pos: cut_pos, prev })` so global CSA2 KV up to `cut_pos` is reused
///    and the trailing `replay_window` (>= 128) tokens reconstruct all 40 SWA rings + `main_rows`.
fn plan_read_with_disk(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    job: &Job,
    swa: SwaReplayCfg,
) -> Result<PlanResult, Exception> {
    let (stable, mut ram_from, mut ram_start) = plan_read(sch, job);
    let ram_kdn_replay = plan_kdn_swa_replay_hit(sch, stable, &job.prompt, ram_from, ram_start, swa);
    let mut ram_slice: Option<SliceAt> = None;
    let mut ram_tier = if ram_start > 0 { "l1" } else { "cold" };
    if let Some(kdn_plan) = ram_kdn_replay {
        ram_from = kdn_plan.from;
        ram_slice = kdn_plan.slice;
        ram_start = kdn_plan.start;
        ram_tier = kdn_plan.kv_tier;
    }
    if job.one_call {
        return Ok(PlanResult { stable, from: ram_from, slice: None, start: ram_start, kv_tier: "cold" });
    }
    let key = job.cache_key();
    let striped_on = deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1);
    let disk_on = deepseek_v41_mlx::kv_disk::enabled();
    let striped_hit = if striped_on { sch.best_striped_ram(key, stable) } else { None };
    let disk_hit = if disk_on { sch.best_disk(key, stable) } else { None };

    let best_exact_len = ram_start
        .max(striped_hit.as_ref().map_or(0, |(_, n)| *n))
        .max(disk_hit.as_ref().map_or(0, |(_, n)| *n));

    // ADR 0006 Cross-Pair Unified KV Pool (Tier 3.5): when local L1/L1.5/L2 lack a full match and a peer
    // TP pair (e.g., Pair A <-> Pair B over idle TB5 links) holds a strictly longer prefix (>256 tok gain),
    // pull its stripes in parallel across local ranks and reconstruct via intra-pair all_gather (~30-55 ms).
    if deepseek_v41_mlx::kv_peer::peer_fetch_enabled() && stable > best_exact_len + 256 {
        if let Some(peer_hit) = deepseek_v41_mlx::kv_peer::query_peer_best_prefix(
            &key[..stable],
            best_exact_len + 257,
        ) {
            if peer_hit.matched_len > best_exact_len + 256 {
                if let Some(evicted) = sch.make_room_with_entries(peer_hit.matched_len, None) {
                    evict_entries(eng, workers, group, sch, evicted, None, None)?;
                    let id = sch.next_entry;
                    sch.next_entry += 1;
                    let t0 = Instant::now();
                    let res = run(
                        eng,
                        workers,
                        &Op::LoadPeer {
                            entry: id,
                            hash: peer_hit.hash.clone(),
                            expected_epoch: peer_hit.server_epoch,
                        },
                        group,
                    )?;
                    let ok = res.first().map_or(false, |(v, _)| *v == 1);
                    if ok {
                        let tier_code = res.first().and_then(|(_, v)| v.first().copied()).unwrap_or(peer_hit.tier as i32);
                        let kv_tier = if tier_code == deepseek_v41_mlx::kv_peer::TIER_L15_RAM as i32 {
                            "peer_l15_ram"
                        } else {
                            "peer_l2_ssd"
                        };
                        sch.clock += 1;
                        sch.entries.insert(
                            id,
                            Entry {
                                tokens: key[..peer_hit.matched_len].to_vec(),
                                used: sch.clock,
                                superseded: false,
                            },
                        );
                        log(&format!(
                            "kv-peer hit ({kv_tier}): pulled {} tokens ({}) into entry {id} in {:.1} ms (beat local {best_exact_len})",
                            peer_hit.matched_len,
                            peer_hit.hash,
                            t0.elapsed().as_secs_f64() * 1e3
                        ));
                        return Ok(PlanResult {
                            stable,
                            from: Some(id),
                            slice: None,
                            start: peer_hit.matched_len,
                            kv_tier,
                        });
                    } else {
                        log(&format!(
                            "kv-peer miss: Op::LoadPeer failed for {} ({} tokens, res={res:?})",
                            peer_hit.hash, peer_hit.matched_len
                        ));
                    }
                } else {
                    log(&format!(
                        "kv-peer skip: no L1 cache room for {} tokens (budget={}, max_entries={})",
                        peer_hit.matched_len, sch.budget, sch.max_entries
                    ));
                }
            }
        }
    }

    // Partial-Prefix SWA Bounded Replay: only triggers when slicing a strictly longer cached entry
    // beats our best exact-prefix hit across all tiers by >256 tokens. Exact-prefix hits never pay replay.
    if swa.enabled && stable >= swa.min_cut + swa.effective_window() {
        let rw = swa.effective_window();
        let min_cut_needed = (best_exact_len + 257).max(swa.min_cut);
        let min_lcp = min_cut_needed + rw;
        if stable >= min_lcp {
            let p_l1 = sch.best_partial(key, stable, min_lcp);
            let p_l15 = if striped_on { sch.best_striped_ram_partial(key, stable, min_lcp) } else { None };
            let p_l2 = if disk_on { sch.best_disk_partial(key, stable, min_lcp) } else { None };
            let l15_lcp = p_l15.map_or(0, |(_, n)| n);
            let l2_lcp = p_l2.as_ref().map_or(0, |(_, n)| *n);
            let make_slice = |cut: usize| SliceAt {
                pos: cut as i32,
                prev: job.prompt[cut.saturating_sub(3)..cut].to_vec(),
            };
            // Prefer L1 over L1.5/L2 unless a lower tier yields >256 more matched tokens.
            if let Some((id, lcp)) = p_l1 {
                if lcp + 256 >= l15_lcp.max(l2_lcp) {
                    if let Some(cut) = swa.cut_pos(lcp) {
                        if cut > best_exact_len + 256 && stable >= cut + swa.model_window {
                            sch.clock += 1;
                            if let Some(e) = sch.entries.get_mut(&id) {
                                e.used = sch.clock;
                            }
                            log(&format!(
                                "swa-replay hit (l1): entry {id} matched {lcp} tokens -> slice@{cut} (replay {} tok, saved {} over exact {best_exact_len})",
                                lcp - cut,
                                cut - best_exact_len
                            ));
                            return Ok(PlanResult {
                                stable,
                                from: Some(id),
                                slice: Some(make_slice(cut)),
                                start: cut,
                                kv_tier: "l1_swa_replay",
                            });
                        }
                    }
                }
            }
            if let Some((from_s, lcp)) = p_l15 {
                if lcp + 256 >= l2_lcp {
                    if let Some(cut) = swa.cut_pos(lcp) {
                        if cut > best_exact_len + 256 && stable >= cut + swa.model_window {
                            let orig_tokens = sch.striped_ram.get(&from_s).map(|e| e.tokens.clone());
                            if let Some(orig_tokens) = orig_tokens {
                                if let Some(evicted) = sch.make_room_with_entries(orig_tokens.len(), None) {
                                    evict_entries(eng, workers, group, sch, evicted, None, Some(from_s))?;
                                    let id = sch.next_entry;
                                    sch.next_entry += 1;
                                    let t0 = Instant::now();
                                    let res = run(eng, workers, &Op::PromoteRam { from: from_s, to: id }, group)?;
                                    let ok = res.first().map_or(false, |(v, _)| *v == 1);
                                    sch.remove_striped_ram(from_s);
                                    if ok {
                                        let full_len = orig_tokens.len();
                                        sch.clock += 1;
                                        sch.entries.insert(id, Entry { tokens: orig_tokens, used: sch.clock, superseded: false });
                                        log(&format!(
                                            "swa-replay hit (l15): promoted {full_len}-tok entry {from_s} -> {id} in {:.1} ms, matched {lcp} -> slice@{cut} (replay {} tok)",
                                            t0.elapsed().as_secs_f64() * 1e3,
                                            lcp - cut
                                        ));
                                        return Ok(PlanResult {
                                            stable,
                                            from: Some(id),
                                            slice: Some(make_slice(cut)),
                                            start: cut,
                                            kv_tier: "l15_swa_replay",
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some((hash, lcp)) = p_l2 {
                if let Some(cut) = swa.cut_pos(lcp) {
                    if cut > best_exact_len + 256 && stable >= cut + swa.model_window {
                        let orig_tokens = sch.disk_entries.get(&hash).map(|e| e.tokens.clone());
                        if let Some(orig_tokens) = orig_tokens {
                            if let Some(evicted) = sch.make_room_with_entries(orig_tokens.len(), None) {
                                evict_entries(eng, workers, group, sch, evicted, Some(&hash), None)?;
                                let id = sch.next_entry;
                                sch.next_entry += 1;
                                let t0 = Instant::now();
                                let res = run(eng, workers, &Op::LoadDisk { entry: id, hash: hash.clone() }, group)?;
                                let loaded = res.first().map_or(false, |(ok, _)| *ok == 1);
                                if loaded {
                                    let full_len = orig_tokens.len();
                                    sch.touch_disk_entry(&hash);
                                    sch.clock += 1;
                                    sch.entries.insert(id, Entry { tokens: orig_tokens, used: sch.clock, superseded: false });
                                    log(&format!(
                                        "swa-replay hit (l2): restored {full_len}-tok {hash} into entry {id} in {:.1} ms, matched {lcp} -> slice@{cut} (replay {} tok)",
                                        t0.elapsed().as_secs_f64() * 1e3,
                                        lcp - cut
                                    ));
                                    return Ok(PlanResult {
                                        stable,
                                        from: Some(id),
                                        slice: Some(make_slice(cut)),
                                        start: cut,
                                        kv_tier: "l2_swa_replay",
                                    });
                                } else {
                                    sch.remove_disk_entry(&hash);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Prefer L1.5 Striped Cluster RAM whenever it beats L1 by >256 tokens and is at least as long as L2 SSD!
    let disk_len_cmp = disk_hit.as_ref().map_or(0, |(_, n)| *n);
    if let Some((from_s, s_len)) = striped_hit {
        if s_len > ram_start + 256 && s_len >= disk_len_cmp {
            if let Some(evicted) = sch.make_room_with_entries(s_len, None) {
                evict_entries(eng, workers, group, sch, evicted, None, Some(from_s))?;
                let id = sch.next_entry;
                sch.next_entry += 1;
                let t0 = Instant::now();
                let res = run(eng, workers, &Op::PromoteRam { from: from_s, to: id }, group)?;
                let ok = res.first().map_or(false, |(v, _)| *v == 1);
                sch.remove_striped_ram(from_s);
                if ok {
                    sch.clock += 1;
                    sch.entries.insert(id, Entry { tokens: key[..s_len].to_vec(), used: sch.clock, superseded: false });
                    log(&format!(
                        "kv-ram-stripe hit: promoted {} tokens (entry {} -> {}) via TB5 all_gather in {:.1} ms",
                        s_len,
                        from_s,
                        id,
                        t0.elapsed().as_secs_f64() * 1e3
                    ));
                    return Ok(PlanResult { stable, from: Some(id), slice: None, start: s_len, kv_tier: "l15_striped_ram" });
                }
            }
        }
    }

    let Some((hash, disk_len)) = disk_hit else {
        return Ok(PlanResult { stable, from: ram_from, slice: ram_slice, start: ram_start, kv_tier: ram_tier });
    };
    if disk_len <= ram_start + 256 {
        return Ok(PlanResult { stable, from: ram_from, slice: ram_slice, start: ram_start, kv_tier: ram_tier });
    }
    let Some(evicted) = sch.make_room_with_entries(disk_len, None) else {
        return Ok(PlanResult { stable, from: ram_from, slice: ram_slice, start: ram_start, kv_tier: ram_tier });
    };
    evict_entries(eng, workers, group, sch, evicted, Some(&hash), None)?;
    let id = sch.next_entry;
    sch.next_entry += 1;
    let t0 = Instant::now();
    let res = run(eng, workers, &Op::LoadDisk { entry: id, hash: hash.clone() }, group)?;
    let loaded = res.first().map_or(false, |(ok, _)| *ok == 1);
    if loaded {
        sch.touch_disk_entry(&hash);
        sch.clock += 1;
        sch.entries.insert(id, Entry { tokens: key[..disk_len].to_vec(), used: sch.clock, superseded: false });
        log(&format!("kv-disk hit: restored {} tokens ({hash}) into entry {id} in {:.1} ms", disk_len, t0.elapsed().as_secs_f64() * 1e3));
        Ok(PlanResult { stable, from: Some(id), slice: None, start: disk_len, kv_tier: "l2_striped_ssd" })
    } else {
        sch.remove_disk_entry(&hash);
        Ok(PlanResult { stable, from: ram_from, slice: ram_slice, start: ram_start, kv_tier: ram_tier })
    }
}

/// Asynchronously persists a newly kept RAM cache entry to local NVMe on all ranks when `kv_disk=1`.
fn maybe_save_disk(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    keep: Option<u64>,
    stable: usize,
    prompt: &[i32],
) -> Result<(), Exception> {
    let Some(id) = keep else { return Ok(()) };
    if !deepseek_v41_mlx::kv_disk::enabled() || stable < deepseek_v41_mlx::kv_disk::min_tokens() {
        return Ok(());
    }
    let prefix = &prompt[..stable];
    let prev_disk = sch.best_disk(prefix, stable).map_or(0, |(_, n)| n);
    if prev_disk > 0 && stable < prev_disk + deepseek_v41_mlx::kv_disk::save_stride() {
        return Ok(());
    }
    let hash = deepseek_v41_mlx::kv_disk::kv_hash(eng.num_blocks(), prefix);
    if sch.disk_entries.contains_key(&hash) {
        sch.touch_disk_entry(&hash);
        return Ok(());
    }
    workers
        .send(&Op::SaveDisk { entry: id, hash: hash.clone() })
        .map_err(|e| Exception::custom(format!("the control channel: {e}")))?;
    if let Some(bytes) = eng.save_disk_local(id, hash.clone(), prefix.to_vec(), group)? {
        sch.insert_disk_entry(hash.clone(), prefix.to_vec(), bytes);
        enforce_disk_budget(eng, workers, group, sch, Some(&hash))?;
    }
    Ok(())
}

/// The tokens a waiting job has to read (its prompt beyond the best cache entry), found again only after the cache has
/// changed: `next_entry` moves with every entry kept, and entries are dropped only to make room for one.
fn need_of(sch: &Scheduler, j: &mut Job) -> usize {
    match j.need {
        Some((at, n)) if at == sch.next_entry => n,
        _ => {
            let stable = if j.one_call { 0 } else { j.stable.min(j.prompt.len().saturating_sub(1)) };
            let start = if j.one_call { 0 } else { sch.best(j.cache_key(), stable).map_or(0, |(_, n)| n) };
            let n = j.prompt.len() - start;
            j.need = Some((sch.next_entry, n));
            n
        }
    }
}

/// Short requests first (switch `short_first`): which waiting job to admit next. The first job with at most
/// `short_max` tokens to read goes ahead of the longer jobs before it, and each of those counts a pass; a job at the
/// head that has been passed `short_bypass` times goes next whatever waits behind it. A read under way is never touched.
fn pick_next(sch: &Scheduler, waiting: &mut std::collections::VecDeque<Job>, short_max: usize, short_bypass: usize) -> usize {
    if waiting.len() < 2 || waiting[0].passed >= short_bypass || need_of(sch, &mut waiting[0]) <= short_max {
        return 0;
    }
    for i in 1..waiting.len() {
        if need_of(sch, &mut waiting[i]) <= short_max {
            for j in 0..i {
                waiting[j].passed += 1;
            }
            return i;
        }
    }
    0
}

/// Effective OASP scheduling priority (0..=255):
/// base dynamic priority + deadline slack boost (EDF) + bounded within-class aging.
fn effective_priority(job: &Job, now: Instant) -> u8 {
    let base = job.sched.priority_now();
    // Bounded aging: +2/sec capped at +30, within the class ceiling (cross-class starvation is
    // prevented separately by the `starvation_ms` WRR floor in `pick_next_oasp`).
    let wait_secs = now.saturating_duration_since(job.sched.enqueued_at).as_secs();
    let age_boost = (wait_secs.saturating_mul(2)).min(30) as u8;
    let slack_boost = if let Some(dl) = job.sched.earliest_deadline() {
        let rem_ms = dl.saturating_duration_since(now).as_millis();
        if rem_ms <= 500 {
            30
        } else if rem_ms <= 2_000 {
            15
        } else {
            0
        }
    } else {
        0
    };
    let cap = if base >= 200 { 255 } else { 199 };
    base.saturating_add(age_boost).saturating_add(slack_boost).min(cap)
}

/// Remove cancelled jobs and fast-fail `drop_if_missed` / `abort_if_missed` jobs whose estimated queue + prefill time
/// exceeds their `ttft_deadline_at` or `completion_deadline_at` (`-32020 deadline_unachievable`).
fn purge_cancelled_and_expired(
    sch: &Scheduler,
    waiting: &mut std::collections::VecDeque<Job>,
    reading_rem_tokens: usize,
    reading_prio: u8,
    now: Instant,
) -> (u64, u64) {
    let mut cancelled = 0u64;
    let mut dropped = 0u64;
    // Pass 1: drop explicitly cancelled waiters immediately.
    let mut i = 0;
    while i < waiting.len() {
        if waiting[i].sched.is_cancelled() {
            let job = waiting.remove(i).unwrap();
            let _ = job.events.send(Event::Done {
                finish: "cancelled",
                prompt: job.prompt.len(),
                cached: 0,
                completion: 0,
                reasoning: 0,
                kv_tier: "cold",
            });
            cancelled += 1;
        } else {
            i += 1;
        }
    }
    // Pass 2: evaluate `drop_if_missed` / `abort_if_missed` deadlines against estimated wait + own prefill (~0.18 ms/tok).
    let mut i = 0;
    while i < waiting.len() {
        if waiting[i].sched.drop_if_missed {
            if let Some(dl) = waiting[i].sched.earliest_deadline() {
                let my_prio = effective_priority(&waiting[i], now);
                let my_need = need_of(sch, &mut waiting[i]);
                let mut ahead_tokens = if reading_rem_tokens > 0 && reading_prio + 30 > my_prio {
                    reading_rem_tokens
                } else {
                    0
                };
                for idx in 0..waiting.len() {
                    if idx != i && effective_priority(&waiting[idx], now) >= my_prio {
                        ahead_tokens = ahead_tokens.saturating_add(need_of(sch, &mut waiting[idx]));
                    }
                }
                let est_ms = (((ahead_tokens + my_need) as f64) * 0.18).ceil() as u64;
                if now >= dl || dl.saturating_duration_since(now).as_millis() < est_ms as u128 {
                    let job = waiting.remove(i).unwrap();
                    let _ = job.events.send(Event::Failed("deadline_unachievable".to_string()));
                    dropped += 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    (cancelled, dropped)
}

/// OASP priority + EDF + starvation-free WRR floor + short-first selector.
/// Returns `(selected_index, was_starvation_promotion)`.
fn pick_next_oasp(
    sch: &Scheduler,
    waiting: &mut std::collections::VecDeque<Job>,
    short_first: bool,
    short_max: usize,
    short_bypass: usize,
    starvation_ms: u64,
    now: Instant,
) -> (usize, bool) {
    if waiting.len() < 2 {
        return (0, false);
    }
    // Starvation-free floor (`wrr_floor`): if any lower-priority job has waited >= `starvation_ms`,
    // promote the longest-waiting starved job for one guaranteed admission slot even under sustained interactive load.
    if starvation_ms > 0 {
        let thresh = Duration::from_millis(starvation_ms);
        let mut starved_idx: Option<(usize, Duration)> = None;
        for (i, j) in waiting.iter().enumerate() {
            let waited = now.saturating_duration_since(j.sched.enqueued_at);
            if waited >= thresh {
                if starved_idx.is_none_or(|(_, best_w)| waited > best_w) {
                    starved_idx = Some((i, waited));
                }
            }
        }
        if let Some((idx, _)) = starved_idx {
            let best_prio = waiting.iter().map(|j| effective_priority(j, now)).max().unwrap_or(0);
            let promoted = effective_priority(&waiting[idx], now) < best_prio;
            return (idx, promoted);
        }
    }
    let mut best_prio = 0u8;
    for j in waiting.iter() {
        let p = effective_priority(j, now);
        if p > best_prio {
            best_prio = p;
        }
    }
    // Check if all jobs share the same effective priority band (classic FIFO / short_first case).
    let all_same = waiting.iter().all(|j| effective_priority(j, now) == best_prio);
    if all_same {
        if short_first && !waiting.front().is_some_and(|j| j.warm_only) {
            return (pick_next(sch, waiting, short_max, short_bypass), false);
        }
        // Within `control` class, always prefer shortest uncached prompt (SJF fast lane).
        if waiting[0].sched.class == "control" {
            let mut best_idx = 0;
            let mut best_need = need_of(sch, &mut waiting[0]);
            for i in 1..waiting.len() {
                let n = need_of(sch, &mut waiting[i]);
                if n < best_need {
                    best_need = n;
                    best_idx = i;
                }
            }
            return (best_idx, false);
        }
        return (0, false);
    }
    // Pick the best job among those at `best_prio`, breaking ties by shortest need for `control` else earliest.
    let mut best_idx: Option<usize> = None;
    let mut best_need = usize::MAX;
    for i in 0..waiting.len() {
        if effective_priority(&waiting[i], now) != best_prio {
            continue;
        }
        if waiting[i].sched.class == "control" {
            let n = need_of(sch, &mut waiting[i]);
            if best_idx.is_none() || n < best_need {
                best_need = n;
                best_idx = Some(i);
            }
        } else {
            return (i, false);
        }
    }
    (best_idx.unwrap_or(0), false)
}

/// Select which live decode requests advance on this step:
/// when `decode_yield` is enabled, preemptible low-priority slots (`batch`/`background`) pause in-slot
/// (preserving 100% of KV state) while higher-priority turns (`prio >= low + 30`, e.g. `interactive`/`control`/`agent`)
/// decode at full speed, with a starvation-free `decode_starvation_ms` WRR heartbeat floor.
/// Returns `(selected_indices, newly_preempted_count)`.
fn select_decode_step_indices(
    live: &mut [Request],
    decode_yield: bool,
    decode_starvation_ms: u64,
    now: Instant,
) -> (Vec<usize>, u64) {
    if !decode_yield || live.len() <= 1 {
        for r in live.iter_mut() {
            r.decode_paused_since = None;
        }
        return ((0..live.len()).collect(), 0);
    }
    let max_prio = live
        .iter()
        .filter(|r| r.done.is_none())
        .map(|r| r.job.sched.priority_now())
        .max()
        .unwrap_or(0);
    let mut step_indices = Vec::with_capacity(live.len());
    let mut newly_preempted = 0u64;
    for (idx, r) in live.iter_mut().enumerate() {
        let p = r.job.sched.priority_now();
        let should_yield = r.done.is_none()
            && r.job.sched.preemptible
            && max_prio >= p.saturating_add(30);
        if should_yield {
            let starved = decode_starvation_ms > 0
                && r.decode_paused_since
                    .is_some_and(|since| now.saturating_duration_since(since) >= Duration::from_millis(decode_starvation_ms));
            if starved {
                // Starvation-free floor: let this paused stream emit one heartbeat step, then re-arm timer.
                r.decode_paused_since = Some(now);
                step_indices.push(idx);
            } else {
                if r.decode_paused_since.is_none() {
                    r.decode_paused_since = Some(now);
                    newly_preempted += 1;
                    let _ = r.job.events.send(Event::Preempted {
                        tokens_done: r.generated,
                        tokens_total: r.job.max_tokens,
                    });
                    log(&format!(
                        "oasp-decode-yield: paused slot {} (class={}, prio={}, gen={}) for higher-priority live turn (prio={})",
                        r.slot, r.job.sched.class, p, r.generated, max_prio
                    ));
                }
            }
        } else {
            r.decode_paused_since = None;
            step_indices.push(idx);
        }
    }
    if step_indices.is_empty() {
        step_indices.extend(0..live.len());
    }
    (step_indices, newly_preempted)
}

/// Pick the best preemptible live decode slot to evict when all `n_slots` are occupied and a
/// higher-priority request (`waiter_prio >= victim_prio + 30`) is waiting for admission.
/// Prefers lowest priority, tie-breaking by fewest generated tokens to minimize resume replay.
fn pick_decode_evict_victim(live: &[Request], waiter_prio: u8) -> Option<usize> {
    let mut best: Option<(usize, u8, usize)> = None;
    for (idx, r) in live.iter().enumerate() {
        if r.done.is_some() || !r.job.sched.preemptible || r.job.one_call {
            continue;
        }
        let p = r.job.sched.priority_now();
        if waiter_prio < p.saturating_add(30) {
            continue;
        }
        let cand = (p, r.generated);
        if best.is_none_or(|(_, bp, bg)| cand < (bp, bg)) {
            best = Some((idx, p, r.generated));
        }
    }
    best.map(|(idx, _, _)| idx)
}

/// Convert an evicted decode `Request` back into a resumable `Job` stored in `waiting`,
/// appending its already-emitted token IDs onto `prompt` so re-admission hits the original
/// L1 prefix cache and resumes at the exact next token with zero dropped/duplicated output.
fn evict_request_to_resumed_job(
    victim: Request,
    paused_decode: &mut HashMap<u64, ResumeDecodeState>,
    next_resume_id: &mut u64,
) -> Job {
    let Request {
        mut job,
        orig_prompt_len,
        detok,
        split,
        generated,
        reasoning_tokens,
        cached,
        held,
        generated_tokens,
        ..
    } = victim;
    let _ = job.events.send(Event::Preempted {
        tokens_done: generated,
        tokens_total: job.max_tokens,
    });
    if !generated_tokens.is_empty() {
        job.prompt.extend_from_slice(&generated_tokens);
        if let Some(ref mut ck) = job.cache_tokens {
            ck.extend_from_slice(&generated_tokens);
        }
    }
    job.stable = job.prompt.len().saturating_sub(1);
    job.copy_history = None;
    job.need = None;
    let rid = *next_resume_id;
    *next_resume_id = next_resume_id.saturating_add(1);
    paused_decode.insert(
        rid,
        ResumeDecodeState {
            orig_prompt_len,
            detok,
            split,
            generated,
            reasoning_tokens,
            cached,
            held,
            generated_tokens,
        },
    );
    job.sched.resume_id = Some(rid);
    job
}

#[allow(clippy::too_many_arguments)]
fn publish_telemetry(
    sink: &std::sync::Mutex<EngineTelemetry>,
    sch: &Scheduler,
    live: &[Request],
    waiting: &std::collections::VecDeque<Job>,
    reading: Option<&Reading>,
    n_slots: usize,
    starvation_ms: u64,
    preemptions_total: u64,
    deadlines_dropped_total: u64,
    cancellations_total: u64,
    starvation_promotions_total: u64,
) {
    let reading_rem = reading.map_or(0, |rd| rd.st.len().saturating_sub(rd.off));
    let mut wait_toks_total = reading_rem;
    let mut toks_hi = 0usize;
    let mut toks_agent = 0usize;
    let mut toks_batch = 0usize;
    for j in waiting {
        let t = j.need.map_or(j.prompt.len(), |(_, n)| n);
        wait_toks_total = wait_toks_total.saturating_add(t);
        let p = j.sched.priority_now();
        if p >= 170 {
            toks_hi = toks_hi.saturating_add(t);
        } else if p >= 110 {
            toks_agent = toks_agent.saturating_add(t);
        } else {
            toks_batch = toks_batch.saturating_add(t);
        }
    }
    let to_ms = |toks: usize| -> u64 { ((toks as f64) * 0.18).ceil() as u64 + 40 };
    let l1_tokens: usize = sch.entries.values().map(|e| e.tokens.len()).sum();
    if let Ok(mut t) = sink.lock() {
        t.active_slots = live.len() + usize::from(reading.is_some());
        t.max_slots = n_slots;
        t.waiting_count = waiting.len();
        t.prefill_queue_tokens = wait_toks_total;
        t.reading_active = reading.is_some();
        t.reading_class = reading.map_or("", |rd| rd.job.sched.class);
        t.starvation_policy = if starvation_ms > 0 { "wrr_floor" } else { "strict_priority" };
        t.preemption_mode = "pause_in_slot";
        t.l1_entries = sch.entries.len();
        t.l1_tokens = l1_tokens;
        t.l1_budget = sch.budget;
        t.l15_entries = sch.striped_ram.len();
        t.l2_entries = sch.disk_entries.len();
        t.preemptions_total = preemptions_total;
        t.deadlines_dropped_total = deadlines_dropped_total;
        t.cancellations_total = cancellations_total;
        t.starvation_promotions_total = starvation_promotions_total;
        let preempt_overhead = if reading.is_some_and(|rd| rd.job.sched.prefill_preemptible) {
            reading.map_or(0, |rd| rd.widths.get(rd.next).copied().unwrap_or(0).min(4096))
        } else {
            reading_rem
        };
        t.est_ttft_interactive_ms = to_ms(toks_hi + preempt_overhead);
        t.est_ttft_control_ms = to_ms(toks_hi + preempt_overhead);
        t.est_ttft_agent_ms = to_ms(toks_hi + toks_agent + preempt_overhead);
        t.est_ttft_batch_ms = to_ms(toks_hi + toks_agent + toks_batch + reading_rem);
        t.est_ttft_background_ms = to_ms(wait_toks_total);
    }
}

/// Length of the longest common token prefix of `a` and `b`.
fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Single-flight shared-prefix coalescing: when `job` and one or more queued siblings in `waiting` share an uncached
/// prefix of length `>= start + min_len` and `< stable` (e.g., 12 sub-agents sharing a 15K system/deck root with
/// distinct slide tails), return `Some((shared_len, sibling_count))` so rank 0 warms `prompt[..shared_len]` ONCE via
/// `Op::WarmPrefix` before admitting `job` and every sibling automatically hits that L1 entry.
fn shared_uncached_prefix(
    job: &Job,
    waiting: &std::collections::VecDeque<Job>,
    start: usize,
    stable: usize,
    min_len: usize,
) -> Option<(usize, usize)> {
    if min_len == 0 || stable < start + min_len || waiting.is_empty() {
        return None;
    }
    let min_lcp = start + min_len;
    let mut best_lcp: Option<usize> = None;
    let mut siblings = 0usize;
    for sib in waiting {
        if sib.one_call || sib.set.is_some() {
            continue;
        }
        let sib_stable = if sib.warm_only {
            sib.stable.min(sib.prompt.len())
        } else {
            sib.stable.min(sib.prompt.len().saturating_sub(1))
        };
        let lcp = common_prefix_len(&job.cache_key()[..stable], &sib.cache_key()[..sib_stable]);
        if lcp >= min_lcp && lcp < stable {
            siblings += 1;
            best_lcp = Some(best_lcp.map_or(lcp, |cur| cur.min(lcp)));
        }
    }
    best_lcp.map(|lcp| (lcp, siblings))
}

/// Pre-warms `prompt[start..end]` from `from` into a new L1 cache entry across all ranks via `Op::WarmPrefix`
/// without allocating a decode slot or sampling a token.
#[allow(clippy::too_many_arguments)]
fn warm_prefix_entry(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    prompt: &[i32],
    cache_key: &[i32],
    vision: Option<&VisionEmbeds>,
    from: Option<u64>,
    slice: Option<SliceAt>,
    start: usize,
    end: usize,
) -> Result<Option<u64>, Exception> {
    if end <= start {
        return Ok(from);
    }
    let Some(evicted) = sch.make_room_with_entries(end, from) else {
        return Ok(None);
    };
    evict_entries(eng, workers, group, sch, evicted, None, None)?;
    let id = sch.next_entry;
    sch.next_entry += 1;
    let vis = slice_vision_for_range(prompt, vision, start..end)?;
    let op = Op::WarmPrefix { from, slice, tokens: prompt[start..end].to_vec(), keep: id, vision: vis };
    run(eng, workers, &op, group)?;
    sch.clock += 1;
    sch.entries.insert(id, Entry { tokens: cache_key[..end].to_vec(), used: sch.clock, superseded: false });
    maybe_save_disk(eng, workers, group, sch, Some(id), end, cache_key)?;
    Ok(Some(id))
}

/// The session after the stable part kept as a cache entry when it adds enough to be worth one and fits the cache.
#[allow(clippy::too_many_arguments)]
fn keep_entry(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, sch: &mut Scheduler, job: &Job, from: Option<u64>, is_sliced: bool, start: usize, stable: usize) -> Result<Option<u64>, Exception> {
    if job.no_cache || stable < start + 256 {
        return Ok(None);
    }
    let Some(evicted) = sch.make_room_with_entries(stable, from) else { return Ok(None) };
    evict_entries(eng, workers, group, sch, evicted, None, None)?;
    // Only mark `from` superseded on true linear extension (NOT on partial-prefix SWA replay forks).
    if !is_sliced {
        if let Some(p) = from {
            if let Some(pe) = sch.entries.get_mut(&p) {
                pe.superseded = true;
            }
        }
    }
    let id = sch.next_entry;
    sch.next_entry += 1;
    sch.entries.insert(id, Entry { tokens: job.cache_key()[..stable].to_vec(), used: sch.clock, superseded: false });
    Ok(Some(id))
}

/// Runs an admission op and turns its first token into a live request (a failed op fails the request and the server).
#[allow(clippy::too_many_arguments)]
fn admitted(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    tokens: &Tokens,
    mut job: Job,
    slot: i32,
    op: &Op,
    start: usize,
    kv_tier: &'static str,
    t: Instant,
    how: &str,
    paused_decode: &mut HashMap<u64, ResumeDecodeState>,
) -> Result<Request, Exception> {
    let out = match run(eng, workers, op, group) {
        Ok(o) => o,
        Err(e) => {
            if let Some(rid) = job.sched.resume_id.take() {
                paused_decode.remove(&rid);
            }
            let _ = job.events.send(Event::Failed(e.to_string()));
            return Err(e);
        }
    };
    let resumed = job.sched.resume_id.take().and_then(|rid| paused_decode.remove(&rid));
    let resume_tag = if resumed.is_some() { " [resumed]" } else { "" };
    log(&format!(
        "admit slot {slot}{resume_tag}: prompt {} tokens, {} from the cache ({kv_tier}), read {} {how}in {:.2} s",
        job.prompt.len(),
        start,
        job.prompt.len() - start,
        t.elapsed().as_secs_f64()
    ));
    let copy_history = job.copy_history.take();
    let mut r = if let Some(rs) = resumed {
        Request {
            job,
            slot,
            orig_prompt_len: rs.orig_prompt_len,
            detok: rs.detok,
            split: rs.split,
            generated: rs.generated,
            reasoning_tokens: rs.reasoning_tokens,
            cached: rs.cached,
            kv_tier,
            held: rs.held,
            done: None,
            unindexed: Vec::new(),
            generated_tokens: rs.generated_tokens,
            decode_paused_since: None,
            copy_history,
            copy_proposed: 0,
            copy_accepted: 0,
            copy_shared_proposed: 0,
            copy_armed: false,
            copy_ema: 0.85,
            copy_verified_ema_n: 0,
            copy_streak: 0,
        }
    } else {
        let orig_prompt_len = job.prompt.len();
        Request {
            split: ThinkSplit::new(job.thinking),
            job,
            slot,
            orig_prompt_len,
            detok: Detok::default(),
            generated: 0,
            reasoning_tokens: 0,
            cached: start,
            kv_tier,
            held: String::new(),
            done: None,
            unindexed: Vec::new(),
            generated_tokens: Vec::new(),
            decode_paused_since: None,
            copy_history,
            copy_proposed: 0,
            copy_accepted: 0,
            copy_shared_proposed: 0,
            copy_armed: false,
            copy_ema: 0.85,
            copy_verified_ema_n: 0,
            copy_streak: 0,
        }
    };
    for (_, toks) in &out {
        for &t in toks {
            emit(&mut r, tokens, t);
        }
    }
    Ok(r)
}

/// A job admitted in one op (its stable part, the cache entry, the opening and its first token).
#[allow(clippy::too_many_arguments)]
fn admit_now(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    tokens: &Tokens,
    job: Job,
    slot: i32,
    from: Option<u64>,
    slice: Option<SliceAt>,
    start: usize,
    stable: usize,
    kv_tier: &'static str,
    paused_decode: &mut HashMap<u64, ResumeDecodeState>,
) -> Result<Request, Exception> {
    let keep = keep_entry(eng, workers, group, sch, &job, from, slice.is_some(), start, stable)?;
    // with no entry to keep, the prompt is read in one call: the stable part and the opening apart cost a
    // decode-width call after the prompt-width one (~0.15-0.2 s on four Macs; short prompts: most of the
    // ~97 ms admissions of window 45)
    let (st_part, sfx) = if keep.is_some() { (job.prompt[start..stable].to_vec(), job.prompt[stable..].to_vec()) } else { (Vec::new(), job.prompt[start..].to_vec()) };
    let vis = slice_vision_for_range(&job.prompt, job.vision.as_ref(), start..job.prompt.len())?;
    let op = Op::Admit { slot, from, slice, stable: st_part, suffix: sfx, keep, sampling: job.sampling, vision: vis };
    let req = admitted(eng, workers, group, tokens, job, slot, &op, start, kv_tier, Instant::now(), "", paused_decode)?;
    maybe_save_disk(eng, workers, group, sch, keep, stable, req.job.cache_key())?;
    Ok(req)
}

/// The next part (one call) of a long read.
fn read_part(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, rd: &mut Reading) -> Result<Duration, Exception> {
    let started = Instant::now();
    let w = rd.widths[rd.next];
    // the next part's first call: its Engram rows are read behind this part's last call
    let next = match rd.widths.get(rd.next + 1) {
        Some(&nw) => rd.st[rd.off + w..rd.off + w + nw].to_vec(),
        None => Vec::new(),
    };
    // Preemptible reads materialize each chunk cleanly (`last_defers: false`) so higher-priority
    // interactive requests can safely interleave `Op::Admit` / `Op::Step` between chunks.
    let last_defers = !rd.job.sched.prefill_preemptible && rd.next + 1 < rd.widths.len();
    let vis = slice_vision_for_range(&rd.job.prompt, rd.job.vision.as_ref(), rd.start + rd.off..rd.start + rd.off + w)?;
    let op = Op::ReadPart {
        slot: rd.slot,
        from: if rd.next == 0 { rd.from } else { None },
        slice: if rd.next == 0 { rd.slice.clone() } else { None },
        tokens: rd.st[rd.off..rd.off + w].to_vec(),
        widths: vec![w],
        last_defers,
        next,
        vision: vis,
    };
    if let Err(e) = run(eng, workers, &op, group) {
        let _ = rd.job.events.send(Event::Failed(e.to_string()));
        return Err(e);
    }
    rd.off += w;
    rd.next += 1;
    let _ = rd.job.events.send(Event::PrefillProgress { tokens_done: rd.off, tokens_total: rd.st.len() });
    Ok(started.elapsed())
}

enum DecodeBudget {
    Steps(usize),
    Until(Instant),
}

impl DecodeBudget {
    fn after_read(finished: Instant, read_time: Duration, has_more: bool, steps: usize, share_pct: usize) -> Self {
        let share_pct = share_pct.min(50);
        if share_pct == 0 {
            return Self::Steps(steps);
        }
        if !has_more {
            return Self::Steps(0);
        }
        // At a 25% share, every 3 ms of prefill buys 1 ms of decode.
        let decode_time = read_time.mul_f64(share_pct as f64 / (100 - share_pct) as f64);
        Self::Until(finished + decode_time)
    }

    fn exhausted(&self, now: Instant) -> bool {
        match self {
            Self::Steps(steps) => *steps == 0,
            Self::Until(deadline) => now >= *deadline,
        }
    }

    fn take_step(&mut self, now: Instant) -> bool {
        if self.exhausted(now) {
            return false;
        }
        if let Self::Steps(steps) = self {
            *steps -= 1;
        }
        true
    }
}

/// A long read's last step: its cache entry (decided now, so nothing could look the entry up before the session
/// exists) and its admission, which resumes the session its parts read.
fn finish_read(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    tokens: &Tokens,
    rd: Reading,
    paused_decode: &mut HashMap<u64, ResumeDecodeState>,
) -> Result<Request, Exception> {
    let Reading { job, slot, from, slice, start, stable, kv_tier, t0, widths, .. } = rd;
    sch.clock += 1;
    let keep = keep_entry(eng, workers, group, sch, &job, from, slice.is_some(), start, stable)?;
    let vis = slice_vision_for_range(&job.prompt, job.vision.as_ref(), stable..job.prompt.len())?;
    let op = Op::Admit { slot, from: None, slice: None, stable: Vec::new(), suffix: job.prompt[stable..].to_vec(), keep, sampling: job.sampling, vision: vis };
    let req = admitted(eng, workers, group, tokens, job, slot, &op, start, kv_tier, t0, &format!("in {} parts ", widths.len()), paused_decode)?;
    maybe_save_disk(eng, workers, group, sch, keep, stable, req.job.cache_key())?;
    Ok(req)
}

fn scheduler(
    eng: &mut Engine,
    workers: &mut Workers,
    jobs: Receiver<Job>,
    tokens: &Tokens,
    group: Option<&Group>,
    telemetry: Arc<std::sync::Mutex<EngineTelemetry>>,
    vision: Option<VisionEncoder>,
    kdn_bridge: Arc<MlxKdnBridge>,
) -> Result<(), Exception> {
    let n_slots = eng.slots();
    let mut sch = Scheduler {
        entries: HashMap::new(),
        swa_elided_entries: HashSet::new(),
        striped_ram: HashMap::new(),
        striped_buckets: HashMap::new(),
        disk_entries: HashMap::new(),
        disk_buckets: HashMap::new(),
        next_entry: 1,
        clock: 0,
        // a cache entry costs ~3.7 KB a token on each rank (measured 2026-11-29: 213 MB for 57K tokens, 409 MB for
        // 114K): 6M tokens is ~22 GB a rank (mlx-serve keeps 49 GB and 384 entries); AgentX's 48 conversations of
        // median 93K tokens fit where 600K tokens held about six
        // 14M tokens (~55 GB a rank at 3.9 KB a token): the first AgentX run (eng_a, 2026-11-29) filled 6M at 68 entries
        // and read 91.7% of prompt tokens from cache against the endpoint's 96% (~12.5M tokens); the room came from
        // releasing the experts' duplicate gate/up weights (~45 GB a rank)
        budget: std::env::var("DSV41_CACHE_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(14_000_000),
        max_entries: std::env::var("DSV41_CACHE_ENTRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(384),
        prune: std::env::var("DSV41_CACHE_PRUNE").map(|v| v != "0").unwrap_or(true),
    };
    if deepseek_v41_mlx::kv_disk::enabled() {
        sch.load_disk_index(eng.num_blocks(), eng.peer_pool());
        enforce_disk_budget(eng, workers, group, &mut sch, None)?;
    }
    // one admission between steps while streams decode (window 55's burst: the longest stall of the decoding streams
    // 2,155 -> 695 ms, first tokens and throughput unchanged); `DSV41_ADMIT_PER_STEP=0` admits all that fit
    let mut admit_cap: usize = std::env::var("DSV41_ADMIT_PER_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut live: Vec<Request> = Vec::new();
    // time of batched steps: (between steps, in the model, handing out tokens, steps)
    let mut acc = (0.0f64, 0.0f64, 0.0f64, 0u64);
    let mut between: Option<Instant> = None;
    // a lone stream's steps: (between steps, in the model, count) and when the last one ended
    let mut lone = (0.0f64, 0.0f64, 0u64);
    let mut lone_after: Option<Instant> = None;
    let mut engram_seen = deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed);
    let mut reads_seen = eng.model_engram_reads();
    let (mut b_wait_seen, mut b_reads_seen) = (engram_seen, reads_seen);
    let mut g_seen: (Vec<u64>, Vec<u64>, Vec<u64>) = (vec![0; 3], vec![0; 3], vec![0; 4]);
    let mut waiting: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    let mut disk_prefetch_wait: Option<(String, u8)> = None;
    // boundary admission (`DSV41_BOUNDARY=1` or the `boundary` switch at 1: on): a stable part of more than `long_read`
    // tokens to read (`DSV41_LONG_READ`, default 20,480) is read one call a part; between parts up to `bmax`
    // (`DSV41_BOUNDARY_MAX_COUNT`, 4) waiting jobs with at most `btail` (`DSV41_BOUNDARY_MAX_TAIL`, 4,096) tokens to read
    // are admitted. A positive `read_share_pct` budgets decode from the last part's measured wall time.
    // At zero, `read_steps` retains the fixed-step policy.
    let envu = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    // off by default until measured on the live engine (2026-11-30: `DSV41_BOUNDARY=1` or the `boundary` switch turns it on)
    let mut boundary = std::env::var("DSV41_BOUNDARY").map(|v| v != "0").unwrap_or(false);
    let long_read = envu("DSV41_LONG_READ", 20_480).max(4096);
    let bmax = envu("DSV41_BOUNDARY_MAX_COUNT", 4);
    let btail = envu("DSV41_BOUNDARY_MAX_TAIL", 4096);
    let mut read_steps = envu("DSV41_READ_STEPS", 0);
    let mut read_share_pct = envu("DSV41_READ_SHARE_PCT", 0).min(50);
    // Keep widths fixed for a long read once started so Engram can prefetch the next part.
    let mut read_chunk_tokens = envu("DSV41_READ_CHUNK_TOKENS", 0);
    let mut copy_width = envu("DSV41_COPY_WIDTH", 14).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
    let mut group_copy_width = envu("DSV41_GROUP_COPY_WIDTH", 10).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
    let mut copy_min_match = envu("DSV41_COPY_MIN_MATCH", COPY_SHORT).clamp(COPY_SHORT, COPY_MATCH);
    let mut copy_v2 = std::env::var("DSV41_COPY_V2").map(|v| v != "0").unwrap_or(true);
    let mut shared_copy = std::env::var("DSV41_SHARED_COPY").map(|v| v != "0").unwrap_or(true);
    let mut shared_copy_pool = SharedCopyPool::default();
    // short requests first (`DSV41_SHORT_FIRST=1` or the `short_first` switch; off by default until measured, 2026-11-30):
    // a waiting job with at most `short_max` tokens to read (`DSV41_SHORT_MAX`, 4,096) is admitted ahead of longer
    // waiting jobs, each of which goes next once passed `short_bypass` times (`DSV41_SHORT_BYPASS`, 4)
    let mut short_first = std::env::var("DSV41_SHORT_FIRST").map(|v| v != "0").unwrap_or(false);
    let mut short_max = envu("DSV41_SHORT_MAX", 4096);
    let mut short_bypass = envu("DSV41_SHORT_BYPASS", 4);
    // Single-flight shared-prefix coalescing (ADR 0002 Phase 1): pre-warm shared uncached prefixes >= `coalesce_min`
    // tokens ONCE across waiting siblings so parallel sub-agents share one prefill instead of N duplicate prefills.
    let mut prefix_coalesce = std::env::var("DSV41_PREFIX_COALESCE").map(|v| v != "0").unwrap_or(true);
    let mut coalesce_min = envu("DSV41_COALESCE_MIN", 2048);
    // Partial-prefix SWA Bounded Replay (`swa_replay`, `swa_replay_window`, `swa_replay_min`): slices global CSA2 KV
    // from a strictly longer cached entry at `align(lcp - window)` and replays `window` (>= 128) tokens to rebuild
    // all 40 SWA rings + `main_rows`. Never triggers on exact-prefix hits.
    let model_window = eng.window().max(128);
    let kv_align = eng.kv_ratio_lcm().max(1);
    let mut swa_cfg = SwaReplayCfg {
        enabled: std::env::var("DSV41_SWA_REPLAY").map(|v| v != "0").unwrap_or(true),
        window: envu("DSV41_SWA_REPLAY_WINDOW", model_window).clamp(model_window, 1024),
        min_cut: envu("DSV41_SWA_REPLAY_MIN", 1024).max(256),
        model_window,
        align: kv_align,
    };
    // OASP/1.0-draft chunk-level preemptible prefill (`pause_in_slot`) + decode yield + starvation-free WRR floor (ADR 0003).
    let mut oasp_preempt = std::env::var("DSV41_OASP_PREEMPT").map(|v| v != "0").unwrap_or(true);
    let mut oasp_preempt_max_prio: u8 = envu("DSV41_OASP_PREEMPT_MAX_PRIO", 170).min(255) as u8;
    let mut oasp_decode_yield = std::env::var("DSV41_OASP_DECODE_YIELD").map(|v| v != "0").unwrap_or(true);
    let mut decode_starvation_ms: u64 = envu("DSV41_DECODE_STARVATION_MS", 2_000) as u64;
    let mut preempt_chunk = envu("DSV41_PREEMPT_CHUNK", 4096).max(2048);
    let mut starvation_ms: u64 = envu("DSV41_STARVATION_MS", 10_000) as u64;
    let mut preemptions_total: u64 = 0;
    let mut deadlines_dropped_total: u64 = 0;
    let mut cancellations_total: u64 = 0;
    let mut starvation_promotions_total: u64 = 0;
    let mut paused_decode: HashMap<u64, ResumeDecodeState> = HashMap::new();
    let mut next_resume_id: u64 = 1;
    let mut reading: Option<Reading> = None;
    let mut decode_budget = DecodeBudget::Steps(0);
    loop {
        publish_telemetry(
            &telemetry,
            &sch,
            &live,
            &waiting,
            reading.as_ref(),
            n_slots,
            starvation_ms,
            preemptions_total,
            deadlines_dropped_total,
            cancellations_total,
            starvation_promotions_total,
        );
        // new requests: block when idle
        let mut incoming: Vec<Job> = Vec::new();
        if live.is_empty() && waiting.is_empty() && reading.is_none() {
            match jobs.recv() {
                Ok(j) => incoming.push(j),
                Err(_) => return Ok(()),
            }
        }
        while let Ok(j) = jobs.try_recv() {
            incoming.push(j);
        }
        for j in incoming {
            if let Some((preps, reply)) = j.encode_vision {
                let res = match &vision {
                    Some(enc) => {
                        let mut encoded = Vec::with_capacity(preps.len());
                        let mut err: Option<String> = None;
                        for (idx, prep) in preps.into_iter().enumerate() {
                            match enc.encode(&prep).and_then(|arr| VisionEmbeds::from_array(&arr)) {
                                Ok(embeds) => encoded.push(Arc::new(CachedImage {
                                    sha256: prep.sha256,
                                    num_tokens: prep.plan.num_tokens,
                                    embeds,
                                })),
                                Err(e) => {
                                    err = Some(format!("image[{idx}]: {e}"));
                                    break;
                                }
                            }
                        }
                        match err {
                            Some(e) => Err(e),
                            None => Ok(encoded),
                        }
                    }
                    None => Err("image inputs are not enabled on this server (vision weights not loaded)".into()),
                };
                let _ = reply.send(res);
                continue;
            }
            if let Some(kdn_op) = j.kdn_op {
                match kdn_op {
                    KdnSchedulerOp::InstallSession { prompt_tokens, frames_b64, swa_elided, reply } => {
                        let res: Result<u64, String> = (|| {
                            let n_toks = prompt_tokens.len();
                            if let Some((existing_id, existing_len)) = sch.best(&prompt_tokens, n_toks) {
                                if existing_len == n_toks {
                                    return Ok(existing_id);
                                }
                            }
                            let Some(evicted) = sch.make_room_with_entries(n_toks, None) else {
                                return Err(format!("L1 cache budget ({}) cannot fit imported {n_toks}-token KDN session", sch.budget));
                            };
                            evict_entries(eng, workers, group, &mut sch, evicted, None, None)
                                .map_err(|e| format!("evict for KDN import: {e}"))?;
                            let id = sch.next_entry;
                            sch.next_entry += 1;
                            let prev_tail = &prompt_tokens[n_toks.saturating_sub(3)..n_toks];
                            let history = eng.history_for_tokens(prev_tail);
                            run(eng, workers, &Op::ImportKdn { entry: id, frames_b64, history }, group)
                                .map_err(|e| format!("Op::ImportKdn failed: {e}"))?;
                            sch.clock += 1;
                            sch.entries.insert(id, Entry { tokens: prompt_tokens, used: sch.clock, superseded: false });
                            if swa_elided {
                                sch.swa_elided_entries.insert(id);
                            }
                            log(&format!("kdn-import: installed {n_toks}-token session into L1 entry {id} (swa_elided={swa_elided})"));
                            Ok(id)
                        })();
                        let _ = reply.send(res);
                        continue;
                    }
                    KdnSchedulerOp::StageFromCache { prompt_tokens, ctx_id, include_swa, reply } => {
                        let res: Result<Vec<ChunkId>, String> = (|| {
                            let Some((entry_id, matched_len)) = sch.best(&prompt_tokens, prompt_tokens.len()) else {
                                return Err("no resident L1 cached session matches prompt_tokens".into());
                            };
                            eng.stage_cache_entry_to_kdn(
                                entry_id,
                                &prompt_tokens[..matched_len],
                                &kdn_bridge,
                                ctx_id.as_deref(),
                                include_swa,
                            )
                        })();
                        let _ = reply.send(res);
                        continue;
                    }
                    KdnSchedulerOp::ProbePrefix { prompt_tokens, stable, reply } => {
                        let stable_cap = stable.min(prompt_tokens.len().saturating_sub(1));
                        let mut best_len = sch
                            .best(&prompt_tokens, stable_cap)
                            .map(|(id, len)| {
                                if sch.swa_elided_entries.contains(&id) {
                                    len.saturating_sub(128)
                                } else {
                                    len
                                }
                            })
                            .unwrap_or(0);
                        if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1) {
                            if let Some((_, n)) = sch.best_striped_ram(&prompt_tokens, stable_cap) {
                                best_len = best_len.max(n);
                            }
                        }
                        if deepseek_v41_mlx::kv_disk::enabled() {
                            if let Some((_, n)) = sch.best_disk(&prompt_tokens, stable_cap) {
                                best_len = best_len.max(n);
                            }
                        }
                        let _ = reply.send(best_len);
                        continue;
                    }
                }
            }
            let Some((name, value)) = j.set.clone() else {
                waiting.push_back(j);
                continue;
            };
            // a switch between two steps: every rank applies it at this boundary
            if name == "admit_per_step" {
                admit_cap = value.max(0) as usize;
            } else if name == "boundary" {
                boundary = value != 0;
            } else if name == "read_steps" {
                read_steps = value.max(0) as usize;
            } else if name == "read_share_pct" {
                read_share_pct = value.clamp(0, 50) as usize;
            } else if name == "read_chunk_tokens" {
                read_chunk_tokens = value.max(0) as usize;
            } else if name == "copy_width" {
                copy_width = (value.max(0) as usize).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
            } else if name == "group_copy_width" {
                group_copy_width = (value.max(0) as usize).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
            } else if name == "copy_min_match" {
                copy_min_match = (value.max(0) as usize).clamp(COPY_SHORT, COPY_MATCH);
            } else if name == "copy_v2" {
                copy_v2 = value != 0;
            } else if name == "shared_copy" {
                shared_copy = value != 0;
            } else if name == "cache_prune" {
                sch.prune = value != 0;
            } else if name == "cache_budget" {
                sch.budget = value.max(0) as usize;
                for e in sch.trim_to_budget() {
                    run(eng, workers, &Op::Evict { entry: e }, group)?;
                }
            } else if name == "kv_disk" {
                if let Err(e) = run(eng, workers, &Op::Set { name: name.clone(), value }, group) {
                    let _ = j.events.send(Event::Failed(e.to_string()));
                    return Err(e);
                }
                if value != 0 {
                    sch.load_disk_index(eng.num_blocks(), eng.peer_pool());
                    enforce_disk_budget(eng, workers, group, &mut sch, None)?;
                }
            } else if name == "kv_disk_mb" || name == "kv_disk_gb" {
                if let Err(e) = run(eng, workers, &Op::Set { name: name.clone(), value }, group) {
                    let _ = j.events.send(Event::Failed(e.to_string()));
                    return Err(e);
                }
                enforce_disk_budget(eng, workers, group, &mut sch, None)?;
            } else if name == "kv_ram_stripe" || name == "kv_ram_stripe_mb" {
                if let Err(e) = run(eng, workers, &Op::Set { name: name.clone(), value }, group) {
                    let _ = j.events.send(Event::Failed(e.to_string()));
                    return Err(e);
                }
                if name == "kv_ram_stripe" && value == 0 {
                    let all_ids: Vec<u64> = sch.striped_ram.keys().copied().collect();
                    if !all_ids.is_empty() {
                        for &id in &all_ids {
                            sch.remove_striped_ram(id);
                        }
                        run(eng, workers, &Op::EvictStripedRam { entries: all_ids }, group)?;
                    }
                } else {
                    enforce_striped_ram_budget(eng, workers, group, &mut sch, None)?;
                }
            } else if name == "short_first" {
                short_first = value != 0;
            } else if name == "short_max" {
                short_max = value.max(0) as usize;
            } else if name == "short_bypass" {
                short_bypass = value.max(0) as usize;
            } else if name == "prefix_coalesce" {
                prefix_coalesce = value != 0;
            } else if name == "coalesce_min" {
                coalesce_min = value.max(0) as usize;
            } else if name == "swa_replay" {
                swa_cfg.enabled = value != 0;
            } else if name == "swa_replay_window" {
                swa_cfg.window = (value.max(0) as usize).clamp(swa_cfg.model_window, 1024);
            } else if name == "swa_replay_min" {
                swa_cfg.min_cut = (value.max(0) as usize).max(256);
            } else if name == "oasp_preempt" {
                oasp_preempt = value != 0;
            } else if name == "oasp_preempt_max_prio" {
                oasp_preempt_max_prio = value.clamp(0, 255) as u8;
            } else if name == "oasp_decode_yield" {
                oasp_decode_yield = value != 0;
            } else if name == "decode_starvation_ms" {
                decode_starvation_ms = value.max(0) as u64;
            } else if name == "preempt_chunk" {
                preempt_chunk = (value.max(2048)) as usize;
            } else if name == "starvation_ms" {
                starvation_ms = value.max(0) as u64;
            } else if let Err(e) = run(eng, workers, &Op::Set { name: name.clone(), value }, group) {
                let _ = j.events.send(Event::Failed(e.to_string()));
                return Err(e);
            }
            log(&format!("switch {name} = {value} ({} requests live)", live.len()));
            let _ = j.events.send(Event::Done { finish: "set", prompt: 0, cached: 0, completion: 0, reasoning: 0, kv_tier: "cold" });
        }
        // Purge cancelled waiting jobs and fast-fail unachievable `drop_if_missed` deadlines before admission.
        let now_sched = Instant::now();
        let (rd_rem, rd_prio) = reading.as_ref().map_or((0, 0), |rd| {
            (rd.st.len().saturating_sub(rd.off), rd.job.sched.priority_now())
        });
        let (c_n, d_n) = purge_cancelled_and_expired(&sch, &mut waiting, rd_rem, rd_prio, now_sched);
        cancellations_total += c_n;
        deadlines_dropped_total += d_n;
        if (c_n > 0 || d_n > 0) && !paused_decode.is_empty() {
            let reading_rid = reading.as_ref().and_then(|rd| rd.job.sched.resume_id);
            paused_decode.retain(|rid, _| {
                Some(*rid) == reading_rid || waiting.iter().any(|j| j.sched.resume_id == Some(*rid))
            });
        }

        // Mark cancelled or `abort_if_missed` completion-expired live decoding requests immediately.
        for r in &mut live {
            if r.done.is_none() {
                if r.job.sched.is_cancelled() {
                    r.done = Some("cancelled");
                    cancellations_total += 1;
                } else if r.job.sched.is_completion_expired(now_sched) {
                    r.done = Some("deadline_missed");
                    deadlines_dropped_total += 1;
                }
            }
        }

        // admit while a slot is free, at most `admit_cap` between two steps while other streams are decoding (a burst
        // of new prompts otherwise holds every live stream for all their reads: Codex review, 2026-11-28)
        // A long read in progress (boundary admission or OASP preemptible chunked prefill):
        // 1. If cancelled, release its slot immediately via `Op::Free`.
        // 2. If preemptible and higher-priority waiters arrived, admit them immediately into free slots and pause
        //    this prefill while any higher-priority request is decoding (zero wasted prefill compute).
        // 3. Otherwise follow boundary admission (`bmax`/`btail`) and read the next chunk.
        if let Some(mut rd) = reading.take() {
            if rd.job.sched.is_cancelled() {
                if let Some(rid) = rd.job.sched.resume_id.take() {
                    paused_decode.remove(&rid);
                }
                run(eng, workers, &Op::Free { slot: rd.slot }, group)?;
                let _ = rd.job.events.send(Event::Done {
                    finish: "cancelled",
                    prompt: rd.job.prompt.len(),
                    cached: rd.start,
                    completion: 0,
                    reasoning: 0,
                    kv_tier: rd.kv_tier,
                });
                cancellations_total += 1;
                log(&format!("oasp-cancel: aborted chunked prefill on slot {} at {}/{} tokens", rd.slot, rd.off, rd.st.len()));
            } else if rd.job.sched.is_completion_expired(now_sched) {
                if let Some(rid) = rd.job.sched.resume_id.take() {
                    paused_decode.remove(&rid);
                }
                run(eng, workers, &Op::Free { slot: rd.slot }, group)?;
                let _ = rd.job.events.send(Event::Failed("deadline_unachievable".to_string()));
                deadlines_dropped_total += 1;
                log(&format!("oasp-deadline: aborted chunked prefill on slot {} at {}/{} tokens", rd.slot, rd.off, rd.st.len()));
            } else {
                // OASP chunk-boundary preemption: admit any higher-priority waiter immediately into free slots.
                let rd_prio_now = rd.job.sched.priority_now();
                let mut preempted_now = false;
                if rd.job.sched.prefill_preemptible {
                    let mut i = 0usize;
                    while i < waiting.len() {
                        let w_prio = effective_priority(&waiting[i], now_sched);
                        if w_prio < rd_prio_now.saturating_add(30) {
                            i += 1;
                            continue;
                        }
                        if waiting[i].warm_only {
                            let job = waiting.remove(i).expect("a job");
                            let plan = plan_read_with_disk(eng, workers, group, &mut sch, &job, swa_cfg)?;
                            if !job.no_cache && plan.stable > plan.start {
                                warm_prefix_entry(eng, workers, group, &mut sch, &job.prompt, job.cache_key(), job.vision.as_ref(), plan.from, plan.slice, plan.start, plan.stable)?;
                            }
                            let _ = job.events.send(Event::Done { finish: "warm", prompt: job.prompt.len(), cached: plan.start, completion: 0, reasoning: 0, kv_tier: plan.kv_tier });
                            preempted_now = true;
                            continue;
                        }
                        let Some(slot) = (0..n_slots as i32).find(|k| !live.iter().any(|r| r.slot == *k) && *k != rd.slot) else {
                            break;
                        };
                        let job = waiting.remove(i).expect("a job");
                        let plan = plan_read_with_disk(eng, workers, group, &mut sch, &job, swa_cfg)?;
                        let r = admit_now(eng, workers, group, &mut sch, tokens, job, slot, plan.from, plan.slice, plan.start, plan.stable, plan.kv_tier, &mut paused_decode)?;
                        log(&format!(
                            "oasp-preempt: admitted class={} (prio={}) on slot {} ahead of paused {} prefill ({}/{})",
                            r.job.sched.class,
                            w_prio,
                            slot,
                            rd.job.sched.class,
                            rd.off,
                            rd.st.len()
                        ));
                        live.push(r);
                        preempted_now = true;
                    }
                    if preempted_now && !rd.preempted_notified {
                        rd.preempted_notified = true;
                        preemptions_total += 1;
                        let _ = rd.job.events.send(Event::Preempted { tokens_done: rd.off, tokens_total: rd.st.len() });
                    }
                }
                let high_prio_live = rd.job.sched.prefill_preemptible
                    && live.iter().any(|r| r.done.is_none() && r.job.sched.priority_now() >= rd_prio_now.saturating_add(30));
                if high_prio_live {
                    // Keep `rd` paused in its slot with partial KV intact while higher-priority turns decode at full speed.
                    decode_budget = DecodeBudget::Steps(1);
                    reading = Some(rd);
                } else if decode_budget.exhausted(Instant::now()) {
                    rd.preempted_notified = false;
                    let mut n = 0usize;
                    let mut i = 0usize;
                    while (read_share_pct == 0 || rd.next < rd.widths.len()) && n < bmax && i < waiting.len() {
                        if waiting[i].warm_only {
                            i += 1;
                            continue;
                        }
                        let Some(slot) = (0..n_slots as i32).find(|k| !live.iter().any(|r| r.slot == *k) && *k != rd.slot) else { break };
                        let plan = plan_read_with_disk(eng, workers, group, &mut sch, &waiting[i], swa_cfg)?;
                        // Single-flight guard in boundary mode: hold siblings that overlap the in-flight long read's prefix.
                        if prefix_coalesce && coalesce_min > 0 {
                            let overlap = common_prefix_len(&waiting[i].cache_key()[..plan.stable], &rd.job.cache_key()[..rd.stable]);
                            if overlap >= plan.start + coalesce_min {
                                i += 1;
                                continue;
                            }
                        }
                        if waiting[i].prompt.len() - plan.start > btail {
                            i += 1;
                            continue;
                        }
                        let job = waiting.remove(i).expect("a job");
                        let r = admit_now(eng, workers, group, &mut sch, tokens, job, slot, plan.from, plan.slice, plan.start, plan.stable, plan.kv_tier, &mut paused_decode)?;
                        live.push(r);
                        n += 1;
                    }
                    if rd.next < rd.widths.len() {
                        let read_time = read_part(eng, workers, group, &mut rd)?;
                        decode_budget = DecodeBudget::after_read(Instant::now(), read_time, rd.next < rd.widths.len(), read_steps, read_share_pct);
                        reading = Some(rd);
                    } else {
                        // the last part read: the request's admission (the cache entry, the opening and its first token)
                        let r = finish_read(eng, workers, group, &mut sch, tokens, rd, &mut paused_decode)?;
                        live.push(r);
                    }
                } else {
                    reading = Some(rd);
                }
            }
        } else {
            // admit while a slot is free (or a `warm_only` prefix warm-up is waiting, which needs no decode slot),
            // at most `admit_cap` between two steps while other streams are decoding (a burst of new prompts otherwise
            // holds every live stream for all their reads: Codex review, 2026-11-28)
            let mut admitted = 0usize;
            while live.len() < n_slots || waiting.iter().any(|j| j.warm_only) || (oasp_preempt && oasp_decode_yield && !waiting.is_empty()) {
                if admit_cap > 0 && !live.is_empty() && admitted >= admit_cap {
                    break;
                }
                if waiting.is_empty() {
                    break;
                }
                // Full-slot OASP decode eviction: if all `n_slots` are occupied and a higher-priority
                // non-warm waiter is queued, evict the lowest-priority preemptible decode slot into
                // `waiting` (preserving all emitted tokens for seamless L1-cached continuation).
                if live.len() >= n_slots && oasp_preempt && oasp_decode_yield {
                    let best_waiter_prio = waiting
                        .iter()
                        .filter(|j| !j.warm_only)
                        .map(|j| effective_priority(j, now_sched))
                        .max()
                        .unwrap_or(0);
                    if let Some(v_idx) = pick_decode_evict_victim(&live, best_waiter_prio) {
                        let victim = live.remove(v_idx);
                        let v_slot = victim.slot;
                        let v_class = victim.job.sched.class;
                        let v_prio = victim.job.sched.priority_now();
                        let v_gen = victim.generated;
                        run(eng, workers, &Op::Free { slot: v_slot }, group)?;
                        let resumed_job = evict_request_to_resumed_job(victim, &mut paused_decode, &mut next_resume_id);
                        waiting.push_back(resumed_job);
                        preemptions_total += 1;
                        log(&format!(
                            "oasp-decode-evict: freed slot {v_slot} (class={v_class}, prio={v_prio}, gen={v_gen}) for higher-priority waiter (prio={best_waiter_prio})"
                        ));
                    }
                }
                let (pick, starved_promoted) = if live.len() >= n_slots {
                    // Slots full and no preemptible victim: only admit a slot-free `warm_only` job if one is waiting.
                    match waiting.iter().position(|j| j.warm_only) {
                        Some(idx) => (idx, false),
                        None => break,
                    }
                } else {
                    pick_next_oasp(&sch, &mut waiting, short_first, short_max, short_bypass, starvation_ms, now_sched)
                };
                if starved_promoted {
                    starvation_promotions_total += 1;
                }
                // Zero-stall async NVMe prefetch: when active users are decoding and the next waiting job hits NVMe,
                // start background parallel pread on all ranks and let active users run 1-2 decode steps (~0 ms pause).
                if !live.is_empty() && deepseek_v41_mlx::kv_disk::enabled() && deepseek_v41_mlx::kv_disk::prefetch_enabled() {
                    if let Some(peek) = waiting.get(pick) {
                        if !peek.one_call {
                            let stable_p = if peek.warm_only {
                                peek.stable.min(peek.prompt.len())
                            } else {
                                peek.stable.min(peek.prompt.len().saturating_sub(1))
                            };
                            let peek_key = peek.cache_key();
                            let ram_len = sch.best(peek_key, stable_p).map_or(0, |(_, n)| n);
                            let striped_len = if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1) {
                                sch.best_striped_ram(peek_key, stable_p).map_or(0, |(_, n)| n)
                            } else {
                                0
                            };
                            let mut prefetch_hash: Option<String> = None;
                            if let Some((hash, disk_len)) = sch.best_disk(peek_key, stable_p) {
                                if disk_len > ram_len.max(striped_len) + 256 {
                                    prefetch_hash = Some(hash);
                                }
                            }
                            if prefetch_hash.is_none() && swa_cfg.enabled {
                                let rw = swa_cfg.effective_window();
                                let min_lcp = (ram_len.max(striped_len) + 257).max(swa_cfg.min_cut) + rw;
                                if stable_p >= min_lcp {
                                    let p_ram = sch.best_partial(peek_key, stable_p, min_lcp).map_or(0, |(_, n)| n);
                                    let p_l15 = if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1) {
                                        sch.best_striped_ram_partial(peek_key, stable_p, min_lcp).map_or(0, |(_, n)| n)
                                    } else {
                                        0
                                    };
                                    if let Some((hash, lcp)) = sch.best_disk_partial(peek_key, stable_p, min_lcp) {
                                        if lcp > p_ram.max(p_l15) + 256 && swa_cfg.cut_pos(lcp).is_some() {
                                            prefetch_hash = Some(hash);
                                        }
                                    }
                                }
                            }
                            if let Some(hash) = prefetch_hash {
                                if !eng.is_disk_prefetched(&hash) {
                                    let waits = match &mut disk_prefetch_wait {
                                        Some((h, c)) if h == &hash => { *c += 1; *c }
                                        slot => {
                                            let _ = run(eng, workers, &Op::PrefetchDisk { hash: hash.clone() }, group);
                                            *slot = Some((hash.clone(), 1));
                                            1
                                        }
                                    };
                                    if waits <= 3 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                disk_prefetch_wait = None;
                let Some(job) = waiting.remove(pick) else { break };
                if pick > 0 {
                    let first = waiting.front().and_then(|j| j.need).map_or(0, |(_, n)| n);
                    log(&format!("short first: {} tokens to read, ahead of {pick} waiting (the first has {first})", job.need.map_or(0, |(_, n)| n)));
                }
                admitted += 1;
                let PlanResult { stable, mut from, mut slice, mut start, mut kv_tier } = plan_read_with_disk(eng, workers, group, &mut sch, &job, swa_cfg)?;
                // `POST /v1/responses` with `generate: false`: warm prefix into L1/L2 without consuming a decode slot.
                if job.warm_only {
                    let t0 = Instant::now();
                    if !job.no_cache && stable > start {
                        if let Err(e) = warm_prefix_entry(eng, workers, group, &mut sch, &job.prompt, job.cache_key(), job.vision.as_ref(), from, slice, start, stable) {
                            let _ = job.events.send(Event::Failed(e.to_string()));
                            return Err(e);
                        }
                    }
                    if shared_copy && !job.no_cache {
                        shared_copy_pool.ingest_slice(&job.prompt);
                    }
                    log(&format!(
                        "warm-prefix: {} tokens ({} cached via {kv_tier}, {} newly warmed) in {:.2} s",
                        job.prompt.len(),
                        start,
                        stable.saturating_sub(start),
                        t0.elapsed().as_secs_f64()
                    ));
                    let _ = job.events.send(Event::Done {
                        finish: "warm",
                        prompt: job.prompt.len(),
                        cached: start,
                        completion: 0,
                        reasoning: 0,
                        kv_tier,
                    });
                    continue;
                }
                // Single-flight shared-prefix coalescing across queued siblings: warm the shared root ONCE so every
                // waiting sibling hits L1 instead of repeating the uncached prefix N times.
                if prefix_coalesce && !job.one_call && !job.no_cache {
                    if let Some((lcp, n_sibs)) = shared_uncached_prefix(&job, &waiting, start, stable, coalesce_min) {
                        let t_c = Instant::now();
                        if let Some(shared_id) = warm_prefix_entry(eng, workers, group, &mut sch, &job.prompt, job.cache_key(), job.vision.as_ref(), from, slice.clone(), start, lcp)? {
                            log(&format!(
                                "prefix-coalesce: warmed shared {} tokens ({} new) into entry {} for {} waiting sibling(s) in {:.2} s",
                                lcp,
                                lcp - start,
                                shared_id,
                                n_sibs,
                                t_c.elapsed().as_secs_f64()
                            ));
                            from = Some(shared_id);
                            slice = None;
                            start = lcp;
                            kv_tier = "l1";
                        }
                    }
                }
                let slot = (0..n_slots as i32).find(|k| !live.iter().any(|r| r.slot == *k)).expect("a free slot");
                let use_preempt_chunks = oasp_preempt
                    && job.sched.prefill_preemptible
                    && job.sched.priority_now() < oasp_preempt_max_prio
                    && !job.one_call
                    && stable > start
                    && stable - start > preempt_chunk;
                let use_boundary_chunks = boundary && !job.one_call && stable > start && stable - start > long_read;
                if use_preempt_chunks || use_boundary_chunks {
                    // a long read: its stable part in parts, the first one now (it copies the cache entry it starts
                    // from before anything else can evict it)
                    let st = job.prompt[start..stable].to_vec();
                    let chunk = if use_preempt_chunks {
                        preempt_chunk.max(2048)
                    } else if read_chunk_tokens > 0 && live.iter().any(|r| r.done.is_none()) {
                        read_chunk_tokens.max(2048)
                    } else {
                        deepseek_v41_mlx::serve::prompt_chunk()
                    };
                    let widths = deepseek_v41_mlx::model::prompt_call_widths(st.len(), chunk);
                    let mut rd = Reading {
                        job,
                        slot,
                        st,
                        widths,
                        next: 0,
                        off: 0,
                        from,
                        slice,
                        start,
                        stable,
                        kv_tier,
                        t0: Instant::now(),
                        preempted_notified: false,
                    };
                    let read_time = read_part(eng, workers, group, &mut rd)?;
                    decode_budget = DecodeBudget::after_read(Instant::now(), read_time, rd.next < rd.widths.len(), read_steps, read_share_pct);
                    reading = Some(rd);
                    break;
                }
                let r = admit_now(eng, workers, group, &mut sch, tokens, job, slot, from, slice, start, stable, kv_tier, &mut paused_decode)?;
                live.push(r);
            }
        }
        // end the requests that are done
        let mut k = 0;
        while k < live.len() {
            if live[k].done.is_some() {
                let mut r = live.remove(k);
                run(eng, workers, &Op::Free { slot: r.slot }, group)?;
                if shared_copy && !r.job.no_cache {
                    if let Some(ref h) = r.copy_history {
                        shared_copy_pool.ingest_slice(&h.tokens);
                    } else {
                        let mut full = Vec::with_capacity(r.job.prompt.len() + r.unindexed.len());
                        full.extend_from_slice(&r.job.prompt);
                        full.extend_from_slice(&r.unindexed);
                        shared_copy_pool.ingest_slice(&full);
                    }
                }
                if r.copy_proposed > 0 {
                    if r.copy_shared_proposed > 0 {
                        log(&format!(
                            "copy drafts for slot {}: {}/{} accepted ({} from shared pool)",
                            r.slot, r.copy_accepted, r.copy_proposed, r.copy_shared_proposed
                        ));
                    } else {
                        log(&format!("copy drafts for slot {}: {}/{} accepted", r.slot, r.copy_accepted, r.copy_proposed));
                    }
                }
                let (reasoning, content) = r.split.finish();
                let content = if r.job.stop.is_empty() { content } else { std::mem::take(&mut r.held) + &content };
                if !reasoning.is_empty() || !content.is_empty() {
                    let _ = r.job.events.send(Event::Delta { reasoning, content });
                }
                let finish = r.done.unwrap_or("stop");
                if finish == "deadline_missed" {
                    let _ = r.job.events.send(Event::Failed("deadline_unachievable".to_string()));
                } else {
                    let _ = r.job.events.send(Event::Done { finish, prompt: r.orig_prompt_len, cached: r.cached, completion: r.generated + usize::from(finish == "stop"), reasoning: r.reasoning_tokens, kv_tier: r.kv_tier });
                }
            } else {
                k += 1;
            }
        }
        if live.is_empty() {
            // nobody to decode for: a long read's next part (or its finish) goes now. Waiting for decode steps
            // that cannot run would loop here without reading on, and the endpoint would hang (2026-11-30)
            decode_budget = DecodeBudget::Steps(0);
            continue;
        }
        if reading.is_some() && !decode_budget.take_step(Instant::now()) {
            continue;
        }
        // one step for active (non-yielded) live requests
        let (step_indices, decode_preempts) = select_decode_step_indices(
            &mut live,
            oasp_preempt && oasp_decode_yield,
            decode_starvation_ms,
            Instant::now(),
        );
        preemptions_total += decode_preempts;
        let slots: Vec<i32> = step_indices.iter().map(|&idx| live[idx].slot).collect();
        let n_live = slots.len();
        let t_step = Instant::now();
        if let Some(t) = between.take() {
            if n_live > 1 {
                acc.0 += t.elapsed().as_secs_f64();
            }
        }
        let lone_between = if n_live == 1 { lone_after.take().map(|t| t.elapsed().as_secs_f64()) } else { None };
        let mut op = Op::Step { slots: slots.clone() };
        let mut group_copy_slots: Vec<bool> = Vec::new();
        if copy_width > 0 && n_live == 1 {
            let r = &mut live[step_indices[0]];
            let history = r.copy_history.get_or_insert_with(|| CopyHistory::from_tokens(&r.job.prompt, r.unindexed.drain(..)));
            let limit = copy_width.min(r.job.max_tokens.saturating_sub(r.generated + 1));
            let long_prompt = r.job.prompt.len() > 32_768;
            let eff_min = if !r.copy_armed || (copy_v2 && r.copy_verified_ema_n >= 16 && r.copy_ema < 0.55) {
                COPY_MATCH
            } else if copy_v2 && long_prompt && r.copy_streak < 2 {
                copy_min_match.max(10)
            } else {
                copy_min_match
            };
            let mut used_shared = false;
            let matched_draft: Option<Vec<i32>> = if copy_v2 {
                let own = history.draft_v2(limit, eff_min).map(|(d, m)| (d.to_vec(), m));
                let best_v2 = if shared_copy && own.as_ref().map_or(true, |(_, m)| *m < 24) {
                    match (own, shared_copy_pool.draft_v2(history.tail(64), limit)) {
                        (Some((_, om)), Some((sd, sm))) if sm > om => {
                            used_shared = true;
                            Some((sd.to_vec(), sm))
                        }
                        (Some(o), _) => Some(o),
                        (None, Some((sd, sm))) => {
                            used_shared = true;
                            Some((sd.to_vec(), sm))
                        }
                        (None, None) => None,
                    }
                } else {
                    own
                };
                best_v2.and_then(|(d, mlen)| {
                    let p = copy_v2_prob(mlen, r.copy_ema, r.copy_verified_ema_n, r.copy_streak);
                    // On lone rounds, skip noisy sub-16-token matches unless an active high-confidence streak is
                    // underway; otherwise DSpark (~84% acceptance, ~205 tok/s) strictly outperforms short copies.
                    if mlen < COPY_MATCH && (r.copy_streak < 2 || p < 0.78) {
                        return None;
                    }
                    // Scale proposed depth to exact expected tokens/ms optimum (plain ~10.7 ms, marginal row ~1.75 ms)
                    // while allowing full `limit` (up to 14) on verified verbatim runs (`p >= 0.95`).
                    let (opt_k, exp_rate) = optimal_lone_copy_len(p, d.len(), 10.7, 1.75);
                    if exp_rate < 0.185 && mlen < 24 {
                        return None;
                    }
                    let take = opt_k.max(4).min(d.len());
                    Some(d[..take].to_vec())
                })
            } else {
                history.draft_min(limit, eff_min).map(|d| d.to_vec())
            };
            if let Some(drafts) = matched_draft {
                let n_prop = drafts.len();
                op = Op::CopyStep { slot: r.slot, drafts };
                r.copy_proposed += n_prop;
                if used_shared {
                    r.copy_shared_proposed += n_prop;
                }
            }
        } else if group_copy_width > 0 && n_live >= 2 && n_live <= deepseek_v41_mlx::serve::group_max().min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS) {
            let mut copies: Vec<Vec<i32>> = Vec::with_capacity(n_live);
            let mut probs: Vec<f32> = Vec::with_capacity(n_live);
            let mut any = false;
            group_copy_slots.reserve(n_live);
            for &idx in &step_indices {
                let r = &mut live[idx];
                let history = r.copy_history.get_or_insert_with(|| CopyHistory::from_tokens(&r.job.prompt, r.unindexed.drain(..)));
                let limit = group_copy_width.min(r.job.max_tokens.saturating_sub(r.generated + 1));
                let long_prompt = r.job.prompt.len() > 32_768;
                let eff_min = if !r.copy_armed || (copy_v2 && r.copy_verified_ema_n >= 16 && r.copy_ema < 0.40) {
                    COPY_MATCH
                } else if copy_v2 && long_prompt && r.copy_streak < 2 {
                    copy_min_match.max(10)
                } else {
                    copy_min_match
                };
                if copy_v2 {
                    let own = history.draft_v2(limit, eff_min).map(|(d, m)| (d.to_vec(), m));
                    let mut used_shared = false;
                    let best_v2 = if shared_copy && own.as_ref().map_or(true, |(_, m)| *m < 24) {
                        match (own, shared_copy_pool.draft_v2(history.tail(64), limit)) {
                            (Some((_, om)), Some((sd, sm))) if sm > om => {
                                used_shared = true;
                                Some((sd.to_vec(), sm))
                            }
                            (Some(o), _) => Some(o),
                            (None, Some((sd, sm))) => {
                                used_shared = true;
                                Some((sd.to_vec(), sm))
                            }
                            (None, None) => None,
                        }
                    } else {
                        own
                    };
                    if let Some((drafts, mlen)) = best_v2 {
                        let p = copy_v2_prob(mlen, r.copy_ema, r.copy_verified_ema_n, r.copy_streak);
                        if used_shared {
                            r.copy_shared_proposed += drafts.len();
                        }
                        copies.push(drafts);
                        probs.push(p);
                        group_copy_slots.push(true);
                        any = true;
                    } else {
                        copies.push(Vec::new());
                        probs.push(0.0);
                        group_copy_slots.push(false);
                    }
                } else if let Some(drafts) = history.draft_min(limit, eff_min) {
                    r.copy_proposed += drafts.len();
                    copies.push(drafts.to_vec());
                    group_copy_slots.push(true);
                    any = true;
                } else {
                    copies.push(Vec::new());
                    group_copy_slots.push(false);
                }
            }
            if any {
                op = Op::GroupCopyStep { slots, copies, probs };
            }
        }
        let out = if n_live == 1
            && matches!(op, Op::Step { .. })
            && copy_width > 0
            && copy_v2
            && deepseek_v41_mlx::model::dspark_copy_extend()
        {
            let r = &mut live[step_indices[0]];
            let max_rem = r.job.max_tokens.saturating_sub(r.generated + 1);
            let ema = r.copy_ema;
            let ema_n = r.copy_verified_ema_n;
            let streak = r.copy_streak;
            let history = r.copy_history.get_or_insert_with(|| CopyHistory::from_tokens(&r.job.prompt, r.unindexed.drain(..)));
            let mut ext_fn = |dspark_drafts: &[i32], max_ext: usize| -> Option<(Vec<i32>, f32)> {
                let cap = max_ext.min(max_rem.saturating_sub(dspark_drafts.len()));
                if cap < 2 || dspark_drafts.is_empty() {
                    return None;
                }
                let mut vtail = [0i32; 64];
                let keep_h = 64usize.saturating_sub(dspark_drafts.len());
                let htail = history.tail(keep_h);
                let n_h = htail.len();
                let n_d = dspark_drafts.len().min(64 - n_h);
                vtail[..n_h].copy_from_slice(htail);
                vtail[n_h..n_h + n_d].copy_from_slice(&dspark_drafts[..n_d]);
                let vt = &vtail[..n_h + n_d];
                let own = history.draft_v2_for_tail_min(vt, cap, 12).map(|(d, m)| (d.to_vec(), m));
                let best = if shared_copy && own.as_ref().map_or(true, |(_, m)| *m < 24) {
                    match (own, shared_copy_pool.draft_v2(vt, cap)) {
                        (Some((_, om)), Some((sd, sm))) if sm > om => Some((sd.to_vec(), sm)),
                        (Some(o), _) => Some(o),
                        (None, Some((sd, sm))) => Some((sd.to_vec(), sm)),
                        (None, None) => None,
                    }
                } else {
                    own
                };
                let (ext_toks, mlen) = best?;
                let p_ext = copy_v2_prob(mlen, ema, ema_n, streak);
                Some((ext_toks, p_ext))
            };
            run_with_extender(eng, workers, &op, group, Some(&mut ext_fn))?
        } else {
            run(eng, workers, &op, group)?
        };
        if matches!(op, Op::CopyStep { .. }) {
            let idx0 = step_indices[0];
            let acc = out.first().map_or(0, |(_, t)| t.len().saturating_sub(1));
            let proposed = match &op { Op::CopyStep { drafts, .. } => drafts.len(), _ => 0 };
            live[idx0].copy_accepted += acc;
            if proposed > 0 {
                let rate = acc as f32 / proposed as f32;
                live[idx0].copy_ema = live[idx0].copy_ema * 0.8 + rate * 0.2;
                live[idx0].copy_verified_ema_n += proposed;
            }
            if acc >= 2 {
                live[idx0].copy_armed = true;
                live[idx0].copy_streak += 1;
            } else if acc == 0 {
                live[idx0].copy_armed = false;
                live[idx0].copy_streak = 0;
            }
        } else if matches!(op, Op::GroupCopyStep { .. }) {
            for (k, (_, t)) in out.iter().enumerate() {
                if group_copy_slots.get(k).copied().unwrap_or(false) {
                    let idx = step_indices[k];
                    let acc = t.len().saturating_sub(1);
                    let ver = eng.last_verified.get(k).copied().unwrap_or(0);
                    if copy_v2 {
                        live[idx].copy_proposed += ver;
                    }
                    live[idx].copy_accepted += acc;
                    if ver > 0 {
                        let rate = acc as f32 / ver as f32;
                        live[idx].copy_ema = live[idx].copy_ema * 0.8 + rate * 0.2;
                        live[idx].copy_verified_ema_n += ver;
                    }
                    if acc >= 2 {
                        live[idx].copy_armed = true;
                        live[idx].copy_streak += 1;
                    } else if acc == 0 {
                        live[idx].copy_armed = false;
                        live[idx].copy_streak = 0;
                    }
                }
            }
        }
        let t_emit = Instant::now();
        if n_live == 1 {
            lone.1 += (t_emit - t_step).as_secs_f64();
            if let Some(b) = lone_between {
                lone.0 += b;
                lone.2 += 1;
            }
            if lone.2 > 0 && lone.2 % 200 == 0 && std::env::var("DSV41_SERVE_TIME").is_ok() {
                // the verify's wait for its Engram rows (`TIMES[4]`, the step's table reads joined), over the same steps
                let w = deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed);
                let er = eng.model_engram_reads();
                log(&format!("lone steps: {:.2} ms a step in the model, {:.3} ms between steps, {:.3} ms of it waiting for Engram rows (means of the last 200); Engram reads since the last line: {} distinct rows, {} from the drive ({:.0} ms of drive reads)",
                    lone.1 / 200.0 * 1e3, lone.0 / 200.0 * 1e3, (w - engram_seen) as f64 / 1e6 / 200.0, er.0 - reads_seen.0, er.1 - reads_seen.1, (er.2 - reads_seen.2) as f64 / 1e3));
                engram_seen = w;
                reads_seen = er;
                lone = (0.0, 0.0, lone.2 + 1);
            }
        }
        for (slot, toks) in out {
            if let Some(r) = live.iter_mut().find(|r| r.slot == slot) {
                for t in toks {
                    emit(r, tokens, t);
                }
            }
        }
        if n_live > 1 {
            acc.1 += (t_emit - t_step).as_secs_f64();
            acc.2 += t_emit.elapsed().as_secs_f64();
            acc.3 += 1;
            if acc.3 % 200 == 0 && std::env::var("DSV41_SERVE_TIME").is_ok() {
                // the Engram side over the same span (lone steps in it too): the waits for rows and the reads
                let w = deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed);
                let er = eng.model_engram_reads();
                log(&format!("batched steps: {:.2} ms a step in the model, {:.2} ms handing out tokens, {:.2} ms between steps (means of the last 200); since the last line {:.0} ms waiting for Engram rows, {} distinct rows read, {} from the drive ({:.0} ms of drive reads)",
                    acc.1 / 200.0 * 1e3, acc.2 / 200.0 * 1e3, acc.0 / 200.0 * 1e3, (w - b_wait_seen) as f64 / 1e6, er.0 - b_reads_seen.0, er.1 - b_reads_seen.1, (er.2 - b_reads_seen.2) as f64 / 1e3));
                b_wait_seen = w;
                b_reads_seen = er;
                // the group rounds among those steps: their parts (draft, verify with sampling, verdict and commit) a round,
                // sessions and rows verified a round
                let gns: Vec<u64> = deepseek_v41_mlx::model::GROUP_ROUND_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                let gct: Vec<u64> = deepseek_v41_mlx::model::GROUP_ROUND_COUNT.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                let gdt: Vec<u64> = deepseek_v41_mlx::model::GROUP_DETAIL_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                let gr = (gct[0] - g_seen.1[0]).max(1) as f64;
                log(&format!("  group rounds among them: {} rounds, {:.2} sessions and {:.2} rows a round; ms a round: draft {:.2}, verify {:.2}, verdict and commit {:.2} (sync0 {:.3}, picks {:.3}, issue {:.2}, sample {:.2})",
                    gct[0] - g_seen.1[0], (gct[1] - g_seen.1[1]) as f64 / gr, (gct[2] - g_seen.1[2]) as f64 / gr,
                    (gns[0] - g_seen.0[0]) as f64 / 1e6 / gr, (gns[1] - g_seen.0[1]) as f64 / 1e6 / gr, (gns[2] - g_seen.0[2]) as f64 / 1e6 / gr,
                    (gdt[0] - g_seen.2[0]) as f64 / 1e6 / gr, (gdt[1] - g_seen.2[1]) as f64 / 1e6 / gr,
                    (gdt[2] - g_seen.2[2]) as f64 / 1e6 / gr, (gdt[3] - g_seen.2[3]) as f64 / 1e6 / gr));
                g_seen = (gns, gct, gdt);
                acc = (0.0, 0.0, 0.0, acc.3);
            }
        }
        between = Some(Instant::now());
        if n_live == 1 {
            lone_after = Some(Instant::now());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP (one request a connection, as the gateway sends them)

const MAX_RESPONSES: usize = 8_192;

/// Pre-encoded image held across multi-turn `/v1/responses` anchors so follow-up turns reuse both
/// the KV prefix cache (via `sha256`) and cached vision embeddings without re-running the ViT.
#[derive(Clone, Debug)]
struct CachedImage {
    sha256: [u8; 32],
    num_tokens: usize,
    embeds: VisionEmbeds,
}

#[derive(Clone, Debug)]
struct ResponseAnchor {
    id: String,
    messages: Vec<Value>,
    tools: Option<Value>,
    thinking: bool,
    effort: Option<Value>,
    images: Vec<Arc<CachedImage>>,
    last_used: u64,
}

#[derive(Default)]
struct ResponseStore {
    clock: u64,
    anchors: HashMap<String, ResponseAnchor>,
}

impl ResponseStore {
    fn get(&mut self, id: &str) -> Option<ResponseAnchor> {
        self.clock += 1;
        let used = self.clock;
        let a = self.anchors.get_mut(id)?;
        a.last_used = used;
        Some(a.clone())
    }

    fn insert(&mut self, mut anchor: ResponseAnchor) {
        self.clock += 1;
        anchor.last_used = self.clock;
        if self.anchors.len() >= MAX_RESPONSES && !self.anchors.contains_key(&anchor.id) {
            if let Some(oldest_id) = self
                .anchors
                .iter()
                .min_by_key(|(_, a)| a.last_used)
                .map(|(k, _)| k.clone())
            {
                self.anchors.remove(&oldest_id);
            }
        }
        self.anchors.insert(anchor.id.clone(), anchor);
    }

    fn remove(&mut self, id: &str) -> bool {
        self.anchors.remove(id).is_some()
    }
}

/// Parse `max_position_embeddings` (or `max_seq_len` / `n_positions` / `rope_scaling` product)
/// from a HuggingFace `config.json` document, checking both top-level and nested text configs.
fn parse_context_length_from_config(cfg: &Value) -> Option<u64> {
    let candidates = [
        cfg,
        &cfg["text_config"],
        &cfg["llm_config"],
        &cfg["language_config"],
    ];
    for c in candidates {
        for key in ["max_position_embeddings", "max_seq_len", "n_positions"] {
            if let Some(n) = c.get(key).and_then(|v| v.as_u64()).filter(|&n| n > 0) {
                return Some(n);
            }
        }
        if let Some(rs) = c.get("rope_scaling") {
            let orig = rs.get("original_max_position_embeddings").and_then(|v| v.as_f64());
            let factor = rs.get("factor").and_then(|v| v.as_f64());
            if let (Some(o), Some(f)) = (orig, factor) {
                let scaled = (o * f).round();
                if scaled > 0.0 && scaled.is_finite() {
                    return Some(scaled as u64);
                }
            }
        }
    }
    None
}

/// Read `(max_model_len, max_output_tokens)` from `<model_dir>/config.json` (and optional
/// `generation_config.json`), with explicit `DSV41_MAX_MODEL_LEN` / `DSV41_MAX_OUTPUT_TOKENS`
/// operator overrides. Never invents a hardcoded context window.
fn read_model_limits(model_dir: &str) -> (Option<u64>, Option<u64>) {
    let dir = std::path::Path::new(model_dir);
    let cfg: Option<Value> = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let gen_cfg: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());

    let max_model_len = std::env::var("DSV41_MAX_MODEL_LEN")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .or_else(|| cfg.as_ref().and_then(parse_context_length_from_config));

    let max_output_tokens = std::env::var("DSV41_MAX_OUTPUT_TOKENS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .or_else(|| {
            gen_cfg.as_ref().and_then(|g| {
                g.get("max_new_tokens")
                    .or_else(|| g.get("max_length"))
                    .and_then(|v| v.as_u64())
                    .filter(|&n| n > 0)
            })
        })
        .or_else(|| {
            cfg.as_ref().and_then(|c| {
                [c, &c["text_config"]]
                    .into_iter()
                    .find_map(|sub| sub.get("max_output_tokens").and_then(|v| v.as_u64()).filter(|&n| n > 0))
            })
        });

    (max_model_len, max_output_tokens)
}

/// Default generation limit when a request omits `max_tokens` / `max_completion_tokens` /
/// `max_output_tokens`. Uses explicit `max_output_tokens` (from `DSV41_MAX_OUTPUT_TOKENS` or
/// `generation_config.json` / `config.json`) when configured; otherwise allows generating up to
/// the full remaining `max_model_len` context window (`max_model_len - prompt_len`) with no
/// artificial silent fallback cap.
fn default_max_tokens(
    max_model_len: Option<u64>,
    max_output_tokens: Option<u64>,
    prompt_len: usize,
) -> usize {
    let remaining = max_model_len
        .map(|ctx| ctx.saturating_sub(prompt_len as u64))
        .unwrap_or(u64::MAX);
    let limit = match max_output_tokens {
        Some(out) => out.min(remaining),
        None => remaining,
    };
    limit.max(1).min(usize::MAX as u64) as usize
}

struct Front {
    tpl: Template,
    tokens: Arc<Tokens>,
    vision_config: Option<VisionConfig>,
    vision_cache: std::sync::Mutex<(u64, HashMap<[u8; 32], (u64, Arc<CachedImage>)>)>,
    key: Option<String>,
    name: String,
    max_model_len: Option<u64>,
    max_output_tokens: Option<u64>,
    jobs: std::sync::Mutex<Sender<Job>>,
    responses: std::sync::Mutex<ResponseStore>,
    telemetry: Arc<std::sync::Mutex<EngineTelemetry>>,
    active_cancels: std::sync::Mutex<HashMap<String, Arc<AtomicBool>>>,
    active_priorities: std::sync::Mutex<HashMap<String, Arc<AtomicU8>>>,
    peer_pool: Arc<deepseek_v41_mlx::kv_peer::PeerKvPool>,
    kdn_bridge: Arc<MlxKdnBridge>,
    tiered_kdn: Arc<TieredKdnStore>,
    semantic_vocab: Arc<SemanticTokenVocab>,
    anchor_registry: Arc<AnchorRegistry>,
    auto_spill_lock: Arc<std::sync::Mutex<()>>,
    swa_checkpoint_stride_chunks: usize,
    node_id: String,
    kdn_tcp_addr: Option<String>,
}

struct ActiveTaskGuard<'a> {
    front: &'a Front,
    keys: Vec<String>,
}

impl<'a> ActiveTaskGuard<'a> {
    fn register(front: &'a Front, keys: Vec<String>, cancel: &Arc<AtomicBool>, prio: &Arc<AtomicU8>) -> Self {
        if let Ok(mut m) = front.active_cancels.lock() {
            for k in &keys {
                m.insert(k.clone(), Arc::clone(cancel));
            }
        }
        if let Ok(mut m) = front.active_priorities.lock() {
            for k in &keys {
                m.insert(k.clone(), Arc::clone(prio));
            }
        }
        Self { front, keys }
    }
}

impl Drop for ActiveTaskGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut m) = self.front.active_cancels.lock() {
            for k in &self.keys {
                m.remove(k);
            }
        }
        if let Ok(mut m) = self.front.active_priorities.lock() {
            for k in &self.keys {
                m.remove(k);
            }
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    query: Option<String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn query_param<'a>(query: Option<&'a str>, key: &str) -> Option<&'a str> {
    let q = query?;
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key && !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn read_request(c: &mut TcpStream) -> std::io::Result<HttpRequest> {
    let mut r = BufReader::new(c.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("");
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), (!q.is_empty()).then(|| q.to_string())),
        None => (raw_target.to_string(), None),
    };
    let mut headers = HashMap::new();
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let n: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; n];
    r.read_exact(&mut body)?;
    Ok(HttpRequest { method, path, query, headers, body })
}

fn respond(c: &mut TcpStream, status: u16, body: &Value) {
    let b = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        422 => "Unprocessable Entity",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let _ = c.write_all(format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes());
}

fn error(c: &mut TcpStream, status: u16, msg: &str) {
    respond(c, status, &json!({"error": {"message": msg, "type": if status < 500 { "invalid_request_error" } else { "server_error" }}}));
}

fn sse(c: &mut TcpStream, v: &Value) -> bool {
    c.write_all(format!("data: {v}\n\n").as_bytes()).is_ok()
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn is_known_switch(name: &str) -> bool {
    [
        "group_rounds", "group_max", "engram_gcd", "admit_per_step", "group_row_us",
        "group_never_skip", "noise_fused", "group_verify_each", "group_fixed", "wo_a_nax",
        "commit_late", "sample_first", "first_call", "engram_prefetch", "group_len_few",
        "group_len_many", "boundary", "read_steps", "read_share_pct", "read_chunk_tokens",
        "copy_width", "group_copy_width", "copy_min_match", "short_first", "short_max",
        "short_bypass", "moe_tops", "group_stats", "group_row_tie", "lone_row_tie", "group_row_cap",
        "group_policy_v2", "moe_mapped", "dec_dense", "idx_nax", "attn_wide", "attn_fewest",
        "markov_sharded", "skip_draft_sync", "engram_decode_share", "engram_ram",
        "spec_ratio", "draft_temp_pm", "copy_prob_pm",
        "wo_a_nax16", "draft_wo_a_tile", "head_nax", "gate_rows", "dec_few_splits",
        "k4_max_rows", "no_kv16", "pend_trim", "ratio_fused", "markov_fused",
        "wq_b_nax", "in_proj_nax", "ced_extra",
        "skip_stable_logits", "group_len_4", "copy_v2", "shared_copy", "cache_prune",
        "tree_draft", "tree_margin_pm",
        "kv_disk", "kv_disk_flush", "kv_disk_nocache_read", "cache_budget",
        "kv_disk_mb", "kv_disk_gb", "kv_disk_striped",
        "kv_ram_stripe", "kv_ram_stripe_mb", "kv_fp4", "active_fp4_kv", "force_active_sparse_kv", "rope_quant_fused", "vision_fused",
        "kv_disk_threads", "kv_disk_prefetch", "kv_disk_evict_save",
        "swa_replay", "swa_replay_window", "swa_replay_min",
        "wo_b_nax", "moe_no_post", "moe_dedup", "moe_up_q", "topk_whole_bpt",
        "engram_wkv_nax", "main_proj_nax", "prompt_groups_min",
        "shared_nax", "idx_shared", "hc_stage_v2", "wq_b_sk", "head_sk", "draft_head_fp8",
        "prefix_coalesce", "coalesce_min", "oasp_preempt", "oasp_preempt_max_prio",
        "oasp_decode_yield", "decode_starvation_ms", "preempt_chunk", "starvation_ms",
    ].contains(&name)
}

fn handle(mut c: TcpStream, front: Arc<Front>) {
    c.set_nodelay(true).ok();
    let req = match read_request(&mut c) {
        Ok(r) => r,
        Err(_) => return,
    };
    if let Some(key) = &front.key {
        let ok = req.headers.get("authorization").map(|v| v.strip_prefix("Bearer ").unwrap_or(v) == key).unwrap_or(false);
        if !ok && req.path != "/health" {
            return error(&mut c, 401, "a valid API key is required");
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => respond(
            &mut c,
            200,
            &build_health_payload(
                &front.name,
                &front.node_id,
                front.vision_config.is_some(),
                front.max_model_len,
                front.max_output_tokens,
                front.kdn_tcp_addr.as_deref(),
            ),
        ),
        // `loaded` and `machine.joined`: what the endpoint's gateway reads to call a backend usable;
        // `max_model_len`, `context_length`, and `max_output_tokens`: read from `<model_dir>/config.json`
        // (or explicit `DSV41_MAX_MODEL_LEN` / `DSV41_MAX_OUTPUT_TOKENS` overrides), discovered by OASP / Octos probes.
        ("GET", "/v1/models") | ("GET", "/models") => {
            let input_modalities = if front.vision_config.is_some() {
                json!(["text", "image"])
            } else {
                json!(["text"])
            };
            let mut item = json!({
                "id": front.name,
                "name": front.name,
                "object": "model",
                "created": now_s(),
                "owned_by": "ominix",
                "loaded": true,
                "vision": front.vision_config.is_some(),
                "input_modalities": input_modalities,
                "output_modalities": ["text"],
                "kdn_profile_id": DSV41_PROFILE_ID
            });
            if let Some(map) = item.as_object_mut() {
                if let Some(ctx) = front.max_model_len {
                    map.insert("context_window".into(), json!(ctx));
                    map.insert("max_model_len".into(), json!(ctx));
                    map.insert("context_length".into(), json!(ctx));
                }
                if let Some(out) = front.max_output_tokens.or(front.max_model_len) {
                    map.insert("max_output_tokens".into(), json!(out));
                }
            }
            respond(&mut c, 200, &json!({
                "object": "list",
                "data": [item],
                "machine": {"joined": true}
            }))
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let chat = req.path == "/v1/chat/completions";
            if let Err(e) = generate(&mut c, &front, &body, chat) {
                error(&mut c, 400, &e);
            }
        }
        ("POST", "/v1/responses") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            if let Err((status, e)) = generate_responses(&mut c, &front, &body) {
                error(&mut c, status, &e);
            }
        }
        ("DELETE", path) if path.starts_with("/v1/responses/") => {
            let rid = &path["/v1/responses/".len()..];
            let deleted = front.responses.lock().map(|mut s| s.remove(rid)).unwrap_or(false);
            if deleted {
                respond(&mut c, 200, &json!({"id": rid, "object": "response.deleted", "deleted": true}));
            } else {
                error(&mut c, 404, &format!("response '{rid}' not found"));
            }
        }
        ("POST", path) if path.starts_with("/v1/responses/") && path.ends_with("/cancel") => {
            let rid = &path["/v1/responses/".len()..path.len() - "/cancel".len()];
            let cancelled = front
                .active_cancels
                .lock()
                .ok()
                .and_then(|m| m.get(rid).cloned())
                .map(|flag| {
                    flag.store(true, Ordering::Relaxed);
                    true
                })
                .unwrap_or(false);
            if cancelled {
                respond(&mut c, 200, &json!({"id": rid, "cancelled": true}));
            } else {
                error(&mut c, 404, &format!("active task/response '{rid}' not found"));
            }
        }
        ("GET", "/v1/oasp/state") => {
            let snap = front.telemetry.lock().map(|t| t.clone()).unwrap_or_default();
            let stored = front.responses.lock().map(|s| s.anchors.len()).unwrap_or(0);
            let l1_pct = if snap.l1_budget > 0 {
                ((snap.l1_tokens as f64 / snap.l1_budget as f64) * 100.0).min(100.0)
            } else {
                0.0
            };
            respond(
                &mut c,
                200,
                &json!({
                    "protocol": "oasp/1.0-draft",
                    "engine_epoch_id": snap.engine_epoch_id,
                    "ts_ms": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0),
                    "model": front.name,
                    "active_slots": snap.active_slots,
                    "max_slots": snap.max_slots,
                    "waiting_count": snap.waiting_count,
                    "prefill_queue_tokens": snap.prefill_queue_tokens,
                    "reading_active": snap.reading_active,
                    "reading_class": snap.reading_class,
                    "starvation_policy": snap.starvation_policy,
                    "preemption_mode": snap.preemption_mode,
                    "stored_responses": stored,
                    "estimated_ttft_ms": {
                        "interactive": snap.est_ttft_interactive_ms,
                        "control": snap.est_ttft_control_ms,
                        "agent": snap.est_ttft_agent_ms,
                        "batch": snap.est_ttft_batch_ms,
                        "background": snap.est_ttft_background_ms,
                    },
                    "kv_occupancy": {
                        "l1_entries": snap.l1_entries,
                        "l1_tokens": snap.l1_tokens,
                        "l1_pct": (l1_pct * 10.0).round() / 10.0,
                        "l15_entries": snap.l15_entries,
                        "l2_entries": snap.l2_entries,
                    },
                    "counters": {
                        "preemptions_total": snap.preemptions_total,
                        "deadlines_dropped_total": snap.deadlines_dropped_total,
                        "cancellations_total": snap.cancellations_total,
                        "starvation_promotions_total": snap.starvation_promotions_total,
                    },
                    "peer_kv": front.peer_pool.stats_json(),
                    "active_kv": ominix_ops::active_kv::active_kv_stats_json(),
                    "overload": snap.active_slots >= snap.max_slots && snap.max_slots > 0,
                }),
            );
        }
        ("POST", "/v1/oasp/tokenize") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            match tokenize_oasp_body(&front, &body) {
                Ok((prompt_tokens, stable)) => {
                    let cached_tokens = {
                        let (ev_tx, _ev_rx) = mpsc::channel();
                        let (reply_tx, reply_rx) = mpsc::channel();
                        let job = Job {
                            prompt: Vec::new(),
                            stable: 0,
                            sampling: Sampling::greedy(),
                            max_tokens: 0,
                            thinking: false,
                            stop: Vec::new(),
                            events: ev_tx,
                            one_call: false,
                            no_cache: false,
                            warm_only: false,
                            ignore_eos: false,
                            set: None,
                            need: None,
                            passed: 0,
                            copy_history: None,
                            sched: ScheduleMeta::default_agent(),
                            vision: None,
                            cache_tokens: None,
                            encode_vision: None,
                            kdn_op: Some(KdnSchedulerOp::ProbePrefix {
                                prompt_tokens: prompt_tokens.clone(),
                                stable,
                                reply: reply_tx,
                            }),
                        };
                        if let Ok(guard) = front.jobs.lock() {
                            if guard.send(job).is_ok() {
                                reply_rx.recv().unwrap_or(0)
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    };
                    let total_tokens = prompt_tokens.len();
                    respond(
                        &mut c,
                        200,
                        &json!({
                            "ok": true,
                            "prompt_tokens": prompt_tokens,
                            "stable": stable,
                            "total_tokens": total_tokens,
                            "cached_tokens": cached_tokens,
                        }),
                    );
                }
                Err((status, msg)) => error(&mut c, status, &msg),
            }
        }
        ("GET", "/v1/oasp/kv/stats") => {
            let snap = front.telemetry.lock().map(|t| t.clone()).unwrap_or_default();
            let (l2_ram_kv, l3_ssd_kv) = front.tiered_kdn.stats_json();
            respond(
                &mut c,
                200,
                &json!({
                    "ok": true,
                    "node_id": front.node_id,
                    "model": front.name,
                    "kdn_profile_id": front.kdn_bridge.profile_id(),
                    "active_kv": ominix_ops::active_kv::active_kv_stats_json(),
                    "l2_ram_kv": l2_ram_kv,
                    "l3_ssd_kv": l3_ssd_kv,
                    "peer_kv": front.peer_pool.stats_json(),
                    "kv_occupancy": {
                        "l1_entries": snap.l1_entries,
                        "l1_tokens": snap.l1_tokens,
                        "l1_budget": snap.l1_budget,
                        "l15_entries": snap.l15_entries,
                        "l2_entries": snap.l2_entries,
                    },
                }),
            );
        }
        ("GET", "/v1/oasp/kv/directory") => {
            let mut snap = front.kdn_bridge.directory_snapshot();
            let mut seen: HashSet<(ChunkId, String)> = snap
                .entries
                .iter()
                .map(|e| (e.chunk_id, e.tier.clone()))
                .collect();
            for entry in front.tiered_kdn.directory_entries() {
                if seen.insert((entry.chunk_id, entry.tier.clone())) {
                    snap.entries.push(entry);
                }
            }
            let (l2_ram_kv, l3_ssd_kv) = front.tiered_kdn.stats_json();
            let payload = build_kdn_directory_payload(
                &snap,
                front.kdn_bridge.profile_id(),
                Some(json!({
                    "peer_kv": front.peer_pool.stats_json(),
                    "active_kv": ominix_ops::active_kv::active_kv_stats_json(),
                    "l2_ram_kv": l2_ram_kv,
                    "l3_ssd_kv": l3_ssd_kv,
                })),
            );
            respond(&mut c, 200, &payload);
        }
        ("POST", "/v1/oasp/kv/l2_spill") | ("POST", "/v1/oasp/kv/l3_spill") => {
            let t0 = Instant::now();
            let force_ssd = req.path == "/v1/oasp/kv/l3_spill";
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let export_req = match parse_kdn_export_body(&body) {
                Ok(r) => r,
                Err(e) => return error(&mut c, 400, &e),
            };
            let already_staged = export_req
                .chunk_ids
                .as_ref()
                .map(|cids| front.kdn_bridge.has_all_chunks(cids))
                .unwrap_or_else(|| {
                    export_req
                        .ctx_id
                        .as_ref()
                        .and_then(|cid| front.kdn_bridge.get_context(cid))
                        .is_some_and(|ctx| front.kdn_bridge.has_all_chunks(&ctx.chunk_ids))
                });
            if !already_staged {
                if let Some(ref toks) = export_req.prompt_tokens {
                    let (ev_tx, _ev_rx) = mpsc::channel();
                    let (reply_tx, reply_rx) = mpsc::channel();
                    let include_swa = export_req.policy == TransferPolicy::FullLossless;
                    let job = Job {
                        prompt: Vec::new(),
                        stable: 0,
                        sampling: Sampling::greedy(),
                        max_tokens: 0,
                        thinking: false,
                        stop: Vec::new(),
                        events: ev_tx,
                        one_call: false,
                        no_cache: false,
                        warm_only: false,
                        ignore_eos: false,
                        set: None,
                        need: None,
                        passed: 0,
                        copy_history: None,
                        sched: ScheduleMeta::default_agent(),
                        vision: None,
                        cache_tokens: None,
                        encode_vision: None,
                        kdn_op: Some(KdnSchedulerOp::StageFromCache {
                            prompt_tokens: toks.clone(),
                            ctx_id: export_req.ctx_id.clone(),
                            include_swa,
                            reply: reply_tx,
                        }),
                    };
                    if let Ok(guard) = front.jobs.lock() {
                        if guard.send(job).is_ok() {
                            if let Ok(Err(e)) = reply_rx.recv() {
                                return error(&mut c, 400, &format!("stage from L1 cache failed: {e}"));
                            }
                        }
                    }
                }
            }
            let target_cids = match front.kdn_bridge.resolve_export_chunk_ids(&export_req) {
                Ok(cids) => cids,
                Err(e) => return error(&mut c, 400, &e),
            };
            let sem_plan_opt = export_req.prompt_tokens.as_ref().map(|toks| {
                let (specs, auto_cfg) = parse_request_semantics(&body);
                plan_request_semantics(
                    export_req.ctx_id.as_deref(),
                    toks,
                    DSV41_DEFAULT_BLOCK_TOKENS,
                    16,
                    None,
                    &specs,
                    &auto_cfg,
                    &front.semantic_vocab,
                    front.swa_checkpoint_stride_chunks,
                )
            });
            let items: Vec<(usize, ChunkId, SpillTierDirective)> = target_cids
                .into_iter()
                .enumerate()
                .map(|(i, cid)| {
                    let dir = sem_plan_opt
                        .as_ref()
                        .map(|p| p.spill_directive_for_chunk(i))
                        .unwrap_or(SpillTierDirective::Default);
                    (i, cid, dir)
                })
                .collect();
            let policy = export_req.policy;
            let results: Result<Vec<(usize, usize, usize, usize, Option<String>)>, (u16, String)> = items
                .par_iter()
                .map(|&(_i, cid, directive)| {
                    if matches!(directive, SpillTierDirective::SkipSpill | SpillTierDirective::HbmOnly) {
                        front
                            .tiered_kdn
                            .skipped_ephemeral_chunks
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok((0usize, 0usize, 1usize, 0usize, None));
                    }
                    let frame = front
                        .kdn_bridge
                        .export_chunk(cid, policy)
                        .map_err(|e| (400u16, format!("export chunk {}: {e}", cid.short_hex())))?;
                    let nbytes = front
                        .tiered_kdn
                        .put_frame_with_directive(&frame, directive, force_ssd)
                        .map_err(|e| (500u16, e))?;
                    let ram_only = usize::from(directive == SpillTierDirective::RamOnly);
                    Ok((
                        nbytes,
                        frame.token_start.saturating_add(frame.token_count),
                        0usize,
                        ram_only,
                        Some(cid.to_hex()),
                    ))
                })
                .collect();
            let results = match results {
                Ok(r) => r,
                Err((status, msg)) => return error(&mut c, status, &msg),
            };
            let mut spilled_chunks = 0usize;
            let mut skipped_chunks = 0usize;
            let mut ram_only_chunks = 0usize;
            let mut spilled_tokens = 0usize;
            let mut wire_bytes = 0usize;
            let mut out_cids: Vec<String> = Vec::with_capacity(results.len());
            for (nb, tok_end, sk, ro, hex_opt) in results {
                skipped_chunks += sk;
                ram_only_chunks += ro;
                if let Some(hex) = hex_opt {
                    spilled_chunks += 1;
                    spilled_tokens = spilled_tokens.max(tok_end);
                    wire_bytes += nb;
                    out_cids.push(hex);
                }
            }
            front.tiered_kdn.spills.fetch_add(1, Ordering::Relaxed);
            let (l2_ram_kv, l3_ssd_kv) = front.tiered_kdn.stats_json();
            respond(
                &mut c,
                200,
                &json!({
                    "ok": true,
                    "tier": if force_ssd { "ssd" } else { "ram" },
                    "spilled_chunks": spilled_chunks,
                    "skipped_chunks": skipped_chunks,
                    "ram_only_chunks": ram_only_chunks,
                    "spilled_tokens": spilled_tokens,
                    "wire_bytes": wire_bytes,
                    "chunk_ids": out_cids,
                    "l2_ram_kv": l2_ram_kv,
                    "l3_ssd_kv": l3_ssd_kv,
                    "elapsed_ms": t0.elapsed().as_millis() as u64,
                }),
            );
        }
        ("POST", "/v1/oasp/kv/l2_restore") | ("POST", "/v1/oasp/kv/l3_restore") => {
            let t0 = Instant::now();
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let Some(prompt_tokens) = body
                .get("prompt_tokens")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_i64().map(|x| x as i32))
                        .collect::<Vec<i32>>()
                })
                .filter(|v| !v.is_empty())
            else {
                return error(&mut c, 400, "prompt_tokens (non-empty integer array) is required");
            };
            let restored = match front.tiered_kdn.restore_prefix_frames_b64(
                front.kdn_bridge.model_id(),
                front.kdn_bridge.profile_id(),
                &prompt_tokens,
            ) {
                Ok(r) => r,
                Err(e) => return error(&mut c, 500, &e),
            };
            let (l2_ram_kv, l3_ssd_kv) = front.tiered_kdn.stats_json();
            let Some((frames_b64, swa_elided, hydrated_tokens, from_ram, from_ssd, wire_bytes)) = restored else {
                return respond(
                    &mut c,
                    200,
                    &json!({
                        "ok": true,
                        "hit": false,
                        "hydrated_chunks": 0,
                        "hydrated_tokens": 0,
                        "from_ram": 0,
                        "from_ssd": 0,
                        "wire_bytes_imported": 0,
                        "l2_ram_kv": l2_ram_kv,
                        "l3_ssd_kv": l3_ssd_kv,
                        "elapsed_ms": t0.elapsed().as_millis() as u64,
                    }),
                );
            };
            let hydrated_chunks = frames_b64.len();
            let (ev_tx, _ev_rx) = mpsc::channel();
            let (reply_tx, reply_rx) = mpsc::channel();
            let job = Job {
                prompt: Vec::new(),
                stable: 0,
                sampling: Sampling::greedy(),
                max_tokens: 0,
                thinking: false,
                stop: Vec::new(),
                events: ev_tx,
                one_call: false,
                no_cache: false,
                warm_only: false,
                ignore_eos: false,
                set: None,
                need: None,
                passed: 0,
                copy_history: None,
                sched: ScheduleMeta::default_agent(),
                vision: None,
                cache_tokens: None,
                encode_vision: None,
                kdn_op: Some(KdnSchedulerOp::InstallSession {
                    prompt_tokens: prompt_tokens[..hydrated_tokens].to_vec(),
                    frames_b64,
                    swa_elided,
                    reply: reply_tx,
                }),
            };
            let install_res = match front.jobs.lock() {
                Ok(guard) => {
                    if guard.send(job).is_ok() {
                        reply_rx.recv().unwrap_or_else(|_| Err("scheduler closed".into()))
                    } else {
                        Err("scheduler channel closed".into())
                    }
                }
                Err(_) => Err("jobs mutex poisoned".into()),
            };
            match install_res {
                Ok(entry_id) => respond(
                    &mut c,
                    200,
                    &json!({
                        "ok": true,
                        "hit": true,
                        "entry_id": entry_id,
                        "hydrated_chunks": hydrated_chunks,
                        "hydrated_tokens": hydrated_tokens,
                        "swa_elided": swa_elided,
                        "from_ram": from_ram,
                        "from_ssd": from_ssd,
                        "wire_bytes_imported": wire_bytes,
                        "l2_ram_kv": l2_ram_kv,
                        "l3_ssd_kv": l3_ssd_kv,
                        "elapsed_ms": t0.elapsed().as_millis() as u64,
                    }),
                ),
                Err(e) => error(&mut c, 500, &format!("install restored session failed: {e}")),
            }
        }
        ("GET", "/v1/oasp/anchors") => {
            let ctx_filter = query_param(req.query.as_deref(), "ctx_id");
            let anchors = front.anchor_registry.list(ctx_filter);
            respond(&mut c, 200, &json!({"anchors": anchors}));
        }
        ("POST", "/v1/oasp/anchor/prefetch") => {
            let t0 = Instant::now();
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let Some(bid) = body
                .get("boundary_id")
                .or_else(|| body.get("anchor_id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return error(&mut c, 400, "Provide 'boundary_id'");
            };
            let Some(entry) = front.anchor_registry.get(bid) else {
                return error(&mut c, 404, &format!("anchor '{bid}' not found"));
            };
            let cid = entry.record.ctx_id.clone().unwrap_or_else(|| bid.to_string());
            let target_toks = entry.token_ids;
            let aligned_target = (target_toks.len() / DSV41_DEFAULT_BLOCK_TOKENS) * DSV41_DEFAULT_BLOCK_TOKENS;

            // 1. Fast L1 probe on scheduler thread
            let cached_l1 = {
                let (ev_tx, _ev_rx) = mpsc::channel();
                let (reply_tx, reply_rx) = mpsc::channel();
                let job = Job {
                    prompt: Vec::new(),
                    stable: 0,
                    sampling: Sampling::greedy(),
                    max_tokens: 0,
                    thinking: false,
                    stop: Vec::new(),
                    events: ev_tx,
                    one_call: false,
                    no_cache: false,
                    warm_only: false,
                    ignore_eos: false,
                    set: None,
                    need: None,
                    passed: 0,
                    copy_history: None,
                    sched: ScheduleMeta::default_agent(),
                    vision: None,
                    cache_tokens: None,
                    encode_vision: None,
                    kdn_op: Some(KdnSchedulerOp::ProbePrefix {
                        prompt_tokens: target_toks.clone(),
                        stable: target_toks.len(),
                        reply: reply_tx,
                    }),
                };
                if let Ok(guard) = front.jobs.lock() {
                    if guard.send(job).is_ok() {
                        reply_rx.recv().unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    0
                }
            };
            if cached_l1 >= aligned_target && aligned_target > 0 {
                return respond(
                    &mut c,
                    200,
                    &json!({
                        "ok": true,
                        "boundary_id": bid,
                        "ctx_id": cid,
                        "hydrated_chunks": cached_l1 / DSV41_DEFAULT_BLOCK_TOKENS,
                        "hydrated_tokens": cached_l1,
                        "tier": "l1",
                        "elapsed_ms": t0.elapsed().as_millis() as u64,
                    }),
                );
            }
            // 2. Transparent parallel restore from branch_ram / L2 RAM / L3 SSD -> L1 Session
            match front.tiered_kdn.restore_prefix_frames_b64(
                front.kdn_bridge.model_id(),
                front.kdn_bridge.profile_id(),
                &target_toks,
            ) {
                Ok(Some((frames_b64, swa_elided, hydrated_tokens, _from_ram, from_ssd, _))) => {
                    let h_chunks = frames_b64.len();
                    let tier_str = if from_ssd > 0 { "ssd" } else { "ram" };
                    let (ev_tx, _ev_rx) = mpsc::channel();
                    let (reply_tx, reply_rx) = mpsc::channel();
                    let job = Job {
                        prompt: Vec::new(),
                        stable: 0,
                        sampling: Sampling::greedy(),
                        max_tokens: 0,
                        thinking: false,
                        stop: Vec::new(),
                        events: ev_tx,
                        one_call: false,
                        no_cache: false,
                        warm_only: false,
                        ignore_eos: false,
                        set: None,
                        need: None,
                        passed: 0,
                        copy_history: None,
                        sched: ScheduleMeta::default_agent(),
                        vision: None,
                        cache_tokens: None,
                        encode_vision: None,
                        kdn_op: Some(KdnSchedulerOp::InstallSession {
                            prompt_tokens: target_toks[..hydrated_tokens].to_vec(),
                            frames_b64,
                            swa_elided,
                            reply: reply_tx,
                        }),
                    };
                    let ok_install = front
                        .jobs
                        .lock()
                        .ok()
                        .and_then(|g| g.send(job).ok())
                        .and_then(|_| reply_rx.recv().ok())
                        .is_some_and(|r| r.is_ok());
                    respond(
                        &mut c,
                        200,
                        &json!({
                            "ok": true,
                            "boundary_id": bid,
                            "ctx_id": cid,
                            "hydrated_chunks": if ok_install { h_chunks } else { 0 },
                            "hydrated_tokens": if ok_install { hydrated_tokens } else { 0 },
                            "tier": if ok_install { tier_str } else { "cold" },
                            "elapsed_ms": t0.elapsed().as_millis() as u64,
                        }),
                    );
                }
                _ => {
                    respond(
                        &mut c,
                        200,
                        &json!({
                            "ok": true,
                            "boundary_id": bid,
                            "ctx_id": cid,
                            "hydrated_chunks": cached_l1 / DSV41_DEFAULT_BLOCK_TOKENS,
                            "hydrated_tokens": cached_l1,
                            "tier": if cached_l1 > 0 { "l1" } else { "cold" },
                            "elapsed_ms": t0.elapsed().as_millis() as u64,
                        }),
                    );
                }
            }
        }
        ("POST", "/v1/oasp/anchor/drop") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let bid = body
                .get("boundary_id")
                .or_else(|| body.get("anchor_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let deleted = !bid.is_empty() && front.anchor_registry.remove(bid).is_some();
            respond(&mut c, 200, &json!({"ok": true, "deleted": deleted, "boundary_id": bid}));
        }
        ("DELETE", path) if path.starts_with("/v1/oasp/anchor/") => {
            let bid = &path["/v1/oasp/anchor/".len()..];
            let deleted = !bid.is_empty() && front.anchor_registry.remove(bid).is_some();
            respond(&mut c, 200, &json!({"ok": true, "deleted": deleted, "boundary_id": bid}));
        }
        ("POST", "/v1/oasp/kv/l3_flush") => {
            let t0 = Instant::now();
            match front.tiered_kdn.flush_ram_to_ssd() {
                Ok(flushed) => {
                    let (l2_ram_kv, l3_ssd_kv) = front.tiered_kdn.stats_json();
                    respond(
                        &mut c,
                        200,
                        &json!({
                            "ok": true,
                            "flushed_chunks": flushed,
                            "l2_ram_kv": l2_ram_kv,
                            "l3_ssd_kv": l3_ssd_kv,
                            "elapsed_ms": t0.elapsed().as_millis() as u64,
                        }),
                    );
                }
                Err(e) => error(&mut c, 500, &e),
            }
        }
        ("POST", "/v1/oasp/kv/import") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let import_req = match parse_kdn_import_body(&body) {
                Ok(r) => r,
                Err(e) => return error(&mut c, 400, &e),
            };
            match front.kdn_bridge.import_frames(&import_req) {
                Ok(batch) => {
                    // When prompt_tokens cover the contiguous hydrated prefix, also install the
                    // live MLX Session across all TP ranks via the single scheduler thread so
                    // subsequent chat/responses turns reuse LongKv and replay ONLY the SWA-128 tail.
                    if batch.contiguous_from_zero {
                        if let Some(ref toks) = import_req.prompt_tokens {
                            let h_toks = batch.response.hydrated_tokens;
                            if h_toks > 0 && toks.len() >= h_toks {
                                let (ev_tx, _ev_rx) = mpsc::channel();
                                let (reply_tx, reply_rx) = mpsc::channel();
                                let job = Job {
                                    prompt: Vec::new(),
                                    stable: 0,
                                    sampling: Sampling::greedy(),
                                    max_tokens: 0,
                                    thinking: false,
                                    stop: Vec::new(),
                                    events: ev_tx,
                                    one_call: false,
                                    no_cache: false,
                                    warm_only: false,
                                    ignore_eos: false,
                                    set: None,
                                    need: None,
                                    passed: 0,
                                    copy_history: None,
                                    sched: ScheduleMeta::default_agent(),
                                    vision: None,
                                    cache_tokens: None,
                                    encode_vision: None,
                                    kdn_op: Some(KdnSchedulerOp::InstallSession {
                                        prompt_tokens: toks[..h_toks].to_vec(),
                                        frames_b64: batch.ordered_frames_b64,
                                        swa_elided: batch.response.swa_elided,
                                        reply: reply_tx,
                                    }),
                                };
                                if let Ok(guard) = front.jobs.lock() {
                                    if guard.send(job).is_ok() {
                                        if let Ok(Err(e)) = reply_rx.recv() {
                                            log(&format!("kdn-import: live session install skipped: {e}"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    respond(
                        &mut c,
                        200,
                        &serde_json::to_value(&batch.response).unwrap_or_else(|_| json!({"ok": true})),
                    );
                }
                Err(e) => error(&mut c, 400, &e),
            }
        }
        ("POST", "/v1/oasp/kv/export") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let export_req = match parse_kdn_export_body(&body) {
                Ok(r) => r,
                Err(e) => return error(&mut c, 400, &e),
            };
            // If requested chunks aren't yet staged in MlxKdnBridge and prompt_tokens are provided,
            // extract them from the live L1 MLX Session cache on the single scheduler thread first.
            let already_staged = export_req
                .chunk_ids
                .as_ref()
                .map(|cids| front.kdn_bridge.has_all_chunks(cids))
                .unwrap_or_else(|| {
                    export_req
                        .ctx_id
                        .as_ref()
                        .and_then(|cid| front.kdn_bridge.get_context(cid))
                        .is_some_and(|ctx| front.kdn_bridge.has_all_chunks(&ctx.chunk_ids))
                });
            if !already_staged {
                if let Some(ref toks) = export_req.prompt_tokens {
                    let (ev_tx, _ev_rx) = mpsc::channel();
                    let (reply_tx, reply_rx) = mpsc::channel();
                    let include_swa = export_req.policy == TransferPolicy::FullLossless;
                    let job = Job {
                        prompt: Vec::new(),
                        stable: 0,
                        sampling: Sampling::greedy(),
                        max_tokens: 0,
                        thinking: false,
                        stop: Vec::new(),
                        events: ev_tx,
                        one_call: false,
                        no_cache: false,
                        warm_only: false,
                        ignore_eos: false,
                        set: None,
                        need: None,
                        passed: 0,
                        copy_history: None,
                        sched: ScheduleMeta::default_agent(),
                        vision: None,
                        cache_tokens: None,
                        encode_vision: None,
                        kdn_op: Some(KdnSchedulerOp::StageFromCache {
                            prompt_tokens: toks.clone(),
                            ctx_id: export_req.ctx_id.clone(),
                            include_swa,
                            reply: reply_tx,
                        }),
                    };
                    if let Ok(guard) = front.jobs.lock() {
                        if guard.send(job).is_ok() {
                            let _ = reply_rx.recv();
                        }
                    }
                }
            }
            match front.kdn_bridge.export_chunks(&export_req) {
                Ok(resp) => respond(
                    &mut c,
                    200,
                    &serde_json::to_value(&resp).unwrap_or_else(|_| json!({"ok": true})),
                ),
                Err(e) => error(&mut c, 400, &e),
            }
        }
        ("POST", "/v1/oasp/reprioritize") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let id = body.get("id").or_else(|| body.get("task_id")).and_then(Value::as_str).unwrap_or("");
            let prio = body
                .get("priority")
                .and_then(Value::as_u64)
                .map(|p| p.min(255) as u8)
                .or_else(|| {
                    body.get("class").and_then(Value::as_str).map(|cls| match cls {
                        "interactive" => 220,
                        "control" => 190,
                        "agent" => 140,
                        "batch" => 80,
                        "background" => 20,
                        _ => 140,
                    })
                });
            let (false, Some(new_prio)) = (id.is_empty(), prio) else {
                return error(&mut c, 400, "id and priority/class are required");
            };
            let updated = front
                .active_priorities
                .lock()
                .ok()
                .and_then(|m| m.get(id).cloned())
                .map(|p| {
                    p.store(new_prio, Ordering::Relaxed);
                    true
                })
                .unwrap_or(false);
            if updated {
                respond(&mut c, 200, &json!({"id": id, "priority": new_prio, "updated": true}));
            } else {
                error(&mut c, 404, &format!("active task '{id}' not found"));
            }
        }
        // a runtime switch for A/B runs in one server start: {"name": "group_rounds" | "group_max" | "engram_gcd" |
        // "admit_per_step", "value": n}
        ("POST", "/x/set") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut c, 400, &format!("the request body: {e}")),
            };
            let (Some(name), Some(value)) = (body.get("name").and_then(|v| v.as_str()), body.get("value").and_then(|v| v.as_i64())) else {
                return error(&mut c, 400, "a name and an integer value are required");
            };
            if !is_known_switch(name) {
                return error(&mut c, 400, &format!("no switch named {name:?}"));
            }
            let (tx, rx) = mpsc::channel();
            let job = Job { prompt: Vec::new(), stable: 0, sampling: Sampling::greedy(), max_tokens: 0, thinking: false, stop: Vec::new(), events: tx, one_call: false, no_cache: false, warm_only: false, ignore_eos: false, set: Some((name.to_string(), value)), need: None, passed: 0, copy_history: None, sched: ScheduleMeta::default_agent(), vision: None, cache_tokens: None, encode_vision: None, kdn_op: None };
            if front.jobs.lock().map(|j| j.send(job).is_ok()).unwrap_or(false) {
                match rx.recv() {
                    Ok(Event::Done { .. }) => respond(&mut c, 200, &json!({"ok": true, "name": name, "value": value})),
                    Ok(Event::Failed(e)) => error(&mut c, 500, &e),
                    _ => error(&mut c, 500, "the scheduler is gone"),
                }
            } else {
                error(&mut c, 500, "the scheduler is gone");
            }
        }
        _ => error(&mut c, 404, "no such route"),
    }
}

/// Encodes an ordered list of image URLs / data URIs.
///
/// Image decoding and smart resizing run on the HTTP worker thread (pure CPU), repeated images hit the
/// SHA-256 visual embedding LRU cache in 0 ms, and cache misses run the 32-layer ViT on the single
/// `scheduler` thread so MLX Metal GPU execution on rank 0 stays 100% single-threaded.
fn encode_request_images(front: &Front, urls: &[String]) -> Result<Vec<Arc<CachedImage>>, String> {
    const VISION_EMBED_CACHE_MAX: usize = 64;
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let Some(cfg) = &front.vision_config else {
        return Err("image inputs are not enabled on this server (vision weights not loaded)".into());
    };
    let mut results: Vec<Option<Arc<CachedImage>>> = vec![None; urls.len()];
    let mut misses: Vec<(usize, PreprocessedImage)> = Vec::new();
    for (idx, url) in urls.iter().enumerate() {
        let prep = preprocess_image_source(url, cfg).map_err(|e| format!("image[{idx}]: {e}"))?;
        let cached = front.vision_cache.lock().ok().and_then(|mut g| {
            let (clk, map) = &mut *g;
            *clk = clk.saturating_add(1);
            let now = *clk;
            map.get_mut(&prep.sha256).map(|(last, img)| {
                *last = now;
                Arc::clone(img)
            })
        });
        if let Some(hit) = cached {
            results[idx] = Some(hit);
        } else {
            misses.push((idx, prep));
        }
    }
    if !misses.is_empty() {
        let (indices, preps): (Vec<usize>, Vec<PreprocessedImage>) = misses.into_iter().unzip();
        let (ev_tx, _ev_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = Job {
            prompt: Vec::new(),
            stable: 0,
            sampling: Sampling::greedy(),
            max_tokens: 0,
            thinking: false,
            stop: Vec::new(),
            events: ev_tx,
            one_call: false,
            no_cache: false,
            warm_only: false,
            ignore_eos: false,
            set: None,
            need: None,
            passed: 0,
            copy_history: None,
            sched: ScheduleMeta::default_agent(),
            vision: None,
            cache_tokens: None,
            encode_vision: Some((preps, reply_tx)),
            kdn_op: None,
        };
        front
            .jobs
            .lock()
            .map_err(|_| "the scheduler is gone".to_string())?
            .send(job)
            .map_err(|_| "the scheduler is gone".to_string())?;
        let encoded = reply_rx
            .recv()
            .map_err(|_| "vision encoder stopped".to_string())??;
        if let Ok(mut g) = front.vision_cache.lock() {
            let (clk, map) = &mut *g;
            for img in &encoded {
                *clk = clk.saturating_add(1);
                let now = *clk;
                map.insert(img.sha256, (now, Arc::clone(img)));
                while map.len() > VISION_EMBED_CACHE_MAX {
                    if let Some((&oldest_k, _)) = map.iter().min_by_key(|(_, (t, _))| *t) {
                        map.remove(&oldest_k);
                    } else {
                        break;
                    }
                }
            }
        }
        for (idx, img) in indices.into_iter().zip(encoded) {
            results[idx] = Some(img);
        }
    }
    Ok(results.into_iter().map(|o| o.expect("all images resolved")).collect())
}

/// Tokenizes rendered prompt (+ optional stable prefix) and expands each `IMAGE_TOKEN_ID` placeholder to its
/// exact image grid while building collision-free multimodal `cache_tokens` and concatenated `VisionEmbeds`.
/// Text-only calls (`images.is_empty()`) return `(ids, stable, None, None)` with zero extra allocation.
fn build_multimodal_prompt(
    tokens: &Tokens,
    text: &str,
    stable_text: Option<&str>,
    images: &[Arc<CachedImage>],
) -> Result<(Vec<i32>, usize, Option<VisionEmbeds>, Option<Vec<i32>>), String> {
    let raw_ids = tokens.encode(text)?;
    if images.is_empty() {
        let stable = match stable_text {
            Some(st_str) => {
                let st = tokens.encode(st_str)?;
                if st.len() <= raw_ids.len() && raw_ids[..st.len()] == st[..] { st.len() } else { 0 }
            }
            None => raw_ids.len().saturating_sub(1).max(1),
        };
        return Ok((raw_ids, stable, None, None));
    }
    let counts: Vec<usize> = images.iter().map(|i| i.num_tokens).collect();
    let (ids, spans) = expand_image_tokens(&raw_ids, &counts, IMAGE_TOKEN_ID)?;
    let stable = match stable_text {
        Some(st_str) => {
            let raw_st = tokens.encode(st_str)?;
            let st_imgs = raw_st.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
            if st_imgs <= counts.len() {
                let (exp_st, _) = expand_image_tokens(&raw_st, &counts[..st_imgs], IMAGE_TOKEN_ID)?;
                if exp_st.len() <= ids.len() && ids[..exp_st.len()] == exp_st[..] { exp_st.len() } else { 0 }
            } else {
                0
            }
        }
        None => ids.len().saturating_sub(1).max(1),
    };
    let parts: Vec<VisionEmbeds> = images.iter().map(|i| i.embeds.clone()).collect();
    let embeds = VisionEmbeds::concat(&parts)?;
    let span_hashes: Vec<(usize, usize, [u8; 32])> = spans
        .iter()
        .zip(images)
        .map(|(&(start, len), img)| (start, len, img.sha256))
        .collect();
    let cache_tokens = deepseek_v41_mlx::kv_disk::cache_key_tokens(&ids, &span_hashes);
    Ok((ids, stable, Some(embeds), Some(cache_tokens)))
}

/// Serialized background semantic auto-spill (`OminiX-Ascend` PR #3 parity):
/// honors `SpillTierDirective` (`RamAndSsd` / `RamOnly` / `SkipSpill`), skips already-stored
/// chunks in O(1) without touching the scheduler thread, and runs `LMKDN001` export + storage
/// exclusively on CPU worker threads so Metal inference is never blocked.
fn spawn_auto_tiered_spill(
    front: Arc<Front>,
    prompt_tokens: Vec<i32>,
    ctx_id: String,
    sem_plan: SemanticScanPlan,
) {
    if !front.tiered_kdn.auto_spill_enabled()
        || prompt_tokens.len() < front.tiered_kdn.auto_spill_min_tokens()
        || sem_plan.all_skip_spill()
    {
        return;
    }
    std::thread::spawn(move || {
        let Ok(_guard) = front.auto_spill_lock.try_lock() else {
            return;
        };
        let full_chunks = prompt_tokens.len() / DSV41_DEFAULT_BLOCK_TOKENS;
        if full_chunks == 0 {
            return;
        }
        let Ok(hasher) = PrefixChainHasher::new(
            front.kdn_bridge.model_id(),
            front.kdn_bridge.profile_id(),
            DSV41_DEFAULT_BLOCK_TOKENS,
        ) else {
            return;
        };
        let cids = hasher.hash_all_full_blocks(&prompt_tokens[..full_chunks * DSV41_DEFAULT_BLOCK_TOKENS]);
        let mut missing: Vec<(usize, ChunkId, SpillTierDirective)> = Vec::new();
        for (idx, &cid) in cids.iter().enumerate() {
            let dir = sem_plan.spill_directive_for_chunk(idx);
            if matches!(dir, SpillTierDirective::SkipSpill | SpillTierDirective::HbmOnly) {
                front
                    .tiered_kdn
                    .skipped_ephemeral_chunks
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if front.tiered_kdn.locate(&cid).is_none() {
                missing.push((idx, cid, dir));
            }
        }
        if missing.is_empty() {
            return;
        }
        let (ev_tx, _ev_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = Job {
            prompt: Vec::new(),
            stable: 0,
            sampling: Sampling::greedy(),
            max_tokens: 0,
            thinking: false,
            stop: Vec::new(),
            events: ev_tx,
            one_call: false,
            no_cache: false,
            warm_only: false,
            ignore_eos: false,
            set: None,
            need: None,
            passed: 0,
            copy_history: None,
            sched: ScheduleMeta::default_agent(),
            vision: None,
            cache_tokens: None,
            encode_vision: None,
            kdn_op: Some(KdnSchedulerOp::StageFromCache {
                prompt_tokens: prompt_tokens.clone(),
                ctx_id: Some(ctx_id),
                include_swa: false,
                reply: reply_tx,
            }),
        };
        let staged_ok = front
            .jobs
            .lock()
            .ok()
            .and_then(|g| g.send(job).ok())
            .and_then(|_| reply_rx.recv().ok())
            .is_some_and(|r| r.is_ok());
        if !staged_ok {
            return;
        }
        let written_cnt: usize = missing
            .par_iter()
            .map(|&(_idx, cid, dir)| {
                let Ok(frame) = front
                    .kdn_bridge
                    .export_chunk(cid, TransferPolicy::ElideSwaTailLossless)
                else {
                    return 0usize;
                };
                match front.tiered_kdn.put_frame_with_directive(&frame, dir, false) {
                    Ok(n) if n > 0 => 1,
                    _ => 0,
                }
            })
            .sum();
        if written_cnt > 0 {
            front.tiered_kdn.auto_spills.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// A partial block can yield a tool call at EOF. On cancellation discard both
/// pending text and calls, including calls already parsed before cancellation.
fn finish_chat_dsml(dsml: Option<DsmlStream>, finish: &str) -> Option<(String, Vec<ParsedToolCall>)> {
    let (tail, _, calls) = dsml.filter(|_| finish != "cancelled")?.finish();
    Some((tail, calls))
}

/// A chat or text completion: the prompt's tokens to the scheduler, its events back to the client.
fn generate(c: &mut TcpStream, front: &Arc<Front>, body: &Value, chat: bool) -> Result<(), String> {
    let has_tools = chat && body.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
    let (prompt, stable, thinking, vision, cache_tokens) = if chat {
        let (thinking, effort) = thinking_of(body);
        let raw_msgs = body.get("messages").ok_or("messages is required")?;
        let (norm_msgs, image_urls) = normalize_chat_messages_multimodal(raw_msgs);
        let encoded_images = encode_request_images(front, &image_urls)?;
        let req = ChatRequest { messages: norm_msgs, tools: body.get("tools").cloned(), thinking, effort };
        let r = front.tpl.render(&req)?;
        let (ids, stable, vision, cache_tokens) =
            build_multimodal_prompt(&front.tokens, &r.text, Some(&r.stable), &encoded_images)?;
        (ids, stable, thinking, vision, cache_tokens)
    } else {
        let p = body.get("prompt").ok_or("prompt is required")?;
        let ids = match p {
            Value::String(s) => front.tokens.encode(s)?,
            Value::Array(a) if a.iter().all(|x| x.is_i64()) => a.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect(),
            Value::Array(a) if a.len() == 1 && a[0].is_string() => front.tokens.encode(a[0].as_str().unwrap_or(""))?,
            _ => return Err("prompt: a string or a list of token ids".into()),
        };
        let stable = ids.len();
        (ids, stable, false, None, None)
    };
    if prompt.is_empty() {
        return Err("an empty prompt".into());
    }
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v.max(1).min(usize::MAX as u64) as usize)
        .unwrap_or_else(|| default_max_tokens(front.max_model_len, front.max_output_tokens, prompt.len()));
    let temperature = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or_else(|| {
        let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7);
        n ^ NEXT_ID.load(std::sync::atomic::Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    let stop: Vec<String> = match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let usage_chunk = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or(&front.name).to_string();
    let (tx, rx) = mpsc::channel();
    let one_call = body.get("x_one_call").and_then(|v| v.as_bool()).unwrap_or(false);
    let no_cache = body.pointer("/x_ominix_cache/cache_retention").and_then(|v| v.as_str()) == Some("none");
    let ignore_eos = body.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let sched = ScheduleMeta::from_request_body(body);
    let cancel_flag = Arc::clone(&sched.cancel);
    let id = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let (explicit_specs, semantic_auto) = parse_request_semantics(body);
    let sem_plan = plan_request_semantics(
        Some(&id),
        &prompt,
        DSV41_DEFAULT_BLOCK_TOKENS,
        16,
        None,
        &explicit_specs,
        &semantic_auto,
        &front.semantic_vocab,
        front.swa_checkpoint_stride_chunks,
    );
    let prompt_for_sem = prompt.clone();
    // Pre-build prompt suffix index on the HTTP handler thread (off the GPU scheduler loop) so admits never stall decode.
    let copy_history = Some(CopyHistory::from_tokens(&prompt, std::iter::empty()));
    let job = Job { prompt, stable, sampling: Sampling { temperature: temperature.max(0.0), seed }, max_tokens, thinking, stop, events: tx, one_call, no_cache, warm_only: false, ignore_eos, set: None, need: None, passed: 0, copy_history, sched, vision, cache_tokens, encode_vision: None, kdn_op: None };
    front.jobs.lock().map_err(|_| "the scheduler is gone")?.send(job).map_err(|_| "the scheduler is gone")?;
    let created = now_s();
    let usage = |prompt: usize, cached: usize, completion: usize, reasoning: usize| {
        let mut u = json!({
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_cache_hit_tokens": cached,
            "prompt_cache_miss_tokens": prompt.saturating_sub(cached),
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning}
        });
        let cp = build_checkpoint_report(prompt, cached, &sem_plan.anchors);
        if !cp.anchors.is_empty() || cp.restored_boundary_id.is_some() {
            u["semantic_checkpoint"] = serde_json::to_value(&cp).unwrap_or(Value::Null);
        }
        u
    };
    if stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if c.write_all(head.as_bytes()).is_err() {
            cancel_flag.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let chunk = |delta: Value, finish: Value| {
            if chat {
                json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "system_fingerprint": "ominix-dsv41", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "usage": null})
            } else {
                json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": delta.get("content").cloned().unwrap_or(json!("")), "finish_reason": finish}], "usage": null})
            }
        };
        if chat && !sse(c, &chunk(json!({"role": "assistant", "content": ""}), Value::Null)) {
            cancel_flag.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let mut dsml = has_tools.then(DsmlStream::default);
        for ev in rx {
            match ev {
                Event::Delta { reasoning, content } => {
                    if !reasoning.is_empty() && chat && !sse(c, &chunk(json!({"reasoning_content": reasoning}), Value::Null)) {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    if !content.is_empty() {
                        if let Some(d) = dsml.as_mut() {
                            let safe = d.push(&content);
                            if !safe.is_empty() && !sse(c, &chunk(json!({"content": safe}), Value::Null)) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        } else if !sse(c, &chunk(json!({"content": content}), Value::Null)) {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                }
                Event::PrefillProgress { .. } | Event::Preempted { .. } => {}
                Event::Done { finish, prompt, cached, completion, reasoning, .. } => {
                    let mut effective_finish = finish;
                    if let Some((tail, parsed_calls)) = finish_chat_dsml(dsml, finish) {
                        if !tail.is_empty() && !sse(c, &chunk(json!({"content": tail}), Value::Null)) {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        if !parsed_calls.is_empty() {
                            let tc_deltas: Vec<Value> = parsed_calls
                                .iter()
                                .enumerate()
                                .map(|(idx, tc)| {
                                    let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                                    json!({
                                        "index": idx,
                                        "id": format!("call_{}_{}", id.trim_start_matches("chatcmpl-"), idx),
                                        "type": "function",
                                        "function": {"name": tc.name, "arguments": args_str}
                                    })
                                })
                                .collect();
                            if !sse(c, &chunk(json!({"tool_calls": tc_deltas}), Value::Null)) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            if effective_finish == "stop" {
                                effective_finish = "tool_calls";
                            }
                        }
                    }
                    sse(c, &chunk(json!({}), json!(effective_finish)));
                    if usage_chunk {
                        sse(c, &json!({"id": id, "object": if chat { "chat.completion.chunk" } else { "text_completion" }, "created": created, "model": model, "choices": [], "usage": usage(prompt, cached, completion, reasoning)}));
                    }
                    let _ = c.write_all(b"data: [DONE]\n\n");
                    front
                        .anchor_registry
                        .record_anchors(&id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                    if !no_cache {
                        spawn_auto_tiered_spill(Arc::clone(front), prompt_for_sem, id, sem_plan);
                    }
                    return Ok(());
                }
                Event::Failed(e) => {
                    sse(c, &json!({"error": {"message": e, "type": "server_error"}}));
                    return Ok(());
                }
            }
        }
        return Ok(());
    }
    let (mut reasoning_text, mut content_text) = (String::new(), String::new());
    for ev in rx {
        match ev {
            Event::Delta { reasoning, content } => {
                reasoning_text += &reasoning;
                content_text += &content;
            }
            Event::PrefillProgress { .. } | Event::Preempted { .. } => {}
            Event::Done { finish, prompt, cached, completion, reasoning, .. } => {
                let u = usage(prompt, cached, completion, reasoning);
                let v = if chat {
                    let (clean_text, parsed_calls) = if has_tools {
                        parse_dsml_tool_calls(&content_text)
                    } else {
                        (content_text.clone(), Vec::new())
                    };
                    let mut effective_finish = finish;
                    let mut msg = json!({"role": "assistant", "content": if clean_text.is_empty() && !parsed_calls.is_empty() { Value::Null } else { json!(clean_text) }});
                    if !reasoning_text.is_empty() {
                        msg["reasoning_content"] = json!(reasoning_text);
                    }
                    if !parsed_calls.is_empty() {
                        let tcs: Vec<Value> = parsed_calls
                            .iter()
                            .enumerate()
                            .map(|(idx, tc)| {
                                let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                                json!({
                                    "id": format!("call_{}_{}", id.trim_start_matches("chatcmpl-"), idx),
                                    "type": "function",
                                    "function": {"name": tc.name, "arguments": args_str}
                                })
                            })
                            .collect();
                        msg["tool_calls"] = Value::Array(tcs);
                        if effective_finish == "stop" {
                            effective_finish = "tool_calls";
                        }
                    }
                    json!({"id": id, "object": "chat.completion", "created": created, "model": model, "system_fingerprint": "ominix-dsv41", "choices": [{"index": 0, "message": msg, "finish_reason": effective_finish}], "usage": u})
                } else {
                    json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": content_text, "finish_reason": finish}], "usage": u})
                };
                respond(c, 200, &v);
                front
                    .anchor_registry
                    .record_anchors(&id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                if !no_cache {
                    spawn_auto_tiered_spill(Arc::clone(front), prompt_for_sem, id, sem_plan);
                }
                return Ok(());
            }
            Event::Failed(e) => return Err(e),
        }
    }
    Err("the scheduler dropped the request".into())
}

/// Selects the deepest offered `x_ominix_cache.semantic_boundaries` checkpoint whose estimated prefix length is
/// covered by the restored `cached` token count.
fn select_semantic_checkpoint(body: &Value, prompt: usize, cached: usize) -> Option<Value> {
    let boundaries = body
        .pointer("/x_ominix_cache/semantic_boundaries")
        .and_then(Value::as_array)?;
    let restored_id = if cached > 0 {
        boundaries
            .iter()
            .filter_map(|b| {
                let id = b.get("boundary_id").and_then(Value::as_str)?;
                let est = b.get("prefix_token_estimate").and_then(Value::as_u64)? as usize;
                (est <= cached).then_some((est, id))
            })
            .max_by_key(|(est, _)| *est)
            .map(|(_, id)| id.to_string())
    } else {
        None
    };
    Some(json!({
        "restored_boundary_id": restored_id,
        "restored_prefix_tokens": cached,
        "re_prefill_tokens": prompt.saturating_sub(cached),
    }))
}

fn build_responses_output_and_assistant(
    reasoning_text: &str,
    content_text: &str,
    has_tools: bool,
    resp_id: &str,
) -> (Vec<Value>, Option<Value>, Vec<(String, String, String, String)>) {
    let (clean_text, parsed_calls) = if has_tools {
        parse_dsml_tool_calls(content_text)
    } else {
        (content_text.to_string(), Vec::new())
    };
    build_responses_output_and_assistant_parsed(reasoning_text, &clean_text, &parsed_calls, resp_id)
}

fn build_responses_output_and_assistant_parsed(
    reasoning_text: &str,
    clean_text: &str,
    parsed_calls: &[ParsedToolCall],
    resp_id: &str,
) -> (Vec<Value>, Option<Value>, Vec<(String, String, String, String)>) {
    let mut output: Vec<Value> = Vec::new();
    let mut emitted_calls: Vec<(String, String, String, String)> = Vec::new(); // (item_id, call_id, name, args_json)
    if !reasoning_text.is_empty() {
        output.push(json!({
            "type": "reasoning",
            "id": format!("rs_{resp_id}"),
            "content": [{"type": "reasoning_text", "text": reasoning_text}],
        }));
    }
    if !clean_text.is_empty() {
        output.push(json!({
            "type": "message",
            "id": format!("msg_{resp_id}"),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": clean_text}],
        }));
    }
    let mut assistant_tcs: Vec<Value> = Vec::new();
    for (idx, tc) in parsed_calls.iter().enumerate() {
        let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let item_id = format!("fc_{seq}_{idx}");
        let call_id = format!("call_{seq}_{idx}");
        let args_str = tc.arguments.to_string();
        output.push(json!({
            "type": "function_call",
            "id": item_id,
            "call_id": call_id,
            "name": tc.name,
            "arguments": args_str,
            "status": "completed",
        }));
        assistant_tcs.push(json!({
            "id": call_id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": tc.arguments,
            }
        }));
        emitted_calls.push((item_id, call_id, tc.name.clone(), args_str));
    }
    let assistant_msg = if !clean_text.is_empty() || !assistant_tcs.is_empty() || !reasoning_text.is_empty() {
        let mut msg = json!({"role": "assistant", "content": clean_text});
        if !reasoning_text.is_empty() {
            msg["reasoning_content"] = json!(reasoning_text);
        }
        if !assistant_tcs.is_empty() {
            msg["tool_calls"] = Value::Array(assistant_tcs);
        }
        Some(msg)
    } else {
        None
    };
    (output, assistant_msg, emitted_calls)
}

/// Stateful OpenAI Responses API (`POST /v1/responses`, ADR 0002 Phase 1):
/// supports `previous_response_id` delta turns & zero-copy KV forking, `generate: false` prefix warm-up,
/// `store: false` / `x_ominix_cache.cache_retention == "none"`, `SemanticCheckpointReport`, and DSML tool calls.
fn tokenize_oasp_body(front: &Front, body: &Value) -> Result<(Vec<i32>, usize), (u16, String)> {
    if body.get("input").is_some() || body.get("previous_response_id").is_some() {
        let prev_anchor = if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str) {
            let found = front
                .responses
                .lock()
                .map_err(|_| (500, "response store unavailable".to_string()))?
                .get(prev_id);
            match found {
                Some(a) => Some(a),
                None => return Err((404, format!("previous_response_id '{prev_id}' not found"))),
            }
        } else {
            None
        };
        let instructions = body.get("instructions").and_then(Value::as_str);
        let (delta_msgs, delta_image_urls) = responses_input_to_messages_multimodal(
            body.get("input"),
            if prev_anchor.is_some() { None } else { instructions },
        )
        .map_err(|e| (400, e))?;
        if !delta_image_urls.is_empty() || prev_anchor.as_ref().is_some_and(|a| !a.images.is_empty()) {
            return Err((422, "multimodal tokenize offload skipped".into()));
        }
        let mut messages = prev_anchor.as_ref().map(|a| a.messages.clone()).unwrap_or_default();
        messages.extend(delta_msgs);
        if messages.is_empty() {
            return Err((400, "input is required".into()));
        }
        let tools = body.get("tools").cloned().or_else(|| prev_anchor.as_ref().and_then(|a| a.tools.clone()));
        let explicit_reasoning = body.get("reasoning").is_some()
            || body.get("reasoning_effort").is_some()
            || body.get("thinking_mode").is_some()
            || body.get("enable_thinking").is_some()
            || body.get("thinking").is_some()
            || body.get("chat_template_kwargs").is_some();
        let (thinking, effort) = if explicit_reasoning || prev_anchor.is_none() {
            thinking_of(body)
        } else {
            let a = prev_anchor.as_ref().unwrap();
            (a.thinking, a.effort.clone())
        };
        let req = ChatRequest {
            messages: Value::Array(messages),
            tools,
            thinking,
            effort,
        };
        let r = front.tpl.render(&req).map_err(|e| (400, e))?;
        let (prompt, stable, _, _) =
            build_multimodal_prompt(&front.tokens, &r.text, Some(&r.stable), &[]).map_err(|e| (400, e))?;
        return Ok((prompt, stable));
    }
    if let Some(raw_msgs) = body.get("messages") {
        let (thinking, effort) = thinking_of(body);
        let (norm_msgs, image_urls) = normalize_chat_messages_multimodal(raw_msgs);
        if !image_urls.is_empty() {
            return Err((422, "multimodal tokenize offload skipped".into()));
        }
        let req = ChatRequest {
            messages: norm_msgs,
            tools: body.get("tools").cloned(),
            thinking,
            effort,
        };
        let r = front.tpl.render(&req).map_err(|e| (400, e))?;
        let (prompt, stable, _, _) =
            build_multimodal_prompt(&front.tokens, &r.text, Some(&r.stable), &[]).map_err(|e| (400, e))?;
        return Ok((prompt, stable));
    }
    if let Some(p) = body.get("prompt") {
        let ids: Vec<i32> = match p {
            Value::String(s) => front.tokens.encode(s).map_err(|e| (400, e))?,
            Value::Array(a) if a.iter().all(|x| x.is_i64()) => a.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect(),
            Value::Array(a) if a.len() == 1 && a[0].is_string() => front.tokens.encode(a[0].as_str().unwrap_or("")).map_err(|e| (400, e))?,
            _ => return Err((400, "prompt: a string or a list of token ids".into())),
        };
        let stable = ids.len().saturating_sub(1);
        return Ok((ids, stable));
    }
    Err((400, "Provide 'input', 'messages', or 'prompt'".into()))
}

fn generate_responses(c: &mut TcpStream, front: &Arc<Front>, body: &Value) -> Result<(), (u16, String)> {
    let prev_anchor = if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str) {
        let found = front
            .responses
            .lock()
            .map_err(|_| (500, "response store unavailable".to_string()))?
            .get(prev_id);
        match found {
            Some(a) => Some(a),
            None => {
                return Err((
                    404,
                    format!("previous_response_id '{prev_id}' not found"),
                ));
            }
        }
    } else {
        None
    };

    let instructions = body.get("instructions").and_then(Value::as_str);
    let (delta_msgs, delta_image_urls) = responses_input_to_messages_multimodal(
        body.get("input"),
        if prev_anchor.is_some() { None } else { instructions },
    )
    .map_err(|e| (400, e))?;
    let new_images = encode_request_images(front, &delta_image_urls).map_err(|e| (400, e))?;

    let mut messages = prev_anchor
        .as_ref()
        .map(|a| a.messages.clone())
        .unwrap_or_default();
    messages.extend(delta_msgs);
    let mut all_images = prev_anchor
        .as_ref()
        .map(|a| a.images.clone())
        .unwrap_or_default();
    all_images.extend(new_images);
    if messages.is_empty() {
        return Err((400, "input is required".into()));
    }

    let tools = body
        .get("tools")
        .cloned()
        .or_else(|| prev_anchor.as_ref().and_then(|a| a.tools.clone()));
    let has_tools = tools
        .as_ref()
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());

    let explicit_reasoning = body.get("reasoning").is_some()
        || body.get("reasoning_effort").is_some()
        || body.get("thinking_mode").is_some()
        || body.get("enable_thinking").is_some()
        || body.get("thinking").is_some()
        || body.get("chat_template_kwargs").is_some();
    let (thinking, effort) = if explicit_reasoning || prev_anchor.is_none() {
        thinking_of(body)
    } else {
        let a = prev_anchor.as_ref().unwrap();
        (a.thinking, a.effort.clone())
    };

    let warm_only = body.get("generate").and_then(Value::as_bool) == Some(false);
    let (prompt, stable, vision, cache_tokens) = if warm_only {
        let bare = front
            .tpl
            .render_with(&Value::Array(messages.clone()), tools.as_ref(), thinking, effort.as_ref(), false)
            .map_err(|e| (400, e))?;
        // Trim the single trailing token so later turns appending text (e.g. consecutive user messages
        // joined by `\n\n`) never lose the entire prefix match to a boundary BPE token merge.
        build_multimodal_prompt(&front.tokens, &bare, None, &all_images).map_err(|e| (400, e))?
    } else {
        let req = ChatRequest {
            messages: Value::Array(messages.clone()),
            tools: tools.clone(),
            thinking,
            effort: effort.clone(),
        };
        let r = front.tpl.render(&req).map_err(|e| (400, e))?;
        build_multimodal_prompt(&front.tokens, &r.text, Some(&r.stable), &all_images).map_err(|e| (400, e))?
    };
    if prompt.is_empty() {
        return Err((400, "an empty prompt".into()));
    }

    let store = body.get("store").and_then(Value::as_bool).unwrap_or(true);
    let retention_none = body
        .pointer("/x_ominix_cache/cache_retention")
        .and_then(Value::as_str)
        == Some("none");
    let no_cache = (!store && !warm_only) || retention_none;

    let max_tokens = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v.max(1).min(usize::MAX as u64) as usize)
        .unwrap_or_else(|| default_max_tokens(front.max_model_len, front.max_output_tokens, prompt.len()));
    let temperature = body.get("temperature").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7);
        n ^ NEXT_ID.load(std::sync::atomic::Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    let stop: Vec<String> = match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model = body.get("model").and_then(Value::as_str).unwrap_or(&front.name).to_string();
    let one_call = body.get("x_one_call").and_then(Value::as_bool).unwrap_or(false);
    let ignore_eos = body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);

    let id = format!("resp_{}", NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now_s();
    let sched = ScheduleMeta::from_request_body(body);
    let cancel_flag = Arc::clone(&sched.cancel);
    let mut reg_keys = vec![id.clone()];
    if let Some(tid) = body
        .pointer("/x_ominix_schedule/task_id")
        .or_else(|| body.pointer("/schedule/task_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        reg_keys.push(tid.to_string());
    }
    let _active_guard = ActiveTaskGuard::register(front, reg_keys, &sched.cancel, &sched.priority);

    let prompt_len = prompt.len();
    let (explicit_specs, semantic_auto) = parse_request_semantics(body);
    let sem_plan = plan_request_semantics(
        Some(&id),
        &prompt,
        DSV41_DEFAULT_BLOCK_TOKENS,
        16,
        None,
        &explicit_specs,
        &semantic_auto,
        &front.semantic_vocab,
        front.swa_checkpoint_stride_chunks,
    );
    let prompt_for_sem = prompt.clone();
    let copy_history = if warm_only {
        None
    } else {
        Some(CopyHistory::from_tokens(&prompt, std::iter::empty()))
    };
    let (tx, rx) = mpsc::channel();
    let job = Job {
        prompt,
        stable,
        sampling: Sampling { temperature: temperature.max(0.0), seed },
        max_tokens,
        thinking,
        stop,
        events: tx,
        one_call,
        no_cache,
        warm_only,
        ignore_eos,
        set: None,
        need: None,
        passed: 0,
        copy_history,
        sched,
        vision,
        cache_tokens,
        encode_vision: None,
        kdn_op: None,
    };
    front
        .jobs
        .lock()
        .map_err(|_| (500, "the scheduler is gone".to_string()))?
        .send(job)
        .map_err(|_| (500, "the scheduler is gone".to_string()))?;

    let make_usage = |prompt: usize, cached: usize, completion: usize, reasoning: usize, kv_tier: &str| {
        let mut u = json!({
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": reasoning},
            "kv_tier": kv_tier,
        });
        let cp = build_checkpoint_report(prompt, cached, &sem_plan.anchors);
        if !cp.anchors.is_empty() || cp.restored_boundary_id.is_some() {
            u["semantic_checkpoint"] = serde_json::to_value(&cp).unwrap_or(Value::Null);
        } else if let Some(legacy) = select_semantic_checkpoint(body, prompt, cached) {
            u["semantic_checkpoint"] = legacy;
        }
        u
    };

    if stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if c.write_all(head.as_bytes()).is_err() {
            cancel_flag.store(true, Ordering::Relaxed);
            return Ok(());
        }
        if !sse(
            c,
            &json!({
                "type": "response.created",
                "response": {
                    "id": id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": model,
                    "output": [],
                    "usage": {"input_tokens": prompt_len}
                }
            }),
        ) {
            cancel_flag.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let (mut reasoning_text, mut content_text) = (String::new(), String::new());
        let mut dsml = has_tools.then(DsmlStream::default);
        for ev in rx {
            match ev {
                Event::PrefillProgress { tokens_done, tokens_total } => {
                    if !sse(c, &json!({"type": "oasp.prefill", "tokens_done": tokens_done, "tokens_total": tokens_total})) {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                Event::Preempted { tokens_done, tokens_total } => {
                    if !sse(c, &json!({"type": "oasp.preempted", "tokens_done": tokens_done, "tokens_total": tokens_total})) {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                Event::Delta { reasoning, content } => {
                    if !reasoning.is_empty() {
                        reasoning_text += &reasoning;
                        if !sse(c, &json!({"type": "response.reasoning_text.delta", "delta": reasoning})) {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                    if !content.is_empty() {
                        if let Some(d) = dsml.as_mut() {
                            let safe = d.push(&content);
                            if !safe.is_empty()
                                && !sse(c, &json!({"type": "response.output_text.delta", "delta": safe}))
                            {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        } else {
                            content_text += &content;
                            if !sse(c, &json!({"type": "response.output_text.delta", "delta": content})) {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        }
                    }
                }
                Event::Done { finish, prompt, cached, completion, reasoning, kv_tier } => {
                    let (output, assistant_msg, emitted_calls) = if warm_only || finish == "cancelled" {
                        (Vec::new(), None, Vec::new())
                    } else if let Some(d) = dsml.take() {
                        let (tail, clean_text, parsed_calls) = d.finish();
                        if !tail.is_empty() && !sse(c, &json!({"type": "response.output_text.delta", "delta": tail})) {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        build_responses_output_and_assistant_parsed(
                            &reasoning_text,
                            &clean_text,
                            &parsed_calls,
                            &id,
                        )
                    } else {
                        build_responses_output_and_assistant_parsed(
                            &reasoning_text,
                            &content_text,
                            &[],
                            &id,
                        )
                    };
                    for (item_id, call_id, name, args_str) in emitted_calls {
                        let _ = sse(
                            c,
                            &json!({
                                "type": "response.output_item.added",
                                "item": {
                                    "type": "function_call",
                                    "id": item_id,
                                    "call_id": call_id,
                                    "name": name,
                                    "arguments": "",
                                    "status": "in_progress"
                                }
                            }),
                        );
                        let _ = sse(
                            c,
                            &json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": item_id,
                                "delta": args_str
                            }),
                        );
                    }
                    let status = match finish {
                        "length" => "incomplete",
                        "cancelled" => "cancelled",
                        _ => "completed",
                    };
                    if store && status == "completed" {
                        let mut saved = messages;
                        if let Some(m) = assistant_msg {
                            saved.push(m);
                        }
                        if let Ok(mut st) = front.responses.lock() {
                            st.insert(ResponseAnchor {
                                id: id.clone(),
                                messages: saved,
                                tools,
                                thinking,
                                effort,
                                images: all_images,
                                last_used: 0,
                            });
                        }
                    }
                    let ev_type = match status {
                        "incomplete" => "response.incomplete",
                        "cancelled" => "response.cancelled",
                        _ => "response.completed",
                    };
                    let _ = sse(
                        c,
                        &json!({
                            "type": ev_type,
                            "response": {
                                "id": id,
                                "object": "response",
                                "created_at": created,
                                "status": status,
                                "model": model,
                                "output": output,
                                "usage": make_usage(prompt, cached, completion, reasoning, kv_tier),
                            }
                        }),
                    );
                    let _ = c.write_all(b"data: [DONE]\n\n");
                    front
                        .anchor_registry
                        .record_anchors(&id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                    if !no_cache {
                        spawn_auto_tiered_spill(Arc::clone(front), prompt_for_sem, id, sem_plan);
                    }
                    return Ok(());
                }
                Event::Failed(e) => {
                    let code = if e == "deadline_unachievable" { "deadline_unachievable" } else { "server_error" };
                    let _ = sse(c, &json!({"type": "response.failed", "error": {"message": e, "code": code, "type": code}}));
                    return Ok(());
                }
            }
        }
        return Ok(());
    }

    let (mut reasoning_text, mut content_text) = (String::new(), String::new());
    let mut preempted_count = 0u32;
    for ev in rx {
        match ev {
            Event::PrefillProgress { .. } => {}
            Event::Preempted { .. } => {
                preempted_count += 1;
            }
            Event::Delta { reasoning, content } => {
                reasoning_text += &reasoning;
                content_text += &content;
            }
            Event::Done { finish, prompt, cached, completion, reasoning, kv_tier } => {
                let (output, assistant_msg, _) = if warm_only || finish == "cancelled" {
                    (Vec::new(), None, Vec::new())
                } else {
                    build_responses_output_and_assistant(&reasoning_text, &content_text, has_tools, &id)
                };
                let status = match finish {
                    "length" => "incomplete",
                    "cancelled" => "cancelled",
                    _ => "completed",
                };
                if store && status == "completed" {
                    let mut saved = messages;
                    if let Some(m) = assistant_msg {
                        saved.push(m);
                    }
                    if let Ok(mut st) = front.responses.lock() {
                        st.insert(ResponseAnchor {
                            id: id.clone(),
                            messages: saved,
                            tools,
                            thinking,
                            effort,
                            images: all_images,
                            last_used: 0,
                        });
                    }
                }
                let mut resp_json = json!({
                    "id": id,
                    "object": "response",
                    "created_at": created,
                    "status": status,
                    "model": model,
                    "output": output,
                    "usage": make_usage(prompt, cached, completion, reasoning, kv_tier),
                });
                if preempted_count > 0 {
                    resp_json["oasp"] = json!({"preempted_count": preempted_count});
                }
                respond(c, 200, &resp_json);
                front
                    .anchor_registry
                    .record_anchors(&id, Some(0), &prompt_for_sem, &sem_plan.anchors);
                if !no_cache {
                    spawn_auto_tiered_spill(Arc::clone(front), prompt_for_sem, id, sem_plan);
                }
                return Ok(());
            }
            Event::Failed(e) => {
                let code = if e == "deadline_unachievable" { 422 } else { 500 };
                return Err((code, e));
            }
        }
    }
    Err((500, "the scheduler dropped the request".into()))
}

// ---------------------------------------------------------------------------------------------------------------

/// Acquires an exclusive non-blocking process lock on `/tmp/dsv41-serve.lock` so two `dsv41-serve` instances
/// can never load simultaneously on the same Mac and trigger wired-memory exhaustion / watchdog panic.
/// Set `DSV41_ALLOW_MULTI=1` only for tiny unit/multi-rank local tests.
fn acquire_instance_lock() -> Result<Option<std::fs::File>, Exception> {
    if std::env::var("DSV41_ALLOW_MULTI").map(|v| v == "1").unwrap_or(false) {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_EX: i32 = 2;
        const LOCK_NB: i32 = 4;
        let path = std::env::var("DSV41_LOCK_FILE").unwrap_or_else(|_| "/tmp/dsv41-serve.lock".into());
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| Exception::custom(format!("open instance lock {path}: {e}")))?;
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc != 0 {
            return Err(Exception::custom(format!(
                "another dsv41-serve instance already holds {path}; refusing double-load to protect wired RAM"
            )));
        }
        return Ok(Some(file));
    }
    #[cfg(not(unix))]
    Ok(None)
}

fn main() -> Result<(), Exception> {
    let _instance_lock = acquire_instance_lock()?;
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: dsv41-serve <model_dir> <engram_consts> [--port P] [--key-file F] [--slots N] [--layers N] [--name N] [--alone [--shard-of N]]";
    let (dir, consts) = (args.get(1).expect(usage).clone(), args.get(2).expect(usage).clone());
    let val = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: usize| val(name).map(|v| v.parse().expect("a number")).unwrap_or(d);
    eprintln!("[mem] {}", deepseek_v41_mlx::model::apply_early_memory_guard());
    let group = if args.iter().any(|a| a == "--alone") { None } else { Some(Group::init("jaccl")?) };
    // the launchers (rank4.sh, serve4.sh windows) wait for this line from every rank before trusting a start
    if let Some(g) = &group {
        eprintln!("[group] joined as rank {} of {}", g.rank(), g.size());
    }
    let (rank, size) = group.as_ref().map(|g| (g.rank(), g.size())).unwrap_or((0, num("--shard-of", 1) as i32));
    let t = Instant::now();
    let model = RankModel::open(&dir, &consts, rank, size, num("--layers", 40))?;
    eprintln!("[wired] {}", deepseek_v41_mlx::model::apply_wired_policy());
    log(&format!("rank {rank}/{size} resident in {:.1} s", t.elapsed().as_secs_f64()));
    let mut eng = Engine::new_with_group(&model, num("--slots", 8) as i32, group.as_ref())?;
    let ctl = std::env::var("DSV41_CTL").unwrap_or_else(|_| "127.0.0.1:59500".into());
    let n_workers = if group.is_some() { size as usize - 1 } else { 0 };
    if rank != 0 {
        let r = worker_loop(&mut eng, &ctl, rank, group.as_ref());
        if let Err(e) = &r {
            log(&format!("rank {rank}: {e}"));
        }
        unsafe { _exit(if r.is_ok() { 0 } else { 1 }) }
    }
    let listen = if n_workers > 0 { format!("0.0.0.0:{}", ctl.rsplit(':').next().unwrap_or("59500")) } else { String::new() };
    let mut workers = Workers::accept(&listen, n_workers).map_err(|e| Exception::custom(format!("the control channel: {e}")))?;
    let tokens = Arc::new(Tokens::load(&dir).map_err(Exception::custom)?);
    let vision = if std::env::var("DSV41_VISION").map(|v| v != "0").unwrap_or(true)
        && VisionEncoder::has_vision_weights(&dir)
    {
        let tv = Instant::now();
        match VisionEncoder::load(&dir) {
            Ok(enc) => {
                log(&format!(
                    "vision encoder loaded ({} tensors, patch={}, ds={}, max_tokens={}) in {:.2} s",
                    enc.loaded_tensors(),
                    enc.config.patch_size,
                    enc.config.downsample_ratio,
                    enc.config.max_image_tokens,
                    tv.elapsed().as_secs_f64()
                ));
                Some(enc)
            }
            Err(e) => {
                log(&format!("vision encoder unavailable (continuing text-only): {e}"));
                None
            }
        }
    } else {
        None
    };
    let vision_config = vision.as_ref().map(|v| v.config.clone());
    let key = val("--key-file").map(|f| std::fs::read_to_string(&f).map(|s| s.trim().to_string()).unwrap_or_else(|_| panic!("the key file")));
    // `DSV41_SERVE_NO_WARM=1` (a lab switch): serve without the warm-up
    if std::env::var("DSV41_SERVE_NO_WARM").is_err() {
        run(&mut eng, &mut workers, &Op::Warm, group.as_ref())?;
    }
    let (tx, rx) = mpsc::channel::<Job>();
    let epoch_id = format!("ep_{}_{}", now_s(), std::process::id());
    let telemetry = Arc::new(std::sync::Mutex::new(EngineTelemetry {
        engine_epoch_id: epoch_id,
        max_slots: eng.slots(),
        starvation_policy: "wrr_floor",
        preemption_mode: "pause_in_slot",
        ..Default::default()
    }));
    let (max_model_len, max_output_tokens) = read_model_limits(&dir);
    log(&format!(
        "model limits from config.json: max_model_len={:?}, max_output_tokens={:?}",
        max_model_len, max_output_tokens
    ));
    let model_name = val("--name").unwrap_or_else(|| "deepseek-v4.1".into());
    let node_id = std::env::var("DSV41_NODE_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("mlx-dsv41-tp{size}"));
    let replica_id = std::env::var("DSV41_REPLICA_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| node_id.clone());
    let kdn_max_blocks: usize = std::env::var("DSV41_KDN_MAX_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let kdn_bridge = Arc::new(
        MlxKdnBridge::new(
            &node_id,
            &replica_id,
            &model_name,
            eng.peer_pool().epoch(),
            kdn_max_blocks,
            rank.max(0) as usize,
            size.max(1) as usize,
        )
        .map_err(|e| Exception::custom(format!("init MlxKdnBridge: {e}")))?,
    );
    let _kdn_tcp_server = std::env::var("DSV41_KDN_TCP_LISTEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .and_then(|addr_str| match addr_str.parse::<SocketAddr>() {
            Ok(sa) => {
                let store = Arc::new(MemoryKvStore::new(1024 * 1024 * 1024));
                kdn_bridge.attach_frame_store(store.clone());
                let mut tcp_cfg = TcpTransportConfig::default();
                tcp_cfg.io_timeout = Duration::from_secs(120);
                match TcpKvServer::bind_with_bridge(
                    sa,
                    &node_id,
                    store,
                    Some(kdn_bridge.clone() as Arc<dyn lmkdn::KvDeviceBridge>),
                    tcp_cfg,
                ) {
                    Ok(srv) => {
                        log(&format!(
                            "lmkdn TCP server listening on {} (profile={})",
                            srv.local_addr(),
                            DSV41_PROFILE_ID
                        ));
                        Some(srv)
                    }
                    Err(e) => {
                        log(&format!("lmkdn TCP bind {addr_str} failed: {e}"));
                        None
                    }
                }
            }
            Err(e) => {
                log(&format!("invalid DSV41_KDN_TCP_LISTEN '{addr_str}': {e}"));
                None
            }
        });
    let kdn_tcp_addr = _kdn_tcp_server.as_ref().map(|s| {
        std::env::var("DSV41_KDN_TCP_ADVERTISE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| s.local_addr().to_string())
    });
    let tiered_kdn = TieredKdnStore::from_env(&node_id)
        .map_err(|e| Exception::custom(format!("init TieredKdnStore: {e}")))?;
    let semantic_vocab = Arc::new(SemanticTokenVocab::from_lookup(|s| {
        tokens.tok.token_to_id(s).map(|id| id as i32)
    }));
    let swa_checkpoint_stride_chunks: usize = std::env::var("DSV41_SWA_CHECKPOINT_STRIDE_CHUNKS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    log(&format!(
        "tiered LMKDN store ready at {} (hydrated {} .kdn files on startup; active_fp4_kv={}; auto_spill={}; oasp.semantic.v1 ready)",
        tiered_kdn.ssd_dir().display(),
        tiered_kdn.hydrated_on_startup.load(Ordering::Relaxed),
        ominix_ops::active_kv::active_fp4_enabled(),
        tiered_kdn.auto_spill_enabled(),
    ));
    let front = Arc::new(Front {
        tpl: Template::new().map_err(Exception::custom)?,
        tokens: tokens.clone(),
        vision_config,
        vision_cache: std::sync::Mutex::new((0, HashMap::new())),
        key,
        name: model_name,
        max_model_len,
        max_output_tokens,
        jobs: std::sync::Mutex::new(tx),
        responses: std::sync::Mutex::new(ResponseStore::default()),
        telemetry: telemetry.clone(),
        active_cancels: std::sync::Mutex::new(HashMap::new()),
        active_priorities: std::sync::Mutex::new(HashMap::new()),
        peer_pool: eng.peer_pool().clone(),
        kdn_bridge: kdn_bridge.clone(),
        tiered_kdn,
        semantic_vocab,
        anchor_registry: Arc::new(AnchorRegistry::new(4096)),
        auto_spill_lock: Arc::new(std::sync::Mutex::new(())),
        swa_checkpoint_stride_chunks,
        node_id,
        kdn_tcp_addr,
    });
    let port = num("--port", 8013);
    // `DSV41_BIND=127.0.0.1` for a lab beside production (no key needed then)
    let bind = std::env::var("DSV41_BIND").unwrap_or_else(|_| "0.0.0.0".into());
    let listener = TcpListener::bind((bind.as_str(), port as u16)).map_err(|e| Exception::custom(format!("port {port}: {e}")))?;
    log(&format!("serving on port {port} with {} slots", eng.slots()));
    std::thread::spawn(move || {
        for c in listener.incoming().flatten() {
            let f = front.clone();
            std::thread::spawn(move || handle(c, f));
        }
    });
    let r = scheduler(&mut eng, &mut workers, rx, &tokens, group.as_ref(), telemetry, vision, kdn_bridge);
    if let Err(e) = &r {
        log(&format!("the scheduler stopped: {e}"));
    }
    let _ = workers.send(&Op::Quit);
    unsafe { _exit(if r.is_ok() { 0 } else { 1 }) }
}

#[cfg(test)]
mod tests {
    use super::{CopyHistory, DecodeBudget, Entry, Scheduler};
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    #[test]
    fn copy_history_can_propose_from_the_prompt_and_respects_the_token_budget() {
        let mut history = CopyHistory::default();
        for token in 10..50 {
            history.push(token);
        }
        assert!(history.draft(8).is_none());
        for token in 14..30 {
            history.push(token);
        }
        assert_eq!(history.draft(5), Some([30, 31, 32, 33, 34].as_slice()));
        assert!(history.draft(3).is_none());
    }

    #[test]
    fn copy_step_preserves_the_proposal_in_the_rank_protocol() {
        use deepseek_v41_mlx::serve::Op;
        let op = Op::CopyStep { slot: 3, drafts: vec![4, 5, 6, 7] };
        match Op::from_line(op.to_line().trim()) {
            Ok(Op::CopyStep { slot, drafts }) => assert_eq!((slot, drafts), (3, vec![4, 5, 6, 7])),
            other => panic!("copy step did not round trip: {other:?}"),
        }
    }

    #[test]
    fn decode_share_tracks_prefill_time_and_skips_the_final_part() {
        let now = Instant::now();
        let mut short = DecodeBudget::after_read(now, Duration::from_millis(120), true, 16, 25);
        let long = DecodeBudget::after_read(now, Duration::from_millis(480), true, 16, 25);
        let mut final_part = DecodeBudget::after_read(now, Duration::from_millis(120), false, 16, 25);
        assert!(short.take_step(now + Duration::from_millis(39)));
        assert!(!short.take_step(now + Duration::from_millis(40)));
        assert!(!long.exhausted(now + Duration::from_millis(159)));
        assert!(long.exhausted(now + Duration::from_millis(160)));
        assert!(!final_part.take_step(now));
    }

    #[test]
    fn zero_decode_share_preserves_fixed_steps() {
        let now = Instant::now();
        let mut budget = DecodeBudget::after_read(now, Duration::from_millis(120), false, 2, 0);
        assert!(budget.take_step(now));
        assert!(budget.take_step(now));
        assert!(!budget.take_step(now));
    }

    fn sch(budget: usize, max_entries: usize, entries: &[(u64, usize, u64)]) -> Scheduler {
        let mut e = HashMap::new();
        for &(id, n, used) in entries {
            e.insert(id, Entry { tokens: vec![0; n], used, superseded: false });
        }
        Scheduler {
            entries: e,
            swa_elided_entries: std::collections::HashSet::new(),
            striped_ram: HashMap::new(),
            striped_buckets: HashMap::new(),
            disk_entries: HashMap::new(),
            disk_buckets: HashMap::new(),
            next_entry: 100,
            clock: 10,
            budget,
            max_entries,
            prune: false,
        }
    }

    fn total(s: &Scheduler) -> usize {
        s.entries.values().map(|e| e.tokens.len()).sum()
    }

    #[test]
    fn set_op_round_trips() {
        use deepseek_v41_mlx::serve::Op;
        let line = Op::Set { name: "group_rounds".into(), value: 1 }.to_line();
        match Op::from_line(line.trim()) {
            Ok(Op::Set { name, value }) => assert_eq!((name.as_str(), value), ("group_rounds", 1)),
            other => panic!("not the same op back: {other:?}"),
        }
    }

    #[test]
    fn read_part_op_round_trips() {
        use deepseek_v41_mlx::serve::{Op, SliceAt};
        let op = Op::ReadPart { slot: 3, from: Some(7), slice: None, tokens: vec![1, 2, 3], widths: vec![3], last_defers: true, next: vec![4, 5], vision: None };
        match Op::from_line(op.to_line().trim()) {
            Ok(Op::ReadPart { slot, from, slice, tokens, widths, last_defers, next, vision }) => {
                assert_eq!((slot, from, slice, tokens, widths, last_defers, next, vision), (3, Some(7), None, vec![1, 2, 3], vec![3], true, vec![4, 5], None));
            }
            other => panic!("not the same op back: {other:?}"),
        }
        let sliced = Op::ReadPart {
            slot: 1,
            from: Some(9),
            slice: Some(SliceAt { pos: 2048, prev: vec![10, 20, 30] }),
            tokens: vec![31, 32],
            widths: vec![2],
            last_defers: false,
            next: vec![],
            vision: None,
        };
        match Op::from_line(sliced.to_line().trim()) {
            Ok(Op::ReadPart { slot, from, slice, .. }) => {
                assert_eq!((slot, from, slice), (1, Some(9), Some(SliceAt { pos: 2048, prev: vec![10, 20, 30] })));
            }
            other => panic!("sliced ReadPart did not round-trip: {other:?}"),
        }
    }

    /// `prompt_call_widths` against the split `extend_chunked` made before it (a 4,096-token first call when the read
    /// is longer than it and one full call, 16,384-token calls, a remainder under 2,048 merged into the call before it).
    #[test]
    fn call_widths_match_the_old_split() {
        use deepseek_v41_mlx::model::prompt_call_widths;
        let old = |len: usize, chunk: usize, first: usize| -> Vec<usize> {
            if chunk == 0 || len <= chunk {
                return vec![len];
            }
            let head = if first >= 1024 && first < chunk && len > first + chunk { first } else { 0 };
            let mut parts: Vec<usize> = Vec::new();
            if head > 0 {
                parts.push(head);
            }
            let mut left = len - head;
            while left > 0 {
                let w = left.min(chunk);
                parts.push(w);
                left -= w;
            }
            if parts.len() > 1 && *parts.last().unwrap() < 2048 {
                let last = parts.pop().unwrap();
                *parts.last_mut().unwrap() += last;
            }
            parts
        };
        for len in [1usize, 100, 4096, 16_384, 16_385, 18_000, 20_480, 20_481, 22_000, 36_553, 57_000, 65_536, 163_840, 205_911] {
            let w = prompt_call_widths(len, 16_384);
            assert_eq!(w.iter().sum::<usize>(), len, "widths cover {len}");
            assert_eq!(w, old(len, 16_384, 4096), "widths of {len}");
        }
    }

    #[test]
    fn oversized_entry_is_not_kept() {
        let mut s = sch(600_000, 48, &[(1, 1000, 1)]);
        assert_eq!(s.make_room(600_001, None), None);
        assert_eq!(s.entries.len(), 1, "nothing evicted for an entry that cannot fit");
    }

    #[test]
    fn disabled_cache_keeps_nothing() {
        let mut s = sch(600_000, 0, &[]);
        assert_eq!(s.make_room(10, None), None);
    }

    #[test]
    fn pinned_parent_over_budget_keeps_nothing_and_evicts_nothing() {
        // the parent (pinned) 320,000 + the new 330,000 is over 600,000 even with the other entry gone
        let mut s = sch(600_000, 48, &[(1, 320_000, 5), (2, 200_000, 1)]);
        assert_eq!(s.make_room(330_000, Some(1)), None);
        assert_eq!(s.entries.len(), 2);
    }

    #[test]
    fn least_recently_used_goes_first_and_the_parent_stays() {
        // 300 (pinned) + 100 + 100 + 200 new: the oldest unpinned entry goes, the parent and the newer one stay
        let mut s = sch(600, 48, &[(1, 300, 1), (2, 100, 2), (3, 100, 9)]);
        let out = s.make_room(200, Some(1)).expect("fits after evicting");
        assert_eq!(out, vec![2]);
        assert!(s.entries.contains_key(&1) && s.entries.contains_key(&3));
        assert!(total(&s) + 200 <= 600);
        // 300 new needs both unpinned entries gone
        let mut t = sch(600, 48, &[(1, 300, 1), (2, 100, 2), (3, 100, 9)]);
        assert_eq!(t.make_room(300, Some(1)), Some(vec![2, 3]));
    }

    fn job(prompt: Vec<i32>) -> super::Job {
        let (tx, _rx) = std::sync::mpsc::channel();
        let stable = prompt.len();
        super::Job { prompt, stable, sampling: deepseek_v41_mlx::model::Sampling::greedy(), max_tokens: 1, thinking: false, stop: Vec::new(), events: tx, one_call: false, no_cache: false, warm_only: false, ignore_eos: false, set: None, need: None, passed: 0, copy_history: None, sched: super::ScheduleMeta::default_agent(), vision: None, cache_tokens: None, encode_vision: None, kdn_op: None }
    }

    /// Short requests first: the first short job goes ahead and the longer ones before it count a pass; a head passed
    /// `short_bypass` times goes next; a job's tokens to read are found again once the cache has changed.
    #[test]
    fn short_first_order_and_its_cap() {
        use super::{need_of, pick_next};
        let mut s = sch(1_000_000, 8, &[]);
        s.entries.insert(1, Entry { tokens: vec![7; 1000], used: 1, superseded: false });
        let long = |seed: i32| job((0..10_000).map(|i| seed * 100_000 + i).collect());
        let cached_short = || job([vec![7; 1000], (1..=500).collect()].concat());
        let fresh_short = || job((1..=300).collect());
        let mut w: std::collections::VecDeque<_> = vec![long(1), cached_short(), fresh_short()].into();
        assert_eq!(pick_next(&s, &mut w, 4096, 2), 1, "the short one behind the long head goes first");
        assert_eq!(w[1].need.map(|(_, n)| n), Some(500), "only the 500 tokens past the cache entry are read");
        w.remove(1);
        assert_eq!(pick_next(&s, &mut w, 4096, 2), 1);
        w.remove(1);
        assert_eq!(w[0].passed, 2);
        assert_eq!(pick_next(&s, &mut w, 4096, 2), 0, "a lone job goes next");
        let mut w: std::collections::VecDeque<_> = vec![long(2), fresh_short(), fresh_short()].into();
        assert_eq!(pick_next(&s, &mut w, 4096, 1), 1);
        w.remove(1);
        assert_eq!(pick_next(&s, &mut w, 4096, 1), 0, "the head passed short_bypass times goes next");
        let mut w: std::collections::VecDeque<_> = vec![fresh_short(), long(3), fresh_short()].into();
        assert_eq!(pick_next(&s, &mut w, 4096, 4), 0, "a short head keeps its turn");
        let mut w: std::collections::VecDeque<_> = vec![long(4), long(5)].into();
        assert_eq!(pick_next(&s, &mut w, 4096, 4), 0, "no short job: the order stays");
        let mut j = long(6);
        assert_eq!(need_of(&s, &mut j), 10_000);
        s.entries.insert(s.next_entry, Entry { tokens: j.prompt[..9_000].to_vec(), used: 2, superseded: false });
        s.next_entry += 1;
        assert_eq!(need_of(&s, &mut j), 1_000, "found again after the cache changed");
    }

    #[test]
    fn entry_limit_is_kept() {
        let mut s = sch(1_000_000, 2, &[(1, 10, 1), (2, 10, 2)]);
        assert_eq!(s.make_room(10, None), Some(vec![1]));
        assert_eq!(s.entries.len(), 1);
        let mut t = sch(1_000_000, 1, &[(1, 10, 1)]);
        assert_eq!(t.make_room(10, Some(1)), None, "a one-entry cache cannot keep the parent and a new entry");
    }

    #[test]
    fn group_copy_step_round_trips() {
        let op = deepseek_v41_mlx::serve::Op::GroupCopyStep {
            slots: vec![0, 2, 3],
            copies: vec![vec![10, 11, 12, 13], vec![], vec![42, 43, 44, 45]],
            probs: vec![0.88, 0.0, 0.72],
        };
        let line = op.to_line();
        match deepseek_v41_mlx::serve::Op::from_line(&line).expect("parse group_copy_step") {
            deepseek_v41_mlx::serve::Op::GroupCopyStep { slots, copies, probs } => {
                assert_eq!(slots, vec![0, 2, 3]);
                assert_eq!(copies, vec![vec![10, 11, 12, 13], vec![], vec![42, 43, 44, 45]]);
                assert_eq!(probs.len(), 3);
                assert!((probs[0] - 0.88).abs() < 1e-4 && (probs[2] - 0.72).abs() < 1e-4);
            }
            other => panic!("unexpected op: {other:?}"),
        }
    }

    #[test]
    fn copy_history_short_match_scales_to_matched_length() {
        let mut h = super::CopyHistory::default();
        // Prompt has a 10-token motif [100..110] followed by 12 tokens [200..212].
        for t in (1..=20).chain(100..110).chain(200..212).chain(300..305) {
            h.push(t);
        }
        // Output now repeats only the 10-token motif [100..110] (shorter than 16).
        for t in 100..110 {
            h.push(t);
        }
        assert_eq!(h.draft_min(12, 16), None, "16-token threshold ignores a 10-token match");
        assert_eq!(h.draft_min(12, 8), Some(&(200..210).collect::<Vec<_>>()[..]), "8-token threshold matches 10 tokens and scales draft to 10");
        assert_eq!(h.draft_min(6, 8), Some(&(200..206).collect::<Vec<_>>()[..]), "respects caller limit");
    }

    #[test]
    fn copy_v2_picks_longest_backward_match_across_occurrences() {
        let mut h = super::CopyHistory::default();
        // First occurrence has a 24-token prefix [100..124] followed by [500..508].
        for t in (100..124).chain(500..508) {
            h.push(t);
        }
        // Second (more recent) occurrence has only the 16-token suffix [108..124] followed by [900..908].
        for t in (1..9).chain(108..124).chain(900..908) {
            h.push(t);
        }
        // Output now repeats the full 24-token prefix [100..124].
        for t in 100..124 {
            h.push(t);
        }
        let (drafts, mlen) = h.draft_v2(8, 8).expect("v2 match");
        assert_eq!(mlen, 24);
        assert_eq!(drafts, &(500..508).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn copy_v2_scales_to_deep_span_on_32_token_match_and_optimal_len_gates_depth() {
        let mut h = super::CopyHistory::default();
        for t in (100..136).chain(500..516).chain(900..904) {
            h.push(t);
        }
        for t in 100..136 {
            h.push(t);
        }
        let (drafts, mlen) = h.draft_v2(14, 8).expect("deep v2 match");
        assert_eq!(mlen, 36);
        assert_eq!(drafts.len(), 14);
        assert_eq!(drafts, &(500..514).collect::<Vec<_>>()[..]);
        // Optimal copy length unlocks 14 rows at high verbatim survival, stays conservative at moderate p.
        let (k_hi, r_hi) = super::optimal_lone_copy_len(0.97, 14, 10.7, 1.75);
        let (k_mid, _) = super::optimal_lone_copy_len(0.86, 14, 10.7, 1.75);
        let (_, r_low) = super::optimal_lone_copy_len(0.60, 4, 10.7, 1.75);
        assert_eq!(k_hi, 14);
        assert!(r_hi > 0.30, "expected >300 tok/s on verbatim copy, got {r_hi}");
        assert!((5..=7).contains(&k_mid), "moderate p=0.86 should cap around 6 drafts, got {k_mid}");
        assert!(r_low < 0.185, "short low-confidence copy should lose to DSpark gate, got {r_low}");
    }

    #[test]
    fn shared_copy_pool_matches_across_sessions_isolates_segments_and_rotates() {
        let mut pool = super::SharedCopyPool::new(80);
        // Also verify virtual-tail hybrid extension matching when DSpark's 5-token draft completes a 12+ token match.
        let mut h = super::CopyHistory::default();
        let prompt: Vec<i32> = (100..160).collect();
        for &t in &prompt {
            h.push(t);
        }
        // Append only 9 tokens of a repeat (below COPY_MATCH=16, so normal CopyStep would miss!)
        for &t in &prompt[10..19] {
            h.push(t);
        }
        assert!(h.draft_v2(14, super::COPY_MATCH).is_none(), "normal CopyStep should miss on 9-token prefix");
        // DSpark drafts the next 5 tokens [prompt[19..24]]: virtual tail now matches 14 tokens (>= 12)!
        let dspark = &prompt[19..24];
        let mut vtail = Vec::new();
        vtail.extend_from_slice(h.tail(59));
        vtail.extend_from_slice(dspark);
        let (ext, matched) = h.draft_v2_for_tail_min(&vtail, 10, 12).expect("hybrid virtual tail must hit");
        assert!(matched >= 14, "expected >=14 matched tokens, got {matched}");
        assert_eq!(ext, &prompt[24..24 + ext.len()]);
        assert!(ext.len() >= 4);
        // Verify economic optimizer strictly extends past 5 drafts when DSpark chain + copy match are confident.
        let p_comb = [0.95f32, 0.94, 0.93, 0.92, 0.92, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95];
        let (picks, _) = deepseek_v41_mlx::policy::choose_group_rows(&[&p_comb], |rows| {
            2.4 + 10.6 + 1.65 * (rows - 1) as f32
        });
        assert!(picks[0] > 5, "expected hybrid extension past 5 drafts, got {}", picks[0]);
        // Session 1 ingests a 48-token code span.
        let seg1: Vec<i32> = (1000..1048).collect();
        pool.ingest_slice(&seg1);
        // Session 2 has only the first 32 tokens in its tail and wants the next 14 tokens.
        let tail_s2: Vec<i32> = (1000..1032).collect();
        let (drafts, mlen) = pool.draft_v2(&tail_s2, 14).expect("cross-session match");
        assert_eq!(mlen, 32);
        assert_eq!(drafts, &(1032..1046).collect::<Vec<_>>()[..]);

        // Segment isolation: ingest a second 48-token segment -> triggers rotation (seg1 -> prev, seg2 -> active)
        // AND trailing end of seg1 must never bleed into start of seg2.
        let seg2: Vec<i32> = (2000..2048).collect();
        pool.ingest_slice(&seg2);
        // seg1 is still reachable from `prev`.
        let (d_prev, m_prev) = pool.draft_v2(&tail_s2, 14).expect("prev-generation match");
        assert_eq!(m_prev, 32);
        assert_eq!(d_prev, &(1032..1046).collect::<Vec<_>>()[..]);
        // Tail at the very end of seg1 (only 2 tokens left before segment end) must NOT propose into seg2 or `-1`.
        let tail_end: Vec<i32> = (1030..1046).collect();
        assert_eq!(pool.draft_v2(&tail_end, 14), None);

        // Ingesting a third segment into `active` keeps `seg2` + `seg3` bounded and evicts `seg1`.
        let seg3: Vec<i32> = (3000..3048).collect();
        pool.ingest_slice(&seg3);
        assert_eq!(pool.draft_v2(&tail_s2, 14), None, "evicted generation must drop oldest segment");
        let tail_s3: Vec<i32> = (3000..3024).collect();
        let (d3, m3) = pool.draft_v2(&tail_s3, 14).expect("active-generation match");
        assert_eq!(m3, 24);
        assert_eq!(d3, &(3024..3034).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn cache_prune_evicts_superseded_ancestors_before_leaves() {
        let mut s = sch(200, 10, &[(1, 80, 1), (2, 80, 5), (3, 40, 2)]);
        s.prune = true;
        s.entries.get_mut(&2).unwrap().superseded = true;
        let ev = s.make_room(50, None).expect("room");
        assert_eq!(ev, vec![2], "superseded entry 2 should be evicted before older leaf entry 1");
        assert!(s.entries.contains_key(&1) && s.entries.contains_key(&3));
    }

    #[test]
    fn phase1_switches_are_accepted() {
        for name in [
            "markov_sharded", "skip_draft_sync", "engram_decode_share", "engram_ram",
            "group_copy_width", "copy_min_match", "spec_ratio", "draft_temp_pm", "copy_prob_pm",
            "wo_a_nax16", "draft_wo_a_tile", "head_nax", "gate_rows", "dec_few_splits",
            "k4_max_rows", "no_kv16", "pend_trim", "ratio_fused", "markov_fused",
            "wq_b_nax", "in_proj_nax", "ced_extra",
            "skip_stable_logits", "group_len_4", "copy_v2", "shared_copy", "cache_prune",
            "tree_draft", "tree_margin_pm",
            "kv_disk", "kv_disk_flush", "kv_disk_nocache_read", "cache_budget",
            "wo_b_nax", "moe_no_post", "moe_dedup", "moe_up_q", "topk_whole_bpt", "lone_row_tie",
        ] {
            assert!(super::is_known_switch(name), "{name} missing from /x/set allowlist");
        }
        for name in [
            "markov_sharded", "skip_draft_sync", "engram_decode_share", "spec_ratio", "draft_temp_pm", "copy_prob_pm",
            "wo_a_nax16", "draft_wo_a_tile", "head_nax", "gate_rows", "dec_few_splits",
            "k4_max_rows", "no_kv16", "pend_trim", "ratio_fused", "markov_fused",
            "wq_b_nax", "in_proj_nax", "ced_extra",
            "skip_stable_logits", "group_len_4", "kv_disk", "kv_disk_nocache_read",
            "kv_disk_mb", "kv_disk_gb", "kv_disk_striped", "kv_ram_stripe", "kv_ram_stripe_mb",
            "kv_disk_threads", "kv_disk_prefetch", "kv_disk_evict_save",
            "wo_b_nax", "moe_no_post", "moe_dedup", "moe_up_q", "topk_whole_bpt", "lone_row_tie",
            "tree_draft", "tree_margin_pm", "active_fp4_kv", "force_active_sparse_kv", "rope_quant_fused", "vision_fused",
        ] {
            assert!(deepseek_v41_mlx::serve::set_switch(name, 1), "{name} missing from serve::set_switch");
            assert!(super::is_known_switch(name), "{name} missing from /x/set allowlist");
        }
        // Keep defaults aligned after probing switches
        let _ = deepseek_v41_mlx::serve::set_switch("kv_disk_striped", 1);
        let _ = deepseek_v41_mlx::serve::set_switch("kv_ram_stripe", 1);
        let _ = deepseek_v41_mlx::serve::set_switch("tree_draft", 0);
        let _ = deepseek_v41_mlx::serve::set_switch("tree_margin_pm", 15);
        let _ = deepseek_v41_mlx::serve::set_switch("moe_up_q", 0);
        let _ = deepseek_v41_mlx::serve::set_switch("active_fp4_kv", 0);
        let _ = deepseek_v41_mlx::serve::set_switch("force_active_sparse_kv", 0);
    }

    #[test]
    fn striped_ram_ops_and_lru_eviction() {
        use deepseek_v41_mlx::serve::Op;
        for op in [
            Op::DemoteRam { entry: 7 },
            Op::PromoteRam { from: 7, to: 11 },
            Op::EvictStripedRam { entries: vec![1, 2, 3] },
            Op::EvictDisk { hashes: vec!["abc".into(), "def".into()] },
        ] {
            let line = op.to_line();
            Op::from_line(line.trim()).expect("op JSON roundtrip");
        }
        let mut s = sch(1_000_000, 64, &[]);
        s.prune = true;
        let a: Vec<i32> = (0..300).map(|i| 100 + i).collect();
        let b0: Vec<i32> = (0..300).map(|i| 2000 + i).collect();
        let b1: Vec<i32> = (0..450).map(|i| 2000 + i).collect();
        s.insert_striped_ram(1, a.clone(), 50);
        s.insert_striped_ram(2, b0.clone(), 50);
        s.insert_striped_ram(3, b1.clone(), 70);
        assert_eq!(s.best_striped_ram(&b1, 450), Some((3, 450)));
        assert!(s.striped_ram[&2].superseded, "b0 must be superseded by b1");
        let (ev, freed) = s.trim_striped_ram_to_budget(120, Some(1));
        assert_eq!(ev, vec![2], "superseded b0 must be evicted first");
        assert_eq!(freed, 50);
        assert!(s.striped_ram.contains_key(&1) && s.striped_ram.contains_key(&3));
    }

    #[test]
    fn disk_true_lru_and_superseded_first_eviction() {
        let mut s = sch(1_000_000, 64, &[]);
        s.prune = true;
        // User A Turn 0 (hot older user) and User B (newer cold user)
        let u_a_t0: Vec<i32> = (0..300).map(|i| 1000 + i).collect();
        let u_b: Vec<i32> = (0..300).map(|i| 5000 + i).collect();
        let u_c_t0: Vec<i32> = (0..300).map(|i| 9000 + i).collect();
        let u_c_t1: Vec<i32> = (0..400).map(|i| 9000 + i).collect();

        s.insert_disk_entry("h_a".into(), u_a_t0, 100);
        s.insert_disk_entry("h_b".into(), u_b, 100);
        s.insert_disk_entry("h_c0".into(), u_c_t0, 100);
        // Touch h_a (hot session!) -> h_a is now MRU, ahead of h_b
        s.touch_disk_entry("h_a");
        // User C advances to Turn 1 -> h_c0 is automatically marked superseded!
        s.insert_disk_entry("h_c1".into(), u_c_t1, 120);
        assert!(s.disk_entries["h_c0"].superseded, "Turn 0 must be marked superseded by Turn 1");
        assert!(!s.disk_entries["h_c1"].superseded);

        // Total = 420 bytes; trim to 300 -> superseded h_c0 (100) evicted FIRST, then cold h_b (100), keeping hot h_a & leaf h_c1!
        let (ev1, freed1) = s.trim_disk_to_budget(250, None);
        assert_eq!(ev1, vec!["h_c0".to_string(), "h_b".to_string()]);
        assert_eq!(freed1, 200);
        assert!(s.disk_entries.contains_key("h_a"), "touched hot session h_a must survive");
        assert!(s.disk_entries.contains_key("h_c1"), "active leaf h_c1 must survive");

        // Pinned entry is never evicted even when budget is tighter than pinned entry alone
        let (ev2, _) = s.trim_disk_to_budget(50, Some("h_a"));
        assert_eq!(ev2, vec!["h_c1".to_string()]);
        assert!(s.disk_entries.contains_key("h_a"), "pinned entry must never be evicted");
    }

    #[test]
    fn instance_lock_blocks_second_holder() {
        let p = std::env::temp_dir().join(format!("dsv41_lock_test_{}.lock", std::process::id()));
        let _ = std::fs::remove_file(&p);
        std::env::set_var("DSV41_LOCK_FILE", &p);
        let first = super::acquire_instance_lock().expect("first lock should succeed");
        assert!(first.is_some());
        let second = super::acquire_instance_lock();
        assert!(second.is_err(), "second concurrent lock on same lockfile must fail");
        drop(first);
        let third = super::acquire_instance_lock().expect("lock after release should succeed");
        assert!(third.is_some());
        drop(third);
        std::env::remove_var("DSV41_LOCK_FILE");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn warm_prefix_op_round_trips() {
        use deepseek_v41_mlx::serve::{Op, SliceAt};
        let op = Op::WarmPrefix { from: Some(3), slice: None, tokens: vec![11, 22, 33], keep: 9, vision: None };
        match Op::from_line(op.to_line().trim()) {
            Ok(Op::WarmPrefix { from, slice, tokens, keep, vision }) => {
                assert_eq!((from, slice, tokens, keep, vision), (Some(3), None, vec![11, 22, 33], 9, None));
            }
            other => panic!("unexpected op: {other:?}"),
        }
        let op_sl = Op::WarmPrefix {
            from: Some(3),
            slice: Some(SliceAt { pos: 4096, prev: vec![7, 8, 9] }),
            tokens: vec![11, 22],
            keep: 10,
            vision: None,
        };
        match Op::from_line(op_sl.to_line().trim()) {
            Ok(Op::WarmPrefix { from, slice, tokens, keep, vision }) => {
                assert_eq!((from, slice, tokens, keep, vision), (Some(3), Some(SliceAt { pos: 4096, prev: vec![7, 8, 9] }), vec![11, 22], 10, None));
            }
            other => panic!("unexpected sliced WarmPrefix: {other:?}"),
        }
        assert!(super::is_known_switch("prefix_coalesce"));
        assert!(super::is_known_switch("coalesce_min"));
    }

    #[test]
    fn shared_uncached_prefix_coalesces_divergent_and_hierarchical_siblings() {
        use std::collections::VecDeque;
        let root: Vec<i32> = (0..3000).collect();
        let make_job = |tail: &[i32]| {
            let mut p = root.clone();
            p.extend_from_slice(tail);
            p.push(999_999); // assistant opening suffix
            let stable = p.len() - 1;
            let mut j = job(p);
            j.stable = stable;
            j
        };
        let leader = make_job(&(10_000..10_200).collect::<Vec<_>>());
        let sib1 = make_job(&(20_000..20_200).collect::<Vec<_>>());
        let sib2 = make_job(&(30_000..30_200).collect::<Vec<_>>());
        let waiting: VecDeque<_> = vec![sib1, sib2].into();
        // Shared uncached prefix is exactly 3000 tokens (< leader.stable = 3200).
        assert_eq!(
            super::shared_uncached_prefix(&leader, &waiting, 0, leader.stable, 2048),
            Some((3000, 2))
        );
        // Already cached up to 1500 -> remaining uncached shared prefix is 1500 (< 2048 min) -> None.
        assert_eq!(
            super::shared_uncached_prefix(&leader, &waiting, 1500, leader.stable, 2048),
            None
        );
        // Identical sibling (lcp == leader.stable) does not need separate WarmPrefix (leader admit already caches it).
        let ident = make_job(&(10_000..10_200).collect::<Vec<_>>());
        let waiting_ident: VecDeque<_> = vec![ident].into();
        assert_eq!(
            super::shared_uncached_prefix(&leader, &waiting_ident, 0, leader.stable, 2048),
            None
        );
    }

    #[test]
    fn cancelled_chat_discards_pending_text_and_tool_calls() {
        let finish = |raw: &str, reason: &str| {
            let mut parser = super::DsmlStream::default();
            parser.push(raw);
            super::finish_chat_dsml(Some(parser), reason)
        };
        let partial = "<｜DSML｜ calls><｜DSML｜ invoke name=\"read\">";
        let closed = format!("{partial}</｜DSML｜ invoke></｜DSML｜ calls>");
        for raw in [partial, &closed, "text <｜DS"] {
            assert!(finish(raw, "cancelled").is_none());
        }
        assert_eq!(finish("text <｜DS", "stop").unwrap().0, " <｜DS");
        for (raw, reason) in [(partial, "length"), (closed.as_str(), "stop")] {
            let (tail, calls) = finish(raw, reason).unwrap();
            assert!(tail.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "read");
        }
        assert!(super::finish_chat_dsml(None, "stop").is_none());
    }

    #[test]
    fn response_store_and_semantic_checkpoint_selection() {
        let mut store = super::ResponseStore::default();
        store.insert(super::ResponseAnchor {
            id: "resp_1".into(),
            messages: vec![serde_json::json!({"role": "user", "content": "hi"})],
            tools: None,
            thinking: true,
            effort: None,
            images: Vec::new(),
            last_used: 0,
        });
        assert!(store.get("resp_1").is_some());
        assert!(store.get("resp_missing").is_none());
        assert!(store.remove("resp_1"));
        assert!(!store.remove("resp_1"));

        let body = serde_json::json!({
            "x_ominix_cache": {
                "semantic_boundaries": [
                    {"boundary_id": "b_sys", "prefix_token_estimate": 500},
                    {"boundary_id": "b_deck", "prefix_token_estimate": 8000},
                    {"boundary_id": "b_future", "prefix_token_estimate": 20000}
                ]
            }
        });
        let cp = super::select_semantic_checkpoint(&body, 10_000, 8_400).expect("checkpoint");
        assert_eq!(cp["restored_boundary_id"], serde_json::json!("b_deck"));
        assert_eq!(cp["restored_prefix_tokens"], serde_json::json!(8400));
        assert_eq!(cp["re_prefill_tokens"], serde_json::json!(1600));

        let (out, msg, calls) = super::build_responses_output_and_assistant(
            "plan step",
            "Calling tool.\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            true,
            "resp_9",
        );
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["type"], "reasoning");
        assert_eq!(out[1]["type"], "message");
        assert_eq!(out[2]["type"], "function_call");
        assert_eq!(out[2]["name"], "read_file");
        assert_eq!(calls.len(), 1);
        assert_eq!(msg.unwrap()["tool_calls"][0]["function"]["arguments"]["path"], "a.rs");
    }

    #[test]
    fn oasp_priority_edf_reprioritize_cancel_and_drop_if_missed() {
        use std::collections::VecDeque;
        use std::sync::atomic::Ordering;
        let s = sch(10_000, 16, &[]);
        let now = Instant::now();

        let mut bg = job((0..8000).collect());
        bg.sched = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {"class": "background"}
        }));
        assert_eq!(bg.sched.priority_now(), 20);
        assert!(bg.sched.preemptible);

        let mut inter = job((0..500).collect());
        inter.sched = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {"class": "interactive"}
        }));
        assert_eq!(inter.sched.priority_now(), 220);
        assert!(!inter.sched.preemptible);

        // Interactive jumps ahead of background in waiting queue
        let mut q: VecDeque<_> = vec![bg, inter].into();
        assert_eq!(super::pick_next_oasp(&s, &mut q, false, 4096, 4, 10_000, now), (1, false));

        // Starvation-free WRR floor promotes a background job waited >= starvation_ms above interactive
        let later = now + Duration::from_millis(12_000);
        q[1].sched.enqueued_at = later - Duration::from_millis(100);
        assert_eq!(super::pick_next_oasp(&s, &mut q, false, 4096, 4, 10_000, later), (0, true));
        // With strict_priority (starvation_ms == 0), interactive still wins
        assert_eq!(super::pick_next_oasp(&s, &mut q, false, 4096, 4, 0, later), (1, false));

        // Live atomic reprioritize promotes index 0 above index 1
        q[0].sched.priority.store(240, Ordering::Relaxed);
        assert_eq!(super::pick_next_oasp(&s, &mut q, false, 4096, 4, 10_000, now), (0, false));

        // Cooperative cancel and split ttft_deadline_ms / completion_deadline_ms (abort_if_missed)
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        let mut cancelled_job = job((0..100).collect());
        cancelled_job.events = tx_c;
        cancelled_job.sched.cancel.store(true, Ordering::Relaxed);

        let (tx_d, rx_d) = std::sync::mpsc::channel();
        let mut expired_job = job((0..20_000).collect()); // est prefill ~3600ms
        expired_job.events = tx_d;
        expired_job.sched = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {
                "class": "agent",
                "ttft_deadline_ms": 100,
                "completion_deadline_ms": 500,
                "deadline_policy": "abort_if_missed"
            }
        }));
        assert!(expired_job.sched.abort_if_missed);
        assert!(expired_job.sched.is_completion_expired(Instant::now() + Duration::from_millis(600)));

        let mut q2: VecDeque<_> = vec![cancelled_job, expired_job].into();
        let (c_n, d_n) = super::purge_cancelled_and_expired(&s, &mut q2, 0, 0, Instant::now());
        assert_eq!((c_n, d_n), (1, 1));
        assert!(q2.is_empty());
        assert!(matches!(rx_c.recv().unwrap(), super::Event::Done { finish: "cancelled", .. }));
        assert!(matches!(rx_d.recv().unwrap(), super::Event::Failed(m) if m == "deadline_unachievable"));
    }

    #[test]
    fn oasp_agent_4k_prefill_and_decode_yield_and_evict_resume() {
        use std::collections::HashMap;
        let now = Instant::now();

        // 1. Agent (140) defaults to prefill_preemptible=true (yields 4K prefill to interactive/control)
        //    while keeping decode preemptible=false unless explicitly opted in.
        let agent_meta = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {"class": "agent"}
        }));
        assert_eq!(agent_meta.priority_now(), 140);
        assert!(!agent_meta.preemptible);
        assert!(agent_meta.prefill_preemptible);

        let agent_pinned = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {"class": "agent", "preemptible": false}
        }));
        assert!(!agent_pinned.prefill_preemptible);

        let inter_meta = super::ScheduleMeta::from_request_body(&serde_json::json!({
            "schedule": {"class": "interactive"}
        }));
        assert!(!inter_meta.prefill_preemptible);

        // 2. In-batch decode yield: batch(80) pauses in-slot while interactive(220) decodes solo,
        //    emits Event::Preempted, and gets a starvation-free heartbeat step after decode_starvation_ms.
        let make_req = |slot: i32, class: &str, gen_toks: Vec<i32>| -> (super::Request, std::sync::mpsc::Receiver<super::Event>) {
            let (tx, rx) = std::sync::mpsc::channel();
            let mut j = job((1..=10).collect());
            j.max_tokens = 128;
            j.events = tx;
            j.sched = super::ScheduleMeta::from_request_body(&serde_json::json!({
                "schedule": {"class": class}
            }));
            let r = super::Request {
                orig_prompt_len: j.prompt.len(),
                split: super::ThinkSplit::new(false),
                job: j,
                slot,
                detok: super::Detok::default(),
                generated: gen_toks.len(),
                reasoning_tokens: 0,
                cached: 4,
                kv_tier: "l1",
                held: String::new(),
                done: None,
                unindexed: Vec::new(),
                generated_tokens: gen_toks,
                decode_paused_since: None,
                copy_history: None,
                copy_proposed: 0,
                copy_accepted: 0,
                copy_shared_proposed: 0,
                copy_armed: false,
                copy_ema: 0.85,
                copy_verified_ema_n: 0,
                copy_streak: 0,
            };
            (r, rx)
        };

        let (r_batch, rx_batch) = make_req(0, "batch", vec![101, 102, 103]);
        let (r_inter, _rx_inter) = make_req(1, "interactive", vec![201]);
        let mut live = vec![r_batch, r_inter];

        let (idxs, preempts) = super::select_decode_step_indices(&mut live, true, 2_000, now);
        assert_eq!(idxs, vec![1], "interactive(220) runs solo while batch(80) yields in-slot");
        assert_eq!(preempts, 1);
        assert!(matches!(rx_batch.try_recv().unwrap(), super::Event::Preempted { tokens_done: 3, tokens_total: 128 }));

        // Second step shortly after: still yielded, no duplicate preemption event
        let (idxs2, preempts2) = super::select_decode_step_indices(&mut live, true, 2_000, now + Duration::from_millis(500));
        assert_eq!(idxs2, vec![1]);
        assert_eq!(preempts2, 0);

        // After starvation_ms (2500ms): starvation-free WRR heartbeat advances batch(80) 1 step
        let (idxs3, _) = super::select_decode_step_indices(&mut live, true, 2_000, now + Duration::from_millis(2_500));
        assert_eq!(idxs3, vec![0, 1]);

        // 3. Full-slot decode eviction picks lowest-priority fewest-generated preemptible victim,
        //    never evicts non-preemptible agent/interactive, and builds lossless continuation job.
        let (r_bg_short, _rx_bg1) = make_req(2, "background", vec![301]);
        let (r_bg_long, _rx_bg2) = make_req(3, "background", vec![301, 302, 303, 304]);
        let (r_agent, _rx_ag) = make_req(4, "agent", vec![401]);
        let mut full_live = vec![live.remove(0), live.remove(0), r_bg_short, r_bg_long, r_agent];
        assert_eq!(super::pick_decode_evict_victim(&full_live, 140), Some(2), "must pick background(20) with 1 gen token");
        assert_eq!(super::pick_decode_evict_victim(&full_live, 20), None, "equal priority must not evict");

        let victim = full_live.remove(2);
        let mut paused = HashMap::new();
        let mut next_rid = 1u64;
        let resumed = super::evict_request_to_resumed_job(victim, &mut paused, &mut next_rid);
        assert_eq!(resumed.prompt, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 301]);
        assert_eq!(resumed.stable, 10);
        let rid = resumed.sched.resume_id.expect("resume_id attached");
        let saved = paused.get(&rid).expect("saved decode state");
        assert_eq!(saved.orig_prompt_len, 10);
        assert_eq!(saved.generated, 1);
        assert_eq!(saved.generated_tokens, vec![301]);
    }

    #[test]
    fn swa_replay_partial_prefix_lookup_cut_alignment_and_switches() {
        use deepseek_v41_mlx::serve::{Op, SliceAt};
        for name in ["kv_fp4", "swa_replay", "swa_replay_window", "swa_replay_min"] {
            assert!(super::is_known_switch(name), "{name} missing from /x/set allowlist");
        }
        assert!(deepseek_v41_mlx::serve::set_switch("kv_fp4", 1));

        // Op::Admit round-trips cleanly both with and without SliceAt.
        let op = Op::Admit {
            slot: 2,
            from: Some(5),
            slice: Some(SliceAt { pos: 3872, prev: vec![101, 102, 103] }),
            stable: vec![104, 105],
            suffix: vec![106],
            keep: Some(6),
            sampling: deepseek_v41_mlx::model::Sampling::greedy(),
            vision: None,
        };
        match Op::from_line(op.to_line().trim()) {
            Ok(Op::Admit { slot, from, slice, keep, .. }) => {
                assert_eq!((slot, from, slice, keep), (2, Some(5), Some(SliceAt { pos: 3872, prev: vec![101, 102, 103] }), Some(6)));
            }
            other => panic!("unexpected op: {other:?}"),
        }

        let cfg = super::SwaReplayCfg { enabled: true, window: 128, min_cut: 1024, model_window: 128, align: 2 };
        assert_eq!(cfg.cut_pos(4000), Some(3872));
        assert_eq!(cfg.cut_pos(4001), Some(3872), "odd lcp must align down to even cut_pos");
        assert_eq!(cfg.cut_pos(1152), Some(1024));
        assert_eq!(cfg.cut_pos(1150), None, "cut_pos below min_cut must return None");
        assert_eq!(cfg.cut_pos(128), None);

        // Build a 5000-token cached conversation across L1, L1.5, and L2.
        let base_5k: Vec<i32> = (0..5000).map(|i| 1000 + i).collect();
        let mut s = sch(1_000_000, 64, &[]);
        s.entries.insert(10, Entry { tokens: base_5k.clone(), used: 1, superseded: false });
        s.insert_striped_ram(20, base_5k.clone(), 4096);
        s.insert_disk_entry("hash_5k".into(), base_5k.clone(), 4096);

        // Divergent prompt matches first 4000 tokens, then forks for 300 tokens -> exact match is None, partial is 4000!
        let mut forked = base_5k[..4000].to_vec();
        forked.extend((0..300).map(|i| 90_000 + i));
        assert_eq!(s.best(&forked, forked.len()), None);
        assert_eq!(s.best_striped_ram(&forked, forked.len()), None);
        assert_eq!(s.best_disk(&forked, forked.len()), None);
        assert_eq!(s.best_partial(&forked, forked.len(), 1152), Some((10, 4000)));
        assert_eq!(s.best_striped_ram_partial(&forked, forked.len(), 1152), Some((20, 4000)));
        assert_eq!(s.best_disk_partial(&forked, forked.len(), 1152), Some(("hash_5k".to_string(), 4000)));

        // Rewound exact prefix of length 3000 (< 5000): exact match is None, partial returns 3000!
        assert_eq!(s.best_partial(&base_5k, 3000, 1152), Some((10, 3000)));

        // Full exact prefix (>= 5000): handled by `best()`, so `best_partial` returns None (never triggers replay!).
        let mut extended = base_5k.clone();
        extended.extend([77_001, 77_002]);
        assert_eq!(s.best(&extended, extended.len()), Some((10, 5000)));
        assert_eq!(s.best_partial(&extended, extended.len(), 1152), None);
    }

    #[test]
    fn multimodal_ops_round_trip_vision_slice_and_visual_prefix_cache_isolation() {
        use deepseek_v41_mlx::{
            kv_disk::{cache_key_tokens, sha256_bytes},
            serve::Op,
            vision::{VisionEmbeds, IMAGE_TOKEN_ID},
        };

        // 1. VisionEmbeds round-trips cleanly through Op::Admit, Op::ReadPart, and Op::WarmPrefix;
        //    text-only ops omit vision_bf16 completely from JSON.
        let text_admit = Op::Admit {
            slot: 0,
            from: None,
            slice: None,
            stable: vec![1, 2, 3],
            suffix: vec![4],
            keep: None,
            sampling: deepseek_v41_mlx::model::Sampling::greedy(),
            vision: None,
        };
        assert!(!text_admit.to_line().contains("vision_bf16"), "text-only Op must omit vision payload");

        let vis = VisionEmbeds {
            rows: 3,
            dim: 4,
            bf16_bytes: (0u8..24u8).collect(),
        };
        let mm_admit = Op::Admit {
            slot: 1,
            from: None,
            slice: None,
            stable: vec![10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID],
            suffix: vec![IMAGE_TOKEN_ID, 20],
            keep: Some(42),
            sampling: deepseek_v41_mlx::model::Sampling::greedy(),
            vision: Some(vis.clone()),
        };
        match Op::from_line(mm_admit.to_line().trim()).expect("parse mm admit") {
            Op::Admit { slot, keep, vision, .. } => {
                assert_eq!(slot, 1);
                assert_eq!(keep, Some(42));
                assert_eq!(vision, Some(vis.clone()));
            }
            other => panic!("unexpected op: {other:?}"),
        }

        let mm_read = Op::ReadPart {
            slot: 2,
            from: None,
            slice: None,
            tokens: vec![IMAGE_TOKEN_ID, 99, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID],
            widths: vec![4],
            last_defers: true,
            next: vec![100],
            vision: Some(vis.clone()),
        };
        match Op::from_line(mm_read.to_line().trim()).expect("parse mm read_part") {
            Op::ReadPart { vision, .. } => assert_eq!(vision, Some(vis.clone())),
            other => panic!("unexpected op: {other:?}"),
        }

        let mm_warm = Op::WarmPrefix {
            from: None,
            slice: None,
            tokens: vec![IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID],
            keep: 7,
            vision: Some(vis.clone()),
        };
        match Op::from_line(mm_warm.to_line().trim()).expect("parse mm warm_prefix") {
            Op::WarmPrefix { vision, .. } => assert_eq!(vision, Some(vis.clone())),
            other => panic!("unexpected op: {other:?}"),
        }

        // 2. slice_vision_for_range extracts exact vision rows per chunk and returns None for text-only ranges
        let prompt = vec![10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 20, IMAGE_TOKEN_ID, 30];
        let s0 = super::slice_vision_for_range(&prompt, Some(&vis), 0..3).unwrap().unwrap();
        assert_eq!((s0.rows, s0.dim, s0.bf16_bytes.as_slice()), (2, 4, &vis.bf16_bytes[0..16]));
        let s1 = super::slice_vision_for_range(&prompt, Some(&vis), 3..6).unwrap().unwrap();
        assert_eq!((s1.rows, s1.dim, s1.bf16_bytes.as_slice()), (1, 4, &vis.bf16_bytes[16..24]));
        assert_eq!(super::slice_vision_for_range(&prompt, Some(&vis), 5..6).unwrap(), None);

        // 3. Scheduler prefix cache reuses visual prefix for same image, never false-hits a different image
        let mut p1 = vec![1, 2, 3];
        p1.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(184));
        p1.extend([10, 11, 12]);
        let sha_img1 = sha256_bytes(b"img-one");
        let sha_img2 = sha256_bytes(b"img-two");
        let key_img1 = cache_key_tokens(&p1, &[(3, 184, sha_img1)]);

        let mut s = sch(1_000_000, 32, &[]);
        s.entries.insert(1, Entry { tokens: key_img1.clone(), used: 1, superseded: false });

        // Turn 2 with SAME image + follow-up text -> exact cache hit on all 190 visual prefix tokens!
        let mut p1_followup = p1.clone();
        p1_followup.extend([50, 51, 52]);
        let key_img1_followup = cache_key_tokens(&p1_followup, &[(3, 184, sha_img1)]);
        assert_eq!(s.best(&key_img1_followup, key_img1_followup.len()), Some((1, 190)));

        // Different user with DIFFERENT image (same 184 grid size & same text) -> MUST MISS!
        let key_img2 = cache_key_tokens(&p1_followup, &[(3, 184, sha_img2)]);
        assert_eq!(s.best(&key_img2, key_img2.len()), None, "different image must never collide in visual KV cache");
    }

    #[test]
    fn model_context_length_reads_config_without_hardcoding() {
        assert_eq!(
            super::parse_context_length_from_config(&serde_json::json!({
                "max_position_embeddings": 131072
            })),
            Some(131_072)
        );
        assert_eq!(
            super::parse_context_length_from_config(&serde_json::json!({
                "model_type": "deepseek_v41",
                "text_config": { "max_position_embeddings": 1048576 }
            })),
            Some(1_048_576)
        );
        assert_eq!(super::parse_context_length_from_config(&serde_json::json!({})), None);

        let real_dir = "/Users/Shared/models/DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp";
        if std::path::Path::new(real_dir).join("config.json").exists() {
            let (ctx, _) = super::read_model_limits(real_dir);
            assert_eq!(ctx, Some(1_048_576));
        }
    }

    #[test]
    fn default_max_tokens_uses_remaining_context_without_silent_cap() {
        // No explicit max_output_tokens -> full remaining 1M context window.
        assert_eq!(super::default_max_tokens(Some(1_048_576), None, 200), 1_048_376);
        // Explicit operator cap -> honored unless remaining context is smaller.
        assert_eq!(super::default_max_tokens(Some(1_048_576), Some(262_144), 200), 262_144);
        assert_eq!(super::default_max_tokens(Some(1_048_576), Some(262_144), 1_000_000), 48_576);
        // Unknown model limits -> unbounded up to usize::MAX (no arbitrary cap).
        assert_eq!(super::default_max_tokens(None, None, 100), usize::MAX);
        // Prompt at or past context window still clamps to at least 1 token.
        assert_eq!(super::default_max_tokens(Some(1024), None, 2048), 1);
    }

    #[test]
    fn kdn_import_op_and_swa_tail_replay_planning() {
        use deepseek_v41_mlx::kdn_bridge::build_health_payload;
        use deepseek_v41_mlx::serve::Op;

        // 1. /health advertises canonical kdn_profile_id
        let h = build_health_payload("DeepSeek-V4.1-Flash", "mlx-ms001", true, Some(1_048_576), None, None);
        assert_eq!(h["status"], "ok");
        assert_eq!(h["kdn_profile_id"], "dsv41-mla-c2-v1");
        assert_eq!(h["max_model_len"], 1_048_576);

        // 2. Op::ImportKdn round-trips cleanly across the TP control channel
        let op = Op::ImportKdn {
            entry: 77,
            frames_b64: vec!["TE1LRE4wMDE=".into()],
            history: [11, 22, 33],
        };
        match Op::from_line(op.to_line().trim()).expect("parse import_kdn") {
            Op::ImportKdn { entry, frames_b64, history } => {
                assert_eq!(entry, 77);
                assert_eq!(frames_b64, vec!["TE1LRE4wMDE=".to_string()]);
                assert_eq!(history, [11, 22, 33]);
            }
            other => panic!("unexpected op: {other:?}"),
        }

        // 3. Imported SWA-elided 32K prefix slices at 32768 - 128 = 32640 so MLX replays ONLY 128 tail tokens!
        let prompt_32k: Vec<i32> = (0..32_800).map(|i| 100 + i).collect();
        let mut s = sch(1_000_000, 64, &[]);
        s.entries.insert(5, Entry { tokens: prompt_32k[..32_768].to_vec(), used: 1, superseded: false });
        s.swa_elided_entries.insert(5);
        let swa = super::SwaReplayCfg { enabled: true, window: 128, min_cut: 1024, model_window: 128, align: 2 };
        let plan = super::plan_kdn_swa_replay_hit(&s, 32_799, &prompt_32k, Some(5), 32_768, swa)
            .expect("swa-elided KDN hit must produce replay plan");
        assert_eq!(plan.from, Some(5));
        assert_eq!(plan.start, 32_640);
        assert_eq!(plan.kv_tier, "l1_kdn_swa_replay");
        let sl = plan.slice.expect("must slice at 32640");
        assert_eq!(sl.pos, 32_640);
        assert_eq!(sl.prev, prompt_32k[32_637..32_640].to_vec());
    }
}
