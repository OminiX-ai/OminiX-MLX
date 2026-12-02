//! `dsv41-serve <model_dir> <engram_consts> [--port 8013] [--key-file F] [--slots 8] [--layers 40] [--name N]
//! [--alone [--shard-of N]]`: DeepSeek V4.1 behind an OpenAI-compatible API (`/v1/chat/completions`,
//! `/v1/completions`, `/v1/models`, streaming as mlx-serve streams).
//!
//! Every rank runs this binary (launched as `dsv41-rank` is, with JACCL's environment). Rank 0 serves HTTP, renders
//! chats (mlx-serve's DeepSeek V4.1 template), schedules, and sends each serving operation (`serve::Op`) to the other
//! ranks over a TCP control channel (`DSV41_CTL`, default 127.0.0.1:59500: rank 0 listens, the others connect)
//! before applying it itself; the others apply the same operations in the same order.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deepseek_v41_mlx::{
    chat::{thinking_of, ChatRequest, Detok, Template, ThinkSplit, Tokens},
    dist::Group,
    model::{RankModel, Sampling},
    serve::{Engine, Op},
};
use mlx_rs::error::Exception;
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
    Done { finish: &'static str, prompt: usize, cached: usize, completion: usize, reasoning: usize },
    Failed(String),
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

struct Request {
    job: Job,
    slot: i32,
    detok: Detok,
    split: ThinkSplit,
    generated: usize,
    reasoning_tokens: usize,
    cached: usize,
    /// Content not yet handed out (held back while it could be the start of a stop string).
    held: String,
    done: Option<&'static str>,
    unindexed: Vec<i32>,
    copy_history: Option<CopyHistory>,
    copy_proposed: usize,
    copy_accepted: usize,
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
const COPY_POS_CAP: usize = 4;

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

    /// `copy_v2` suffix lookup: scans up to 4 recent occurrences per match key and selects the occurrence with the
    /// longest backward match (up to 48 tokens), returning `(draft_tokens, matched_len)` so the caller can calibrate
    /// both draft width and survival probability.
    fn draft_v2(&mut self, limit: usize, min_match: usize) -> Option<(&[i32], usize)> {
        const MAX_BACK: usize = 48;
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
                let cap = if matched >= 24 { limit } else { limit.min(6) };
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

/// Calibrated per-token survival probability for a `copy_v2` proposal based on backward match length and the slot's
/// observed per-verified-row acceptance EMA.
fn copy_v2_prob(matched: usize, ema: f32, ema_n: usize) -> f32 {
    let prior = if matched >= 24 {
        0.92
    } else if matched >= 16 {
        0.86
    } else if matched >= 12 {
        0.74
    } else {
        0.60
    };
    if ema_n >= 8 {
        (0.5 * prior + 0.5 * ema.clamp(0.30, 0.96)).clamp(0.35, 0.96)
    } else {
        prior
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

impl Scheduler {
    /// The cache entry whose tokens are the longest prefix of `prompt[..stable]`.
    fn best(&self, prompt: &[i32], stable: usize) -> Option<(u64, usize)> {
        self.entries.iter().filter(|(_, e)| e.tokens.len() <= stable && prompt[..e.tokens.len()] == e.tokens[..]).max_by_key(|(_, e)| e.tokens.len()).map(|(&id, e)| (id, e.tokens.len()))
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

    /// Rebuilds rank 0's disk prefix index by reading only the small headers of `*.kv` files (sorted by mtime
    /// ascending so true-LRU recency survives restarts).
    fn load_disk_index(&mut self, num_blocks: u32) {
        self.disk_entries.clear();
        self.disk_buckets.clear();
        let dir = deepseek_v41_mlx::kv_disk::disk_dir();
        let headers = deepseek_v41_mlx::kv_disk::scan_headers(&dir, num_blocks);
        let mut toks_sum = 0usize;
        let mut bytes_sum = 0u64;
        for h in headers {
            toks_sum += h.tokens.len();
            bytes_sum += h.file_bytes;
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

/// A long read in progress (boundary admission): the job, its slot, the stable tokens to read and their calls.
struct Reading {
    job: Job,
    slot: i32,
    st: Vec<i32>,
    widths: Vec<usize>,
    next: usize,
    off: usize,
    from: Option<u64>,
    start: usize,
    stable: usize,
    t0: Instant,
}

/// A job's stable part, the cache entry it starts from and how many tokens that holds (the entry's use stamped).
fn plan_read(sch: &mut Scheduler, job: &Job) -> (usize, Option<u64>, usize) {
    let stable = if job.one_call { 0 } else { job.stable.min(job.prompt.len().saturating_sub(1)) };
    let hit = if job.one_call { None } else { sch.best(&job.prompt, stable) };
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

/// 3-tier prefix lookup & restore:
/// 1. L1 Hot RAM (`sch.best`, 0 ms)
/// 2. L1.5 4x Cluster-Striped Parked RAM (`sch.best_striped_ram`, TB5 JACCL `all_gather`, zero SSD I/O)
/// 3. L2 Local/4x-Striped NVMe SSD (`sch.best_disk`, prefetched `Op::LoadDisk`)
fn plan_read_with_disk(
    eng: &mut Engine,
    workers: &mut Workers,
    group: Option<&Group>,
    sch: &mut Scheduler,
    job: &Job,
) -> Result<(usize, Option<u64>, usize), Exception> {
    let (stable, ram_from, ram_start) = plan_read(sch, job);
    if job.one_call {
        return Ok((stable, ram_from, ram_start));
    }
    let striped_hit = if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1) {
        sch.best_striped_ram(&job.prompt, stable)
    } else {
        None
    };
    let disk_hit = if deepseek_v41_mlx::kv_disk::enabled() {
        sch.best_disk(&job.prompt, stable)
    } else {
        None
    };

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
                    sch.entries.insert(id, Entry { tokens: job.prompt[..s_len].to_vec(), used: sch.clock, superseded: false });
                    log(&format!(
                        "kv-ram-stripe hit: promoted {} tokens (entry {} -> {}) via TB5 all_gather in {:.1} ms",
                        s_len,
                        from_s,
                        id,
                        t0.elapsed().as_secs_f64() * 1e3
                    ));
                    return Ok((stable, Some(id), s_len));
                }
            }
        }
    }

    let Some((hash, disk_len)) = disk_hit else {
        return Ok((stable, ram_from, ram_start));
    };
    if disk_len <= ram_start + 256 {
        return Ok((stable, ram_from, ram_start));
    }
    let Some(evicted) = sch.make_room_with_entries(disk_len, None) else {
        return Ok((stable, ram_from, ram_start));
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
        sch.entries.insert(id, Entry { tokens: job.prompt[..disk_len].to_vec(), used: sch.clock, superseded: false });
        log(&format!("kv-disk hit: restored {} tokens ({hash}) into entry {id} in {:.1} ms", disk_len, t0.elapsed().as_secs_f64() * 1e3));
        Ok((stable, Some(id), disk_len))
    } else {
        sch.remove_disk_entry(&hash);
        Ok((stable, ram_from, ram_start))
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
            let start = if j.one_call { 0 } else { sch.best(&j.prompt, stable).map_or(0, |(_, n)| n) };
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

/// The session after the stable part kept as a cache entry when it adds enough to be worth one and fits the cache.
fn keep_entry(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, sch: &mut Scheduler, job: &Job, from: Option<u64>, start: usize, stable: usize) -> Result<Option<u64>, Exception> {
    if stable < start + 256 {
        return Ok(None);
    }
    let Some(evicted) = sch.make_room_with_entries(stable, from) else { return Ok(None) };
    evict_entries(eng, workers, group, sch, evicted, None, None)?;
    if let Some(p) = from {
        if let Some(pe) = sch.entries.get_mut(&p) {
            pe.superseded = true;
        }
    }
    let id = sch.next_entry;
    sch.next_entry += 1;
    sch.entries.insert(id, Entry { tokens: job.prompt[..stable].to_vec(), used: sch.clock, superseded: false });
    Ok(Some(id))
}

/// Runs an admission op and turns its first token into a live request (a failed op fails the request and the server).
fn admitted(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, tokens: &Tokens, mut job: Job, slot: i32, op: &Op, start: usize, t: Instant, how: &str) -> Result<Request, Exception> {
    let out = match run(eng, workers, op, group) {
        Ok(o) => o,
        Err(e) => {
            let _ = job.events.send(Event::Failed(e.to_string()));
            return Err(e);
        }
    };
    log(&format!("admit slot {slot}: prompt {} tokens, {} from the cache, read {} {how}in {:.2} s", job.prompt.len(), start, job.prompt.len() - start, t.elapsed().as_secs_f64()));
    let copy_history = job.copy_history.take();
    let mut r = Request {
        split: ThinkSplit::new(job.thinking),
        job,
        slot,
        detok: Detok::default(),
        generated: 0,
        reasoning_tokens: 0,
        cached: start,
        held: String::new(),
        done: None,
        unindexed: Vec::new(),
        copy_history,
        copy_proposed: 0,
        copy_accepted: 0,
        copy_armed: false,
        copy_ema: 0.85,
        copy_verified_ema_n: 0,
        copy_streak: 0,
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
fn admit_now(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, sch: &mut Scheduler, tokens: &Tokens, job: Job, slot: i32, from: Option<u64>, start: usize, stable: usize) -> Result<Request, Exception> {
    let keep = keep_entry(eng, workers, group, sch, &job, from, start, stable)?;
    // with no entry to keep, the prompt is read in one call: the stable part and the opening apart cost a
    // decode-width call after the prompt-width one (~0.15-0.2 s on four Macs; short prompts: most of the
    // ~97 ms admissions of window 45)
    let (st_part, sfx) = if keep.is_some() { (job.prompt[start..stable].to_vec(), job.prompt[stable..].to_vec()) } else { (Vec::new(), job.prompt[start..].to_vec()) };
    let op = Op::Admit { slot, from, stable: st_part, suffix: sfx, keep, sampling: job.sampling };
    let req = admitted(eng, workers, group, tokens, job, slot, &op, start, Instant::now(), "")?;
    maybe_save_disk(eng, workers, group, sch, keep, stable, &req.job.prompt)?;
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
    let op = Op::ReadPart { slot: rd.slot, from: if rd.next == 0 { rd.from } else { None }, tokens: rd.st[rd.off..rd.off + w].to_vec(), widths: vec![w], last_defers: rd.next + 1 < rd.widths.len(), next };
    if let Err(e) = run(eng, workers, &op, group) {
        let _ = rd.job.events.send(Event::Failed(e.to_string()));
        return Err(e);
    }
    rd.off += w;
    rd.next += 1;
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
fn finish_read(eng: &mut Engine, workers: &mut Workers, group: Option<&Group>, sch: &mut Scheduler, tokens: &Tokens, rd: Reading) -> Result<Request, Exception> {
    let Reading { job, slot, from, start, stable, t0, widths, .. } = rd;
    sch.clock += 1;
    let keep = keep_entry(eng, workers, group, sch, &job, from, start, stable)?;
    let op = Op::Admit { slot, from: None, stable: Vec::new(), suffix: job.prompt[stable..].to_vec(), keep, sampling: job.sampling };
    let req = admitted(eng, workers, group, tokens, job, slot, &op, start, t0, &format!("in {} parts ", widths.len()))?;
    maybe_save_disk(eng, workers, group, sch, keep, stable, &req.job.prompt)?;
    Ok(req)
}

fn scheduler(eng: &mut Engine, workers: &mut Workers, jobs: Receiver<Job>, tokens: &Tokens, group: Option<&Group>) -> Result<(), Exception> {
    let n_slots = eng.slots();
    let mut sch = Scheduler {
        entries: HashMap::new(),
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
        sch.load_disk_index(eng.num_blocks());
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
    let mut copy_width = envu("DSV41_COPY_WIDTH", 8).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
    let mut group_copy_width = envu("DSV41_GROUP_COPY_WIDTH", 8).min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS - 1);
    let mut copy_min_match = envu("DSV41_COPY_MIN_MATCH", COPY_SHORT).clamp(COPY_SHORT, COPY_MATCH);
    let mut copy_v2 = std::env::var("DSV41_COPY_V2").map(|v| v != "0").unwrap_or(true);
    // short requests first (`DSV41_SHORT_FIRST=1` or the `short_first` switch; off by default until measured, 2026-11-30):
    // a waiting job with at most `short_max` tokens to read (`DSV41_SHORT_MAX`, 4,096) is admitted ahead of longer
    // waiting jobs, each of which goes next once passed `short_bypass` times (`DSV41_SHORT_BYPASS`, 4)
    let mut short_first = std::env::var("DSV41_SHORT_FIRST").map(|v| v != "0").unwrap_or(false);
    let mut short_max = envu("DSV41_SHORT_MAX", 4096);
    let mut short_bypass = envu("DSV41_SHORT_BYPASS", 4);
    let mut reading: Option<Reading> = None;
    let mut decode_budget = DecodeBudget::Steps(0);
    loop {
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
                    sch.load_disk_index(eng.num_blocks());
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
            } else if let Err(e) = run(eng, workers, &Op::Set { name: name.clone(), value }, group) {
                let _ = j.events.send(Event::Failed(e.to_string()));
                return Err(e);
            }
            log(&format!("switch {name} = {value} ({} requests live)", live.len()));
            let _ = j.events.send(Event::Done { finish: "set", prompt: 0, cached: 0, completion: 0, reasoning: 0 });
        }
        // admit while a slot is free, at most `admit_cap` between two steps while other streams are decoding (a burst
        // of new prompts otherwise holds every live stream for all their reads: Codex review, 2026-11-28)
        // A long read in progress (boundary admission): at each boundary between two of its parts, up to `bmax` short
        // jobs (at most `btail` tokens to read, anywhere in the queue) are admitted into free slots, then its next
        // part is read. In time-budgeted mode the final part proceeds directly to admission.
        if let Some(mut rd) = reading.take() {
            if decode_budget.exhausted(Instant::now()) {
                let mut n = 0usize;
                let mut i = 0usize;
                while (read_share_pct == 0 || rd.next < rd.widths.len()) && n < bmax && i < waiting.len() {
                    let Some(slot) = (0..n_slots as i32).find(|k| !live.iter().any(|r| r.slot == *k) && *k != rd.slot) else { break };
                    let (stable, from, start) = plan_read_with_disk(eng, workers, group, &mut sch, &waiting[i])?;
                    if waiting[i].prompt.len() - start > btail {
                        i += 1;
                        continue;
                    }
                    let job = waiting.remove(i).expect("a job");
                    let r = admit_now(eng, workers, group, &mut sch, tokens, job, slot, from, start, stable)?;
                    live.push(r);
                    n += 1;
                }
                if rd.next < rd.widths.len() {
                    let read_time = read_part(eng, workers, group, &mut rd)?;
                    decode_budget = DecodeBudget::after_read(Instant::now(), read_time, rd.next < rd.widths.len(), read_steps, read_share_pct);
                    reading = Some(rd);
                } else {
                    // the last part read: the request's admission (the cache entry, the opening and its first token)
                    let r = finish_read(eng, workers, group, &mut sch, tokens, rd)?;
                    live.push(r);
                }
            } else {
                reading = Some(rd);
            }
        } else {
            // admit while a slot is free, at most `admit_cap` between two steps while other streams are decoding (a
            // burst of new prompts otherwise holds every live stream for all their reads: Codex review, 2026-11-28)
            let mut admitted = 0usize;
            while live.len() < n_slots {
                if admit_cap > 0 && !live.is_empty() && admitted >= admit_cap {
                    break;
                }
                let pick = if short_first { pick_next(&sch, &mut waiting, short_max, short_bypass) } else { 0 };
                // Zero-stall async NVMe prefetch: when active users are decoding and the next waiting job hits NVMe,
                // start background parallel pread on all ranks and let active users run 1-2 decode steps (~0 ms pause).
                if !live.is_empty() && deepseek_v41_mlx::kv_disk::enabled() && deepseek_v41_mlx::kv_disk::prefetch_enabled() {
                    if let Some(peek) = waiting.get(pick) {
                        if !peek.one_call {
                            let stable_p = peek.stable.min(peek.prompt.len().saturating_sub(1));
                            let ram_len = sch.best(&peek.prompt, stable_p).map_or(0, |(_, n)| n);
                            let striped_len = if deepseek_v41_mlx::kv_disk::ram_stripe_enabled() && group.is_some_and(|g| g.size() > 1) {
                                sch.best_striped_ram(&peek.prompt, stable_p).map_or(0, |(_, n)| n)
                            } else {
                                0
                            };
                            if let Some((hash, disk_len)) = sch.best_disk(&peek.prompt, stable_p) {
                                if disk_len > ram_len.max(striped_len) + 256 && !eng.is_disk_prefetched(&hash) {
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
                let slot = (0..n_slots as i32).find(|k| !live.iter().any(|r| r.slot == *k)).expect("a free slot");
                let (stable, from, start) = plan_read_with_disk(eng, workers, group, &mut sch, &job)?;
                if boundary && !job.one_call && stable > start && stable - start > long_read {
                    // a long read: its stable part in parts, the first one now (it copies the cache entry it starts
                    // from before anything else can evict it)
                    let st = job.prompt[start..stable].to_vec();
                    let chunk = if read_chunk_tokens > 0 && live.iter().any(|r| r.done.is_none()) {
                        read_chunk_tokens.max(2048)
                    } else {
                        deepseek_v41_mlx::serve::prompt_chunk()
                    };
                    let widths = deepseek_v41_mlx::model::prompt_call_widths(st.len(), chunk);
                    let mut rd = Reading { job, slot, st, widths, next: 0, off: 0, from, start, stable, t0: Instant::now() };
                    let read_time = read_part(eng, workers, group, &mut rd)?;
                    decode_budget = DecodeBudget::after_read(Instant::now(), read_time, rd.next < rd.widths.len(), read_steps, read_share_pct);
                    reading = Some(rd);
                    break;
                }
                let r = admit_now(eng, workers, group, &mut sch, tokens, job, slot, from, start, stable)?;
                live.push(r);
            }
        }
        // end the requests that are done
        let mut k = 0;
        while k < live.len() {
            if live[k].done.is_some() {
                let mut r = live.remove(k);
                run(eng, workers, &Op::Free { slot: r.slot }, group)?;
                if r.copy_proposed > 0 {
                    log(&format!("copy drafts for slot {}: {}/{} accepted", r.slot, r.copy_accepted, r.copy_proposed));
                }
                let (reasoning, content) = r.split.finish();
                let content = if r.job.stop.is_empty() { content } else { std::mem::take(&mut r.held) + &content };
                if !reasoning.is_empty() || !content.is_empty() {
                    let _ = r.job.events.send(Event::Delta { reasoning, content });
                }
                let finish = r.done.unwrap_or("stop");
                let _ = r.job.events.send(Event::Done { finish, prompt: r.job.prompt.len(), cached: r.cached, completion: r.generated + usize::from(finish == "stop"), reasoning: r.reasoning_tokens });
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
        // one step for every live request
        let slots: Vec<i32> = live.iter().map(|r| r.slot).collect();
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
            let r = &mut live[0];
            let history = r.copy_history.get_or_insert_with(|| CopyHistory::from_tokens(&r.job.prompt, r.unindexed.drain(..)));
            let limit = copy_width.min(r.job.max_tokens.saturating_sub(r.generated + 1));
            let long_prompt = r.job.prompt.len() > 32_768;
            let eff_min = if !r.copy_armed {
                COPY_MATCH
            } else if copy_v2 && long_prompt && r.copy_streak < 2 {
                copy_min_match.max(10)
            } else {
                copy_min_match
            };
            let matched_draft = if copy_v2 {
                history.draft_v2(limit, eff_min).map(|(d, _)| d)
            } else {
                history.draft_min(limit, eff_min)
            };
            if let Some(drafts) = matched_draft {
                op = Op::CopyStep { slot: r.slot, drafts: drafts.to_vec() };
                r.copy_proposed += drafts.len();
            }
        } else if group_copy_width > 0 && n_live >= 2 && n_live <= deepseek_v41_mlx::serve::group_max().min(deepseek_v41_mlx::policy::MAX_GROUP_ROWS) {
            let mut copies: Vec<Vec<i32>> = Vec::with_capacity(n_live);
            let mut probs: Vec<f32> = Vec::with_capacity(n_live);
            let mut any = false;
            group_copy_slots.reserve(n_live);
            for r in &mut live {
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
                    if let Some((drafts, mlen)) = history.draft_v2(limit, eff_min) {
                        let p = copy_v2_prob(mlen, r.copy_ema, r.copy_verified_ema_n);
                        copies.push(drafts.to_vec());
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
        let out = run(eng, workers, &op, group)?;
        if matches!(op, Op::CopyStep { .. }) {
            let acc = out.first().map_or(0, |(_, t)| t.len().saturating_sub(1));
            let proposed = match &op { Op::CopyStep { drafts, .. } => drafts.len(), _ => 0 };
            live[0].copy_accepted += acc;
            if proposed > 0 {
                let rate = acc as f32 / proposed as f32;
                live[0].copy_ema = live[0].copy_ema * 0.8 + rate * 0.2;
                live[0].copy_verified_ema_n += proposed;
            }
            if acc >= 2 {
                live[0].copy_armed = true;
                live[0].copy_streak += 1;
            } else if acc == 0 {
                live[0].copy_armed = false;
                live[0].copy_streak = 0;
            }
        } else if matches!(op, Op::GroupCopyStep { .. }) {
            for (k, (_, t)) in out.iter().enumerate() {
                if group_copy_slots.get(k).copied().unwrap_or(false) {
                    let acc = t.len().saturating_sub(1);
                    let ver = eng.last_verified.get(k).copied().unwrap_or(0);
                    if copy_v2 {
                        live[k].copy_proposed += ver;
                    }
                    live[k].copy_accepted += acc;
                    if ver > 0 {
                        let rate = acc as f32 / ver as f32;
                        live[k].copy_ema = live[k].copy_ema * 0.8 + rate * 0.2;
                        live[k].copy_verified_ema_n += ver;
                    }
                    if acc >= 2 {
                        live[k].copy_armed = true;
                        live[k].copy_streak += 1;
                    } else if acc == 0 {
                        live[k].copy_armed = false;
                        live[k].copy_streak = 0;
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

struct Front {
    tpl: Template,
    tokens: Arc<Tokens>,
    key: Option<String>,
    name: String,
    jobs: std::sync::Mutex<Sender<Job>>,
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_request(c: &mut TcpStream) -> std::io::Result<HttpRequest> {
    let mut r = BufReader::new(c.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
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
    Ok(HttpRequest { method, path, headers, body })
}

fn respond(c: &mut TcpStream, status: u16, body: &Value) {
    let b = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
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
        "short_bypass", "moe_tops", "group_stats", "group_row_tie", "group_row_cap",
        "group_policy_v2", "moe_mapped", "dec_dense", "idx_nax", "attn_wide", "attn_fewest",
        "markov_sharded", "skip_draft_sync", "engram_decode_share", "engram_ram",
        "spec_ratio", "draft_temp_pm", "copy_prob_pm",
        "wo_a_nax16", "draft_wo_a_tile", "head_nax", "gate_rows", "dec_few_splits",
        "k4_max_rows", "no_kv16", "pend_trim", "ratio_fused", "markov_fused",
        "wq_b_nax", "in_proj_nax", "ced_extra",
        "skip_stable_logits", "group_len_4", "copy_v2", "cache_prune",
        "kv_disk", "kv_disk_flush", "kv_disk_nocache_read", "cache_budget",
        "kv_disk_mb", "kv_disk_gb", "kv_disk_striped",
        "kv_ram_stripe", "kv_ram_stripe_mb",
        "kv_disk_threads", "kv_disk_prefetch", "kv_disk_evict_save",
        "wo_b_nax", "moe_no_post", "moe_dedup", "topk_whole_bpt",
        "engram_wkv_nax", "main_proj_nax", "prompt_groups_min",
        "shared_nax", "idx_shared", "hc_stage_v2", "wq_b_sk", "head_sk", "draft_head_fp8",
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
        ("GET", "/health") => respond(&mut c, 200, &json!({"status": "ok"})),
        // `loaded` and `machine.joined`: what the endpoint's gateway reads to call a backend usable
        ("GET", "/v1/models") => respond(&mut c, 200, &json!({"object": "list", "data": [{"id": front.name, "object": "model", "created": now_s(), "owned_by": "ominix", "loaded": true}], "machine": {"joined": true}})),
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
            let job = Job { prompt: Vec::new(), stable: 0, sampling: Sampling::greedy(), max_tokens: 0, thinking: false, stop: Vec::new(), events: tx, one_call: false, ignore_eos: false, set: Some((name.to_string(), value)), need: None, passed: 0, copy_history: None };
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

/// A chat or text completion: the prompt's tokens to the scheduler, its events back to the client.
fn generate(c: &mut TcpStream, front: &Front, body: &Value, chat: bool) -> Result<(), String> {
    let (prompt, stable, thinking) = if chat {
        let (thinking, effort) = thinking_of(body);
        let req = ChatRequest { messages: body.get("messages").cloned().ok_or("messages is required")?, tools: body.get("tools").cloned(), thinking, effort };
        let r = front.tpl.render(&req)?;
        let ids = front.tokens.encode(&r.text)?;
        let st = front.tokens.encode(&r.stable)?;
        let stable = if st.len() <= ids.len() && ids[..st.len()] == st[..] { st.len() } else { 0 };
        (ids, stable, thinking)
    } else {
        let p = body.get("prompt").ok_or("prompt is required")?;
        let ids = match p {
            Value::String(s) => front.tokens.encode(s)?,
            Value::Array(a) if a.iter().all(|x| x.is_i64()) => a.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect(),
            Value::Array(a) if a.len() == 1 && a[0].is_string() => front.tokens.encode(a[0].as_str().unwrap_or(""))?,
            _ => return Err("prompt: a string or a list of token ids".into()),
        };
        let stable = ids.len();
        (ids, stable, false)
    };
    if prompt.is_empty() {
        return Err("an empty prompt".into());
    }
    let max_tokens = body.get("max_completion_tokens").or_else(|| body.get("max_tokens")).and_then(|v| v.as_u64()).unwrap_or(16_384).max(1) as usize;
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
    let ignore_eos = body.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    // Pre-build prompt suffix index on the HTTP handler thread (off the GPU scheduler loop) so admits never stall decode.
    let copy_history = Some(CopyHistory::from_tokens(&prompt, std::iter::empty()));
    let job = Job { prompt, stable, sampling: Sampling { temperature: temperature.max(0.0), seed }, max_tokens, thinking, stop, events: tx, one_call, ignore_eos, set: None, need: None, passed: 0, copy_history };
    front.jobs.lock().map_err(|_| "the scheduler is gone")?.send(job).map_err(|_| "the scheduler is gone")?;
    let id = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now_s();
    let usage = |prompt: usize, cached: usize, completion: usize, reasoning: usize| {
        json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
               "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens_details": {"reasoning_tokens": reasoning}})
    };
    if stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if c.write_all(head.as_bytes()).is_err() {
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
            return Ok(());
        }
        for ev in rx {
            match ev {
                Event::Delta { reasoning, content } => {
                    if !reasoning.is_empty() && chat && !sse(c, &chunk(json!({"reasoning_content": reasoning}), Value::Null)) {
                        return Ok(());
                    }
                    if !content.is_empty() && !sse(c, &chunk(json!({"content": content}), Value::Null)) {
                        return Ok(());
                    }
                }
                Event::Done { finish, prompt, cached, completion, reasoning } => {
                    sse(c, &chunk(json!({}), json!(finish)));
                    if usage_chunk {
                        sse(c, &json!({"id": id, "object": if chat { "chat.completion.chunk" } else { "text_completion" }, "created": created, "model": model, "choices": [], "usage": usage(prompt, cached, completion, reasoning)}));
                    }
                    let _ = c.write_all(b"data: [DONE]\n\n");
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
            Event::Done { finish, prompt, cached, completion, reasoning } => {
                let u = usage(prompt, cached, completion, reasoning);
                let v = if chat {
                    let mut msg = json!({"role": "assistant", "content": content_text});
                    if !reasoning_text.is_empty() {
                        msg["reasoning_content"] = json!(reasoning_text);
                    }
                    json!({"id": id, "object": "chat.completion", "created": created, "model": model, "system_fingerprint": "ominix-dsv41", "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": u})
                } else {
                    json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": content_text, "finish_reason": finish}], "usage": u})
                };
                respond(c, 200, &v);
                return Ok(());
            }
            Event::Failed(e) => return Err(e),
        }
    }
    Err("the scheduler dropped the request".into())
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
    let mut eng = Engine::new(&model, num("--slots", 8) as i32)?;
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
    let key = val("--key-file").map(|f| std::fs::read_to_string(&f).map(|s| s.trim().to_string()).unwrap_or_else(|_| panic!("the key file")));
    // `DSV41_SERVE_NO_WARM=1` (a lab switch): serve without the warm-up
    if std::env::var("DSV41_SERVE_NO_WARM").is_err() {
        run(&mut eng, &mut workers, &Op::Warm, group.as_ref())?;
    }
    let (tx, rx) = mpsc::channel::<Job>();
    let front = Arc::new(Front { tpl: Template::new().map_err(Exception::custom)?, tokens: tokens.clone(), key, name: val("--name").unwrap_or_else(|| "deepseek-v4.1".into()), jobs: std::sync::Mutex::new(tx) });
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
    let r = scheduler(&mut eng, &mut workers, rx, &tokens, group.as_ref());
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
        use deepseek_v41_mlx::serve::Op;
        let op = Op::ReadPart { slot: 3, from: Some(7), tokens: vec![1, 2, 3], widths: vec![3], last_defers: true, next: vec![4, 5] };
        match Op::from_line(op.to_line().trim()) {
            Ok(Op::ReadPart { slot, from, tokens, widths, last_defers, next }) => assert_eq!((slot, from, tokens, widths, last_defers, next), (3, Some(7), vec![1, 2, 3], vec![3], true, vec![4, 5])),
            other => panic!("not the same op back: {other:?}"),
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
        super::Job { prompt, stable, sampling: deepseek_v41_mlx::model::Sampling::greedy(), max_tokens: 1, thinking: false, stop: Vec::new(), events: tx, one_call: false, ignore_eos: false, set: None, need: None, passed: 0, copy_history: None }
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
            "skip_stable_logits", "group_len_4", "copy_v2", "cache_prune",
            "kv_disk", "kv_disk_flush", "kv_disk_nocache_read", "cache_budget",
            "wo_b_nax", "moe_no_post", "moe_dedup", "topk_whole_bpt",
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
            "wo_b_nax", "moe_no_post", "moe_dedup", "topk_whole_bpt",
        ] {
            assert!(deepseek_v41_mlx::serve::set_switch(name, 1), "{name} missing from serve::set_switch");
            assert!(super::is_known_switch(name), "{name} missing from /x/set allowlist");
        }
        // Keep defaults aligned after probing switches
        let _ = deepseek_v41_mlx::serve::set_switch("kv_disk_striped", 1);
        let _ = deepseek_v41_mlx::serve::set_switch("kv_ram_stripe", 1);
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
}
