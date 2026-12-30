//! Serving: the operations rank 0's scheduler decides and every rank applies in the same order, so the ranks make
//! the same model calls (their cross-Mac sums meet) and hold the same sessions and the same prefix cache.
//!
//! A request's prompt is read in two parts: its stable part (the conversation up to the assistant's opening, what
//! the next request of the same conversation starts with) and the opening. The session after the stable part is kept
//! as a cache entry (a clone: MLX arrays are shared, nothing is copied), and a later prompt that starts with an
//! entry's tokens reads only the rest.
//!
//! Decoding: one active request takes DSpark rounds (draft, verify, the longest accepted prefix); several take one
//! batched step together (`step_block` with a token each, which also commits each session's main rows, so its drafter
//! stays current for when it is alone again).

use std::collections::HashMap;

use mlx_rs::{error::Exception, ops::indexing::IndexOp};
use serde_json::{json, Value};

use crate::{
    dist::Group,
    model::{Batch, RankModel, RoundPolicy, Sampling, Session},
    vision::{VisionEmbeds, IMAGE_TOKEN_ID},
};

/// `DSV41_SERVE_TIME=1`: admissions timed by part (the stable part waited for) on stderr.
fn timed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSV41_SERVE_TIME").is_ok())
}

/// A step that took over 60 ms (`DSV41_SERVE_TIME=1`), on stderr.
fn slow_step(t: std::time::Instant, sessions: usize, tokens: usize) {
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if timed() && ms > 60.0 {
        eprintln!("[serve-time] slow step: {sessions} sessions, {tokens} tokens in {ms:.0} ms");
    }
}

/// Partial-prefix SWA Bounded Replay slice specification attached to `Op::Admit`, `Op::ReadPart`, or `Op::WarmPrefix`:
/// slices a longer cached `Session` back to `pos` (aligned to `kv_ratio_lcm`, e.g. even), keeping global CSA2
/// compressed KV + index keys up to `pos / ratio` and rebuilding exact Engram history from `prev` (the <= 3 tokens
/// immediately preceding `pos`). The caller must then feed at least `window` (128) tokens to reconstruct all 40 SWA rings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceAt {
    pub pos: i32,
    pub prev: Vec<i32>,
}

/// One operation of the serving loop.
#[derive(Clone, Debug)]
pub enum Op {
    /// A request's prompt into `slot`: the cache entry `from` (a session that read a prefix of the prompt, optionally
    /// sliced back via `slice` for partial-prefix SWA Bounded Replay) or a fresh session reads `stable` (the rest of
    /// the prompt's stable part); that session is kept as cache entry `keep`; it reads `suffix` and samples the first token.
    /// Optional `vision` carries precomputed BF16 vision embeddings `[N_img, 5120]` covering `stable` then `suffix`.
    Admit { slot: i32, from: Option<u64>, slice: Option<SliceAt>, stable: Vec<i32>, suffix: Vec<i32>, keep: Option<u64>, sampling: Sampling, vision: Option<VisionEmbeds> },
    /// Boundary admission: a run of a long read's calls (`widths`, as `model::prompt_call_widths` gave them for the
    /// whole stable part) into `slot`'s pending session, started from cache entry `from` (or fresh, optionally sliced
    /// via `slice`) at the first part; `last_defers` when the read's last call is still to come; `next`: the next
    /// part's first call, whose Engram rows are read behind this part's last call for it. The `Admit` that follows
    /// (no stable tokens) resumes the session.
    /// Optional `vision` carries precomputed BF16 vision embeddings for any `IMAGE_TOKEN_ID` tokens inside `tokens`.
    ReadPart { slot: i32, from: Option<u64>, slice: Option<SliceAt>, tokens: Vec<i32>, widths: Vec<usize>, last_defers: bool, next: Vec<i32>, vision: Option<VisionEmbeds> },
    /// One decode step for these slots: a DSpark round for a slot alone (with the drafter loaded), else one batched
    /// step.
    Step { slots: Vec<i32> },
    /// Verify a prompt-lookup proposal for one live slot. Rank 0 sends the same tokens to every rank.
    CopyStep { slot: i32, drafts: Vec<i32> },
    /// A group round with optional per-slot prompt-lookup copy proposals (`copies[k]` non-empty skips DSpark stage
    /// drafting for slot `k`; empty entries still join `draft_many`; optional `probs[k]` gives slot `k`'s calibrated
    /// copy survival probability).
    GroupCopyStep { slots: Vec<i32>, copies: Vec<Vec<i32>>, probs: Vec<f32> },
    /// The request in `slot` ended.
    Free { slot: i32 },
    /// Cache entry `entry` is dropped.
    Evict { entry: u64 },
    /// Persist RAM cache entry `entry` asynchronously to local NVMe under content hash `hash`.
    SaveDisk { entry: u64, hash: String },
    /// Load local NVMe snapshot `hash` into RAM cache slot `entry` iff every rank holds the valid file.
    LoadDisk { entry: u64, hash: String },
    /// Begin non-blocking background NVMe read of snapshot `hash` into host RAM while active sessions decode.
    PrefetchDisk { hash: String },
    /// Cluster-synchronized NVMe eviction: delete the exact `hashes` on every rank in FIFO order after prior saves.
    EvictDisk { hashes: Vec<String> },
    /// Demote L1 RAM cache `entry` into L1.5 4x cluster-striped host RAM (keeps only 1/world bytes, frees 75% RAM).
    DemoteRam { entry: u64 },
    /// Reconstruct L1.5 striped RAM entry `from` across all ranks via TB5 JACCL `all_gather` into L1 cache slot `to`.
    PromoteRam { from: u64, to: u64 },
    /// Drop evicted L1.5 striped RAM entries across all ranks in lockstep.
    EvictStripedRam { entries: Vec<u64> },
    /// ADR 0006: Pull a prefix's KV stripe(s) in parallel from the peer TP pair over idle TB5 links
    /// (`ms003 <- ms001`, `ms004 <- ms002`), reconstruct via intra-pair `all_gather`, and install into L1 `entry`.
    LoadPeer { entry: u64, hash: String, expected_epoch: u64 },
    /// Pre-warm a shared prefix into L1 KV cache entry `keep` without consuming a decode slot or sampling a token
    /// (`POST /v1/responses` `generate: false` warm-up and single-flight shared-prefix coalescing).
    WarmPrefix { from: Option<u64>, slice: Option<SliceAt>, tokens: Vec<i32>, keep: u64, vision: Option<VisionEmbeds> },
    /// LMKDN EdgeDecode hydration: decode canonical `LMKDN001` wire frames (base64) directly into MLX
    /// unified-memory KV cache buffers on every TP rank and install the assembled `Session` at `entry`.
    ImportKdn { entry: u64, frames_b64: Vec<String>, history: [i64; 3] },
    /// The shapes a server meets compiled before it serves (prompt widths with and without row groups, the drafter's
    /// verify widths, batched steps of every width).
    Warm,
    /// A runtime switch set on every rank at this op boundary (`set_switch`; the server's `POST /x/set`), so one
    /// server start can alternate settings for an A/B.
    Set { name: String, value: i64 },
    Quit,
}

impl Op {
    /// One JSON line (the control channel's message).
    pub fn to_line(&self) -> String {
        let attach_vision = |o: &mut Value, vision: &Option<VisionEmbeds>| {
            if let Some(vis) = vision {
                o["vision_rows"] = json!(vis.rows);
                o["vision_dim"] = json!(vis.dim);
                o["vision_bf16"] = json!(vis.to_base64());
            }
        };
        let mut v = match self {
            Op::Admit { slot, from, slice, stable, suffix, keep, sampling, vision } => {
                let mut o = json!({"op": "admit", "slot": slot, "from": from, "stable": stable, "suffix": suffix, "keep": keep, "t": sampling.temperature, "seed": sampling.seed});
                if let Some(sl) = slice {
                    o["slice_pos"] = json!(sl.pos);
                    o["slice_prev"] = json!(sl.prev);
                }
                attach_vision(&mut o, vision);
                o
            }
            Op::ReadPart { slot, from, slice, tokens, widths, last_defers, next, vision } => {
                let mut o = json!({"op": "read_part", "slot": slot, "from": from, "tokens": tokens, "widths": widths, "last_defers": last_defers, "next": next});
                if let Some(sl) = slice {
                    o["slice_pos"] = json!(sl.pos);
                    o["slice_prev"] = json!(sl.prev);
                }
                attach_vision(&mut o, vision);
                o
            }
            Op::Step { slots } => json!({"op": "step", "slots": slots}),
            Op::CopyStep { slot, drafts } => json!({"op": "copy_step", "slot": slot, "drafts": drafts}),
            Op::GroupCopyStep { slots, copies, probs } => {
                if probs.is_empty() {
                    json!({"op": "group_copy_step", "slots": slots, "copies": copies})
                } else {
                    json!({"op": "group_copy_step", "slots": slots, "copies": copies, "probs": probs})
                }
            }
            Op::Free { slot } => json!({"op": "free", "slot": slot}),
            Op::Evict { entry } => json!({"op": "evict", "entry": entry}),
            Op::SaveDisk { entry, hash } => json!({"op": "save_disk", "entry": entry, "hash": hash}),
            Op::LoadDisk { entry, hash } => json!({"op": "load_disk", "entry": entry, "hash": hash}),
            Op::PrefetchDisk { hash } => json!({"op": "prefetch_disk", "hash": hash}),
            Op::EvictDisk { hashes } => json!({"op": "evict_disk", "hashes": hashes}),
            Op::DemoteRam { entry } => json!({"op": "demote_ram", "entry": entry}),
            Op::PromoteRam { from, to } => json!({"op": "promote_ram", "from": from, "to": to}),
            Op::EvictStripedRam { entries } => json!({"op": "evict_striped_ram", "entries": entries}),
            Op::LoadPeer { entry, hash, expected_epoch } => {
                json!({"op": "load_peer", "entry": entry, "hash": hash, "expected_epoch": expected_epoch})
            }
            Op::WarmPrefix { from, slice, tokens, keep, vision } => {
                let mut o = json!({"op": "warm_prefix", "from": from, "tokens": tokens, "keep": keep});
                if let Some(sl) = slice {
                    o["slice_pos"] = json!(sl.pos);
                    o["slice_prev"] = json!(sl.prev);
                }
                attach_vision(&mut o, vision);
                o
            }
            Op::ImportKdn { entry, frames_b64, history } => {
                json!({"op": "import_kdn", "entry": entry, "frames_b64": frames_b64, "history": history})
            }
            Op::Warm => json!({"op": "warm"}),
            Op::Set { name, value } => json!({"op": "set", "name": name, "value": value}),
            Op::Quit => json!({"op": "quit"}),
        };
        let _ = &mut v;
        let mut s = v.to_string();
        s.push('\n');
        s
    }

    pub fn from_line(line: &str) -> Result<Op, String> {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("a control line: {e}"))?;
        let ints = |k: &str| -> Result<Vec<i32>, String> {
            v[k].as_array().ok_or(format!("{k}: not a list"))?.iter().map(|x| x.as_i64().map(|x| x as i32).ok_or(format!("{k}: not an int"))).collect()
        };
        let int = |k: &str| v[k].as_i64().map(|x| x as i32).ok_or(format!("{k}: not an int"));
        let slice = || -> Result<Option<SliceAt>, String> {
            match v["slice_pos"].as_i64() {
                Some(p) => {
                    let prev = if v["slice_prev"].is_array() { ints("slice_prev")? } else { Vec::new() };
                    Ok(Some(SliceAt { pos: p as i32, prev }))
                }
                None => Ok(None),
            }
        };
        let vision = || -> Result<Option<VisionEmbeds>, String> {
            match v["vision_bf16"].as_str() {
                Some(b64) => {
                    let rows = v["vision_rows"].as_u64().ok_or("vision_rows: not an int")? as usize;
                    let dim = v["vision_dim"].as_u64().ok_or("vision_dim: not an int")? as usize;
                    Ok(Some(VisionEmbeds::from_base64(rows, dim, b64)?))
                }
                None => Ok(None),
            }
        };
        Ok(match v["op"].as_str().unwrap_or("") {
            "admit" => Op::Admit {
                slot: int("slot")?,
                from: v["from"].as_u64(),
                slice: slice()?,
                stable: ints("stable")?,
                suffix: ints("suffix")?,
                keep: v["keep"].as_u64(),
                sampling: Sampling { temperature: v["t"].as_f64().unwrap_or(0.0) as f32, seed: v["seed"].as_u64().unwrap_or(0) },
                vision: vision()?,
            },
            "read_part" => Op::ReadPart {
                slot: int("slot")?,
                from: v["from"].as_u64(),
                slice: slice()?,
                tokens: ints("tokens")?,
                widths: v["widths"].as_array().ok_or("widths: not a list")?.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or("widths: not an int")).collect::<Result<_, _>>()?,
                last_defers: v["last_defers"].as_bool().unwrap_or(false),
                next: if v["next"].is_array() { ints("next")? } else { Vec::new() },
                vision: vision()?,
            },
            "step" => Op::Step { slots: ints("slots")? },
            "copy_step" => Op::CopyStep { slot: int("slot")?, drafts: ints("drafts")? },
            "group_copy_step" => {
                let slots = ints("slots")?;
                let copies: Vec<Vec<i32>> = v["copies"]
                    .as_array()
                    .ok_or("copies: not a list")?
                    .iter()
                    .map(|row| {
                        row.as_array()
                            .ok_or("copies row: not a list".to_string())?
                            .iter()
                            .map(|x| x.as_i64().map(|x| x as i32).ok_or("copies elem: not an int".to_string()))
                            .collect()
                    })
                    .collect::<Result<_, _>>()?;
                let probs: Vec<f32> = v["probs"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect())
                    .unwrap_or_default();
                Op::GroupCopyStep { slots, copies, probs }
            }
            "free" => Op::Free { slot: int("slot")? },
            "evict" => Op::Evict { entry: v["entry"].as_u64().ok_or("entry")? },
            "save_disk" => Op::SaveDisk {
                entry: v["entry"].as_u64().ok_or("entry")?,
                hash: v["hash"].as_str().ok_or("hash")?.to_string(),
            },
            "load_disk" => Op::LoadDisk {
                entry: v["entry"].as_u64().ok_or("entry")?,
                hash: v["hash"].as_str().ok_or("hash")?.to_string(),
            },
            "prefetch_disk" => Op::PrefetchDisk {
                hash: v["hash"].as_str().ok_or("hash")?.to_string(),
            },
            "evict_disk" => Op::EvictDisk {
                hashes: v["hashes"]
                    .as_array()
                    .ok_or("hashes: not a list")?
                    .iter()
                    .map(|x| x.as_str().map(str::to_string).ok_or("hashes: not a string".to_string()))
                    .collect::<Result<_, _>>()?,
            },
            "demote_ram" => Op::DemoteRam { entry: v["entry"].as_u64().ok_or("entry")? },
            "promote_ram" => Op::PromoteRam {
                from: v["from"].as_u64().ok_or("from")?,
                to: v["to"].as_u64().ok_or("to")?,
            },
            "evict_striped_ram" => Op::EvictStripedRam {
                entries: v["entries"]
                    .as_array()
                    .ok_or("entries: not a list")?
                    .iter()
                    .map(|x| x.as_u64().ok_or("entries: not a u64".to_string()))
                    .collect::<Result<_, _>>()?,
            },
            "load_peer" => Op::LoadPeer {
                entry: v["entry"].as_u64().ok_or("entry")?,
                hash: v["hash"].as_str().ok_or("hash")?.to_string(),
                expected_epoch: v["expected_epoch"].as_u64().unwrap_or(0),
            },
            "warm_prefix" => Op::WarmPrefix {
                from: v["from"].as_u64(),
                slice: slice()?,
                tokens: ints("tokens")?,
                keep: v["keep"].as_u64().ok_or("keep")?,
                vision: vision()?,
            },
            "import_kdn" => {
                let frames_b64: Vec<String> = v["frames_b64"]
                    .as_array()
                    .ok_or("frames_b64: not a list")?
                    .iter()
                    .map(|x| x.as_str().map(str::to_string).ok_or_else(|| "frames_b64: not a string".to_string()))
                    .collect::<Result<_, _>>()?;
                let h_arr = v["history"].as_array().ok_or("history: not a list")?;
                if h_arr.len() != 3 {
                    return Err("history: expected 3 ints".into());
                }
                let history = [
                    h_arr[0].as_i64().ok_or("history[0]: not an int")?,
                    h_arr[1].as_i64().ok_or("history[1]: not an int")?,
                    h_arr[2].as_i64().ok_or("history[2]: not an int")?,
                ];
                Op::ImportKdn {
                    entry: v["entry"].as_u64().ok_or("entry")?,
                    frames_b64,
                    history,
                }
            }
            "warm" => Op::Warm,
            "set" => Op::Set { name: v["name"].as_str().ok_or("name")?.to_string(), value: v["value"].as_i64().ok_or("value")? },
            "quit" => Op::Quit,
            other => return Err(format!("unknown op {other:?}")),
        })
    }
}

struct Live {
    last: i32,
    sampling: Sampling,
    /// When the request's decoding began and how many tokens its rounds committed (`DSV41_SERVE_TIME=1` logs them).
    since: std::time::Instant,
    committed: usize,
    /// This request's round policy: its own drafting record (a run of short or hard requests must not stop the
    /// next one's drafting: windows 40 and 44 decoded a lone stream at 85-90 tok/s against 121 when the shared record
    /// had turned drafting off), the machine's verify-cost model copied in, and back when it ends.
    pol: RoundPolicy,
    rounds: u32,
    /// `pol.drafted` when the request began: the shared draft-time average comes with it (a request's first draft is
    /// often slow, and seeding a fresh average with it made the policy skip 192 of 256 rounds: window 46, 85 tok/s).
    drafted0: u64,
}

/// A rank's serving state: the batch's slots and their sessions, and the prefix cache.
pub struct Engine<'m> {
    model: &'m RankModel,
    batch: Batch,
    sessions: Vec<Option<Session>>,
    live: Vec<Option<Live>>,
    cache: HashMap<u64, Session>,
    /// Long reads in progress (boundary admission): the slot's session between its `ReadPart`s and its `Admit`.
    reading: HashMap<i32, Session>,
    /// The Engram rows of a long read's next part's first call, read behind its part before.
    prefetched: HashMap<i32, Vec<crate::engram::RawRows>>,
    /// The machine's verify-cost model (a request's policy starts from it and hands it back).
    pub pol: RoundPolicy,
    /// Group rounds' policy (`DSV41_GROUP_ROUNDS=1`): the group verify's cost by sessions and rows, and one drafting
    /// record for whichever sessions decode together (mlx-serve keeps one a model).
    pub gpol: RoundPolicy,
    /// Verified draft counts per slot from the most recent `GroupCopyStep` / group round (for accurate copy stats).
    pub last_verified: Vec<usize>,
    /// Lazy background L2 NVMe KV writer (`kv_disk.rs`).
    disk_writer: Option<crate::kv_disk::DiskWriter>,
    /// Lazy background L2 NVMe KV prefetcher (`kv_disk.rs`) for zero-stall async restores.
    disk_prefetcher: Option<crate::kv_disk::DiskPrefetcher>,
    /// L1.5 4x cluster-striped parked host-RAM KV pool (`kv_ram_stripe=1`, 1/world bytes per Mac).
    striped_ram: HashMap<u64, crate::kv_disk::StripedRamEntry>,
    /// ADR 0006: Shared lock-free L1.5/L2 pool served to peer TP pairs over idle TB5 links.
    peer_pool: std::sync::Arc<crate::kv_peer::PeerKvPool>,
    /// Optional background TB5 TCP listener (`DSV41_KV_PEER_LISTEN`) serving `peer_pool` on idle CPUs.
    #[allow(dead_code)]
    peer_server: Option<crate::kv_peer::KvPeerServer>,
}

/// Whether several sessions decoding together take DSpark group rounds (`RankModel::dspark_group_round`: one stage
/// pass drafts for all, one verify) instead of plain batched steps (`DSV41_GROUP_ROUNDS=1`; every rank must agree).
fn group_rounds() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match GROUP_ROUNDS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            // on by default since 2026-11-29 (same texts as the endpoint: 6 x 57K 291 against its 297, 4 x 57K 244
            // against 251; plain batched steps ~3% lower); `DSV41_GROUP_ROUNDS=0` or the `group_rounds` switch: plain
            let on = std::env::var("DSV41_GROUP_ROUNDS").map(|v| v != "0").unwrap_or(true);
            GROUP_ROUNDS.store(on as u8, Relaxed);
            on
        }
    }
}

/// `group_rounds`' setting once read (2: not read yet) and `group_max`'s (0: not read yet); `Op::Set` changes them.
static GROUP_ROUNDS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
static GROUP_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The runtime switches `Op::Set` takes: `group_rounds` (0/1), `group_max` (1 to 16 sessions), `engram_gcd` (0/1:
/// decode-time Engram misses on GCD's pool or on threads). Every rank applies the same op at the same boundary, so
/// the ranks agree. False for a name it does not know.
/// Group rounds run since the start (the policy line every 100 and the `group_stats` snapshot read it).
static GROUP_ROUNDS_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_switch(name: &str, value: i64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match name {
        "group_rounds" => GROUP_ROUNDS.store((value != 0) as u8, Relaxed),
        "group_max" => GROUP_MAX.store(value.clamp(1, 16) as usize, Relaxed),
        "engram_gcd" => crate::engram_store::set_gcd(value != 0),
        "group_row_us" => crate::policy::ROW_US.store(value.clamp(0, 100_000) as u32, Relaxed),
        "group_never_skip" => crate::policy::NEVER_SKIP.store(value != 0, Relaxed),
        "group_row_tie" => crate::policy::ROW_TIE_PM.store(value.clamp(0, 500) as u32, Relaxed),
        "lone_row_tie" => crate::policy::LONE_ROW_TIE_PM.store(value.clamp(0, 500) as u32, Relaxed),
        "tree_margin_pm" => crate::policy::TREE_MARGIN_PM.store(value.clamp(0, 500) as u32, Relaxed),
        "tree_draft" => crate::model::TREE_DRAFT.store((value != 0) as u8, Relaxed),
        "group_row_cap" => crate::policy::ROW_CAP.store(value.clamp(1, crate::policy::MAX_GROUP_ROWS as i64) as usize, Relaxed),
        "group_policy_v2" => crate::policy::POLICY_V2.store(value != 0, Relaxed),
        "noise_fused" => crate::noise::set_fused(value != 0),
        "group_verify_each" => crate::policy::VERIFY_EACH.store(value != 0, Relaxed),
        "wo_a_nax" => crate::wo_a::NAX_MODE.store(value.clamp(0, 2) as u8, Relaxed),
        "commit_late" => crate::model::COMMIT_LATE.store((value != 0) as u8, Relaxed),
        "sample_first" => crate::model::SAMPLE_FIRST.store((value != 0) as u8, Relaxed),
        "first_call" => crate::model::FIRST_CALL.store(value.clamp(0, 1 << 20) as usize, Relaxed),
        "engram_prefetch" => crate::model::ENGRAM_PREFETCH.store((value != 0) as u8, Relaxed),
        "moe_tops" => crate::gather_tops::MOE_TOPS.store((value != 0) as u8, Relaxed),
        "moe_mapped" => crate::gather_nax::MOE_MAPPED.store((value != 0) as u8, Relaxed),
        "dec_dense" => crate::moe::DEC_DENSE.store((value != 0) as u8, Relaxed),
        "idx_nax" => crate::attn::IDX_NAX.store(value.clamp(0, 2) as u8, Relaxed),
        "attn_wide" => crate::attn::ATTN_WIDE.store(value.clamp(0, 2) as u8, Relaxed),
        "attn_fewest" => crate::attn::ATTN_FEWEST.store((value != 0) as u8, Relaxed),
        "group_len_few" => crate::model::GROUP_LEN[0].store(value.clamp(1, 16) as i32, Relaxed),
        "group_len_many" => crate::model::GROUP_LEN[1].store(value.clamp(1, 16) as i32, Relaxed),
        "markov_sharded" => crate::model::MARKOV_SHARDED.store(value.clamp(0, 2) as u8, Relaxed),
        "skip_draft_sync" => crate::model::SKIP_DRAFT_SYNC.store((value != 0) as u8, Relaxed),
        "engram_decode_share" => crate::model::ENGRAM_DECODE_SHARE.store((value != 0) as u8, Relaxed),
        "spec_ratio" => crate::model::SPEC_RATIO.store((value != 0) as u8, Relaxed),
        "draft_temp_pm" => crate::model::DRAFT_TEMP_PM.store(value.clamp(500, 1500) as u32, Relaxed),
        "copy_prob_pm" => crate::model::COPY_PROB_PM.store(value.clamp(500, 995) as u32, Relaxed),
        "wo_a_nax16" => crate::wo_a::NAX16.store((value != 0) as u8, Relaxed),
        "draft_wo_a_tile" => crate::attn::DRAFT_WO_A_TILE.store((value != 0) as u8, Relaxed),
        "head_nax" => crate::ends::HEAD_NAX.store(value.clamp(0, 3) as u8, Relaxed),
        "gate_rows" => crate::moe_fused::GATE_ROWS.store(value.clamp(0, 3) as u8, Relaxed),
        "wo_b_nax" => crate::moe::WO_B_NAX.store(value.clamp(0, 2) as u8, Relaxed),
        "moe_no_post" => crate::moe_fused::MOE_NO_POST.store((value != 0) as u8, Relaxed),
        "moe_dedup" => crate::moe_fused::MOE_DEDUP.store((value != 0) as u8, Relaxed),
        "moe_up_q" => crate::moe_fused::MOE_UP_Q.store(value.clamp(0, 2) as u8, Relaxed),
        "topk_whole_bpt" => crate::dec_topk::TOPK_WHOLE_BPT.store(value.clamp(4, 16) as i32, Relaxed),
        "kv_disk_nocache_read" => crate::kv_disk::KV_DISK_NOCACHE_READ.store((value != 0) as u8, Relaxed),
        "dec_few_splits" => crate::attn::DEC_FEW_SPLITS.store((value != 0) as u8, Relaxed),
        "k4_max_rows" => crate::idx_score::K4_MAX_ROWS.store(value.clamp(1, crate::idx_score::MAX_ROWS as i64) as i32, Relaxed),
        "no_kv16" => crate::attn::NO_KV16.store((value != 0) as u8, Relaxed),
        "pend_trim" => crate::model::PEND_TRIM.store((value != 0) as u8, Relaxed),
        "ratio_fused" => crate::model::RATIO_FUSED.store(value.clamp(0, 2) as u8, Relaxed),
        "markov_fused" => crate::model::MARKOV_FUSED.store((value != 0) as u8, Relaxed),
        "wq_b_nax" => crate::wq_b::WQ_B_NAX.store(value.clamp(0, 2) as u8, Relaxed),
        "wq_b_sk" => crate::wq_b::WQ_B_SK.store(value.clamp(0, 16) as u8, Relaxed),
        "in_proj_nax" => crate::in_proj::IN_PROJ_NAX.store(value.clamp(0, 3) as u8, Relaxed),
        "ced_extra" => crate::model::CED_EXTRA.store(value.clamp(16, 1024) as i32, Relaxed),
        "skip_stable_logits" => crate::model::SKIP_STABLE_LOGITS.store((value != 0) as u8, Relaxed),
        "group_len_4" => crate::model::GROUP_LEN_4.store(value.clamp(0, 5) as i32, Relaxed),
        "kv_disk" => crate::kv_disk::KV_DISK.store((value != 0) as u8, Relaxed),
        "kv_disk_mb" => crate::kv_disk::KV_DISK_MAX_MB.store(value.max(1) as u64, Relaxed),
        "kv_disk_gb" => crate::kv_disk::KV_DISK_MAX_MB.store((value.max(1) as u64).saturating_mul(1024), Relaxed),
        "kv_disk_threads" => crate::kv_disk::KV_DISK_THREADS.store(value.clamp(1, 8) as u8, Relaxed),
        "kv_disk_prefetch" => crate::kv_disk::KV_DISK_PREFETCH.store((value != 0) as u8, Relaxed),
        "kv_disk_evict_save" => crate::kv_disk::KV_DISK_EVICT_SAVE.store((value != 0) as u8, Relaxed),
        "kv_disk_striped" => crate::kv_disk::KV_DISK_STRIPED.store((value != 0) as u8, Relaxed),
        "kv_ram_stripe" => crate::kv_disk::KV_RAM_STRIPE.store((value != 0) as u8, Relaxed),
        "kv_ram_stripe_mb" => crate::kv_disk::KV_RAM_STRIPE_MB.store(value.max(1) as u64, Relaxed),
        "kv_disk_canonical" => crate::kv_disk::KV_DISK_CANONICAL.store((value != 0) as u8, Relaxed),
        "kv_peer" => crate::kv_peer::KV_PEER_ENABLED.store((value != 0) as u8, Relaxed),
        "kv_fp4" => crate::kv_disk::KV_FP4.store((value != 0) as u8, Relaxed),
        "active_fp4_kv" => ominix_ops::active_kv::ACTIVE_FP4_KV_SWITCH.store((value != 0) as u8, Relaxed),
        "force_active_sparse_kv" => ominix_ops::active_kv::FORCE_ACTIVE_SPARSE_SWITCH.store((value != 0) as u8, Relaxed),
        "rope_quant_fused" => crate::attn::ROPE_QUANT_FUSED.store((value != 0) as u8, Relaxed),
        "vision_fused" => crate::vision::VISION_FUSED.store((value != 0) as u8, Relaxed),
        "engram_wkv_nax" => crate::engram::ENGRAM_WKV_NAX.store((value != 0) as u8, Relaxed),
        "main_proj_nax" => crate::model::MAIN_PROJ_NAX.store((value != 0) as u8, Relaxed),
        "prompt_groups_min" => crate::model::PROMPT_GROUPS_MIN.store(value.clamp(256, 8192) as i32, Relaxed),
        "shared_nax" => crate::moe_fused::SHARED_NAX.store(value.clamp(0, 16) as u8, Relaxed),
        "idx_shared" => crate::idx_score::IDX_SHARED.store((value != 0) as u8, Relaxed),
        "hc_stage_v2" => crate::hc::HC_STAGE_V2.store((value != 0) as u8, Relaxed),
        "head_sk" => crate::ends::HEAD_SK.store((value != 0) as u8, Relaxed),
        "draft_head_fp8" => crate::ends::DRAFT_HEAD_FP8.store((value != 0) as u8, Relaxed),
        "mcf_indexer" => crate::dec_topk::MCF_INDEXER.store((value != 0) as u8, Relaxed),
        "mcf_min_rows" => crate::dec_topk::MCF_MIN_ROWS.store(value.clamp(4096, 524_288) as i32, Relaxed),
        "dspark_copy_extend" => crate::model::DSPARK_COPY_EXTEND.store((value != 0) as u8, Relaxed),
        _ => return false,
    }
    true
}

/// The most sessions a group round takes (`DSV41_GROUP_MAX`, default 8 on NAX + dual-mesh TB5; ABBA-verified e36
/// +22.9% at N=8 vs dropping to plain steps at 6).
pub fn group_max() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    match GROUP_MAX.load(Relaxed) {
        0 => {
            let n = std::env::var("DSV41_GROUP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).max(1);
            GROUP_MAX.store(n, Relaxed);
            n
        }
        n => n,
    }
}


/// Prompt-width reads go in calls of this many tokens (`DSV41_PROMPT_CHUNK`, default 16,384; 0: one call). Every rank
/// must use the same (each call's sums are the group's). With the decoder tail deferred to a prompt's last call, wider
/// calls spread each call's fixed costs: warm 64K reads on four Macs 7.60 s in 8,192-token calls (2 row groups), 7.38
/// in 16,384 (3 groups), 7.40 in 24,576, 7.33 in 32,768 (windows 120-121, 2026-11-29).
pub fn prompt_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("DSV41_PROMPT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(16_384))
}

impl<'m> Engine<'m> {
    /// The model's Engram reader counts (`RankModel::engram_reads`), for the scheduler's step lines.
    pub fn model_engram_reads(&self) -> (u64, u64, u64) {
        self.model.engram_reads()
    }

    pub fn num_blocks(&self) -> u32 {
        self.model.num_blocks()
    }

    pub fn window(&self) -> usize {
        self.model.window() as usize
    }

    pub fn kv_ratio_lcm(&self) -> usize {
        self.model.kv_ratio_lcm() as usize
    }

    pub fn num_engrams(&self) -> usize {
        self.model.num_engrams()
    }

    pub fn history_for_tokens(&self, prev_tokens: &[i32]) -> [i64; 3] {
        self.model.history_for_tokens(prev_tokens)
    }

    /// Extracts canonical 256-token LMKDN chunks from cached MLX `Session` `entry` on the single
    /// scheduler thread and stages them into `kdn` for zero-copy export.
    pub fn stage_cache_entry_to_kdn(
        &self,
        entry: u64,
        cache_key_tokens: &[i32],
        kdn: &crate::kdn_bridge::MlxKdnBridge,
        ctx_id: Option<&str>,
        include_swa_on_last: bool,
    ) -> Result<Vec<lmkdn::ChunkId>, String> {
        let sess = self
            .cache
            .get(&entry)
            .ok_or_else(|| format!("no L1 cache session for entry {entry}"))?;
        kdn.stage_session(sess, cache_key_tokens, ctx_id, include_swa_on_last)
    }

    /// Checks out a session from cache entry `from` (or fresh), optionally slicing it back to `slice.pos`
    /// for partial-prefix SWA Bounded Replay. Enforces that any sliced session will immediately receive at
    /// least `window` (128) tokens via prompt-width prefill so all 40 SWA rings and `main_rows` are rebuilt.
    fn checkout_session(&self, from: Option<u64>, slice: Option<&SliceAt>, feed_len: usize, ctx: &str) -> Result<Session, Exception> {
        let mut s = match from {
            Some(e) => self.cache.get(&e).cloned().ok_or_else(|| Exception::custom(format!("{ctx}: no cache entry {e}")))?,
            None => {
                if slice.is_some() {
                    return Err(Exception::custom(format!("{ctx}: slice requires a cached entry")));
                }
                self.model.session()
            }
        };
        if let Some(sl) = slice {
            let win = self.model.window() as usize;
            if feed_len < win {
                return Err(Exception::custom(format!(
                    "{ctx}: swa_replay feed length {feed_len} < window {win}"
                )));
            }
            self.model.slice_for_swa_replay(&mut s, sl.pos, &sl.prev)?;
        }
        Ok(s)
    }

    pub fn new(model: &'m RankModel, slots: i32) -> Result<Self, Exception> {
        Self::new_with_group(model, slots, None)
    }

    pub fn new_with_group(
        model: &'m RankModel,
        slots: i32,
        group: Option<&Group>,
    ) -> Result<Self, Exception> {
        let local_epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1)
            .wrapping_mul(1_000_000)
            .wrapping_add(std::process::id() as u64);
        let pair_epoch = match group {
            Some(g) if g.size() > 1 => {
                // Synchronize rank 0's epoch across all ranks in the TP group so cross-pair
                // OP_QUERY_PREFIX (rank 0) and OP_GET_STRIPE (ranks 0..world-1) share one fence.
                let (hi, lo) = if g.rank() == 0 {
                    ((local_epoch >> 32) as u32 as i32, (local_epoch & 0xffff_ffff) as u32 as i32)
                } else {
                    (0i32, 0i32)
                };
                let summed = g.all_sum(&mlx_rs::Array::from_slice(&[hi, lo], &[2]))?;
                summed.eval()?;
                let sl = summed.as_slice::<i32>();
                (((sl[0] as u32) as u64) << 32) | ((sl[1] as u32) as u64)
            }
            _ => local_epoch,
        };
        let peer_pool = crate::kv_peer::PeerKvPool::with_epoch(
            crate::kv_disk::disk_dir(),
            crate::kv_disk::max_ram_stripe_bytes(),
            pair_epoch,
        );
        let peer_server = crate::kv_peer::configured_listen_addr().and_then(|addr| {
            match crate::kv_peer::KvPeerServer::spawn(&addr, peer_pool.clone()) {
                Ok(srv) => {
                    eprintln!(
                        "[kv-peer] listening on {} (epoch={}, disk={}, peers={:?}, rank0={:?})",
                        srv.local_addr(),
                        peer_pool.epoch(),
                        peer_pool.disk_dir().display(),
                        crate::kv_peer::configured_peer_addrs(),
                        crate::kv_peer::configured_peer_rank0(),
                    );
                    Some(srv)
                }
                Err(e) => {
                    eprintln!("[kv-peer] failed to bind {addr}: {e}");
                    None
                }
            }
        });
        Ok(Self {
            model,
            batch: Batch::new(model, slots)?,
            sessions: (0..slots).map(|_| None).collect(),
            reading: HashMap::new(),
            prefetched: HashMap::new(),
            live: (0..slots).map(|_| None).collect(),
            cache: HashMap::new(),
            pol: RoundPolicy::default(),
            gpol: RoundPolicy::default(),
            last_verified: Vec::new(),
            disk_writer: None,
            disk_prefetcher: None,
            striped_ram: HashMap::new(),
            peer_pool,
            peer_server,
        })
    }

    pub fn peer_pool(&self) -> &std::sync::Arc<crate::kv_peer::PeerKvPool> {
        &self.peer_pool
    }

    /// True when `hash` is already prefetched into host RAM on this rank.
    pub fn is_disk_prefetched(&self, hash: &str) -> bool {
        self.disk_prefetcher.as_ref().is_some_and(|p| p.is_ready(hash))
    }

    /// Snapshots cached `entry` on the calling thread and hands it to the background NVMe writer.
    /// When `kv_disk_striped=1` and `group.size() > 1`, writes v2 1/world striped `.kv` (4x cluster SSD capacity).
    /// Returns `Some(file_bytes)` when saved (or already present on disk), `None` if skipped/queue full.
    pub fn save_disk_local(
        &mut self,
        entry: u64,
        hash: String,
        tokens: Vec<i32>,
        group: Option<&Group>,
    ) -> Result<Option<u64>, Exception> {
        let Some(sess) = self.cache.get(&entry) else { return Ok(None) };
        let dir = crate::kv_disk::disk_dir();
        let stripe_spec = group.filter(|g| g.size() > 1).map(|g| (g.rank() as u32, g.size() as u32));
        if crate::kv_disk::has_valid_file_for(&dir, &hash, stripe_spec) {
            return Ok(Some(crate::kv_disk::file_len(&dir, &hash)));
        }
        let mut snap = sess.to_disk_snapshot(hash.clone(), tokens.clone())?;
        if crate::kv_disk::striped_enabled() {
            snap.stripe = stripe_spec;
        }
        // ADR 0006 Decision 3: non-blocking turn-boundary L1 -> L1.5 stripe snapshot for cross-pair serving.
        // Populates canonical chunks both for multi-rank TP groups (`world > 1`) and single-Mac nodes (`world == 1`).
        if crate::kv_peer::peer_snapshot_enabled() {
            let (rank, world) = stripe_spec.unwrap_or((0, 1));
            let (cw, chunk_indices, chunk_len, payload_u32, meta) = if crate::kv_disk::canonical_enabled() {
                let cw = crate::kv_disk::canonical_world().max(world);
                let cids = crate::kv_disk::canonical_chunks_for_rank(rank, world, cw);
                let (m, cl, w) = crate::kv_disk::extract_canonical_chunks_u32(&snap, &cids, cw)?;
                (cw, cids, cl, w, m)
            } else {
                let (m, w) = crate::kv_disk::extract_stripe_u32(&snap, rank, world)?;
                let cl = crate::kv_disk::stripe_len_bytes(m.total_payload, world);
                (world, vec![rank], cl, w, m)
            };
            self.peer_pool.insert_ram(crate::kv_peer::PeerRamEntry {
                hash: hash.clone(),
                meta,
                tokens: tokens.clone(),
                canonical_world: cw,
                chunk_indices,
                chunk_len,
                payload_u32,
                used_seq: std::sync::atomic::AtomicU64::new(0),
            });
        }
        let bytes = snap.estimated_file_bytes();
        self.peer_pool.register_disk(hash, tokens, bytes);
        let writer = self.disk_writer.get_or_insert_with(|| {
            crate::kv_disk::DiskWriter::spawn(dir, crate::kv_disk::max_disk_bytes())
        });
        Ok(writer.try_save(snap).then_some(bytes))
    }

    /// Returns this rank's 1/world stripe byte cost for a demoted L1.5 entry (0 if absent).
    pub fn striped_ram_bytes(&self, entry: u64) -> u64 {
        self.striped_ram.get(&entry).map_or(0, |e| e.stripe_bytes())
    }

    /// Asynchronously bumps `.kv` file `mtime` on cache hit so true-LRU recency survives restarts.
    pub fn touch_disk_local(&mut self, hash: String) {
        let dir = crate::kv_disk::disk_dir();
        let writer = self.disk_writer.get_or_insert_with(|| {
            crate::kv_disk::DiskWriter::spawn(dir, crate::kv_disk::max_disk_bytes())
        });
        writer.touch(hash);
    }

    pub fn slots(&self) -> usize {
        self.sessions.len()
    }

    /// The session in `slot`'s position (tokens read so far).
    pub fn position(&self, slot: i32) -> Option<i32> {
        self.sessions.get(slot as usize).and_then(|s| s.as_ref()).map(|s| s.position)
    }

    /// Applies `op`; returns the tokens it committed, by slot.
    pub fn apply(&mut self, op: &Op, group: Option<&Group>) -> Result<Vec<(i32, Vec<i32>)>, Exception> {
        self.apply_with_extender(op, group, None)
    }

    /// Like `apply`, with an optional Rank-0 hybrid DSpark -> Copy suffix extender for lone `Op::Step` rounds.
    pub fn apply_with_extender(
        &mut self,
        op: &Op,
        group: Option<&Group>,
        copy_extender: Option<crate::model::CopyExtendFn<'_>>,
    ) -> Result<Vec<(i32, Vec<i32>)>, Exception> {
        match op {
            Op::ReadPart { slot, from, slice, tokens, widths, last_defers, next, vision } => {
                let k = *slot as usize;
                if k >= self.sessions.len() || self.sessions[k].is_some() {
                    return Err(Exception::custom(format!("read part into slot {slot}: not free")));
                }
                let tm = std::time::Instant::now();
                let mut s = match self.reading.remove(slot) {
                    Some(s) => s,
                    None => self.checkout_session(*from, slice.as_ref(), tokens.len(), "read part")?,
                };
                crate::model::timeline::set_prefix("part ");
                let at = s.position;
                let given = self.prefetched.remove(slot);
                let vis_arr = vision.as_ref().map(VisionEmbeds::to_array).transpose()?;
                let carried = self.model.extend_calls_ahead_vision(&mut s, tokens, widths, group, *last_defers, given, if next.is_empty() { None } else { Some(next) }, vis_arr.as_ref())?.1;
                if let Some(rows) = carried {
                    self.prefetched.insert(*slot, rows);
                }
                crate::model::timeline::set_prefix("");
                if timed() {
                    eprintln!("[serve-time] read part into slot {slot}: {} tokens at {at} in {} call(s), {:.0} ms", tokens.len(), widths.len(), tm.elapsed().as_secs_f64() * 1e3);
                }
                self.reading.insert(*slot, s);
                Ok(Vec::new())
            }
            Op::WarmPrefix { from, slice, tokens, keep, vision } => {
                let mut s = self.checkout_session(*from, slice.as_ref(), tokens.len(), "warm_prefix")?;
                if !tokens.is_empty() {
                    let vis_arr = vision.as_ref().map(VisionEmbeds::to_array).transpose()?;
                    let l = self.model.extend_chunked_no_logits_vision(&mut s, tokens, group, prompt_chunk(), vis_arr.as_ref())?;
                    if timed() && !crate::model::skip_stable_logits() {
                        l.eval()?;
                    }
                }
                self.cache.insert(*keep, s);
                Ok(Vec::new())
            }
            Op::Admit { slot, from, slice, stable, suffix, keep, sampling, vision } => {
                let k = *slot as usize;
                if k >= self.sessions.len() || self.sessions[k].is_some() {
                    return Err(Exception::custom(format!("admit into slot {slot}: not free")));
                }
                if suffix.is_empty() {
                    return Err(Exception::custom("admit: an empty suffix (the last prompt token goes there)"));
                }
                let tm = std::time::Instant::now();
                let (st_vis, sf_vis) = match vision {
                    Some(v) => {
                        let n_st = stable.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
                        let n_sf = suffix.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
                        if v.rows != n_st + n_sf {
                            return Err(Exception::custom(format!(
                                "admit: vision rows {} != stable ({n_st}) + suffix ({n_sf}) IMAGE_TOKEN_ID tokens",
                                v.rows
                            )));
                        }
                        let st_a = if n_st > 0 { Some(v.slice_rows(0, n_st)?.to_array()?) } else { None };
                        let sf_a = if n_sf > 0 { Some(v.slice_rows(n_st, n_sf)?.to_array()?) } else { None };
                        (st_a, sf_a)
                    }
                    None => (None, None),
                };
                // a long read's session from its parts (boundary admission), else the cache entry or a fresh one
                let resumed = self.reading.remove(slot);
                self.prefetched.remove(slot);
                let was_resumed = resumed.is_some();
                let mut s = match resumed {
                    Some(s) => s,
                    None => {
                        // When slicing for SWA replay: if `stable` is non-empty (or `keep.is_some()`), `stable`
                        // itself must rebuild the full SWA window before caching; otherwise `suffix` rebuilds it.
                        let feed_len = if !stable.is_empty() || keep.is_some() { stable.len() } else { suffix.len() };
                        self.checkout_session(*from, slice.as_ref(), feed_len, "admit")?
                    }
                };
                // the GPU timeline's phases (lab libmlx, MLX_GPU_TIMELINE) tagged by the read's size and part
                let tag = if stable.is_empty() && suffix.len() > 16 { "one-call" } else if stable.len() + suffix.len() > 4000 { "big" } else { "small" };
                crate::model::timeline::set_prefix(&format!("{tag} stable "));
                if !stable.is_empty() {
                    let l = self.model.extend_chunked_no_logits_vision(&mut s, stable, group, prompt_chunk(), st_vis.as_ref())?;
                    if timed() && !crate::model::skip_stable_logits() {
                        l.eval()?;
                    }
                }
                let t_stable = tm.elapsed();
                if let Some(e) = keep {
                    if timed() {
                        // what a cache entry costs this rank (`DSV41_SERVE_TIME=1`), for sizing `DSV41_CACHE_TOKENS`
                        let b = s.nbytes();
                        eprintln!("[serve-time] cache entry {e}: {} tokens, {:.1} MB on this rank ({:.1} KB a token); {} entries kept", s.position, b as f64 / 1e6, b as f64 / 1e3 / s.position.max(1) as f64, self.cache.len() + 1);
                    }
                    self.cache.insert(*e, s.clone());
                }
                crate::model::timeline::set_prefix(&format!("{tag} opening "));
                crate::model::timeline::set_layers_marked(true);
                // A session that read something already takes its opening (the assistant's first tokens, after a cache
                // entry's stable part) as ONE block step on the batch's stacked state: the single-session decode call
                // after a prompt-width read cost ~0.11-0.26 s on four Macs (its layers 0-14), and its rows never
                // reached the drafter's ring. `DSV41_OPEN_PLAIN=1` keeps that call.
                static PLAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                // A follow-up's new tokens (a turn's tail after a cached prefix: 23 in a two-message follow-up) up to 64 go
                // the same way in blocks of 16 rows (the decode-width launches'): a prompt-width call for them took
                // ~70 ms where mlx-serve answers in ~20 (window 118). `DSV41_OPEN_BLOCK_MAX` (16 to 64, default 64).
                static OPEN_MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let open_max = *OPEN_MAX.get_or_init(|| std::env::var("DSV41_OPEN_BLOCK_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).clamp(16, 64));
                let via_batch = sf_vis.is_none() && (was_resumed || !stable.is_empty() || (from.is_some() && slice.is_none())) && suffix.len() <= open_max && !*PLAIN.get_or_init(|| std::env::var("DSV41_OPEN_PLAIN").is_ok());
                let t0 = if via_batch {
                    self.batch.enter(self.model, *slot, &mut s)?;
                    let targets: Vec<usize> = self.model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
                    let mut last = None;
                    for block in suffix.chunks(16) {
                        let pos0 = s.position;
                        let (logits, mh) = self.model.step_block(&mut self.batch, &[*slot], std::slice::from_mut(&mut s), &[block.to_vec()], &targets, group)?;
                        if let Some(mh) = mh {
                            self.batch.commit_main(self.model, *slot, pos0, &mh)?;
                        }
                        last = Some((logits, pos0, block.len() as i32));
                    }
                    let (logits, pos0, n) = last.ok_or_else(|| Exception::custom("admit: an empty suffix"))?;
                    self.model.sample_of(&logits.index((n - 1..n, ..)), sampling, &[pos0 + n], group)?[0]
                } else {
                    let logits = self.model.extend_chunked_vision(&mut s, suffix, group, prompt_chunk(), sf_vis.as_ref())?;
                    // a decode-width read (16 tokens or fewer, a fresh short prompt) hands back every row's logits:
                    // the first token follows the LAST row (row 0's was taken before 2026-11-29, so a short raw
                    // completion began from the prompt's first token)
                    let rows = logits.shape()[0];
                    let logits = if rows > 1 { logits.index((rows - 1.., ..)) } else { logits };
                    let t = self.model.sample_of(&logits, sampling, &[s.position], group)?[0];
                    self.batch.enter(self.model, *slot, &mut s)?;
                    t
                };
                crate::model::timeline::set_layers_marked(false);
                crate::model::timeline::set_prefix("");
                crate::model::timeline::mark("serving");
                let t_suffix = tm.elapsed();
                // the drafter's rings as they are now go to the GPU: a commit left lazy waits for the next draft,
                // and every admission without a draft between makes that draft's graph longer (a 1.4 s round seen)
                mlx_rs::transforms::async_eval(self.batch.stage_rings.iter())?;
                if timed() {
                    let (ma, mc, mp) = crate::model::mlx_memory();
                    eprintln!("[serve-time] admit slot {slot}: {} + {} tokens: stable part {:.0} ms, opening and first token {:.0} ms, entering the batch {:.0} ms; MLX active {ma:.1} GB, parked {mc:.1} GB, peak {mp:.1} GB",
                        stable.len(), suffix.len(), t_stable.as_secs_f64() * 1e3, (t_suffix - t_stable).as_secs_f64() * 1e3, (tm.elapsed() - t_suffix).as_secs_f64() * 1e3);
                }
                self.sessions[k] = Some(s);
                // the machine's costs come with the request: verify costs and the draft-time average (its count, so the
                // average goes on); the drafting record starts fresh
                let pol = RoundPolicy { cost: self.pol.cost.clone(), draft_ms: self.pol.draft_ms, drafted: self.pol.drafted, fixed: self.pol.fixed, ..Default::default() };
                let drafted0 = pol.drafted;
                self.live[k] = Some(Live { last: t0, sampling: *sampling, pol, rounds: 0, since: std::time::Instant::now(), committed: 0, drafted0 });
                Ok(vec![(*slot, vec![t0])])
            }
            Op::Step { slots } => self.step(slots, group, None, None, None, copy_extender),
            Op::CopyStep { slot, drafts } => self.step(&[*slot], group, Some(drafts), None, None, None),
            Op::GroupCopyStep { slots, copies, probs } => self.step(slots, group, None, Some(copies), (!probs.is_empty()).then_some(probs.as_slice()), None),
            Op::Free { slot } => {
                let k = *slot as usize;
                self.reading.remove(slot);
                self.prefetched.remove(slot);
                if let Some(mut s) = self.sessions.get_mut(k).and_then(|s| s.take()) {
                    self.batch.leave(self.model, *slot, &mut s)?;
                }
                if let Some(l) = self.live.get_mut(k).and_then(|l| l.take()) {
                    if timed() && l.rounds > 0 {
                        let p = &l.pol;
                        let tree_note = if p.tree_branched > 0 {
                            format!("; tree {} branched, {} alt-hits (+{} tok)", p.tree_branched, p.tree_hits, p.tree_rescued)
                        } else {
                            String::new()
                        };
                        let ext_note = if p.copy_ext_rounds > 0 {
                            format!("; copy-ext {} rounds (+{}/{} tok)", p.copy_ext_rounds, p.copy_ext_accepted, p.copy_ext_proposed)
                        } else {
                            String::new()
                        };
                        eprintln!("[serve-time] slot {slot} done: {} drafter rounds committed {} tokens in {:.2} s ({:.1} tok/s alone); {} rounds drafted ({} skipped by the policy), {} drafts verified, {} accepted ({:.1} predicted){tree_note}{ext_note}; a draft {:.1} ms; a verify of 1 / 2 / 4 / 6 rows {:.1} / {:.1} / {:.1} / {:.1} ms",
                            l.rounds, l.committed, l.since.elapsed().as_secs_f64(), l.committed as f64 / l.since.elapsed().as_secs_f64().max(1e-9),
                            p.drafted - l.drafted0, p.drafting.skipped, p.verified, p.accepted, p.predicted, p.draft_ms, p.cost.ms(1, 1), p.cost.ms(1, 2), p.cost.ms(1, 4), p.cost.ms(1, 6));
                    }
                    if l.rounds > 0 {
                        self.pol.cost = l.pol.cost;
                        self.pol.draft_ms = l.pol.draft_ms;
                        self.pol.drafted = l.pol.drafted;
                    }
                }
                Ok(Vec::new())
            }
            Op::Evict { entry } => {
                self.cache.remove(entry);
                Ok(Vec::new())
            }
            Op::SaveDisk { entry, hash } => {
                let _ = self.save_disk_local(*entry, hash.clone(), Vec::new(), group)?;
                Ok(Vec::new())
            }
            Op::PrefetchDisk { hash } => {
                let dir = crate::kv_disk::disk_dir();
                let stripe_spec = group.filter(|g| g.size() > 1).map(|g| (g.rank() as u32, g.size() as u32));
                if crate::kv_disk::has_valid_file_for(&dir, hash, stripe_spec) {
                    let pf = self.disk_prefetcher.get_or_insert_with(crate::kv_disk::DiskPrefetcher::spawn);
                    pf.start(dir, hash.clone());
                }
                Ok(Vec::new())
            }
            Op::EvictDisk { hashes } => {
                if let Some(pf) = &self.disk_prefetcher {
                    pf.invalidate(hashes);
                }
                for h in hashes {
                    self.peer_pool.unregister_disk(h);
                }
                let dir = crate::kv_disk::disk_dir();
                let writer = self.disk_writer.get_or_insert_with(|| {
                    crate::kv_disk::DiskWriter::spawn(dir, crate::kv_disk::max_disk_bytes())
                });
                writer.remove(hashes.clone());
                Ok(Vec::new())
            }
            Op::DemoteRam { entry } => {
                let Some(sess) = self.cache.remove(entry) else {
                    return Ok(Vec::new());
                };
                if let Some(g) = group.filter(|g| g.size() > 1) {
                    let t0 = std::time::Instant::now();
                    let rank = g.rank() as u32;
                    let world = g.size() as u32;
                    let snap = sess.to_disk_snapshot(String::new(), Vec::new())?;
                    let (meta, stripe_u32) = crate::kv_disk::extract_stripe_u32(&snap, rank, world)?;
                    let full_mb = meta.total_payload as f64 / 1e6;
                    let s_mb = (stripe_u32.len() * 4) as f64 / 1e6;
                    self.striped_ram.insert(*entry, crate::kv_disk::StripedRamEntry { meta, stripe_u32, world });
                    if timed() {
                        eprintln!(
                            "[kv-ram-stripe] demoted entry {} ({:.1} MB -> {:.1} MB local 1/{} stripe) in {:.1} ms",
                            entry,
                            full_mb,
                            s_mb,
                            world,
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                Ok(Vec::new())
            }
            Op::PromoteRam { from, to } => {
                let local_ok = i32::from(self.striped_ram.contains_key(from));
                let all_have = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[local_ok], &[1]))?;
                        s.eval()?;
                        s.item::<i32>() == g.size()
                    }
                    _ => false,
                };
                if !all_have {
                    return Ok(vec![(0, vec![0])]);
                }
                let g = group.expect("all_have requires multi-rank group");
                let entry_s = self.striped_ram.remove(from).expect("all_have implies present");
                let t0 = std::time::Instant::now();
                let total_bytes = entry_s.meta.total_payload;
                let s_bytes = entry_s.stripe_bytes();
                let loaded = crate::kv_disk::reconstruct_from_stripe(entry_s.meta, &entry_s.stripe_u32, s_bytes, g)
                    .and_then(Session::from_disk_snapshot);
                match loaded {
                    Ok(sess) => {
                        if timed() {
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            let mb = total_bytes as f64 / 1e6;
                            eprintln!(
                                "[kv-ram-stripe] promoted entry {} -> {} ({} tokens, {:.1} MB via TB5 all_gather) in {:.1} ms ({:.2} GB/s)",
                                from,
                                to,
                                sess.position,
                                mb,
                                ms,
                                mb / ms.max(0.01)
                            );
                        }
                        self.cache.insert(*to, sess);
                        Ok(vec![(1, vec![1])])
                    }
                    Err(e) => {
                        eprintln!("[kv-ram-stripe] promote {from} failed: {e}");
                        Ok(vec![(0, vec![0])])
                    }
                }
            }
            Op::EvictStripedRam { entries } => {
                for id in entries {
                    self.striped_ram.remove(id);
                }
                Ok(Vec::new())
            }
            Op::LoadPeer { entry, hash, expected_epoch } => {
                let peers = crate::kv_peer::configured_peer_addrs();
                let t0 = std::time::Instant::now();
                let fetched = if peers.is_empty() {
                    Ok(None)
                } else {
                    crate::kv_peer::fetch_from_peers(&peers, hash, &[], *expected_epoch)
                };
                let (local_ok, local_tier, local_cw) = match &fetched {
                    Ok(Some(f)) => (1i32, f.tier as i32, f.canonical_world as i32),
                    _ => (0i32, 0i32, 0i32),
                };
                let all_have = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[local_ok], &[1]))?;
                        s.eval()?;
                        s.item::<i32>() == g.size()
                    }
                    _ => local_ok == 1,
                };
                if !all_have {
                    match fetched {
                        Err(e) => eprintln!("[kv-peer] fetch {hash} failed: {e}"),
                        Ok(None) => eprintln!("[kv-peer] fetch {hash} returned miss"),
                        Ok(Some(_)) => eprintln!("[kv-peer] fetch {hash}: not all ranks got stripe"),
                    }
                    return Ok(vec![(0, vec![0])]);
                }
                let f = fetched.ok().flatten().expect("all_have implies fetched");
                let loaded_snap = if f.canonical_world == 1 || f.chunk_indices.len() == f.canonical_world as usize {
                    let c_u32 = (f.chunk_len as usize) / 4;
                    let pairs: Vec<(u32, &[u32])> = f
                        .chunk_indices
                        .iter()
                        .enumerate()
                        .map(|(i, &cid)| (cid, &f.payload_u32[i * c_u32..(i + 1) * c_u32]))
                        .collect();
                    crate::kv_disk::reassemble_canonical_chunks(
                        f.meta,
                        &pairs,
                        f.canonical_world,
                        f.chunk_len,
                        f.wire_bytes,
                    )
                } else if let Some(g) = group.filter(|g| g.size() > 1) {
                    crate::kv_disk::reconstruct_from_canonical_chunks(
                        f.meta,
                        &f.chunk_indices,
                        &f.payload_u32,
                        f.canonical_world,
                        f.chunk_len,
                        f.wire_bytes,
                        g,
                    )
                } else {
                    Err(Exception::custom(format!(
                        "kv_peer: cannot reconstruct canonical_world={local_cw} without group"
                    )))
                };
                let loaded = loaded_snap.and_then(Session::from_disk_snapshot);
                let ok_load = i32::from(loaded.is_ok());
                let all_loaded = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[ok_load], &[1]))?;
                        s.eval()?;
                        s.item::<i32>() == g.size()
                    }
                    _ => ok_load == 1,
                };
                if all_loaded {
                    let sess = loaded.expect("all_loaded implies ok");
                    if timed() {
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        let mb = sess.nbytes() as f64 / 1e6;
                        let tier_s = if local_tier == crate::kv_peer::TIER_L15_RAM as i32 {
                            "peer_l15_ram"
                        } else {
                            "peer_l2_ssd"
                        };
                        eprintln!(
                            "[kv-peer] loaded {} ({}, {} tokens, {:.1} MB) into entry {} in {:.1} ms ({:.2} GB/s)",
                            hash,
                            tier_s,
                            sess.position,
                            mb,
                            entry,
                            ms,
                            mb / ms.max(0.01)
                        );
                    }
                    self.cache.insert(*entry, sess);
                    Ok(vec![(1, vec![local_tier])])
                } else {
                    if let Err(e) = loaded {
                        eprintln!("[kv-peer] reconstruct {hash} failed: {e}");
                    }
                    Ok(vec![(0, vec![0])])
                }
            }
            Op::LoadDisk { entry, hash } => {
                let dir = crate::kv_disk::disk_dir();
                let stripe_spec = group.filter(|g| g.size() > 1).map(|g| (g.rank() as u32, g.size() as u32));
                let local_ok = i32::from(crate::kv_disk::has_valid_file_for(&dir, hash, stripe_spec));
                let all_have = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[local_ok], &[1]))?;
                        s.eval()?;
                        s.item::<i32>() == g.size()
                    }
                    _ => local_ok == 1,
                };
                if !all_have {
                    return Ok(vec![(0, vec![0])]);
                }
                let t0 = std::time::Instant::now();
                let raw_res = match &self.disk_prefetcher {
                    Some(pf) => pf.take_raw_or_read(&dir, hash),
                    None => crate::kv_disk::read_raw_file(&dir, hash).map_err(Exception::custom),
                };
                let parsed = raw_res.and_then(|raw| crate::kv_disk::parse_snapshot_any(&raw, hash));
                let (is_full, is_striped, is_canonical) = match &parsed {
                    Ok(crate::kv_disk::ParsedSnapshot::Full(_)) => (1i32, 0i32, 0i32),
                    Ok(crate::kv_disk::ParsedSnapshot::Striped { stripe_rank, stripe_world, .. })
                        if stripe_spec == Some((*stripe_rank, *stripe_world)) =>
                    {
                        (0i32, 1i32, 0i32)
                    }
                    Ok(crate::kv_disk::ParsedSnapshot::Canonical { .. }) => (0i32, 0i32, 1i32),
                    _ => (0i32, 0i32, 0i32),
                };
                let (all_full, all_striped, all_canonical) = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[is_full, is_striped, is_canonical], &[3]))?;
                        s.eval()?;
                        let sl = s.as_slice::<i32>();
                        (sl[0] == g.size(), sl[1] == g.size(), sl[2] == g.size())
                    }
                    _ => (is_full == 1, false, is_canonical == 1),
                };
                if !all_full && !all_striped && !all_canonical {
                    if let Err(e) = parsed {
                        eprintln!("[kv-disk] parse {} failed: {e}", hash);
                    }
                    return Ok(vec![(0, vec![0])]);
                }
                let (loaded_snap, was_striped) = if all_canonical {
                    let Ok(crate::kv_disk::ParsedSnapshot::Canonical {
                        meta,
                        canonical_world,
                        mut chunk_indices,
                        chunk_len,
                        mut chunks_u32,
                        file_bytes,
                    }) = parsed
                    else {
                        unreachable!()
                    };
                    if chunk_indices.len() == canonical_world as usize {
                        let c_u32 = (chunk_len as usize) / 4;
                        let pairs: Vec<(u32, &[u32])> = chunk_indices
                            .iter()
                            .enumerate()
                            .map(|(i, &cid)| (cid, &chunks_u32[i * c_u32..(i + 1) * c_u32]))
                            .collect();
                        (
                            crate::kv_disk::reassemble_canonical_chunks(
                                meta,
                                &pairs,
                                canonical_world,
                                chunk_len,
                                file_bytes,
                            ),
                            false,
                        )
                    } else if let Some(g) = group.filter(|g| g.size() > 1) {
                        let world = g.size() as u32;
                        let per_rank = (canonical_world / world).max(1) as usize;
                        // ADR 0006 Decision 4: if written under TP=4 (1 chunk/Mac) and now reading under TP=2
                        // (needs 2 chunks/Mac), pull this rank's missing canonical chunk(s) from peer over TB5!
                        if chunk_indices.len() < per_rank && canonical_world % world == 0 {
                            let need_more = per_rank - chunk_indices.len();
                            let peers = crate::kv_peer::configured_peer_addrs();
                            // Deterministic partner chunk: rank r holding [r] pairs with [r + world].
                            let mut want: Vec<u32> = Vec::with_capacity(need_more);
                            for step in 1..=(need_more as u32) {
                                let cid = (g.rank() as u32 + step * world) % canonical_world;
                                if !chunk_indices.contains(&cid) {
                                    want.push(cid);
                                }
                            }
                            if let Ok(Some(fetched)) = crate::kv_peer::fetch_from_peers(&peers, hash, &want, 0) {
                                chunk_indices.extend_from_slice(&fetched.chunk_indices);
                                chunks_u32.extend_from_slice(&fetched.payload_u32);
                            }
                        } else if chunk_indices.len() > per_rank {
                            // Written under TP=2 (2 chunks/Mac), now reading under TP=4 (1 chunk/Mac): slice local chunk.
                            let want_cid = g.rank() as u32 % canonical_world;
                            if let Some(sliced) = crate::kv_disk::slice_canonical_chunk(
                                &chunks_u32,
                                &chunk_indices,
                                chunk_len,
                                want_cid,
                            ) {
                                chunk_indices = vec![want_cid];
                                chunks_u32 = sliced;
                            }
                        }
                        (
                            crate::kv_disk::reconstruct_from_canonical_chunks(
                                meta,
                                &chunk_indices,
                                &chunks_u32,
                                canonical_world,
                                chunk_len,
                                file_bytes,
                                g,
                            ),
                            true,
                        )
                    } else {
                        (Err(Exception::custom("kv_disk: canonical snapshot requires multi-rank group")), false)
                    }
                } else if all_striped {
                    let g = group.expect("all_striped requires multi-rank group");
                    let Ok(crate::kv_disk::ParsedSnapshot::Striped { meta, stripe_u32, file_bytes, .. }) = parsed else {
                        unreachable!()
                    };
                    (crate::kv_disk::reconstruct_from_stripe(meta, &stripe_u32, file_bytes, g), true)
                } else {
                    let Ok(crate::kv_disk::ParsedSnapshot::Full(snap)) = parsed else {
                        unreachable!()
                    };
                    (Ok(snap), false)
                };
                let loaded = loaded_snap.and_then(|snap| {
                    crate::kv_disk::STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::kv_disk::STATS[2].fetch_add(snap.file_bytes, std::sync::atomic::Ordering::Relaxed);
                    crate::kv_disk::STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    Session::from_disk_snapshot(snap)
                });
                let ok_load = i32::from(loaded.is_ok());
                let all_loaded = match group {
                    Some(g) if g.size() > 1 => {
                        let s = g.all_sum(&mlx_rs::Array::from_slice(&[ok_load], &[1]))?;
                        s.eval()?;
                        s.item::<i32>() == g.size()
                    }
                    _ => ok_load == 1,
                };
                if all_loaded {
                    let sess = loaded.expect("all_loaded implies ok");
                    if timed() {
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        let mb = sess.nbytes() as f64 / 1e6;
                        let kind = if was_striped { "striped-4x" } else { "replicated" };
                        eprintln!(
                            "[kv-disk] loaded {} ({}, {} tokens, {:.1} MB) into entry {} in {:.1} ms ({:.2} GB/s)",
                            hash,
                            kind,
                            sess.position,
                            mb,
                            entry,
                            ms,
                            mb / ms.max(0.01)
                        );
                    }
                    self.cache.insert(*entry, sess);
                    self.touch_disk_local(hash.clone());
                    Ok(vec![(1, vec![1])])
                } else {
                    if let Err(e) = loaded {
                        eprintln!("[kv-disk] load {} failed: {e}", hash);
                    }
                    Ok(vec![(0, vec![0])])
                }
            }
            Op::ImportKdn { entry, frames_b64, history } => {
                let mut slots = Vec::with_capacity(frames_b64.len());
                for (idx, b64) in frames_b64.iter().enumerate() {
                    let raw = crate::vision::decode_base64(b64)
                        .map_err(|e| Exception::custom(format!("import_kdn base64[{idx}]: {e}")))?;
                    let frame = lmkdn::KdnChunkFrame::from_bytes(&raw)
                        .map_err(|e| Exception::custom(format!("import_kdn frame[{idx}]: {e}")))?;
                    let decoded = lmkdn::decode_dsv41_chunk(&frame)
                        .map_err(|e| Exception::custom(format!("import_kdn decode[{idx}]: {e}")))?;
                    let slot = crate::kdn_bridge::MlxUnifiedSlot::from_host_chunk(
                        &decoded.host,
                        decoded.swa_elided,
                    )
                    .map_err(|e| Exception::custom(format!("import_kdn mlx slot[{idx}]: {e}")))?;
                    slots.push(slot);
                }
                slots.sort_by_key(|s| s.token_start);
                let sess = Session::from_kdn_slots(
                    &slots,
                    self.model.num_blocks() as usize,
                    self.model.num_engrams(),
                    *history,
                )?;
                self.cache.insert(*entry, sess);
                Ok(vec![(1, vec![1])])
            }
            Op::Warm => {
                self.warm(group)?;
                Ok(Vec::new())
            }
            Op::Set { name, value } => {
                if name == "kv_disk_flush" {
                    if let Some(w) = &self.disk_writer {
                        w.flush();
                    }
                    if let Some(g) = group.filter(|g| g.size() > 1) {
                        let barrier = mlx_rs::Array::from_slice(&[1i32], &[1]);
                        g.all_sum(&barrier)?.eval()?;
                    }
                    let saves = crate::kv_disk::STATS[0].load(std::sync::atomic::Ordering::Relaxed);
                    let loads = crate::kv_disk::STATS[1].load(std::sync::atomic::Ordering::Relaxed);
                    let bytes = crate::kv_disk::STATS[2].load(std::sync::atomic::Ordering::Relaxed);
                    let ns = crate::kv_disk::STATS[3].load(std::sync::atomic::Ordering::Relaxed);
                    let gb_s = if ns > 0 { (bytes as f64 / 1e9) / (ns as f64 / 1e9) } else { 0.0 };
                    eprintln!("[kv-disk] flushed: saves={saves} loads={loads} read={:.1} MB ({gb_s:.2} GB/s)", bytes as f64 / 1e6);
                    return Ok(Vec::new());
                }
                if name == "group_stats" {
                    // a snapshot of the group policy's counters (no change): the RSI loop's before / after a run
                    use std::sync::atomic::Ordering::Relaxed;
                    let g = &self.gpol;
                    let by_pos: Vec<String> = crate::policy::GROUP_POS
                        .iter()
                        .map(|c| format!("{}/{} ({:.0})", c[1].load(Relaxed), c[0].load(Relaxed), c[2].load(Relaxed) as f64 / 1e6))
                        .collect();
                    eprintln!(
                        "[serve] group stats: {} rounds; drafts {} verified, {} accepted ({:.1} predicted; by position {}); {} rounds skipped",
                        GROUP_ROUNDS_DONE.load(Relaxed), g.verified, g.accepted, g.predicted, by_pos.join(" "), g.drafting.skipped
                    );
                    return Ok(Vec::new());
                }
                if name == "engram_ram" {
                    if *value != 0 {
                        let Some(g) = group.filter(|g| g.size() > 1) else {
                            return Err(Exception::custom("engram_ram requires a multi-rank group"));
                        };
                        self.model.load_engram_ram(g.rank(), g.size())?;
                        crate::engram_store::set_ram(true);
                        let barrier = mlx_rs::Array::from_slice(&[1i32], &[1]);
                        g.all_sum(&barrier)?.eval()?;
                    } else {
                        crate::engram_store::set_ram(false);
                    }
                    eprintln!("[serve] switch {name} = {value}");
                    return Ok(Vec::new());
                }
                if name == "group_fixed" {
                    // the group policy's own `fixed` (verify every draft that fits): a lab switch
                    self.gpol.fixed = *value != 0;
                    eprintln!("[serve] switch {name} = {value}");
                } else if set_switch(name, *value) {
                    eprintln!("[serve] switch {name} = {value}");
                } else {
                    eprintln!("[serve] no switch named {name:?}: nothing changed");
                }
                Ok(Vec::new())
            }
            Op::Quit => Ok(Vec::new()),
        }
    }

    fn step(&mut self, slots: &[i32], group: Option<&Group>, copy: Option<&[i32]>, group_copies: Option<&[Vec<i32>]>, copy_probs: Option<&[f32]>, copy_extender: Option<crate::model::CopyExtendFn<'_>>) -> Result<Vec<(i32, Vec<i32>)>, Exception> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let missing = || Exception::custom("step: a slot without a session");
        let tm = std::time::Instant::now();
        if slots.len() == 1 && self.model.dspark.is_some() {
            let k = slots[0];
            let scratch = (0..self.sessions.len() as i32)
                .find(|&idx| idx != k && self.sessions[idx as usize].is_none());
            let s = self.sessions[k as usize].as_mut().ok_or_else(missing)?;
            let l = self.live[k as usize].as_mut().ok_or_else(missing)?;
            // a request's first round absorbs the GPU work its prompt left queued (its draft measured 13-17 ms against
            // 4.4 ms after: windows 46 and 47): that round's costs and drafting record are not kept
            let before = if l.rounds == 0 { Some(l.pol.clone()) } else { None };
            let (toks, _) = match copy {
                Some(drafts) => self.model.copy_round_with(&mut self.batch, k, s, l.last, &mut l.pol, &l.sampling, group, drafts)?,
                None => self.model.dspark_round_with_extend(&mut self.batch, k, scratch, s, l.last, &mut l.pol, &l.sampling, group, copy_extender)?,
            };
            if let Some(b) = before {
                l.pol.cost = b.cost;
                l.pol.drafting = b.drafting;
                l.pol.draft_ms = b.draft_ms;
                l.pol.drafted = b.drafted;
            }
            l.rounds += 1;
            l.committed += toks.len();
            l.last = *toks.last().ok_or_else(|| Exception::custom("a round committed no token"))?;
            slow_step(tm, 1, toks.len());
            return Ok(vec![(k, toks)]);
        }
        let mut sess = Vec::with_capacity(slots.len());
        for &k in slots {
            sess.push(self.sessions[k as usize].take().ok_or_else(missing)?);
        }
        let pos0: Vec<i32> = sess.iter().map(|s| s.position).collect();
        let lasts: Vec<i32> = slots.iter().map(|&k| self.live[k as usize].as_ref().map(|l| l.last).unwrap_or(0)).collect();
        if group_rounds() && self.model.dspark.is_some() && slots.len() <= group_max().min(crate::policy::MAX_GROUP_ROWS) {
            // a group round: every session's block drafted in one stage pass, one verify, each keeps its prefix
            let samplings: Vec<Sampling> = slots.iter().map(|&k| self.live[k as usize].as_ref().map(|l| l.sampling).unwrap_or(Sampling::greedy())).collect();
            let done = self.model.dspark_group_round_with_copies(&mut self.batch, slots, &mut sess, &lasts, &samplings, &mut self.gpol, group, group_copies, copy_probs, Some(&mut self.last_verified));
            for (&k, s) in slots.iter().zip(sess) {
                self.sessions[k as usize] = Some(s);
            }
            let toks = done?;
            let mut out = Vec::with_capacity(slots.len());
            let mut n_tok = 0;
            for (&k, t) in slots.iter().zip(toks) {
                if let Some(l) = self.live[k as usize].as_mut() {
                    l.last = *t.last().ok_or_else(|| Exception::custom("a group round committed no token for a slot"))?;
                    l.committed += t.len();
                    l.rounds += 1;
                }
                n_tok += t.len();
                out.push((k, t));
            }
            slow_step(tm, slots.len(), n_tok);
            // the group's policy every 100 group rounds (rank 0's log carries it)
            let r = GROUP_ROUNDS_DONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if r % 100 == 0 {
                let g = &self.gpol;
                // by block position: accepted / verified (predicted)
                let by_pos: Vec<String> = crate::policy::GROUP_POS
                    .iter()
                    .map(|c| {
                        let (v, a, p) = (c[0].load(std::sync::atomic::Ordering::Relaxed), c[1].load(std::sync::atomic::Ordering::Relaxed), c[2].load(std::sync::atomic::Ordering::Relaxed));
                        format!("{a}/{v} ({:.0})", p as f64 / 1e6)
                    })
                    .collect();
                eprintln!(
                    "[serve] group rounds: {r} in all; drafts {} verified, {} accepted ({:.1} predicted; by position {}); drafting gain {:.1} ms spent {:.1} ms a drafted round, {} rounds skipped; verify plain {}: {:.1} ms, a draft row {:.2} ms; a draft {:.1} ms",
                    g.verified, g.accepted, g.predicted, by_pos.join(" "), g.drafting.gain, g.drafting.spent, g.drafting.skipped, slots.len(), g.cost.plain_ms(slots.len()), g.cost.row_ms(), g.draft_ms
                );
            }
            return Ok(out);
        }
        // Batched steps take `step_batch` (measured on one Mac, 8 sessions: 668-727 tok/s against 434-537 on
        // `step_block`); a session's drafter then misses the rows it decoded in company until its ring refills.
        // `DSV41_SERVE_BLOCK_BATCH=1`: `step_block`, which commits every session's main rows.
        static PLAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let plain = *PLAIN.get_or_init(|| std::env::var("DSV41_SERVE_BLOCK_BATCH").is_err());
        let stepped = match self.model.dspark.as_ref().filter(|_| !plain) {
            Some(ds) => {
                let toks: Vec<Vec<i32>> = lasts.iter().map(|&t| vec![t]).collect();
                self.model.step_block(&mut self.batch, slots, &mut sess, &toks, &ds.targets, group)
            }
            None => self.model.step_batch_logits(&mut self.batch, slots, &mut sess, &lasts, group).map(|l| (l, None)),
        };
        // the sessions go back whatever the step did
        let (logits, mh) = match stepped {
            Ok(v) => v,
            Err(e) => {
                for (&k, s) in slots.iter().zip(sess) {
                    self.sessions[k as usize] = Some(s);
                }
                return Err(e);
            }
        };
        let rows: Vec<(Sampling, i32)> = slots.iter().zip(&pos0).map(|(&k, &p)| (self.live[k as usize].as_ref().map(|l| l.sampling).unwrap_or(Sampling::greedy()), p + 1)).collect();
        let next = self.model.sample_rows(&logits, &rows, group);
        if let (Some(mh), true) = (&mh, next.is_ok()) {
            for (i, &k) in slots.iter().enumerate() {
                self.batch.commit_main(self.model, k, pos0[i], &mh.index((i as i32..i as i32 + 1, ..)))?;
            }
            mlx_rs::transforms::async_eval(self.batch.stage_rings.iter())?;
        }
        for (&k, s) in slots.iter().zip(sess) {
            self.sessions[k as usize] = Some(s);
        }
        let next = next?;
        let mut out = Vec::with_capacity(slots.len());
        for (&k, &t) in slots.iter().zip(&next) {
            if let Some(l) = self.live[k as usize].as_mut() {
                l.last = t;
            }
            out.push((k, vec![t]));
        }
        slow_step(tm, slots.len(), slots.len());
        Ok(out)
    }

    /// Compiles what serving meets, on throwaway sessions: prompt reads of a few widths (with the row groups a
    /// tensor group takes from 4,096 rows), the drafter's verify widths, a batched step of every width.
    fn warm(&mut self, group: Option<&Group>) -> Result<(), Exception> {
        let t = std::time::Instant::now();
        let ids = |n: usize, salt: usize| -> Vec<i32> { (0..n).map(|i| 1000 + ((i * 7919 + salt * 104_729) % 60_000) as i32).collect() };
        for (n, salt) in [(600usize, 1usize), (5_000, 2), (13_000, 3)] {
            let mut s = self.model.session();
            let l = self.model.extend_chunked(&mut s, &ids(n, salt), group, prompt_chunk())?;
            l.eval()?;
            eprintln!("[serve] warm: a {n}-token prompt read ({:.1} s)", t.elapsed().as_secs_f64());
        }
        let slots = self.slots() as i32;
        for k in 0..slots {
            let op = Op::Admit { slot: k, from: None, slice: None, stable: ids(300, 10 + k as usize), suffix: vec![128804, 128821], keep: None, sampling: Sampling { temperature: 1.0, seed: k as u64 }, vision: None };
            self.apply(&op, group)?;
        }
        eprintln!("[serve] warm: {slots} sessions admitted ({:.1} s)", t.elapsed().as_secs_f64());
        if self.model.dspark.is_some() {
            let s = self.sessions[0].as_mut().expect("slot 0");
            let last = self.live[0].as_ref().map(|l| l.last).unwrap_or(0);
            self.model.warm_rounds(&mut self.batch, 0, s, last, group)?;
            for _ in 0..3 {
                self.step(&[0], group, None, None, None, None)?;
            }
        }
        eprintln!("[serve] warm: drafter rounds done ({:.1} s)", t.elapsed().as_secs_f64());
        for n in 2..=slots {
            let all: Vec<i32> = (0..n).collect();
            self.step(&all, group, None, None, None, None)?;
        }
        eprintln!("[serve] warm: batched steps of 2 to {slots} sessions done ({:.1} s)", t.elapsed().as_secs_f64());
        if group_rounds() && self.model.dspark.is_some() {
            // every group size's draft and verify shapes compiled before traffic (their first rounds would have made the
            // group's drafting record judge drafting by compile times): drafting forced, then the record reset
            self.gpol.fixed = true;
            for n in 2..=slots.min(group_max() as i32) {
                let all: Vec<i32> = (0..n).collect();
                for _ in 0..2 {
                    self.step(&all, group, None, None, None, None)?;
                }
            }
            self.gpol.fixed = false;
            let cost = std::mem::take(&mut self.gpol.cost);
            self.gpol = RoundPolicy { cost, ..Default::default() };
            for row in &crate::policy::GROUP_POS {
                for c in row {
                    c.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            eprintln!("[serve] warm: group rounds of 2 to {slots} sessions done ({:.1} s)", t.elapsed().as_secs_f64());
        }
        for k in 0..slots {
            self.apply(&Op::Free { slot: k }, group)?;
        }
        // the warm-up's drafting record is not the traffic's (its verify costs are the machine's: kept)
        let cost = std::mem::take(&mut self.pol.cost);
        self.pol = RoundPolicy { cost, ..Default::default() };
        eprintln!("[serve] warm in {:.1} s", t.elapsed().as_secs_f64());
        Ok(())
    }
}
