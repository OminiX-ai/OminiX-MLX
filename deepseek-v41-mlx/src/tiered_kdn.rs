//! ADR 0007 Phase 4 + OminiX-Ascend PR #3 Parity:
//! LMKDN001 Persistent 3-Tier KV Store (`L2 Host RAM <-> branch_ram <-> L3 NVMe SSD`) with:
//! - **Fast O(1) header-only startup hydration** of existing `.kdn` files on `DSV41_L3_SSD_DIR`
//!   (reads only `24 + hdr_len` bytes, cleans up stale `.kdn.tmp.*` crash artifacts, immediately
//!   advertises `tier = "ssd"` in `GET /v1/oasp/kv/directory`).
//! - **Semantic 3-tier spillover (`oasp-semantic::SpillTierDirective`)**:
//!   - `RamAndSsd` / `Default` (`immutable_prefix`, `tier = "l2"`) → `TieredKvStore` (L2 RAM + L3 `.kdn` SSD)
//!   - `RamOnly` (`branch_point` / `reasoning_cut`, `tier = "l1.5"`) → dedicated `branch_ram` O(log n) LRU
//!     overlay (**0 NVMe SSD writes**, protects non-replaceable Mac Studio SSD TBW!)
//!   - `SkipSpill` / `HbmOnly` (`ephemeral`, `tier = "none"`) → skipped cleanly (0 RAM/SSD pollution)
//! - **Parallel `rayon` NVMe L3 reads & frame serialization** (`get_frames_parallel` + parallel
//!   base64 encoding) saturating Apple Silicon's idle CPU cores & internal NVMe bandwidth.
//! - **Background `auto_spill` configuration** + unified JSON telemetry (`l2_ram_kv`, `l3_ssd_kv`)
//!   aligned with `OminiX-Ascend` PR #3 (`c7f1c935`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use lmkdn::addressing::{ChunkId, KvDirectoryEntry, PrefixChainHasher};
use lmkdn::codec::KdnChunkFrame;
use lmkdn::dsv41::{DSV41_DEFAULT_BLOCK_TOKENS, DSV41_PROFILE_ID};
use lmkdn::profile::KvTensorRole;
use lmkdn::store::{KvObjectStore, KvTier, TierWritePolicy, TieredKvStore, TieredStoreConfig};
use oasp_semantic::SpillTierDirective;
use rayon::prelude::*;
use serde_json::{json, Value};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct TieredChunkMeta {
    pub chunk_id: ChunkId,
    pub model_id: String,
    pub profile_id: String,
    pub token_start: usize,
    pub token_count: usize,
    pub has_swa: bool,
    pub wire_bytes: u64,
    pub last_hit_unix_ms: u64,
}

impl TieredChunkMeta {
    pub fn from_frame(frame: &KdnChunkFrame, wire_bytes: u64) -> Self {
        let has_swa = !frame.swa_elided
            && frame
                .tensors
                .iter()
                .any(|t| t.role == KvTensorRole::SwaWindow);
        Self {
            chunk_id: frame.chunk_id,
            model_id: frame.model_id.clone(),
            profile_id: frame.profile_id.clone(),
            token_start: frame.token_start,
            token_count: frame.token_count,
            has_swa,
            wire_bytes,
            last_hit_unix_ms: now_unix_ms(),
        }
    }
}

/// Strict `O(log n)` LRU bounded host-RAM overlay for `SpillTierDirective::RamOnly`
/// (`branch_point` / `reasoning_cut` / `l1.5`) so transient branches never write to NVMe SSD.
struct LruBranchInner {
    seq: u64,
    map: HashMap<ChunkId, (u64, Vec<u8>)>,
    age: BTreeMap<(u64, ChunkId), usize>,
    total_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

struct LruBranchRamStore {
    max_bytes: usize,
    inner: Mutex<LruBranchInner>,
}

impl LruBranchRamStore {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(64 << 20),
            inner: Mutex::new(LruBranchInner {
                seq: 0,
                map: HashMap::new(),
                age: BTreeMap::new(),
                total_bytes: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    fn put(&self, frame: &KdnChunkFrame) -> Result<(usize, Vec<ChunkId>), String> {
        let bytes = frame
            .to_bytes()
            .map_err(|e| format!("serialize branch_ram frame: {e}"))?;
        let n = bytes.len();
        if n > self.max_bytes {
            return Err(format!(
                "chunk {} ({n} B) exceeds branch_ram cap ({} B)",
                frame.chunk_id.short_hex(),
                self.max_bytes
            ));
        }
        let mut g = self.inner.lock().unwrap();
        let mut evicted = Vec::new();
        if let Some((old_seq, old_bytes)) = g.map.remove(&frame.chunk_id) {
            g.age.remove(&(old_seq, frame.chunk_id));
            g.total_bytes = g.total_bytes.saturating_sub(old_bytes.len());
        }
        while g.total_bytes + n > self.max_bytes {
            let Some((&(v_seq, v_id), _)) = g.age.iter().next() else {
                break;
            };
            g.age.remove(&(v_seq, v_id));
            if let Some((_, v_bytes)) = g.map.remove(&v_id) {
                g.total_bytes = g.total_bytes.saturating_sub(v_bytes.len());
                g.evictions += 1;
                evicted.push(v_id);
            }
        }
        g.seq = g.seq.wrapping_add(1);
        let s = g.seq;
        g.total_bytes += n;
        g.age.insert((s, frame.chunk_id), n);
        g.map.insert(frame.chunk_id, (s, bytes));
        Ok((n, evicted))
    }

    fn get(&self, cid: &ChunkId) -> Result<Option<KdnChunkFrame>, String> {
        let raw_opt = {
            let mut g = self.inner.lock().unwrap();
            if let Some((old_seq, raw)) = g.map.remove(cid) {
                g.age.remove(&(old_seq, *cid));
                g.seq = g.seq.wrapping_add(1);
                let s = g.seq;
                let len = raw.len();
                let raw_clone = raw.clone();
                g.age.insert((s, *cid), len);
                g.map.insert(*cid, (s, raw));
                g.hits += 1;
                Some(raw_clone)
            } else {
                g.misses += 1;
                None
            }
        };
        match raw_opt {
            Some(raw) => KdnChunkFrame::from_bytes(&raw)
                .map(Some)
                .map_err(|e| format!("decode branch_ram frame: {e}")),
            None => Ok(None),
        }
    }

    fn contains(&self, cid: &ChunkId) -> bool {
        self.inner.lock().unwrap().map.contains_key(cid)
    }

    fn remove(&self, cid: &ChunkId) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some((old_seq, old_bytes)) = g.map.remove(cid) {
            g.age.remove(&(old_seq, *cid));
            g.total_bytes = g.total_bytes.saturating_sub(old_bytes.len());
            true
        } else {
            false
        }
    }

    fn stats(&self) -> (usize, u64, u64, u64, u64) {
        let g = self.inner.lock().unwrap();
        (g.map.len(), g.total_bytes as u64, g.hits, g.misses, g.evictions)
    }
}

/// Runtime options for [`TieredKdnStore`].
#[derive(Clone, Debug)]
pub struct TieredKdnConfig {
    pub ssd_dir: PathBuf,
    pub l2_ram_bytes: usize,
    pub l3_ssd_bytes: Option<usize>,
    pub write_policy: TierWritePolicy,
    pub auto_spill: bool,
    pub auto_spill_min_tokens: usize,
}

impl TieredKdnConfig {
    pub fn from_env() -> Self {
        let ssd_dir = std::env::var("DSV41_L3_SSD_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::kv_disk::disk_dir().join("kdn-l3"));
        let ram_gb: usize = std::env::var("DSV41_L2_RAM_KV_GB")
            .ok()
            .or_else(|| std::env::var("DSV41_L2_RAM_GB").ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(4);
        let ssd_gb: usize = std::env::var("DSV41_L3_SSD_KV_GB")
            .ok()
            .or_else(|| std::env::var("DSV41_L3_SSD_GB").ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(256);
        let write_policy = match std::env::var("DSV41_L3_WRITE_POLICY")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("write_back") | Some("write-back") | Some("wb") => TierWritePolicy::WriteBack,
            _ => TierWritePolicy::WriteThroughL2,
        };
        let auto_spill = std::env::var("DSV41_AUTO_TIER_SPILL")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let auto_spill_min_tokens: usize = std::env::var("DSV41_AUTO_SPILL_MIN_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(DSV41_DEFAULT_BLOCK_TOKENS)
            .max(DSV41_DEFAULT_BLOCK_TOKENS);
        Self {
            ssd_dir,
            l2_ram_bytes: ram_gb.max(1).saturating_mul(1usize << 30),
            l3_ssd_bytes: if ssd_gb > 0 {
                Some(ssd_gb.saturating_mul(1usize << 30))
            } else {
                None
            },
            write_policy,
            auto_spill,
            auto_spill_min_tokens,
        }
    }
}

/// Manages `LMKDN001` RAM + `branch_ram` + NVMe SSD `.kdn` frames for `dsv41-serve`.
pub struct TieredKdnStore {
    config: TieredKdnConfig,
    store: TieredKvStore,
    branch_ram: LruBranchRamStore,
    node_id: String,
    meta: RwLock<HashMap<ChunkId, TieredChunkMeta>>,
    pub spills: AtomicU64,
    pub auto_spills: AtomicU64,
    pub spilled_chunks: AtomicU64,
    pub restores: AtomicU64,
    pub restored_chunks: AtomicU64,
    pub restored_from_ram: AtomicU64,
    pub restored_from_ssd: AtomicU64,
    pub skipped_ephemeral_chunks: AtomicU64,
    pub ram_only_branch_chunks: AtomicU64,
    pub hydrated_on_startup: AtomicU64,
}

impl TieredKdnStore {
    /// Opens a `TieredKdnStore` with explicit config and hydrates headers of pre-existing `.kdn`
    /// files on startup (cleaning up any stale `.kdn.tmp.*` artifacts from earlier SIGKILLs).
    pub fn open_with_config(config: TieredKdnConfig, node_id: &str) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&config.ssd_dir)
            .map_err(|e| format!("create L3 SSD dir {:?}: {e}", config.ssd_dir))?;

        let mut meta_map = HashMap::new();
        let mut hydrated = 0u64;
        if let Ok(rd) = std::fs::read_dir(&config.ssd_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let fname = ent.file_name();
                let Some(s) = fname.to_str() else { continue };
                if s.contains(".kdn.tmp.") {
                    let _ = std::fs::remove_file(&p);
                    continue;
                }
                if let Some(hex) = s.strip_suffix(".kdn") {
                    if let Ok(expected_cid) = ChunkId::from_hex(hex) {
                        if let Some(m) = read_kdn_header_meta(&p) {
                            if m.chunk_id == expected_cid {
                                meta_map.insert(m.chunk_id, m);
                                hydrated += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut cfg = TieredStoreConfig::new(config.l2_ram_bytes, config.l3_ssd_bytes);
        cfg.write_policy = config.write_policy;
        cfg.promote_l2_to_l15_on_hit = true;
        let store = TieredKvStore::open(cfg, &config.ssd_dir, None)
            .map_err(|e| format!("open LMKDN TieredKvStore at {:?}: {e}", config.ssd_dir))?;

        let branch_ram_cap = (config.l2_ram_bytes / 4).max(64 << 20);
        Ok(Arc::new(Self {
            config,
            store,
            branch_ram: LruBranchRamStore::new(branch_ram_cap),
            node_id: node_id.to_string(),
            meta: RwLock::new(meta_map),
            spills: AtomicU64::new(0),
            auto_spills: AtomicU64::new(0),
            spilled_chunks: AtomicU64::new(0),
            restores: AtomicU64::new(0),
            restored_chunks: AtomicU64::new(0),
            restored_from_ram: AtomicU64::new(0),
            restored_from_ssd: AtomicU64::new(0),
            skipped_ephemeral_chunks: AtomicU64::new(0),
            ram_only_branch_chunks: AtomicU64::new(0),
            hydrated_on_startup: AtomicU64::new(hydrated),
        }))
    }

    pub fn open(
        ssd_dir: impl AsRef<Path>,
        node_id: &str,
        l2_ram_bytes: usize,
        l3_ssd_bytes: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        Self::open_with_config(
            TieredKdnConfig {
                ssd_dir: ssd_dir.as_ref().to_path_buf(),
                l2_ram_bytes,
                l3_ssd_bytes,
                write_policy: TierWritePolicy::WriteThroughL2,
                auto_spill: true,
                auto_spill_min_tokens: DSV41_DEFAULT_BLOCK_TOKENS,
            },
            node_id,
        )
    }

    pub fn from_env(node_id: &str) -> Result<Arc<Self>, String> {
        Self::open_with_config(TieredKdnConfig::from_env(), node_id)
    }

    pub fn config(&self) -> &TieredKdnConfig {
        &self.config
    }

    pub fn ssd_dir(&self) -> &Path {
        &self.config.ssd_dir
    }

    pub fn auto_spill_enabled(&self) -> bool {
        self.config.auto_spill
    }

    pub fn auto_spill_min_tokens(&self) -> usize {
        self.config.auto_spill_min_tokens
    }

    /// Returns current storage tier of `cid` (`branch_ram` checked first, then `TieredKvStore`).
    pub fn locate(&self, cid: &ChunkId) -> Option<KvTier> {
        if self.branch_ram.contains(cid) {
            return Some(KvTier::L15HostRam);
        }
        self.store.locate(cid).ok().flatten()
    }

    /// Stores one canonical `LMKDN001` frame in L2 RAM (and immediately demotes to L3 `.kdn` SSD
    /// when `force_ssd` is true).
    pub fn put_frame(&self, frame: &KdnChunkFrame, force_ssd: bool) -> Result<usize, String> {
        self.put_frame_with_directive(frame, SpillTierDirective::Default, force_ssd)
    }

    /// Stores one canonical `LMKDN001` frame honoring a semantic [`SpillTierDirective`]:
    /// - `SkipSpill` / `HbmOnly` → skipped cleanly (0 RAM/SSD writes).
    /// - `RamOnly` (`branch_point` / `l1.5`) → stored in `branch_ram` overlay ONLY (0 SSD writes!).
    /// - `RamAndSsd` / `Default` (`immutable_prefix` / `l2`) → stored in `TieredKvStore` (and
    ///   demoted from L2 RAM to L3 SSD when `force_ssd` is true).
    pub fn put_frame_with_directive(
        &self,
        frame: &KdnChunkFrame,
        directive: SpillTierDirective,
        force_ssd: bool,
    ) -> Result<usize, String> {
        match directive {
            SpillTierDirective::SkipSpill | SpillTierDirective::HbmOnly => {
                self.skipped_ephemeral_chunks.fetch_add(1, Ordering::Relaxed);
                return Ok(0);
            }
            SpillTierDirective::RamOnly => {
                let (written, evicted) = self.branch_ram.put(frame)?;
                if !evicted.is_empty() {
                    let mut mg = self.meta.write().unwrap();
                    for vid in evicted {
                        if self.store.locate(&vid).ok().flatten().is_none() {
                            mg.remove(&vid);
                        }
                    }
                }
                let m = TieredChunkMeta::from_frame(frame, written as u64);
                self.meta.write().unwrap().insert(frame.chunk_id, m);
                self.spilled_chunks.fetch_add(1, Ordering::Relaxed);
                self.ram_only_branch_chunks.fetch_add(1, Ordering::Relaxed);
                return Ok(written);
            }
            SpillTierDirective::RamAndSsd | SpillTierDirective::Default => {}
        }

        // Promoting to durable L2/L3 supersedes any transient RAM-only copy.
        self.branch_ram.remove(&frame.chunk_id);
        let nbytes = self
            .store
            .put(frame)
            .map_err(|e| format!("tiered kdn put {}: {e}", frame.chunk_id))?;
        if force_ssd {
            let _ = self
                .store
                .demote_from_l15(&frame.chunk_id)
                .map_err(|e| format!("tiered kdn demote {}: {e}", frame.chunk_id))?;
        }
        let m = TieredChunkMeta::from_frame(frame, nbytes as u64);
        self.meta.write().unwrap().insert(frame.chunk_id, m);
        self.spilled_chunks.fetch_add(1, Ordering::Relaxed);
        Ok(nbytes)
    }

    /// Reads a chunk by `ChunkId`, checking `branch_ram` first, then `TieredKvStore`
    /// (promoting SSD -> RAM on hit).
    pub fn get_frame(&self, cid: &ChunkId) -> Result<Option<(KdnChunkFrame, KvTier)>, String> {
        if self.branch_ram.contains(cid) {
            if let Some(frame) = self.branch_ram.get(cid)? {
                if let Some(m) = self.meta.write().unwrap().get_mut(cid) {
                    m.last_hit_unix_ms = now_unix_ms();
                }
                return Ok(Some((frame, KvTier::L15HostRam)));
            }
        }
        let tier_before = self
            .store
            .locate(cid)
            .map_err(|e| format!("tiered kdn locate {cid}: {e}"))?;
        let Some(tier) = tier_before else {
            return Ok(None);
        };
        let frame_opt = self
            .store
            .get(cid)
            .map_err(|e| format!("tiered kdn get {cid}: {e}"))?;
        if let Some(frame) = frame_opt {
            if let Some(m) = self.meta.write().unwrap().get_mut(cid) {
                m.last_hit_unix_ms = now_unix_ms();
            }
            return Ok(Some((frame, tier)));
        }
        self.meta.write().unwrap().remove(cid);
        Ok(None)
    }

    /// Parallel multi-thread NVMe + RAM batch fetch using `rayon` worker threads while preserving
    /// exact input chunk order. Returns `(frames, from_ram, from_ssd)`.
    pub fn get_frames_parallel(
        &self,
        chunk_ids: &[ChunkId],
    ) -> Result<(Vec<KdnChunkFrame>, u64, u64), String> {
        if chunk_ids.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        if chunk_ids.len() <= 2 {
            let mut frames = Vec::with_capacity(chunk_ids.len());
            let mut from_ram = 0u64;
            let mut from_ssd = 0u64;
            for cid in chunk_ids {
                match self.get_frame(cid)? {
                    Some((frame, tier)) => {
                        match tier {
                            KvTier::L2LocalNvme => from_ssd += 1,
                            _ => from_ram += 1,
                        }
                        frames.push(frame);
                    }
                    None => break,
                }
            }
            return Ok((frames, from_ram, from_ssd));
        }

        let results: Vec<Result<Option<(KdnChunkFrame, KvTier)>, String>> = chunk_ids
            .par_iter()
            .map(|cid| self.get_frame(cid))
            .collect();
        let mut frames = Vec::with_capacity(results.len());
        let mut from_ram = 0u64;
        let mut from_ssd = 0u64;
        for r in results {
            match r? {
                Some((frame, tier)) => {
                    match tier {
                        KvTier::L2LocalNvme => from_ssd += 1,
                        _ => from_ram += 1,
                    }
                    frames.push(frame);
                }
                None => break,
            }
        }
        Ok((frames, from_ram, from_ssd))
    }

    /// Flushes all `LMKDN001` frames currently in L2 RAM down to L3 `.kdn` NVMe SSD files
    /// (leaving `branch_ram` RAM-only branches untouched with 0 SSD writes!).
    pub fn flush_ram_to_ssd(&self) -> Result<usize, String> {
        self.store
            .flush_l15_to_l2()
            .map_err(|e| format!("tiered kdn l3_flush: {e}"))
    }

    /// Restores the deepest contiguous prefix of `prompt_tokens` available across
    /// `branch_ram ∪ L2 RAM ∪ L3 SSD` using parallel `rayon` reads and parallel frame serialization.
    /// Returns `(frames_b64, swa_elided, hydrated_tokens, from_ram, from_ssd, wire_bytes)`.
    pub fn restore_prefix_frames_b64(
        &self,
        model_id: &str,
        profile_id: &str,
        prompt_tokens: &[i32],
    ) -> Result<Option<(Vec<String>, bool, usize, u64, u64, u64)>, String> {
        let Some((frames, hydrated_tokens, from_ram, from_ssd, _)) =
            self.restore_prefix_frames(model_id, profile_id, prompt_tokens)?
        else {
            return Ok(None);
        };
        let swa_elided = frames.last().is_some_and(|f| f.swa_elided);
        let encoded: Result<Vec<(String, u64)>, String> = frames
            .par_iter()
            .map(|f| {
                let raw = f
                    .to_bytes()
                    .map_err(|e| format!("encode restored frame: {e}"))?;
                let len = raw.len() as u64;
                Ok((crate::vision::encode_base64(&raw), len))
            })
            .collect();
        let encoded = encoded?;
        let wire_bytes: u64 = encoded.iter().map(|(_, n)| *n).sum();
        let frames_b64: Vec<String> = encoded.into_iter().map(|(s, _)| s).collect();
        Ok(Some((
            frames_b64,
            swa_elided,
            hydrated_tokens,
            from_ram,
            from_ssd,
            wire_bytes,
        )))
    }

    /// Restores the deepest contiguous prefix of `prompt_tokens` available across
    /// `branch_ram ∪ L2 RAM ∪ L3 SSD` via parallel `rayon` `get_frames_parallel`.
    /// Returns `(frames, hydrated_tokens, from_ram, from_ssd, wire_bytes)`.
    pub fn restore_prefix_frames(
        &self,
        model_id: &str,
        profile_id: &str,
        prompt_tokens: &[i32],
    ) -> Result<Option<(Vec<KdnChunkFrame>, usize, u64, u64, u64)>, String> {
        let max_chunks = prompt_tokens.len() / DSV41_DEFAULT_BLOCK_TOKENS;
        if max_chunks == 0 {
            return Ok(None);
        }
        let hasher = PrefixChainHasher::new(model_id, profile_id, DSV41_DEFAULT_BLOCK_TOKENS)
            .map_err(|e| format!("PrefixChainHasher: {e}"))?;
        let cids =
            hasher.hash_all_full_blocks(&prompt_tokens[..max_chunks * DSV41_DEFAULT_BLOCK_TOKENS]);

        // O(1) in-memory contiguous prefix scan before launching parallel NVMe/RAM reads.
        let mut hit_count = 0usize;
        for cid in &cids {
            if self.locate(cid).is_some() {
                hit_count += 1;
            } else {
                break;
            }
        }
        if hit_count == 0 {
            return Ok(None);
        }

        let (frames, from_ram, from_ssd) = self.get_frames_parallel(&cids[..hit_count])?;
        if frames.is_empty() {
            return Ok(None);
        }
        let wire_bytes: u64 = frames
            .par_iter()
            .map(|f| f.to_bytes().map(|b| b.len() as u64).unwrap_or(0))
            .sum();
        let hydrated_tokens = frames.len() * DSV41_DEFAULT_BLOCK_TOKENS;
        self.restores.fetch_add(1, Ordering::Relaxed);
        self.restored_chunks
            .fetch_add(frames.len() as u64, Ordering::Relaxed);
        self.restored_from_ram
            .fetch_add(from_ram, Ordering::Relaxed);
        self.restored_from_ssd
            .fetch_add(from_ssd, Ordering::Relaxed);
        Ok(Some((frames, hydrated_tokens, from_ram, from_ssd, wire_bytes)))
    }

    /// Exports `KvDirectoryEntry` records for all RAM & SSD chunks so `GET /v1/oasp/kv/directory`
    /// advertises `tier = "ram"` / `tier = "ssd"` matching `OminiX-Ascend`.
    pub fn directory_entries(&self) -> Vec<KvDirectoryEntry> {
        let guard = self.meta.read().unwrap();
        let mut out = Vec::with_capacity(guard.len());
        for (cid, m) in guard.iter() {
            let tier_str = match self.locate(cid) {
                Some(KvTier::L15HostRam) => "ram",
                Some(KvTier::L2LocalNvme) => "ssd",
                Some(KvTier::L3ObjectStore) => "object_store",
                _ => continue,
            };
            out.push(KvDirectoryEntry {
                chunk_id: *cid,
                model_id: m.model_id.clone(),
                profile_id: m.profile_id.clone(),
                prefix_tokens: m.token_start.saturating_add(m.token_count),
                tier: tier_str.to_string(),
                wire_bytes: m.wire_bytes,
                last_hit_unix_ms: m.last_hit_unix_ms,
                pinned: false,
            });
        }
        out.sort_by(|a, b| {
            a.prefix_tokens
                .cmp(&b.prefix_tokens)
                .then(a.chunk_id.cmp(&b.chunk_id))
        });
        out
    }

    /// Returns `(l2_ram_kv, l3_ssd_kv)` JSON telemetry matching `OminiX-Ascend` PR #3 `/v1/oasp/kv/stats`.
    pub fn stats_json(&self) -> (Value, Value) {
        let m = self.store.metrics();
        let cfg = self.store.config();
        let (br_objs, br_bytes, br_hits, _, br_evictions) = self.branch_ram.stats();
        let wp = match self.config.write_policy {
            TierWritePolicy::WriteBack => "write_back",
            TierWritePolicy::WriteThroughL2 => "write_through",
            TierWritePolicy::WriteThroughAll => "write_through_all",
        };
        let l2 = json!({
            "node_id": self.node_id,
            "objects": m.l15_objects + br_objs,
            "bytes": m.l15_bytes + br_bytes,
            "budget_bytes": cfg.l15_max_bytes,
            "branch_ram_chunks": br_objs,
            "branch_ram_bytes": br_bytes,
            "hits": m.hits_l15 + br_hits,
            "promotions_from_ssd": m.promotions_l2_to_l15,
            "demotions_to_ssd": m.demotions_l15_to_l2,
            "evictions": m.evictions_l15 + br_evictions,
            "spills": self.spills.load(Ordering::Relaxed),
            "auto_spills": self.auto_spills.load(Ordering::Relaxed),
            "auto_spill_enabled": self.config.auto_spill,
            "spilled_chunks": self.spilled_chunks.load(Ordering::Relaxed),
            "skipped_ephemeral_chunks": self.skipped_ephemeral_chunks.load(Ordering::Relaxed),
            "ram_only_branch_chunks": self.ram_only_branch_chunks.load(Ordering::Relaxed),
            "restores": self.restores.load(Ordering::Relaxed),
            "restored_chunks": self.restored_chunks.load(Ordering::Relaxed),
            "restored_from_ram": self.restored_from_ram.load(Ordering::Relaxed),
            "write_policy": wp,
        });
        let l3 = json!({
            "dir": self.config.ssd_dir.display().to_string(),
            "profile_id": DSV41_PROFILE_ID,
            "objects": m.l2_objects,
            "bytes": m.l2_bytes,
            "budget_bytes": cfg.l2_max_bytes,
            "hits": m.hits_l2,
            "evictions": m.evictions_l2,
            "hydrated_on_startup": self.hydrated_on_startup.load(Ordering::Relaxed),
            "restored_from_ssd": self.restored_from_ssd.load(Ordering::Relaxed),
            "write_policy": wp,
        });
        (l2, l3)
    }
}

/// Fast O(1) startup header-only parser for `.kdn` files (`LMKDN001` framing).
/// Reads only the 24-byte binary prefix + JSON header (~1–2 KiB), skipping multi-MB KV payloads.
fn read_kdn_header_meta(path: &Path) -> Option<TieredChunkMeta> {
    #[derive(serde::Deserialize)]
    struct TensorRoleOnly {
        role: KvTensorRole,
    }
    #[derive(serde::Deserialize)]
    struct HeaderLite {
        chunk_id: ChunkId,
        model_id: String,
        profile_id: String,
        token_start: usize,
        token_count: usize,
        #[serde(default)]
        swa_elided: bool,
        #[serde(default)]
        tensors: Vec<TensorRoleOnly>,
    }

    let mut f = File::open(path).ok()?;
    let wire_bytes = f.metadata().ok()?.len();
    if wire_bytes < 28 {
        return None;
    }
    let mut prefix = [0u8; 24];
    f.read_exact(&mut prefix).ok()?;
    if &prefix[0..8] != b"LMKDN001" {
        return None;
    }
    let hdr_len = u32::from_le_bytes(prefix[12..16].try_into().ok()?) as usize;
    let payload_len = u64::from_le_bytes(prefix[16..24].try_into().ok()?);
    let expected = 24u64
        .checked_add(hdr_len as u64)?
        .checked_add(payload_len)?
        .checked_add(4)?;
    if expected != wire_bytes || hdr_len == 0 || hdr_len > (16 << 20) {
        return None;
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf).ok()?;
    let hdr: HeaderLite = serde_json::from_slice(&hdr_buf).ok()?;
    let has_swa = !hdr.swa_elided
        && hdr
            .tensors
            .iter()
            .any(|t| t.role == KvTensorRole::SwaWindow);
    Some(TieredChunkMeta {
        chunk_id: hdr.chunk_id,
        model_id: hdr.model_id,
        profile_id: hdr.profile_id,
        token_start: hdr.token_start,
        token_count: hdr.token_count,
        has_swa,
        wire_bytes,
        last_hit_unix_ms: now_unix_ms(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmkdn::dsv41::{encode_dsv41_chunk, Dsv41CodecOptions, Dsv41HostChunk, Dsv41LayerTensor};
    use lmkdn::profile::TransferPolicy;

    fn make_test_frame(cid: ChunkId, token_start: usize) -> KdnChunkFrame {
        let chunk = Dsv41HostChunk {
            chunk_id: cid,
            model_id: "dsv41".into(),
            token_start,
            token_count: DSV41_DEFAULT_BLOCK_TOKENS,
            long_kv: vec![
                Dsv41LayerTensor::new(KvTensorRole::LongKv, 2, 128, 512, vec![0x3c00u16; 128 * 512]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::LongKv, 8, 128, 512, vec![0x3c00u16; 128 * 512]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::LongKv, 14, 128, 512, vec![0x3c00u16; 128 * 512]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::LongKv, 20, 256, 512, vec![0x3c00u16; 256 * 512]).unwrap(),
            ],
            indexer_keys: vec![
                Dsv41LayerTensor::new(KvTensorRole::IndexerKey, 2, 128, 128, vec![0x3c00u16; 128 * 128]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::IndexerKey, 8, 128, 128, vec![0x3c00u16; 128 * 128]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::IndexerKey, 14, 128, 128, vec![0x3c00u16; 128 * 128]).unwrap(),
                Dsv41LayerTensor::new(KvTensorRole::IndexerKey, 20, 256, 128, vec![0x3c00u16; 256 * 128]).unwrap(),
            ],
            swa_window: Vec::new(),
            carry_states: Vec::new(),
        };
        encode_dsv41_chunk(
            &chunk,
            Dsv41CodecOptions::for_policy(TransferPolicy::ElideSwaTailLossless),
        )
        .unwrap()
    }

    #[test]
    fn tiered_kdn_store_spill_flush_cold_restart_hydrate_and_restore() {
        let dir = std::env::temp_dir().join(format!("dsv41_tiered_kdn_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let tokens: Vec<i32> = (100..(100 + DSV41_DEFAULT_BLOCK_TOKENS as i32)).collect();
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS).unwrap();
        let cid = hasher.hash_all_full_blocks(&tokens)[0];
        let frame = make_test_frame(cid, 0);

        let store1 = TieredKdnStore::open(&dir, "mlx-test", 64 << 20, Some(256 << 20)).unwrap();
        store1.put_frame(&frame, false).unwrap();
        let flushed = store1.flush_ram_to_ssd().unwrap();
        assert_eq!(flushed, 1);
        drop(store1);

        // Simulate full server cold restart: re-open and verify startup hydration -> tier='ssd' -> restore!
        let store2 = TieredKdnStore::open(&dir, "mlx-test", 64 << 20, Some(256 << 20)).unwrap();
        assert_eq!(store2.hydrated_on_startup.load(Ordering::Relaxed), 1);
        let dir_entries = store2.directory_entries();
        assert_eq!(dir_entries.len(), 1);
        assert_eq!(dir_entries[0].tier, "ssd");

        let (frames, htoks, from_ram, from_ssd, _) = store2
            .restore_prefix_frames("dsv41", DSV41_PROFILE_ID, &tokens)
            .unwrap()
            .expect("expected SSD prefix hit");
        assert_eq!(frames.len(), 1);
        assert_eq!(htoks, DSV41_DEFAULT_BLOCK_TOKENS);
        assert_eq!(from_ram, 0);
        assert_eq!(from_ssd, 1);

        // Second lookup hits promoted L2 RAM!
        let (_, _, from_ram2, from_ssd2, _) = store2
            .restore_prefix_frames("dsv41", DSV41_PROFILE_ID, &tokens)
            .unwrap()
            .expect("expected promoted RAM hit");
        assert_eq!(from_ram2, 1);
        assert_eq!(from_ssd2, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn semantic_directives_skip_ephemeral_keep_branch_ram_only_and_parallel_fetch_ssd() {
        let dir = std::env::temp_dir().join(format!(
            "dsv41_sem_kdn_test_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let tokens: Vec<i32> = (1000..(1000 + (5 * DSV41_DEFAULT_BLOCK_TOKENS) as i32)).collect();
        let hasher =
            PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS).unwrap();
        let cids = hasher.hash_all_full_blocks(&tokens);
        assert_eq!(cids.len(), 5);
        let frames: Vec<KdnChunkFrame> = cids
            .iter()
            .enumerate()
            .map(|(i, &cid)| make_test_frame(cid, i * DSV41_DEFAULT_BLOCK_TOKENS))
            .collect();

        let store = TieredKdnStore::open(&dir, "mlx-sem-test", 128 << 20, Some(512 << 20)).unwrap();

        // Chunks 0..3 -> RamAndSsd (immutable_prefix), chunk 3 -> RamOnly (branch_point), chunk 4 -> SkipSpill (ephemeral)
        for i in 0..3 {
            assert!(
                store
                    .put_frame_with_directive(&frames[i], SpillTierDirective::RamAndSsd, false)
                    .unwrap()
                    > 0
            );
        }
        assert!(
            store
                .put_frame_with_directive(&frames[3], SpillTierDirective::RamOnly, false)
                .unwrap()
                > 0
        );
        assert_eq!(
            store
                .put_frame_with_directive(&frames[4], SpillTierDirective::SkipSpill, false)
                .unwrap(),
            0
        );

        // Verify chunk 3 is in branch_ram ONLY (0 SSD writes!) and chunk 4 is absent everywhere
        assert_eq!(store.locate(&cids[3]), Some(KvTier::L15HostRam));
        assert!(!dir.join(format!("{}.kdn", cids[3].to_hex())).exists());
        assert_eq!(store.locate(&cids[4]), None);
        assert!(dir.join(format!("{}.kdn", cids[0].to_hex())).exists());

        // Flush L2 RAM -> SSD: chunks 0..3 move to SSD only, while chunk 3 remains in branch_ram!
        let _ = store.flush_ram_to_ssd().unwrap();
        let (got, htoks, from_ram, from_ssd, _) = store
            .restore_prefix_frames("dsv41", DSV41_PROFILE_ID, &tokens)
            .unwrap()
            .expect("expected 4-chunk parallel prefix hit");
        assert_eq!(got.len(), 4);
        assert_eq!(htoks, 4 * DSV41_DEFAULT_BLOCK_TOKENS);
        assert_eq!(from_ssd, 3);
        assert_eq!(from_ram, 1);
        for i in 0..4 {
            assert_eq!(got[i].chunk_id, cids[i]);
        }
        assert_eq!(store.skipped_ephemeral_chunks.load(Ordering::Relaxed), 1);
        assert_eq!(store.ram_only_branch_chunks.load(Ordering::Relaxed), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
