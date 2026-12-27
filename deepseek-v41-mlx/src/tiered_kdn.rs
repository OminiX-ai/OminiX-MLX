//! ADR 0007 Phase 4: LMKDN001 Persistent Tiered KV Store (`L2 Host RAM <-> L3 NVMe SSD`)
//! aligned with `OminiX-Ascend/deepseek-v41-ascend/src/tiered_kv.rs` (`49f731d0`).
//!
//! Wraps `lmkdn::store::TieredKvStore` (`MemoryKvStore` + crash-safe `.kdn` `FsKvStore`) with:
//! - Fast header-only startup hydration of existing `.kdn` files on `DSV41_L3_SSD_DIR` so cached
//!   prefixes survive full server restarts and immediately advertise `tier = "ssd"` in
//!   `GET /v1/oasp/kv/directory`.
//! - Explicit spill (`l2_spill` / `l3_spill`), transparent restore (`SSD -> RAM -> L1 Session` via
//!   `l2_restore` / `l3_restore`), and graceful shutdown flush (`l3_flush`).
//! - Unified JSON telemetry (`l2_ram_kv`, `l3_ssd_kv`) matching `OminiX-Ascend` `/v1/oasp/kv/stats`.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use lmkdn::addressing::{ChunkId, KvDirectoryEntry, PrefixChainHasher};
use lmkdn::codec::KdnChunkFrame;
use lmkdn::dsv41::{DSV41_DEFAULT_BLOCK_TOKENS, DSV41_PROFILE_ID};
use lmkdn::profile::KvTensorRole;
use lmkdn::store::{KvObjectStore, KvTier, TieredKvStore, TieredStoreConfig};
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

/// Manages `LMKDN001` RAM + NVMe SSD `.kdn` frames for `dsv41-serve`.
pub struct TieredKdnStore {
    store: TieredKvStore,
    ssd_dir: PathBuf,
    node_id: String,
    meta: RwLock<HashMap<ChunkId, TieredChunkMeta>>,
    pub spills: AtomicU64,
    pub spilled_chunks: AtomicU64,
    pub restores: AtomicU64,
    pub restored_chunks: AtomicU64,
    pub restored_from_ram: AtomicU64,
    pub restored_from_ssd: AtomicU64,
    pub hydrated_on_startup: AtomicU64,
}

impl TieredKdnStore {
    /// Opens a `TieredKdnStore` over `ssd_dir` and hydrates metadata headers of pre-existing
    /// `.kdn` files on startup without loading multi-MB tensor payloads into RAM.
    pub fn open(
        ssd_dir: impl AsRef<Path>,
        node_id: &str,
        l2_ram_bytes: usize,
        l3_ssd_bytes: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        let ssd_dir = ssd_dir.as_ref().to_path_buf();
        let cfg = TieredStoreConfig::new(l2_ram_bytes, l3_ssd_bytes);
        let store = TieredKvStore::open(cfg, &ssd_dir, None)
            .map_err(|e| format!("open LMKDN TieredKvStore at {:?}: {e}", ssd_dir))?;

        let mut meta_map = HashMap::new();
        let mut hydrated = 0u64;
        if let Ok(rd) = std::fs::read_dir(&ssd_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) != Some("kdn") {
                    continue;
                }
                if let Some(m) = read_kdn_header_meta(&p) {
                    meta_map.insert(m.chunk_id, m);
                    hydrated += 1;
                }
            }
        }

        Ok(Arc::new(Self {
            store,
            ssd_dir,
            node_id: node_id.to_string(),
            meta: RwLock::new(meta_map),
            spills: AtomicU64::new(0),
            spilled_chunks: AtomicU64::new(0),
            restores: AtomicU64::new(0),
            restored_chunks: AtomicU64::new(0),
            restored_from_ram: AtomicU64::new(0),
            restored_from_ssd: AtomicU64::new(0),
            hydrated_on_startup: AtomicU64::new(hydrated),
        }))
    }

    pub fn from_env(node_id: &str) -> Result<Arc<Self>, String> {
        let ssd_dir = std::env::var("DSV41_L3_SSD_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::kv_disk::disk_dir().join("kdn-l3"));
        let ram_gb: usize = std::env::var("DSV41_L2_RAM_KV_GB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(4);
        let ssd_gb: usize = std::env::var("DSV41_L3_SSD_KV_GB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(256);
        let l2_ram_bytes = ram_gb.max(1).saturating_mul(1usize << 30);
        let l3_ssd_bytes = if ssd_gb > 0 {
            Some(ssd_gb.saturating_mul(1usize << 30))
        } else {
            None
        };
        Self::open(ssd_dir, node_id, l2_ram_bytes, l3_ssd_bytes)
    }

    pub fn ssd_dir(&self) -> &Path {
        &self.ssd_dir
    }

    /// Stores one canonical `LMKDN001` frame in L2 RAM (and immediately demotes to L3 `.kdn` SSD
    /// when `force_ssd` is true).
    pub fn put_frame(&self, frame: &KdnChunkFrame, force_ssd: bool) -> Result<usize, String> {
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

    /// Reads a chunk by `ChunkId`, reporting whether it came from RAM or SSD (promoting SSD -> RAM).
    pub fn get_frame(&self, cid: &ChunkId) -> Result<Option<(KdnChunkFrame, KvTier)>, String> {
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
        Ok(None)
    }

    /// Flushes all `LMKDN001` frames currently in L2 RAM down to L3 `.kdn` NVMe SSD files.
    pub fn flush_ram_to_ssd(&self) -> Result<usize, String> {
        self.store
            .flush_l15_to_l2()
            .map_err(|e| format!("tiered kdn l3_flush: {e}"))
    }

    /// Restores the deepest contiguous prefix of `prompt_tokens` available across `RAM ∪ SSD`.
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
        let mut frames = Vec::new();
        let mut from_ram = 0u64;
        let mut from_ssd = 0u64;
        let mut wire_bytes = 0u64;
        for cid in cids {
            match self.get_frame(&cid)? {
                Some((frame, tier)) => {
                    wire_bytes += frame
                        .to_bytes()
                        .map(|b| b.len() as u64)
                        .unwrap_or(0);
                    match tier {
                        KvTier::L15HostRam => from_ram += 1,
                        _ => from_ssd += 1,
                    }
                    frames.push(frame);
                }
                None => break,
            }
        }
        if frames.is_empty() {
            return Ok(None);
        }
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
            let tier_str = match self.store.locate(cid).ok().flatten() {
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
        out
    }

    /// Returns `(l2_ram_kv, l3_ssd_kv)` JSON telemetry matching `OminiX-Ascend` `/v1/oasp/kv/stats`.
    pub fn stats_json(&self) -> (Value, Value) {
        let m = self.store.metrics();
        let cfg = self.store.config();
        let l2 = json!({
            "node_id": self.node_id,
            "objects": m.l15_objects,
            "bytes": m.l15_bytes,
            "budget_bytes": cfg.l15_max_bytes,
            "hits": m.hits_l15,
            "promotions_from_ssd": m.promotions_l2_to_l15,
            "demotions_to_ssd": m.demotions_l15_to_l2,
            "evictions": m.evictions_l15,
            "spills": self.spills.load(Ordering::Relaxed),
            "spilled_chunks": self.spilled_chunks.load(Ordering::Relaxed),
            "restores": self.restores.load(Ordering::Relaxed),
            "restored_chunks": self.restored_chunks.load(Ordering::Relaxed),
            "restored_from_ram": self.restored_from_ram.load(Ordering::Relaxed),
        });
        let l3 = json!({
            "dir": self.ssd_dir.display().to_string(),
            "profile_id": DSV41_PROFILE_ID,
            "objects": m.l2_objects,
            "bytes": m.l2_bytes,
            "budget_bytes": cfg.l2_max_bytes,
            "hits": m.hits_l2,
            "evictions": m.evictions_l2,
            "hydrated_on_startup": self.hydrated_on_startup.load(Ordering::Relaxed),
            "restored_from_ssd": self.restored_from_ssd.load(Ordering::Relaxed),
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
    let mut prefix = [0u8; 24];
    f.read_exact(&mut prefix).ok()?;
    if &prefix[0..8] != b"LMKDN001" {
        return None;
    }
    let hdr_len = u32::from_le_bytes(prefix[12..16].try_into().ok()?) as usize;
    if hdr_len == 0 || hdr_len > (16 << 20) {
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
    use lmkdn::dsv41::{Dsv41CodecOptions, Dsv41HostChunk, Dsv41LayerTensor, encode_dsv41_chunk};
    use lmkdn::profile::TransferPolicy;

    #[test]
    fn tiered_kdn_store_spill_flush_cold_restart_hydrate_and_restore() {
        let dir = std::env::temp_dir().join(format!("dsv41_tiered_kdn_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let tokens: Vec<i32> = (100..(100 + DSV41_DEFAULT_BLOCK_TOKENS as i32)).collect();
        let hasher = PrefixChainHasher::new("dsv41", DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS).unwrap();
        let cid = hasher.hash_all_full_blocks(&tokens)[0];

        let chunk = Dsv41HostChunk {
            chunk_id: cid,
            model_id: "dsv41".into(),
            token_start: 0,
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
        let frame = encode_dsv41_chunk(
            &chunk,
            Dsv41CodecOptions::for_policy(TransferPolicy::ElideSwaTailLossless),
        )
        .unwrap();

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
}
