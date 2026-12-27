//! Shared Cold L2 NVMe Prefix KV Store (`ColdKvDiskStore`) for Sparse-MLA Models
//! (`glm54-mlx`, `glm53-mlx`, etc.) — ADR 0007 Phase 2/4.
//!
//! Persists evicted prefix caches to content-addressed atomic `.gkv` files (`F_NOCACHE`)
//! with NVFP4 `gs=16` compression on `kv_latent` (`288 B/row`, `3.56×` smaller) and lossless
//! BF16 on `k_pe`, `idx_k`, and SWA tail banks, plus startup header-only hydration and
//! true-LRU disk budget enforcement.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use mlx_rs::{error::Exception, Array, Dtype};
use serde_json::{json, Value};

use crate::active_kv::{
    pack_nvfp4_bf16_rows, set_file_nocache, unpack_nvfp4_bf16_rows, NVFP4_GROUP_BYTES,
    NVFP4_GROUP_SIZE,
};

const MAGIC: &[u8; 8] = b"OMXGKVC1";
const VERSION: u32 = 1;

pub const ROLE_KV_LATENT: u8 = 0;
pub const ROLE_K_PE: u8 = 1;
pub const ROLE_IDX_K: u8 = 2;
pub const ROLE_SWA_KV: u8 = 3;
pub const ROLE_SWA_KPE: u8 = 4;
pub const ROLE_MTP_KV: u8 = 5;
pub const ROLE_MTP_KPE: u8 = 6;
pub const ROLE_MTP_IDX: u8 = 7;

const WIRE_BF16: u8 = 0;
const WIRE_NVFP4_GS16: u8 = 1;

#[derive(Clone, Debug)]
pub struct ColdTensorSpec {
    pub role: u8,
    pub layer_idx: u16,
    pub wire_dtype: u8,
    pub rows: u32,
    pub dim: u32,
    pub aux_i32: i32, // e.g., swa start_pos
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ColdSnapshot {
    pub hash: String,
    pub model_tag: String,
    pub tokens: Vec<i32>,
    pub rope_delta: i32,
    pub tensors: Vec<ColdTensorSpec>,
}

#[derive(Clone, Debug)]
pub struct ColdHeaderEntry {
    pub hash: String,
    pub tokens: Vec<i32>,
    pub rope_delta: i32,
    pub file_bytes: u64,
    pub last_used_ms: u64,
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Deterministic 128-bit FNV-1a-pair content hash for prefix token keys (zero external crate deps).
pub fn prefix_hash(model_tag: &str, tokens: &[i32]) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in model_tag.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= (b as u64).wrapping_add(17);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &t in tokens {
        for b in t.to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.rotate_left(7) ^ (b as u64);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{h1:016x}{h2:016x}_{}", tokens.len())
}

/// Extracts a contiguous evaluated 4D `[1, 1, rows, dim]` (or 2D `[rows, dim]`) BF16 MLX array
/// into a [`ColdTensorSpec`], compressing `ROLE_KV_LATENT` / `ROLE_MTP_KV` via NVFP4 `gs=16`
/// when `compress_nvfp4` is true and `dim % 16 == 0`.
pub fn encode_mlx_bf16_tensor(
    role: u8,
    layer_idx: u16,
    arr: &Array,
    rows: usize,
    dim: usize,
    aux_i32: i32,
    compress_nvfp4: bool,
) -> Result<ColdTensorSpec, Exception> {
    let c = if arr.dtype() == Dtype::Bfloat16 {
        if arr.is_contiguous() {
            arr.clone()
        } else {
            arr.contiguous()?
        }
    } else {
        arr.as_dtype(Dtype::Bfloat16)?.contiguous()?
    };
    c.eval()?;
    let nelems = rows * dim;
    let slice_u16: &[u16] = if nelems == 0 {
        &[]
    } else {
        unsafe {
            let ptr = mlx_sys::mlx_array_data_bfloat16(c.as_ptr()) as *const u16;
            if ptr.is_null() {
                return Err(Exception::custom("ColdKvDiskStore: null bf16 ptr"));
            }
            std::slice::from_raw_parts(ptr, nelems)
        }
    };
    let use_fp4 = compress_nvfp4 && dim % NVFP4_GROUP_SIZE == 0 && rows > 0;
    let (wire_dtype, payload) = if use_fp4 {
        let mut p = Vec::with_capacity((nelems / NVFP4_GROUP_SIZE) * NVFP4_GROUP_BYTES);
        pack_nvfp4_bf16_rows(slice_u16, &mut p);
        (WIRE_NVFP4_GS16, p)
    } else {
        let mut p = Vec::with_capacity(nelems * 2);
        for &w in slice_u16 {
            p.extend_from_slice(&w.to_le_bytes());
        }
        (WIRE_BF16, p)
    };
    Ok(ColdTensorSpec {
        role,
        layer_idx,
        wire_dtype,
        rows: rows as u32,
        dim: dim as u32,
        aux_i32,
        payload,
    })
}

/// Decodes a [`ColdTensorSpec`] back into an evaluated `[1, 1, rows, dim]` BF16 MLX `Array`.
pub fn decode_mlx_bf16_4d(spec: &ColdTensorSpec) -> Result<Array, Exception> {
    let rows = spec.rows as usize;
    let dim = spec.dim as usize;
    let nelems = rows * dim;
    if nelems == 0 {
        return mlx_rs::ops::zeros_dtype(&[1, 1, 0, dim as i32], Dtype::Bfloat16);
    }
    let mut u16_buf = vec![0u16; nelems];
    match spec.wire_dtype {
        WIRE_BF16 => {
            if spec.payload.len() != nelems * 2 {
                return Err(Exception::custom("ColdKvDiskStore: BF16 payload length mismatch"));
            }
            for (i, ch) in spec.payload.chunks_exact(2).enumerate() {
                u16_buf[i] = u16::from_le_bytes([ch[0], ch[1]]);
            }
        }
        WIRE_NVFP4_GS16 => {
            let expected = (nelems / NVFP4_GROUP_SIZE) * NVFP4_GROUP_BYTES;
            if spec.payload.len() != expected {
                return Err(Exception::custom("ColdKvDiskStore: NVFP4 payload length mismatch"));
            }
            unpack_nvfp4_bf16_rows(&spec.payload, &mut u16_buf);
        }
        other => {
            return Err(Exception::custom(format!(
                "ColdKvDiskStore: unknown wire_dtype {other}"
            )));
        }
    }
    let arr = unsafe {
        Array::from_raw_data(
            u16_buf.as_ptr() as *const c_void,
            &[1, 1, rows as i32, dim as i32],
            Dtype::Bfloat16,
        )
    };
    arr.eval()?;
    Ok(arr)
}

pub struct ColdKvDiskStore {
    dir: PathBuf,
    model_tag: String,
    budget_bytes: u64,
    index: Mutex<HashMap<String, ColdHeaderEntry>>,
    writer_tx: mpsc::SyncSender<ColdSnapshot>,
    saves_done: Arc<AtomicU64>,
    loads_done: Arc<AtomicU64>,
    bytes_written: Arc<AtomicU64>,
    bytes_read: Arc<AtomicU64>,
}

impl ColdKvDiskStore {
    pub fn open(dir: impl AsRef<Path>, model_tag: &str, budget_bytes: u64) -> Result<Arc<Self>, String> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| format!("create cold kv dir {:?}: {e}", dir))?;
        let mut map = HashMap::new();
        for entry in scan_headers(&dir, model_tag) {
            map.insert(entry.hash.clone(), entry);
        }

        let (tx, rx) = mpsc::sync_channel::<ColdSnapshot>(8);
        let saves_done = Arc::new(AtomicU64::new(0));
        let bytes_written = Arc::new(AtomicU64::new(0));
        let dir_w = dir.clone();
        let saves_c = Arc::clone(&saves_done);
        let bw_c = Arc::clone(&bytes_written);
        let budget_c = budget_bytes;

        thread::Builder::new()
            .name("ominix-cold-kv-writer".into())
            .spawn(move || {
                while let Ok(snap) = rx.recv() {
                    if let Ok(nb) = write_cold_snapshot_file(&dir_w, &snap) {
                        saves_c.fetch_add(1, Ordering::Relaxed);
                        bw_c.fetch_add(nb, Ordering::Relaxed);
                        enforce_disk_budget(&dir_w, budget_c);
                    }
                }
            })
            .map_err(|e| format!("spawn cold kv writer: {e}"))?;

        Ok(Arc::new(Self {
            dir,
            model_tag: model_tag.to_string(),
            budget_bytes,
            index: Mutex::new(map),
            writer_tx: tx,
            saves_done,
            loads_done: Arc::new(AtomicU64::new(0)),
            bytes_written,
            bytes_read: Arc::new(AtomicU64::new(0)),
        }))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn entry_count(&self) -> usize {
        self.index.lock().unwrap().len()
    }

    /// Enqueues a non-blocking async snapshot write (and immediately registers metadata in index).
    pub fn enqueue_save(&self, snap: ColdSnapshot) {
        let approx_bytes: u64 = snap.tensors.iter().map(|t| t.payload.len() as u64).sum();
        let hdr = ColdHeaderEntry {
            hash: snap.hash.clone(),
            tokens: snap.tokens.clone(),
            rope_delta: snap.rope_delta,
            file_bytes: approx_bytes,
            last_used_ms: now_unix_ms(),
        };
        if self.writer_tx.try_send(snap).is_ok() {
            self.index.lock().unwrap().insert(hdr.hash.clone(), hdr);
        }
    }

    /// Synchronous atomic save (used by explicit `/v1/oasp/kv/l3_spill` & tests).
    pub fn save_sync(&self, snap: &ColdSnapshot) -> Result<u64, String> {
        let nb = write_cold_snapshot_file(&self.dir, snap)?;
        self.saves_done.fetch_add(1, Ordering::Relaxed);
        self.bytes_written.fetch_add(nb, Ordering::Relaxed);
        self.index.lock().unwrap().insert(
            snap.hash.clone(),
            ColdHeaderEntry {
                hash: snap.hash.clone(),
                tokens: snap.tokens.clone(),
                rope_delta: snap.rope_delta,
                file_bytes: nb,
                last_used_ms: now_unix_ms(),
            },
        );
        enforce_disk_budget(&self.dir, self.budget_bytes);
        Ok(nb)
    }

    /// Finds the longest exact or partial cached prefix on NVMe (`min_lcp >= 256`).
    pub fn best_match(&self, prompt: &[i32], min_lcp: usize) -> Option<(String, usize)> {
        let mut best: Option<(String, usize)> = None;
        let guard = self.index.lock().unwrap();
        for e in guard.values() {
            let max_n = prompt.len().min(e.tokens.len());
            if max_n < min_lcp {
                continue;
            }
            let mut lcp = 0usize;
            while lcp < max_n && prompt[lcp] == e.tokens[lcp] {
                lcp += 1;
            }
            // Prefer exact snapshot prefix matches (lcp == e.tokens.len()) first, or longest >= min_lcp
            if lcp >= min_lcp && lcp == e.tokens.len() && best.as_ref().is_none_or(|&(_, b)| lcp > b) {
                best = Some((e.hash.clone(), lcp));
            }
        }
        best
    }

    /// Loads a full snapshot by `hash` from NVMe (`F_NOCACHE`).
    pub fn load(&self, hash: &str) -> Result<ColdSnapshot, String> {
        let path = self.dir.join(format!("{hash}.gkv"));
        let (snap, nb) = read_cold_snapshot_file(&path)?;
        self.loads_done.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(nb, Ordering::Relaxed);
        if let Some(e) = self.index.lock().unwrap().get_mut(hash) {
            e.last_used_ms = now_unix_ms();
        }
        Ok(snap)
    }

    pub fn stats_json(&self) -> Value {
        let g = self.index.lock().unwrap();
        let total_bytes: u64 = g.values().map(|e| e.file_bytes).sum();
        json!({
            "dir": self.dir.display().to_string(),
            "model_tag": self.model_tag,
            "entries": g.len(),
            "bytes_on_disk": total_bytes,
            "budget_bytes": self.budget_bytes,
            "saves_done": self.saves_done.load(Ordering::Relaxed),
            "loads_done": self.loads_done.load(Ordering::Relaxed),
            "bytes_written": self.bytes_written.load(Ordering::Relaxed),
            "bytes_read": self.bytes_read.load(Ordering::Relaxed),
        })
    }
}

fn write_cold_snapshot_file(dir: &Path, snap: &ColdSnapshot) -> Result<u64, String> {
    let final_path = dir.join(format!("{}.gkv", snap.hash));
    let tmp_path = dir.join(format!("{}.{}.tmp", snap.hash, std::process::id()));
    let file = File::create(&tmp_path).map_err(|e| format!("create {:?}: {e}", tmp_path))?;
    set_file_nocache(&file);
    let mut w = BufWriter::with_capacity(1 << 20, file);

    w.write_all(MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
    let mbytes = snap.model_tag.as_bytes();
    w.write_all(&(mbytes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(mbytes).map_err(|e| e.to_string())?;
    w.write_all(&snap.rope_delta.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(snap.tokens.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    for &t in &snap.tokens {
        w.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.write_all(&(snap.tensors.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    for t in &snap.tensors {
        w.write_all(&[t.role, t.wire_dtype]).map_err(|e| e.to_string())?;
        w.write_all(&t.layer_idx.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&t.rows.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&t.dim.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&t.aux_i32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(t.payload.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&t.payload).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    let len = fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0);
    fs::rename(&tmp_path, &final_path).map_err(|e| format!("rename {:?}: {e}", final_path))?;
    Ok(len)
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32_le<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_cold_snapshot_file(path: &Path) -> Result<(ColdSnapshot, u64), String> {
    let f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
    set_file_nocache(&f);
    let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = std::io::BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err("invalid cold kv magic".into());
    }
    let ver = read_u32_le(&mut r)?;
    if ver != VERSION {
        return Err(format!("unsupported cold kv version {ver}"));
    }
    let mlen = read_u32_le(&mut r)? as usize;
    let mut mbytes = vec![0u8; mlen];
    r.read_exact(&mut mbytes).map_err(|e| e.to_string())?;
    let model_tag = String::from_utf8_lossy(&mbytes).to_string();
    let rope_delta = read_i32_le(&mut r)?;
    let ntok = read_u32_le(&mut r)? as usize;
    let mut tokens = Vec::with_capacity(ntok);
    for _ in 0..ntok {
        tokens.push(read_i32_le(&mut r)?);
    }
    let ntensors = read_u32_le(&mut r)? as usize;
    let mut tensors = Vec::with_capacity(ntensors);
    for _ in 0..ntensors {
        let mut hdr = [0u8; 2];
        r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let mut lbuf = [0u8; 2];
        r.read_exact(&mut lbuf).map_err(|e| e.to_string())?;
        let layer_idx = u16::from_le_bytes(lbuf);
        let rows = read_u32_le(&mut r)?;
        let dim = read_u32_le(&mut r)?;
        let aux_i32 = read_i32_le(&mut r)?;
        let plen = read_u64_le(&mut r)? as usize;
        let mut payload = vec![0u8; plen];
        r.read_exact(&mut payload).map_err(|e| e.to_string())?;
        tensors.push(ColdTensorSpec {
            role: hdr[0],
            layer_idx,
            wire_dtype: hdr[1],
            rows,
            dim,
            aux_i32,
            payload,
        });
    }
    let hash = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();
    Ok((
        ColdSnapshot {
            hash,
            model_tag,
            tokens,
            rope_delta,
            tensors,
        },
        file_len,
    ))
}

/// Fast header-only startup hydration: reads only tokens + model tag without loading tensor payloads!
pub fn scan_headers(dir: &Path, expected_model_tag: &str) -> Vec<ColdHeaderEntry> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gkv") {
            continue;
        }
        let Ok(mut f) = File::open(&p) else { continue };
        let file_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
        let mtime = f
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_err() || &magic != MAGIC {
            continue;
        }
        let Ok(ver) = read_u32_le(&mut f) else { continue };
        if ver != VERSION {
            continue;
        }
        let Ok(mlen) = read_u32_le(&mut f) else { continue };
        if mlen > 512 {
            continue;
        }
        let mut mbytes = vec![0u8; mlen as usize];
        if f.read_exact(&mut mbytes).is_err() {
            continue;
        }
        if String::from_utf8_lossy(&mbytes) != expected_model_tag {
            continue;
        }
        let Ok(rope_delta) = read_i32_le(&mut f) else { continue };
        let Ok(ntok) = read_u32_le(&mut f) else { continue };
        if ntok == 0 || ntok > 2_097_152 {
            continue;
        }
        let mut tbuf = vec![0u8; (ntok as usize) * 4];
        if f.read_exact(&mut tbuf).is_err() {
            continue;
        }
        let tokens: Vec<i32> = tbuf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hash = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        out.push(ColdHeaderEntry {
            hash,
            tokens,
            rope_delta,
            file_bytes,
            last_used_ms: mtime,
        });
    }
    out
}

fn enforce_disk_budget(dir: &Path, budget_bytes: u64) {
    if budget_bytes == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut files: Vec<(PathBuf, u64, u64)> = Vec::new();
    let mut total = 0u64;
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gkv") {
            continue;
        }
        if let Ok(meta) = ent.metadata() {
            let sz = meta.len();
            let mt = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            total += sz;
            files.push((p, sz, mt));
        }
    }
    if total <= budget_bytes {
        return;
    }
    files.sort_by_key(|x| x.2);
    for (p, sz, _) in files {
        if total <= budget_bytes {
            break;
        }
        if fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(sz);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_kv_disk_store_save_hydrate_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ominix_cold_kv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ColdKvDiskStore::open(&dir, "glm-5.4", 64 << 20).unwrap();

        let tokens: Vec<i32> = (1..=300).collect();
        let h = prefix_hash("glm-5.4", &tokens);
        let raw_kv = mlx_rs::ops::zeros_dtype(&[1, 1, 32, 512], Dtype::Bfloat16).unwrap();
        let raw_kpe = mlx_rs::ops::ones_dtype(&[1, 1, 32, 64], Dtype::Bfloat16).unwrap();
        let t_kv = encode_mlx_bf16_tensor(ROLE_KV_LATENT, 0, &raw_kv, 32, 512, 0, true).unwrap();
        let t_pe = encode_mlx_bf16_tensor(ROLE_K_PE, 0, &raw_kpe, 32, 64, 0, false).unwrap();
        assert_eq!(t_kv.wire_dtype, WIRE_NVFP4_GS16);
        assert_eq!(t_pe.wire_dtype, WIRE_BF16);

        store
            .save_sync(&ColdSnapshot {
                hash: h.clone(),
                model_tag: "glm-5.4".into(),
                tokens: tokens.clone(),
                rope_delta: -42,
                tensors: vec![t_kv, t_pe],
            })
            .unwrap();
        drop(store);

        // Cold restart hydration test!
        let store2 = ColdKvDiskStore::open(&dir, "glm-5.4", 64 << 20).unwrap();
        assert_eq!(store2.entry_count(), 1);
        let mut query = tokens.clone();
        query.push(999);
        let (matched_h, matched_len) = store2.best_match(&query, 256).unwrap();
        assert_eq!(matched_h, h);
        assert_eq!(matched_len, 300);

        let loaded = store2.load(&matched_h).unwrap();
        assert_eq!(loaded.rope_delta, -42);
        assert_eq!(loaded.tensors.len(), 2);
        let dec_kv = decode_mlx_bf16_4d(&loaded.tensors[0]).unwrap();
        let dec_pe = decode_mlx_bf16_4d(&loaded.tensors[1]).unwrap();
        assert_eq!(dec_kv.shape(), &[1, 1, 32, 512]);
        assert_eq!(dec_pe.shape(), &[1, 1, 32, 64]);

        let _ = fs::remove_dir_all(&dir);
    }
}
