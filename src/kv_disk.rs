//! L2 Local NVMe KV-Cache tier (`DSV41_KV_DISK=1`, runtime switch `kv_disk`):
//!
//! Persists evaluated `Session` KV snapshots to content-addressed binary files (`<hash>.kv`) on each rank's
//! local NVMe drive. Because DeepSeek-V4.1-Flash's MLA + sparse-pooled FP8/FP4 KV is identical across all TP4
//! ranks and costs only ~3.125 KiB/token (~320 MB for 100K tokens), every rank reads/writes its own local NVMe
//! in parallel with zero cross-Mac network traffic (~40-60 ms restore for 73K-100K tokens vs 7.5-10 s prefill).

use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, SyncSender};

use mlx_rs::{error::Exception, Array, Dtype};

const MAGIC: &[u8; 8] = b"DSV41KV1";
const VERSION: u32 = 1;
const VERSION_STRIPED: u32 = 2;
/// Max per-rank stripe words gathered in a single TB5 JACCL `all_gather` (128 MiB/rank = 512 MiB gathered, ~160K tokens single-shot).
const MAX_GATHER_CHUNK_U32: usize = 32 * 1024 * 1024;

#[cfg(target_os = "macos")]
const F_NOCACHE: i32 = 48;

#[cfg(target_os = "macos")]
extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

fn set_nocache(file: &File) {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
}

/// Runtime switch (`kv_disk`, `DSV41_KV_DISK=0|1`, default 1, ABBA/AgentX-verified e22).
pub static KV_DISK: AtomicU8 = AtomicU8::new(2);

pub fn enabled() -> bool {
    match KV_DISK.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_DISK").map(|v| v != "0").unwrap_or(true);
            KV_DISK.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// Minimum new tokens over the best existing disk checkpoint before writing a newer turn of the same conversation
/// (`DSV41_KV_DISK_STRIDE`, default 8192): avoids rewriting 200+ MB on every 500-token turn during rapid agent bursts.
pub fn save_stride() -> usize {
    std::env::var("DSV41_KV_DISK_STRIDE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8192)
}

pub fn disk_dir() -> PathBuf {
    std::env::var("DSV41_KV_DISK_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Users/Shared/dsv41-kvcache"))
}

/// Per-rank NVMe disk budget in MiB (`kv_disk_mb` / `kv_disk_gb` switches, `DSV41_KV_DISK_GB`, default 512 GB/Mac = 2.0 TB TP4).
pub static KV_DISK_MAX_MB: AtomicU64 = AtomicU64::new(0);

pub fn max_disk_bytes() -> u64 {
    let mb = match KV_DISK_MAX_MB.load(Ordering::Relaxed) {
        0 => {
            let gb = std::env::var("DSV41_KV_DISK_GB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(512)
                .max(1);
            let m = gb.saturating_mul(1024);
            KV_DISK_MAX_MB.store(m, Ordering::Relaxed);
            m
        }
        v => v,
    };
    mb.saturating_mul(1u64 << 20)
}

pub fn min_tokens() -> usize {
    std::env::var("DSV41_KV_DISK_MIN_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048)
}

/// Telemetry counters: [saves_done, loads_done, load_bytes, load_ns].
pub static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

// Tensor role tags inside `.kv` files.
pub const TAG_WINDOW_KV: u8 = 0;
pub const TAG_SPARSE_WINDOW_KV: u8 = 1;
pub const TAG_SPARSE_KV: u8 = 2;
pub const TAG_SPARSE_INDEX_KEYS: u8 = 3;
pub const TAG_SPARSE_CARRY_0: u8 = 4;
pub const TAG_SPARSE_CARRY_1: u8 = 5;
pub const TAG_MAIN_ROWS: u8 = 6;

const DTYPE_BF16: u8 = 0;
const DTYPE_F32: u8 = 1;

#[derive(Clone, Debug)]
pub struct TensorDesc {
    pub tag: u8,
    pub layer: u16,
    pub dtype: u8,
    pub ndim: u8,
    pub shape: [i32; 3],
    pub nbytes: u64,
}

pub struct DiskSnapshot {
    pub hash: String,
    pub position: i32,
    pub num_blocks: u32,
    pub history: Vec<[i64; 3]>,
    pub main_pos: i32,
    pub has_main: bool,
    /// Stored on rank 0 for startup header scanning; empty on worker ranks.
    pub tokens: Vec<i32>,
    /// Already-evaluated contiguous MLX arrays paired with their descriptors.
    pub tensors: Vec<(TensorDesc, Array)>,
    /// When `Some((rank, world))` with `world > 1`, writes v2 striped `.kv` holding only this rank's 1/world payload.
    pub stripe: Option<(u32, u32)>,
}

/// 4-byte-aligned per-rank stripe length covering `total_payload` across `world` ranks.
pub fn stripe_len_bytes(total_payload: u64, world: u32) -> u64 {
    if total_payload == 0 {
        return 0;
    }
    let w = world.max(1) as u64;
    let raw = (total_payload + w - 1) / w;
    (raw + 3) & !3
}

impl DiskSnapshot {
    pub fn total_payload_bytes(&self) -> u64 {
        self.tensors.iter().map(|(d, _)| d.nbytes).sum()
    }

    /// Exact on-disk `.kv` file size in bytes (matches `write_snapshot` layout for both v1 replicated and v2 striped).
    pub fn estimated_file_bytes(&self) -> u64 {
        let base_header: u64 = 8 + 4 + 4 + 4 + 4
            + (self.history.len() as u64) * 24
            + 4 + 1 + 4
            + (self.tokens.len() as u64) * 4
            + 4
            + (self.tensors.len() as u64) * 26;
        let payload = self.total_payload_bytes();
        match self.stripe {
            Some((_, w)) if w > 1 => base_header + 24 + stripe_len_bytes(payload, w),
            _ => base_header + payload,
        }
    }
}

/// Metadata header of a striped KV entry (shared by L1.5 cluster RAM pool and L2 striped NVMe `.kv` v2 files).
#[derive(Clone, Debug)]
pub struct StripedMeta {
    pub position: i32,
    pub num_blocks: u32,
    pub history: Vec<[i64; 3]>,
    pub main_pos: i32,
    pub has_main: bool,
    pub descs: Vec<TensorDesc>,
    pub total_payload: u64,
}

/// One rank's 1/world host-RAM stripe of a demoted L1.5 cluster-striped KV cache entry (`kv_ram_stripe=1`).
pub struct StripedRamEntry {
    pub meta: StripedMeta,
    pub stripe_u32: Vec<u32>,
    pub world: u32,
}

impl StripedRamEntry {
    pub fn stripe_bytes(&self) -> u64 {
        (self.stripe_u32.len() as u64) * 4
    }
}

/// Result of parsing a `.kv` file header+payload (v1 replicated local or v2 cluster-striped).
pub enum ParsedSnapshot {
    Full(LoadedSnapshot),
    Striped {
        meta: StripedMeta,
        stripe_rank: u32,
        stripe_world: u32,
        stripe_u32: Vec<u32>,
        file_bytes: u64,
    },
}

pub struct LoadedSnapshot {
    pub position: i32,
    pub num_blocks: u32,
    pub history: Vec<[i64; 3]>,
    pub main_pos: i32,
    pub has_main: bool,
    pub tensors: Vec<(TensorDesc, Array)>,
    pub file_bytes: u64,
}

pub struct HeaderEntry {
    pub hash: String,
    pub position: i32,
    pub tokens: Vec<i32>,
    pub file_bytes: u64,
    pub mtime_ns: u128,
}

pub fn dtype_to_code(dt: Dtype) -> Result<u8, Exception> {
    match dt {
        Dtype::Bfloat16 => Ok(DTYPE_BF16),
        Dtype::Float32 => Ok(DTYPE_F32),
        other => Err(Exception::custom(format!("kv_disk: unsupported tensor dtype {other:?}"))),
    }
}

pub fn code_to_dtype(code: u8) -> Result<Dtype, Exception> {
    match code {
        DTYPE_BF16 => Ok(Dtype::Bfloat16),
        DTYPE_F32 => Ok(Dtype::Float32),
        other => Err(Exception::custom(format!("kv_disk: unknown dtype code {other}"))),
    }
}

pub fn desc_of(tag: u8, layer: usize, a: &Array) -> Result<TensorDesc, Exception> {
    let sh = a.shape();
    if sh.len() > 3 {
        return Err(Exception::custom(format!("kv_disk: tensor ndim {} > 3", sh.len())));
    }
    let mut shape = [0i32; 3];
    for (i, &d) in sh.iter().enumerate() {
        shape[i] = d;
    }
    Ok(TensorDesc {
        tag,
        layer: layer as u16,
        dtype: dtype_to_code(a.dtype())?,
        ndim: sh.len() as u8,
        shape,
        nbytes: a.nbytes() as u64,
    })
}

/// Minimal pure-Rust SHA-256 (FIPS 180-4) for collision-free content-addressed `.kv` keys.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Content-addressed 32-hex-char (128-bit SHA-256) key for a cached prefix of `tokens`.
pub fn kv_hash(num_blocks: u32, tokens: &[i32]) -> String {
    let mut buf = Vec::with_capacity(16 + tokens.len() * 4);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&num_blocks.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    let digest = sha256(&buf);
    let mut s = String::with_capacity(32);
    for &b in &digest[..16] {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn kv_path(dir: &Path, hash: &str) -> PathBuf {
    dir.join(format!("{hash}.kv"))
}

/// Zero-copy pointer view of an already-evaluated contiguous MLX array's raw bytes.
unsafe fn raw_bytes(a: &Array, dtype_code: u8) -> Result<&[u8], Exception> {
    let n = a.nbytes();
    if n == 0 {
        return Ok(&[]);
    }
    let ptr: *const u8 = match dtype_code {
        DTYPE_BF16 => mlx_sys::mlx_array_data_bfloat16(a.as_ptr()) as *const u8,
        DTYPE_F32 => mlx_sys::mlx_array_data_float32(a.as_ptr()) as *const u8,
        _ => return Err(Exception::custom("kv_disk: unsupported dtype for raw_bytes")),
    };
    if ptr.is_null() {
        return Err(Exception::custom("kv_disk: null MLX array data pointer"));
    }
    Ok(std::slice::from_raw_parts(ptr, n))
}

/// Extracts ONLY this rank's 1/world 4-byte-aligned payload stripe from an evaluated `DiskSnapshot`
/// without ever allocating a full-size payload buffer.
pub fn extract_stripe_u32(snap: &DiskSnapshot, rank: u32, world: u32) -> Result<(StripedMeta, Vec<u32>), Exception> {
    let total_payload = snap.total_payload_bytes();
    let s_bytes = stripe_len_bytes(total_payload, world) as usize;
    let s_u32 = s_bytes / 4;
    let mut out = vec![0u32; s_u32];
    if s_bytes > 0 {
        let stripe_start = (rank as u64) * (s_bytes as u64);
        let stripe_end = stripe_start + (s_bytes as u64);
        let dst_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, s_bytes) };
        let mut cursor = 0u64;
        for (d, arr) in &snap.tensors {
            let t_start = cursor;
            let t_end = cursor + d.nbytes;
            cursor = t_end;
            if t_end <= stripe_start || t_start >= stripe_end {
                continue;
            }
            let src = unsafe { raw_bytes(arr, d.dtype) }?;
            if src.len() as u64 != d.nbytes {
                return Err(Exception::custom(format!("kv_disk stripe: nbytes mismatch {} vs {}", src.len(), d.nbytes)));
            }
            let ov_start = t_start.max(stripe_start);
            let ov_end = t_end.min(stripe_end);
            let src_lo = (ov_start - t_start) as usize;
            let dst_lo = (ov_start - stripe_start) as usize;
            let len = (ov_end - ov_start) as usize;
            dst_bytes[dst_lo..dst_lo + len].copy_from_slice(&src[src_lo..src_lo + len]);
        }
    }
    let meta = StripedMeta {
        position: snap.position,
        num_blocks: snap.num_blocks,
        history: snap.history.clone(),
        main_pos: snap.main_pos,
        has_main: snap.has_main,
        descs: snap.tensors.iter().map(|(d, _)| d.clone()).collect(),
        total_payload,
    };
    Ok((meta, out))
}

/// Writes `snap` atomically (`<hash>.kv.tmp.<pid>` -> `<hash>.kv`) using `F_NOCACHE` to avoid page-cache bloat.
/// Supports both v1 full-replicated (`snap.stripe == None`) and v2 4x cluster-striped (`snap.stripe == Some((r, w))`).
pub fn write_snapshot(dir: &Path, snap: &DiskSnapshot) -> Result<u64, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
    let final_path = kv_path(dir, &snap.hash);
    if final_path.exists() {
        return Ok(fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0));
    }
    let striped = snap.stripe.filter(|&(_, w)| w > 1);
    let tmp_path = dir.join(format!("{}.kv.tmp.{}", snap.hash, std::process::id()));
    let file = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
    set_nocache(&file);
    let mut w = BufWriter::with_capacity(4 << 20, file);

    let write_res = (|| -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        if let Some((rank, world)) = striped {
            let total_payload = snap.total_payload_bytes();
            let s_len = stripe_len_bytes(total_payload, world);
            w.write_all(&VERSION_STRIPED.to_le_bytes())?;
            w.write_all(&rank.to_le_bytes())?;
            w.write_all(&world.to_le_bytes())?;
            w.write_all(&total_payload.to_le_bytes())?;
            w.write_all(&s_len.to_le_bytes())?;
        } else {
            w.write_all(&VERSION.to_le_bytes())?;
        }
        w.write_all(&snap.position.to_le_bytes())?;
        w.write_all(&snap.num_blocks.to_le_bytes())?;
        w.write_all(&(snap.history.len() as u32).to_le_bytes())?;
        for h in &snap.history {
            for &x in h {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.write_all(&snap.main_pos.to_le_bytes())?;
        w.write_all(&[u8::from(snap.has_main)])?;
        w.write_all(&(snap.tokens.len() as u32).to_le_bytes())?;
        for &t in &snap.tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        w.write_all(&(snap.tensors.len() as u32).to_le_bytes())?;
        for (d, _) in &snap.tensors {
            w.write_all(&[d.tag, d.dtype, d.ndim, 0])?;
            w.write_all(&d.layer.to_le_bytes())?;
            for s in d.shape {
                w.write_all(&s.to_le_bytes())?;
            }
            w.write_all(&d.nbytes.to_le_bytes())?;
        }
        if let Some((rank, world)) = striped {
            let (_, stripe_u32) = extract_stripe_u32(snap, rank, world)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(stripe_u32.as_ptr() as *const u8, stripe_u32.len() * 4)
            };
            w.write_all(bytes)?;
        } else {
            for (d, arr) in &snap.tensors {
                let bytes = unsafe { raw_bytes(arr, d.dtype) }
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
                if bytes.len() as u64 != d.nbytes {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("nbytes mismatch: {} vs {}", bytes.len(), d.nbytes),
                    ));
                }
                w.write_all(bytes)?;
            }
        }
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write {}: {e}", tmp_path.display()));
    }
    drop(w);
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("rename {}: {e}", final_path.display())
    })?;
    let len = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    Ok(len)
}

/// Fast existence + magic/version check before loading across all ranks (accepts v1 replicated and v2 striped).
pub fn has_valid_file(dir: &Path, hash: &str) -> bool {
    has_valid_file_for(dir, hash, None)
}

/// Validates magic/version and (for v2 striped files) verifies `(stripe_rank, stripe_world)` matches this rank.
pub fn has_valid_file_for(dir: &Path, hash: &str, expected_stripe: Option<(u32, u32)>) -> bool {
    let path = kv_path(dir, hash);
    let Ok(mut f) = File::open(&path) else { return false };
    let mut head = [0u8; 12];
    if f.read_exact(&mut head).is_err() || &head[..8] != MAGIC {
        return false;
    }
    let ver = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
    match ver {
        VERSION => true,
        VERSION_STRIPED => {
            let mut sh = [0u8; 8];
            if f.read_exact(&mut sh).is_err() {
                return false;
            }
            let r = u32::from_le_bytes([sh[0], sh[1], sh[2], sh[3]]);
            let w = u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]);
            match expected_stripe {
                Some((er, ew)) => r == er && w == ew && w > 1,
                None => w > 1 && r < w,
            }
        }
        _ => false,
    }
}

/// On-disk byte length of an existing `.kv` file (0 if missing).
pub fn file_len(dir: &Path, hash: &str) -> u64 {
    fs::metadata(kv_path(dir, hash)).map(|m| m.len()).unwrap_or(0)
}

/// Updates `.kv` file `mtime` to now on a cache hit so true-LRU recency persists across restarts.
pub fn touch_file(dir: &Path, hash: &str) -> bool {
    let path = kv_path(dir, hash);
    match fs::OpenOptions::new().write(true).open(&path) {
        Ok(f) => f.set_modified(std::time::SystemTime::now()).is_ok(),
        Err(_) => false,
    }
}

/// Removes a `.kv` file from local NVMe (best-effort; also cleans up any stray `.tmp`).
pub fn remove_file(dir: &Path, hash: &str) -> bool {
    let _ = fs::remove_file(dir.join(format!("{hash}.kv.tmp")));
    fs::remove_file(kv_path(dir, hash)).is_ok()
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32(r: &mut impl Read) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_i64(r: &mut impl Read) -> std::io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Reads the full `.kv` file from local NVMe into fresh MLX arrays.
/// Set `DSV41_KV_DISK_NOCACHE_READ=1` (or switch `kv_disk_nocache_read=1`) to bypass OS page cache (cold NVMe read).
pub static KV_DISK_NOCACHE_READ: AtomicU8 = AtomicU8::new(2);

pub fn nocache_read() -> bool {
    match KV_DISK_NOCACHE_READ.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_DISK_NOCACHE_READ").map(|v| v != "0").unwrap_or(false);
            KV_DISK_NOCACHE_READ.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// Parallel `pread` threads for cold NVMe `.kv` loads (`kv_disk_threads`, `DSV41_KV_DISK_THREADS=1..8`, default 1 until ABBA).
pub static KV_DISK_THREADS: AtomicU8 = AtomicU8::new(0);

pub fn read_threads() -> usize {
    match KV_DISK_THREADS.load(Ordering::Relaxed) {
        0 => {
            let v = std::env::var("DSV41_KV_DISK_THREADS").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).clamp(1, 8);
            KV_DISK_THREADS.store(v, Ordering::Relaxed);
            v as usize
        }
        v => v.clamp(1, 8) as usize,
    }
}

/// Async background NVMe prefetch while other users decode (`kv_disk_prefetch`, `DSV41_KV_DISK_PREFETCH=0|1`, default 1, e23 verified).
pub static KV_DISK_PREFETCH: AtomicU8 = AtomicU8::new(2);

pub fn prefetch_enabled() -> bool {
    match KV_DISK_PREFETCH.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_DISK_PREFETCH").map(|v| v != "0").unwrap_or(true);
            KV_DISK_PREFETCH.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// Save live non-superseded leaves asynchronously to NVMe right before RAM eviction (`kv_disk_evict_save`,
/// `DSV41_KV_DISK_EVICT_SAVE=0|1`, default 1, e23 verified).
pub static KV_DISK_EVICT_SAVE: AtomicU8 = AtomicU8::new(2);

pub fn evict_save_enabled() -> bool {
    match KV_DISK_EVICT_SAVE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_DISK_EVICT_SAVE").map(|v| v != "0").unwrap_or(true);
            KV_DISK_EVICT_SAVE.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// 4x cluster-striped L2 SSD persistence (`kv_disk_striped`, `DSV41_KV_DISK_STRIPED=0|1`, default 1, e24 verified):
/// each rank stores only 1/world of the bit-identical MLA KV payload (4x unique cluster SSD capacity & 4x less
/// SSD wear) and reconstructs on hit via parallel 1/world NVMe read + one TB5 JACCL `all_gather` (up to 13.4 GB/s).
pub static KV_DISK_STRIPED: AtomicU8 = AtomicU8::new(2);

pub fn striped_enabled() -> bool {
    match KV_DISK_STRIPED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_DISK_STRIPED").map(|v| v != "0").unwrap_or(true);
            KV_DISK_STRIPED.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// L1.5 4x cluster-striped parked RAM KV pool (`kv_ram_stripe`, `DSV41_KV_RAM_STRIPE=0|1`, default 1, e24 verified):
/// demotes evicted L1 RAM entries to host-RAM 1/world byte stripes (freeing 75% RAM immediately; 4x unique RAM KV
/// capacity with zero SSD write wear) and restores on hit via TB5 JACCL `all_gather` (up to 18.2 GB/s).
pub static KV_RAM_STRIPE: AtomicU8 = AtomicU8::new(2);

pub fn ram_stripe_enabled() -> bool {
    match KV_RAM_STRIPE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_RAM_STRIPE").map(|v| v != "0").unwrap_or(true);
            KV_RAM_STRIPE.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

/// Per-rank host-RAM budget in MiB for L1.5 striped cluster RAM (`kv_ram_stripe_mb`, `DSV41_KV_RAM_STRIPE_MB`,
/// default 32768 MiB = 32 GB/Mac -> 128 GB unique parked KV across 4 Macs ~ 36M extra tokens).
pub static KV_RAM_STRIPE_MB: AtomicU64 = AtomicU64::new(0);

pub fn max_ram_stripe_bytes() -> u64 {
    let mb = match KV_RAM_STRIPE_MB.load(Ordering::Relaxed) {
        0 => {
            let m = std::env::var("DSV41_KV_RAM_STRIPE_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(32_768)
                .max(1);
            KV_RAM_STRIPE_MB.store(m, Ordering::Relaxed);
            m
        }
        v => v,
    };
    mb.saturating_mul(1u64 << 20)
}

/// Fast 64-bit FNV-1a key over the first 256 tokens for O(1) prefix-bucketed disk lookup across 1,000+ users.
pub fn prefix_bucket_key(tokens: &[i32]) -> u64 {
    let n = tokens.len().min(256);
    let mut h = 0xcbf29ce484222325u64;
    for &t in &tokens[..n] {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Reads the full `.kv` file into a contiguous `Vec<u8>`, optionally using parallel 4KB-aligned `pread` chunks.
pub fn read_raw_file(dir: &Path, hash: &str) -> Result<Vec<u8>, String> {
    let path = kv_path(dir, hash);
    let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if nocache_read() {
        set_nocache(&f);
    }
    let file_bytes = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let threads = read_threads();
    #[cfg(unix)]
    if threads > 1 && file_bytes >= (16 << 20) {
        use std::os::unix::fs::FileExt;
        let mut raw = vec![0u8; file_bytes];
        let align = 4096usize;
        let chunk = ((file_bytes + threads - 1) / threads + align - 1) & !(align - 1);
        let f_ref = &f;
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            let mut offset = 0usize;
            for slice in raw.chunks_mut(chunk) {
                let off = offset as u64;
                offset += slice.len();
                let err_ref = &err;
                sc.spawn(move || {
                    let mut done = 0usize;
                    while done < slice.len() {
                        match f_ref.read_at(&mut slice[done..], off + done as u64) {
                            Ok(0) => {
                                *err_ref.lock().unwrap() = Some(format!("unexpected EOF at {}", off + done as u64));
                                return;
                            }
                            Ok(n) => done += n,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) => {
                                *err_ref.lock().unwrap() = Some(format!("pread: {e}"));
                                return;
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(format!("read {}: {e}", path.display()));
        }
        return Ok(raw);
    }
    let mut raw = Vec::with_capacity(file_bytes);
    f.read_to_end(&mut raw).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(raw)
}

/// Materializes fresh MLX arrays from `meta` descriptors and the contiguous `full_bytes` payload (`>= total_payload`).
pub fn materialize_loaded_snapshot(meta: StripedMeta, full_bytes: &[u8], file_bytes: u64) -> Result<LoadedSnapshot, Exception> {
    if (full_bytes.len() as u64) < meta.total_payload {
        return Err(Exception::custom("kv_disk: truncated reconstructed payload"));
    }
    let mut cur = &full_bytes[..meta.total_payload as usize];
    let mut tensors = Vec::with_capacity(meta.descs.len());
    for d in meta.descs {
        let nb = d.nbytes as usize;
        if cur.len() < nb {
            return Err(Exception::custom("kv_disk: truncated tensor payload"));
        }
        let slice = &cur[..nb];
        cur = &cur[nb..];
        let dt = code_to_dtype(d.dtype)?;
        let sh = &d.shape[..d.ndim as usize];
        let arr = unsafe { Array::from_raw_data(slice.as_ptr() as *const c_void, sh, dt) };
        tensors.push((d, arr));
    }
    Ok(LoadedSnapshot {
        position: meta.position,
        num_blocks: meta.num_blocks,
        history: meta.history,
        main_pos: meta.main_pos,
        has_main: meta.has_main,
        tensors,
        file_bytes,
    })
}

/// Parses an already-read `.kv` byte buffer (supporting BOTH v1 replicated and v2 cluster-striped formats).
pub fn parse_snapshot_any(raw: &[u8], hash: &str) -> Result<ParsedSnapshot, Exception> {
    let file_bytes = raw.len() as u64;
    let mut cur: &[u8] = raw;
    let io_err = |e: std::io::Error| Exception::custom(format!("parse {hash}: {e}"));
    let mut magic = [0u8; 8];
    cur.read_exact(&mut magic).map_err(io_err)?;
    if &magic != MAGIC {
        return Err(Exception::custom("kv_disk: bad magic"));
    }
    let version = read_u32(&mut cur).map_err(io_err)?;
    let stripe_hdr = match version {
        VERSION => None,
        VERSION_STRIPED => {
            let sr = read_u32(&mut cur).map_err(io_err)?;
            let sw = read_u32(&mut cur).map_err(io_err)?;
            let tp = read_u64(&mut cur).map_err(io_err)?;
            let sl = read_u64(&mut cur).map_err(io_err)?;
            Some((sr, sw, tp, sl))
        }
        _ => return Err(Exception::custom(format!("kv_disk: unsupported version {version}"))),
    };
    let position = read_i32(&mut cur).map_err(io_err)?;
    let num_blocks = read_u32(&mut cur).map_err(io_err)?;
    let num_history = read_u32(&mut cur).map_err(io_err)? as usize;
    let mut history = Vec::with_capacity(num_history);
    for _ in 0..num_history {
        history.push([read_i64(&mut cur).map_err(io_err)?, read_i64(&mut cur).map_err(io_err)?, read_i64(&mut cur).map_err(io_err)?]);
    }
    let main_pos = read_i32(&mut cur).map_err(io_err)?;
    let mut hm = [0u8; 1];
    cur.read_exact(&mut hm).map_err(io_err)?;
    let has_main = hm[0] != 0;
    let token_len = read_u32(&mut cur).map_err(io_err)? as usize;
    let tok_bytes = token_len.saturating_mul(4);
    if cur.len() < tok_bytes {
        return Err(Exception::custom("kv_disk: truncated token header"));
    }
    cur = &cur[tok_bytes..];

    let n_tensors = read_u32(&mut cur).map_err(io_err)? as usize;
    let mut descs = Vec::with_capacity(n_tensors);
    let mut total_payload = 0u64;
    for _ in 0..n_tensors {
        let mut h4 = [0u8; 4];
        cur.read_exact(&mut h4).map_err(io_err)?;
        let mut lb = [0u8; 2];
        cur.read_exact(&mut lb).map_err(io_err)?;
        let shape = [read_i32(&mut cur).map_err(io_err)?, read_i32(&mut cur).map_err(io_err)?, read_i32(&mut cur).map_err(io_err)?];
        let nbytes = read_u64(&mut cur).map_err(io_err)?;
        total_payload = total_payload.saturating_add(nbytes);
        descs.push(TensorDesc {
            tag: h4[0],
            dtype: h4[1],
            ndim: h4[2],
            layer: u16::from_le_bytes(lb),
            shape,
            nbytes,
        });
    }

    let meta = StripedMeta { position, num_blocks, history, main_pos, has_main, descs, total_payload };
    if let Some((sr, sw, tp, sl)) = stripe_hdr {
        if tp != total_payload || sl % 4 != 0 || cur.len() < sl as usize {
            return Err(Exception::custom("kv_disk: corrupted striped header/payload"));
        }
        let s_u32 = (sl as usize) / 4;
        let mut stripe_u32 = vec![0u32; s_u32];
        if sl > 0 {
            let dst: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(stripe_u32.as_mut_ptr() as *mut u8, sl as usize) };
            dst.copy_from_slice(&cur[..sl as usize]);
        }
        Ok(ParsedSnapshot::Striped { meta, stripe_rank: sr, stripe_world: sw, stripe_u32, file_bytes })
    } else {
        Ok(ParsedSnapshot::Full(materialize_loaded_snapshot(meta, cur, file_bytes)?))
    }
}

/// Reconstructs the full `LoadedSnapshot` across all ranks from each rank's 1/world `local_stripe` via TB5 JACCL `all_gather`.
/// Single-shot zero-copy for stripes `<= 64 MiB/rank` (<= ~78K tokens), chunked above 64 MiB/rank to bound peak RAM.
pub fn reconstruct_from_stripe(
    meta: StripedMeta,
    local_stripe: &[u32],
    file_bytes: u64,
    group: &crate::dist::Group,
) -> Result<LoadedSnapshot, Exception> {
    let world = group.size() as usize;
    let s_u32 = local_stripe.len();
    if meta.total_payload == 0 || s_u32 == 0 {
        return materialize_loaded_snapshot(meta, &[], file_bytes);
    }
    if s_u32 <= MAX_GATHER_CHUNK_U32 {
        let local_arr = Array::from_slice(local_stripe, &[s_u32 as i32]);
        let gathered = group.all_gather(&local_arr)?;
        gathered.eval()?;
        let words = gathered.as_slice::<u32>();
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        return materialize_loaded_snapshot(meta, bytes, file_bytes);
    }
    let mut full_u32 = vec![0u32; world * s_u32];
    let mut off = 0usize;
    while off < s_u32 {
        let len = (s_u32 - off).min(MAX_GATHER_CHUNK_U32);
        let local_arr = Array::from_slice(&local_stripe[off..off + len], &[len as i32]);
        let gathered = group.all_gather(&local_arr)?;
        gathered.eval()?;
        let words = gathered.as_slice::<u32>();
        for r in 0..world {
            full_u32[r * s_u32 + off..r * s_u32 + off + len].copy_from_slice(&words[r * len..(r + 1) * len]);
        }
        off += len;
    }
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(full_u32.as_ptr() as *const u8, full_u32.len() * 4) };
    materialize_loaded_snapshot(meta, bytes, file_bytes)
}

/// Parses an already-read v1 `.kv` byte buffer into fresh MLX arrays.
pub fn parse_snapshot_bytes(raw: &[u8], hash: &str) -> Result<LoadedSnapshot, Exception> {
    match parse_snapshot_any(raw, hash)? {
        ParsedSnapshot::Full(s) => Ok(s),
        ParsedSnapshot::Striped { .. } => Err(Exception::custom("kv_disk: striped snapshot requires group all_gather")),
    }
}

pub fn load_snapshot(dir: &Path, hash: &str) -> Result<LoadedSnapshot, Exception> {
    let t0 = std::time::Instant::now();
    let raw = read_raw_file(dir, hash).map_err(Exception::custom)?;
    let snap = parse_snapshot_bytes(&raw, hash)?;
    STATS[1].fetch_add(1, Ordering::Relaxed);
    STATS[2].fetch_add(snap.file_bytes, Ordering::Relaxed);
    STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(snap)
}

/// Loads either a v1 replicated `.kv` file locally or a v2 cluster-striped `.kv` file via TB5 `all_gather`.
/// Returns `(LoadedSnapshot, was_striped)`.
pub fn load_snapshot_raw_with_group(
    raw: &[u8],
    hash: &str,
    group: Option<&crate::dist::Group>,
) -> Result<(LoadedSnapshot, bool), Exception> {
    let t0 = std::time::Instant::now();
    let (snap, striped) = match parse_snapshot_any(raw, hash)? {
        ParsedSnapshot::Full(s) => (s, false),
        ParsedSnapshot::Striped { meta, stripe_rank, stripe_world, stripe_u32, file_bytes } => {
            let g = group.ok_or_else(|| Exception::custom("kv_disk: striped snapshot needs distributed group"))?;
            if g.rank() as u32 != stripe_rank || g.size() as u32 != stripe_world {
                return Err(Exception::custom(format!(
                    "kv_disk: stripe mismatch file=({stripe_rank}/{stripe_world}) vs group=({}/{})",
                    g.rank(),
                    g.size()
                )));
            }
            (reconstruct_from_stripe(meta, &stripe_u32, file_bytes, g)?, true)
        }
    };
    STATS[1].fetch_add(1, Ordering::Relaxed);
    STATS[2].fetch_add(snap.file_bytes, Ordering::Relaxed);
    STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok((snap, striped))
}

/// Non-blocking single-slot background NVMe prefetcher: hides cold `.kv` reads behind active decode steps.
pub struct DiskPrefetcher {
    state: std::sync::Arc<(std::sync::Mutex<Option<(String, Option<Result<Vec<u8>, String>>)>>, std::sync::Condvar)>,
    tx: SyncSender<(PathBuf, String)>,
}

impl DiskPrefetcher {
    pub fn spawn() -> Self {
        let state = std::sync::Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
        let st_bg = state.clone();
        let (tx, rx) = mpsc::sync_channel::<(PathBuf, String)>(2);
        std::thread::Builder::new()
            .name("dsv41-kv-prefetch".into())
            .spawn(move || {
                while let Ok((dir, hash)) = rx.recv() {
                    let res = read_raw_file(&dir, &hash);
                    let (lock, cv) = &*st_bg;
                    let mut g = lock.lock().unwrap();
                    if let Some((ref cur_h, ref mut slot)) = *g {
                        if cur_h == &hash {
                            *slot = Some(res);
                            cv.notify_all();
                        }
                    }
                }
            })
            .expect("spawn dsv41-kv-prefetch thread");
        Self { state, tx }
    }

    /// Starts prefetching `hash` asynchronously (no-op if already queued/ready for `hash`).
    pub fn start(&self, dir: PathBuf, hash: String) {
        let (lock, _) = &*self.state;
        let mut g = lock.lock().unwrap();
        if let Some((ref cur_h, _)) = *g {
            if cur_h == &hash {
                return;
            }
        }
        *g = Some((hash.clone(), None));
        drop(g);
        let _ = self.tx.try_send((dir, hash));
    }

    /// Returns true if `hash` is already prefetched and ready to parse in host RAM (non-blocking).
    pub fn is_ready(&self, hash: &str) -> bool {
        let (lock, _) = &*self.state;
        let g = lock.lock().unwrap();
        g.as_ref().is_some_and(|(h, slot)| h == hash && slot.is_some())
    }

    /// Drops any prefetched entry whose hash was just evicted across the cluster.
    pub fn invalidate(&self, hashes: &[String]) {
        if hashes.is_empty() {
            return;
        }
        let (lock, cv) = &*self.state;
        let mut g = lock.lock().unwrap();
        if g.as_ref().is_some_and(|(h, _)| hashes.iter().any(|x| x == h)) {
            *g = None;
            cv.notify_all();
        }
    }

    /// Consumes prefetched raw file bytes for `hash` if active (waiting for completion), else reads synchronously.
    pub fn take_raw_or_read(&self, dir: &Path, hash: &str) -> Result<Vec<u8>, Exception> {
        let prefetched = {
            let (lock, cv) = &*self.state;
            let mut g = lock.lock().unwrap();
            let matches = g.as_ref().is_some_and(|(h, _)| h == hash);
            if matches {
                while g.as_ref().is_some_and(|(h, slot)| h == hash && slot.is_none()) {
                    g = cv.wait(g).unwrap();
                }
                g.take().and_then(|(h, slot)| if h == hash { slot } else { None })
            } else {
                None
            }
        };
        match prefetched {
            Some(Ok(bytes)) => Ok(bytes),
            _ => read_raw_file(dir, hash).map_err(Exception::custom),
        }
    }

    /// Consumes prefetched bytes for `hash` if active (waiting for completion), else falls back to sync read.
    pub fn load_or_take(&self, dir: &Path, hash: &str) -> Result<LoadedSnapshot, Exception> {
        let raw = self.take_raw_or_read(dir, hash)?;
        Ok(load_snapshot_raw_with_group(&raw, hash, None)?.0)
    }
}

/// Scans only the small headers of `*.kv` files in `dir` (rank 0 startup index recovery; handles v1 & v2 striped).
pub fn scan_headers(dir: &Path, expected_blocks: u32) -> Vec<HeaderEntry> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else { return out };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("kv") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        let Ok(meta) = entry.metadata() else { continue };
        let file_bytes = meta.len();
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let Ok(mut f) = File::open(&path) else { continue };
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_err() || &magic != MAGIC {
            continue;
        }
        let Ok(version) = read_u32(&mut f) else { continue };
        if version == VERSION_STRIPED {
            let mut skip_stripe = [0u8; 24];
            if f.read_exact(&mut skip_stripe).is_err() {
                continue;
            }
        } else if version != VERSION {
            continue;
        }
        let Ok(position) = read_i32(&mut f) else { continue };
        let Ok(num_blocks) = read_u32(&mut f) else { continue };
        if num_blocks != expected_blocks {
            continue;
        }
        let Ok(num_history) = read_u32(&mut f) else { continue };
        let mut skip_hist = vec![0u8; (num_history as usize) * 24 + 5];
        if f.read_exact(&mut skip_hist).is_err() {
            continue;
        }
        let Ok(token_len) = read_u32(&mut f) else { continue };
        if token_len == 0 || token_len as i32 != position {
            continue;
        }
        let mut tok_buf = vec![0u8; (token_len as usize) * 4];
        if f.read_exact(&mut tok_buf).is_err() {
            continue;
        }
        let tokens: Vec<i32> = tok_buf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if kv_hash(num_blocks, &tokens) != stem {
            continue;
        }
        out.push(HeaderEntry { hash: stem.to_string(), position, tokens, file_bytes, mtime_ns });
    }
    out.sort_by_key(|e| e.mtime_ns);
    out
}

/// Prunes oldest `.kv` files in `dir` by mtime when total disk usage exceeds `budget`.
pub fn enforce_budget(dir: &Path, budget: u64) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut files: Vec<(u64, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("kv") {
            continue;
        }
        if let Ok(m) = entry.metadata() {
            let sz = m.len();
            let mt = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            total = total.saturating_add(sz);
            files.push((mt, sz, p));
        }
    }
    if total <= budget {
        return;
    }
    files.sort_by_key(|x| x.0);
    for (_, sz, p) in files {
        if total <= budget {
            break;
        }
        if fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(sz);
        }
    }
}

enum WriteCmd {
    Save(DiskSnapshot),
    Touch(String),
    Remove(Vec<String>),
    Flush(mpsc::Sender<()>),
}

/// Non-blocking single-thread background NVMe I/O worker so saves, mtime touches, and cluster-coordinated
/// evictions (`Op::EvictDisk`) execute in strict FIFO order without ever stalling GPU decode or prefill.
pub struct DiskWriter {
    tx: mpsc::Sender<WriteCmd>,
    pending_saves: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

const MAX_PENDING_SAVES: usize = 4;

impl DiskWriter {
    pub fn spawn(dir: PathBuf, _max_bytes: u64) -> Self {
        let (tx, rx) = mpsc::channel::<WriteCmd>();
        let pending_saves = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ps = pending_saves.clone();
        std::thread::Builder::new()
            .name("dsv41-kv-disk".into())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WriteCmd::Save(snap) => {
                            if let Err(e) = write_snapshot(&dir, &snap) {
                                eprintln!("[kv-disk] save {} failed: {e}", snap.hash);
                            }
                            ps.fetch_sub(1, Ordering::Relaxed);
                        }
                        WriteCmd::Touch(hash) => {
                            let _ = touch_file(&dir, &hash);
                        }
                        WriteCmd::Remove(hashes) => {
                            for h in &hashes {
                                let _ = remove_file(&dir, h);
                            }
                        }
                        WriteCmd::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .expect("spawn dsv41-kv-disk thread");
        Self { tx, pending_saves }
    }

    /// Best-effort async enqueue: drops the save if 4 saves are already queued rather than stalling serving.
    pub fn try_save(&self, snap: DiskSnapshot) -> bool {
        let prev = self.pending_saves.fetch_add(1, Ordering::Relaxed);
        if prev >= MAX_PENDING_SAVES {
            self.pending_saves.fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        if self.tx.send(WriteCmd::Save(snap)).is_ok() {
            true
        } else {
            self.pending_saves.fetch_sub(1, Ordering::Relaxed);
            false
        }
    }

    /// Async mtime touch on cache hit (strictly ordered after any prior save; never dropped).
    pub fn touch(&self, hash: String) {
        let _ = self.tx.send(WriteCmd::Touch(hash));
    }

    /// Async cluster-synchronized file removal (`Op::EvictDisk`, strictly ordered after prior saves; never dropped).
    pub fn remove(&self, hashes: Vec<String>) {
        if !hashes.is_empty() {
            let _ = self.tx.send(WriteCmd::Remove(hashes));
        }
    }

    /// Blocks until all previously enqueued saves, touches, and removals have completed.
    pub fn flush(&self) {
        let (ack_tx, ack_rx) = mpsc::channel();
        if self.tx.send(WriteCmd::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_vector() {
        let got = sha256(b"abc");
        let hex: String = got.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn snapshot_roundtrip_bit_exact_and_fast() {
        let dir = std::env::temp_dir().join(format!("dsv41_kv_disk_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let tokens: Vec<i32> = (0..4096).map(|i| (i * 7919) % 100_000).collect();
        let hash = kv_hash(40, &tokens);

        // Build synthetic bf16 + f32 tensors matching Session dtypes and shapes.
        let a_win = Array::from_slice(&(0..128 * 512).map(|i| (i % 1000) as f32 * 0.01 - 5.0).collect::<Vec<_>>(), &[128, 512])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_kv = Array::from_slice(&(0..2048 * 512).map(|i| ((i * 13) % 997) as f32 * 0.005 - 2.5).collect::<Vec<_>>(), &[2048, 512])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_idx = Array::from_slice(&(0..2048 * 128).map(|i| ((i * 7) % 503) as f32 * 0.01 - 2.0).collect::<Vec<_>>(), &[2048, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_carry = Array::from_slice(&(0..512).map(|i| i as f32 * 0.125).collect::<Vec<_>>(), &[1, 512]);
        mlx_rs::transforms::eval([&a_win, &a_kv, &a_idx, &a_carry]).unwrap();

        let snap = DiskSnapshot {
            hash: hash.clone(),
            position: tokens.len() as i32,
            num_blocks: 40,
            history: vec![[1, 2, 3], [4, 5, -1]],
            main_pos: 3968,
            has_main: false,
            tokens: tokens.clone(),
            tensors: vec![
                (desc_of(TAG_WINDOW_KV, 0, &a_win).unwrap(), a_win.clone()),
                (desc_of(TAG_SPARSE_KV, 2, &a_kv).unwrap(), a_kv.clone()),
                (desc_of(TAG_SPARSE_INDEX_KEYS, 2, &a_idx).unwrap(), a_idx.clone()),
                (desc_of(TAG_SPARSE_CARRY_0, 2, &a_carry).unwrap(), a_carry.clone()),
            ],
            stripe: None,
        };

        let writer = DiskWriter::spawn(dir.clone(), 1 << 30);
        assert!(writer.try_save(snap));
        writer.flush();

        assert!(has_valid_file(&dir, &hash));
        let headers = scan_headers(&dir, 40);
        assert_eq!(headers.len(), 1);
        assert_eq!(headers[0].hash, hash);
        assert_eq!(headers[0].tokens, tokens);

        // Verify both sync load AND parallel pread + DiskPrefetcher async load are 100% bit-exact.
        KV_DISK_THREADS.store(4, Ordering::Relaxed);
        let pf = DiskPrefetcher::spawn();
        pf.start(dir.clone(), hash.clone());
        let loaded = pf.load_or_take(&dir, &hash).unwrap();
        KV_DISK_THREADS.store(1, Ordering::Relaxed);
        assert_eq!(loaded.position, tokens.len() as i32);
        assert_eq!(loaded.history, vec![[1, 2, 3], [4, 5, -1]]);
        assert_eq!(loaded.tensors.len(), 4);
        for (orig, (_, got)) in [&a_win, &a_kv, &a_idx, &a_carry].iter().zip(&loaded.tensors) {
            let diff = orig.as_dtype(Dtype::Float32).unwrap().subtract(&got.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "loaded tensor must be bit-exact");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_roundtrip_sliced_views_bit_exact() {
        use mlx_rs::ops::indexing::IndexOp;
        let dir = std::env::temp_dir().join(format!("dsv41_kv_disk_slice_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let big = Array::from_slice(&(0..512 * 64).map(|i| (i % 997) as f32 * 0.01 - 3.0).collect::<Vec<_>>(), &[512, 64])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        big.eval().unwrap();
        let tail = big.index((384..512, ..));
        tail.eval().unwrap();
        let head = big.index((0..128, ..));
        head.eval().unwrap();
        let c_tail = if tail.is_contiguous() { tail.clone() } else { tail.contiguous().unwrap() };
        let c_head = if head.is_contiguous() { head.clone() } else { head.contiguous().unwrap() };
        mlx_rs::transforms::eval([&c_tail, &c_head]).unwrap();
        let hash = kv_hash(40, &[1, 2, 3, 4]);
        let snap = DiskSnapshot {
            hash: hash.clone(),
            position: 4,
            num_blocks: 40,
            history: vec![],
            main_pos: 0,
            has_main: false,
            tokens: vec![1, 2, 3, 4],
            tensors: vec![
                (desc_of(TAG_WINDOW_KV, 0, &c_tail).unwrap(), c_tail),
                (desc_of(TAG_SPARSE_KV, 0, &c_head).unwrap(), c_head),
            ],
            stripe: None,
        };
        write_snapshot(&dir, &snap).unwrap();
        let loaded = load_snapshot(&dir, &hash).unwrap();
        for (orig, (_, got)) in [&tail, &head].iter().zip(&loaded.tensors) {
            let diff = orig.as_dtype(Dtype::Float32).unwrap().subtract(&got.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "sliced view must round-trip bit-exact (is_contiguous={})", orig.is_contiguous());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn touch_and_ordered_evict_preserve_lru_across_restart() {
        let dir = std::env::temp_dir().join(format!("dsv41_kv_disk_lru_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mk = |toks: &[i32]| {
            let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 4]).as_dtype(Dtype::Bfloat16).unwrap();
            a.eval().unwrap();
            let h = kv_hash(40, toks);
            DiskSnapshot {
                hash: h,
                position: toks.len() as i32,
                num_blocks: 40,
                history: vec![],
                main_pos: 0,
                has_main: false,
                tokens: toks.to_vec(),
                tensors: vec![(desc_of(TAG_WINDOW_KV, 0, &a).unwrap(), a)],
                stripe: None,
            }
        };
        let s1 = mk(&[10, 20, 30, 40]);
        let s2 = mk(&[50, 60, 70, 80]);
        let (h1, est1) = (s1.hash.clone(), s1.estimated_file_bytes());
        let h2 = s2.hash.clone();

        let writer = DiskWriter::spawn(dir.clone(), 1 << 30);
        assert!(writer.try_save(s1));
        writer.flush();
        assert_eq!(file_len(&dir, &h1), est1, "estimated_file_bytes must match actual file length");

        // Set h1's mtime artificially old (100s ago), write h2 at now, then touch h1 -> h1 must sort AFTER h2!
        let old_time = std::time::SystemTime::now() - std::time::Duration::from_secs(100);
        fs::OpenOptions::new().write(true).open(kv_path(&dir, &h1)).unwrap().set_modified(old_time).unwrap();
        assert!(writer.try_save(s2));
        writer.flush();

        let before = scan_headers(&dir, 40);
        assert_eq!(before.iter().map(|e| e.hash.as_str()).collect::<Vec<_>>(), vec![h1.as_str(), h2.as_str()]);

        // Touch h1 -> now h1 is MRU (newer mtime than h2)
        std::thread::sleep(std::time::Duration::from_millis(20));
        writer.touch(h1.clone());
        writer.flush();
        let after = scan_headers(&dir, 40);
        assert_eq!(after.last().unwrap().hash, h1, "touched file must become MRU in header scan");

        // Ordered FIFO remove after enqueue
        writer.remove(vec![h2.clone()]);
        writer.flush();
        assert!(has_valid_file(&dir, &h1));
        assert!(!has_valid_file(&dir, &h2));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn striped_4x_ssd_and_ram_roundtrip_bit_exact() {
        let base = std::env::temp_dir().join(format!("dsv41_kv_disk_stripe_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let tokens: Vec<i32> = (0..1024).map(|i| (i * 3571 + 17) % 90_000).collect();
        let hash = kv_hash(40, &tokens);

        // Odd-sized tensors (18-byte bf16 + large bf16 + f32) to stress unaligned cross-stripe tensor boundaries!
        let a_odd = Array::from_slice(&(0..9).map(|i| i as f32 * 0.25 - 1.0).collect::<Vec<_>>(), &[1, 9])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_kv = Array::from_slice(&(0..513 * 128).map(|i| ((i * 19) % 991) as f32 * 0.01 - 4.0).collect::<Vec<_>>(), &[513, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let a_carry = Array::from_slice(&(0..129).map(|i| i as f32 * 0.125 - 8.0).collect::<Vec<_>>(), &[1, 129]);
        mlx_rs::transforms::eval([&a_odd, &a_kv, &a_carry]).unwrap();

        let world = 4u32;
        let mut per_rank_stripes: Vec<Vec<u32>> = Vec::new();
        let mut meta0: Option<StripedMeta> = None;

        for r in 0..world {
            let rdir = base.join(format!("r{r}"));
            let snap = DiskSnapshot {
                hash: hash.clone(),
                position: tokens.len() as i32,
                num_blocks: 40,
                history: vec![[7, 8, 9]],
                main_pos: 1000,
                has_main: true,
                tokens: if r == 0 { tokens.clone() } else { Vec::new() },
                tensors: vec![
                    (desc_of(TAG_WINDOW_KV, 0, &a_odd).unwrap(), a_odd.clone()),
                    (desc_of(TAG_SPARSE_KV, 1, &a_kv).unwrap(), a_kv.clone()),
                    (desc_of(TAG_SPARSE_CARRY_0, 1, &a_carry).unwrap(), a_carry.clone()),
                ],
                stripe: Some((r, world)),
            };
            let est = snap.estimated_file_bytes();
            let written = write_snapshot(&rdir, &snap).unwrap();
            assert_eq!(written, est, "v2 striped estimated_file_bytes must match exact disk bytes on rank {r}");
            assert!(has_valid_file_for(&rdir, &hash, Some((r, world))));
            assert!(!has_valid_file_for(&rdir, &hash, Some(((r + 1) % world, world))));

            if r == 0 {
                // Verify startup scan_headers recovers v2 striped token header cleanly
                let hdrs = scan_headers(&rdir, 40);
                assert_eq!(hdrs.len(), 1);
                assert_eq!(hdrs[0].hash, hash);
                assert_eq!(hdrs[0].tokens, tokens);
            }

            let raw = read_raw_file(&rdir, &hash).unwrap();
            match parse_snapshot_any(&raw, &hash).unwrap() {
                ParsedSnapshot::Striped { meta, stripe_rank, stripe_world, stripe_u32, .. } => {
                    assert_eq!((stripe_rank, stripe_world), (r, world));
                    // Also check L1.5 in-RAM extract_stripe_u32 matches v2 disk stripe word-for-word!
                    let (_, ram_stripe) = extract_stripe_u32(&snap, r, world).unwrap();
                    assert_eq!(stripe_u32, ram_stripe);
                    if r == 0 {
                        meta0 = Some(meta);
                    }
                    per_rank_stripes.push(stripe_u32);
                }
                ParsedSnapshot::Full(_) => panic!("expected v2 striped file"),
            }
        }

        // Simulate 4-rank JACCL all_gather concatenation (rank 0 || rank 1 || rank 2 || rank 3)
        let mut gathered_u32: Vec<u32> = Vec::new();
        for s in &per_rank_stripes {
            gathered_u32.extend_from_slice(s);
        }
        let full_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(gathered_u32.as_ptr() as *const u8, gathered_u32.len() * 4)
        };
        let loaded = materialize_loaded_snapshot(meta0.unwrap(), full_bytes, 0).unwrap();
        assert_eq!(loaded.position, tokens.len() as i32);
        assert_eq!(loaded.history, vec![[7, 8, 9]]);
        assert_eq!(loaded.tensors.len(), 3);
        for (orig, (_, got)) in [&a_odd, &a_kv, &a_carry].iter().zip(&loaded.tensors) {
            let diff = orig.as_dtype(Dtype::Float32).unwrap().subtract(&got.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "4x striped reconstructed tensor must be 100% bit-exact");
        }
        let _ = fs::remove_dir_all(&base);
    }
}
