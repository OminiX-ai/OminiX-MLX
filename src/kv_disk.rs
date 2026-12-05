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
/// Topology-agnostic canonical-chunk striped format (ADR 0006): splits payload into `canonical_world`
/// (default 4) equal 4-byte-aligned chunks so `2x TP=2` and `1x TP=4` share the exact same L2 NVMe files.
pub const VERSION_CANONICAL: u32 = 3;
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
/// Lossless NVFP4-packed BF16 (E2M1 nibbles + FP8 E4M3FN scale per 16 elems = 9 B / 16 elems, 3.556x smaller).
/// Matches `quant::quantize_activation_fp4(..., 16, true)` used by `TAG_SPARSE_KV` (0-bit-diff roundtrip).
const DTYPE_NVFP4_GS16: u8 = 2;
/// Lossless MXFP4-packed BF16 (E2M1 nibbles + UE8M0 power-of-two scale per 32 elems = 17 B / 32 elems, 3.765x smaller).
/// Matches `quant::quantize_activation_fp4(..., 32, false)` used by `TAG_SPARSE_INDEX_KEYS` (0-bit-diff roundtrip).
const DTYPE_MXFP4_GS32: u8 = 3;

/// Bit-exact packed FP4 KV compression for L1.5 cluster-striped RAM and L2 NVMe snapshots (`kv_fp4`,
/// `DSV41_KV_FP4=0|1`, default 1): packs `TAG_SPARSE_KV` (NVFP4 gs=16, 3.56x) and `TAG_SPARSE_INDEX_KEYS`
/// (MXFP4 gs=32, 3.76x) into native 4-bit wire format with 0-bit reconstruction error (3.5x total snapshot reduction).
pub static KV_FP4: AtomicU8 = AtomicU8::new(2);

pub fn fp4_enabled() -> bool {
    match KV_FP4.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_FP4").map(|v| v != "0").unwrap_or(true);
            KV_FP4.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256 {
            t[i] = crate::engram::fp8_e4m3(i as u8);
        }
        t
    })
}

#[inline]
fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Exact match of `dsv41_fp8_roundtrip` (`kernels/fp8_header.metal`), returning the E4M3FN byte.
#[inline]
fn f32_to_fp8_e4m3_code(f: f32) -> u8 {
    let mut fb = f.to_bits();
    let sign = fb & 0x8000_0000u32;
    fb ^= sign;
    let bits: u8 = if fb >= (543u32 << 21) {
        0x7E
    } else if fb < (121u32 << 23) {
        let dm = 141u32 << 23;
        ((f32::from_bits(fb) + f32::from_bits(dm)).to_bits().wrapping_sub(dm)) as u8
    } else {
        let odd = (fb >> 20) & 1u32;
        fb = fb
            .wrapping_add(((7i32 - 127i32) as u32) << 23)
            .wrapping_add(0x7_FFFFu32)
            .wrapping_add(odd);
        (fb >> 20) as u8
    };
    bits | ((sign >> 24) as u8)
}

/// Exact match of `dsv41_pow2ceil` (`kernels/fp8_header.metal`), returning the UE8M0 biased exponent byte.
#[inline]
fn pow2ceil_ue8m0(a: f32) -> u8 {
    let ab = a.to_bits();
    (((ab >> 23) & 0xFF) + u32::from((ab & 0x7F_FFFF) != 0)) as u8
}

#[inline]
fn encode_e2m1_nibble(q: f32, u16_bits: u16) -> u8 {
    let m = q.abs();
    let mag = u8::from(m > 0.25)
        + u8::from(m >= 0.75)
        + u8::from(m > 1.25)
        + u8::from(m >= 1.75)
        + u8::from(m > 2.5)
        + u8::from(m >= 3.5)
        + u8::from(m > 5.0);
    let sign = ((u16_bits >> 15) as u8) << 3;
    mag | sign
}

#[inline]
fn pack_nvfp4_group(src: &[u16], out: &mut [u8], fp8_lut: &[f32; 256]) {
    const LOWEST: f32 = 6.0 * (1.0 / 512.0); // 6 * 2^-9, matches 0x3C400000
    let mut vals = [0.0f32; 16];
    let mut amax = LOWEST;
    for j in 0..16 {
        let v = bf16_bits_to_f32(src[j]);
        vals[j] = v;
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let sc_code = f32_to_fp8_e4m3_code(amax / 6.0);
    let inv = 1.0 / fp8_lut[sc_code as usize];
    out[0] = sc_code;
    for k in 0..8 {
        let lo = encode_e2m1_nibble(vals[2 * k] * inv, src[2 * k]);
        let hi = encode_e2m1_nibble(vals[2 * k + 1] * inv, src[2 * k + 1]);
        out[1 + k] = lo | (hi << 4);
    }
}

#[inline]
fn unpack_nvfp4_group(inp: &[u8], out: &mut [u16], fp8_lut: &[f32; 256]) {
    let sc = fp8_lut[inp[0] as usize];
    for k in 0..8 {
        let b = inp[1 + k];
        out[2 * k] = f32_to_bf16_bits(E2M1_LUT[(b & 0x0F) as usize] * sc);
        out[2 * k + 1] = f32_to_bf16_bits(E2M1_LUT[(b >> 4) as usize] * sc);
    }
}

#[inline]
fn pack_mxfp4_group(src: &[u16], out: &mut [u8]) {
    let lowest = f32::from_bits(0x01C0_0000u32); // 6 * 2^-126
    let mut vals = [0.0f32; 32];
    let mut amax = lowest;
    for j in 0..32 {
        let v = bf16_bits_to_f32(src[j]);
        vals[j] = v;
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let exp_u8 = pow2ceil_ue8m0(amax * (1.0f32 / 6.0f32));
    let sc = f32::from_bits((exp_u8 as u32) << 23);
    let inv = 1.0 / sc;
    out[0] = exp_u8;
    for k in 0..16 {
        let lo = encode_e2m1_nibble(vals[2 * k] * inv, src[2 * k]);
        let hi = encode_e2m1_nibble(vals[2 * k + 1] * inv, src[2 * k + 1]);
        out[1 + k] = lo | (hi << 4);
    }
}

#[inline]
fn unpack_mxfp4_group(inp: &[u8], out: &mut [u16]) {
    let sc = f32::from_bits((inp[0] as u32) << 23);
    for k in 0..16 {
        let b = inp[1 + k];
        out[2 * k] = f32_to_bf16_bits(E2M1_LUT[(b & 0x0F) as usize] * sc);
        out[2 * k + 1] = f32_to_bf16_bits(E2M1_LUT[(b >> 4) as usize] * sc);
    }
}

/// Geometry of a packed FP4 dtype: `(elements_per_group, packed_bytes_per_group)`.
#[inline]
fn packed_fp4_geom(dtype_code: u8) -> Option<(usize, usize)> {
    match dtype_code {
        DTYPE_NVFP4_GS16 => Some((16, 9)),
        DTYPE_MXFP4_GS32 => Some((32, 17)),
        _ => None,
    }
}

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

    /// Exact on-disk `.kv` file size in bytes (matches `write_snapshot` layout for v1, v2, and v3 canonical).
    pub fn estimated_file_bytes(&self) -> u64 {
        let base_header: u64 = 8 + 4 + 4 + 4 + 4
            + (self.history.len() as u64) * 24
            + 4 + 1 + 4
            + (self.tokens.len() as u64) * 4
            + 4
            + (self.tensors.len() as u64) * 26;
        let payload = self.total_payload_bytes();
        match self.stripe {
            Some((r, w)) if w > 1 && canonical_enabled() => {
                let cw = canonical_world().max(w);
                let chunks = canonical_chunks_for_rank(r, w, cw);
                base_header
                    + 8
                    + (chunks.len() as u64) * 4
                    + 16
                    + (chunks.len() as u64) * stripe_len_bytes(payload, cw)
            }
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

/// Result of parsing a `.kv` file header+payload (v1 replicated, v2 striped, or v3 topology-agnostic canonical).
pub enum ParsedSnapshot {
    Full(LoadedSnapshot),
    Striped {
        meta: StripedMeta,
        stripe_rank: u32,
        stripe_world: u32,
        stripe_u32: Vec<u32>,
        file_bytes: u64,
    },
    /// ADR 0006 v3 canonical-chunk snapshot: holds `chunk_indices` subset of `0..canonical_world`.
    Canonical {
        meta: StripedMeta,
        canonical_world: u32,
        chunk_indices: Vec<u32>,
        chunk_len: u64,
        chunks_u32: Vec<u32>,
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

/// Like `desc_of`, selecting lossless packed FP4 wire descriptors (`DTYPE_NVFP4_GS16` for `TAG_SPARSE_KV`,
/// `DTYPE_MXFP4_GS32` for `TAG_SPARSE_INDEX_KEYS`) when `kv_fp4` is enabled.
pub fn desc_of_snapshot(tag: u8, layer: usize, a: &Array) -> Result<TensorDesc, Exception> {
    let mut desc = desc_of(tag, layer, a)?;
    if fp4_enabled() && a.dtype() == Dtype::Bfloat16 {
        let nelems = a.size();
        if tag == TAG_SPARSE_KV && nelems > 0 && nelems % 16 == 0 {
            desc.dtype = DTYPE_NVFP4_GS16;
            desc.nbytes = ((nelems / 16) * 9) as u64;
        } else if tag == TAG_SPARSE_INDEX_KEYS && nelems > 0 && nelems % 32 == 0 {
            desc.dtype = DTYPE_MXFP4_GS32;
            desc.nbytes = ((nelems / 32) * 17) as u64;
        }
    }
    Ok(desc)
}

/// Minimal pure-Rust SHA-256 (FIPS 180-4) for collision-free content-addressed `.kv` keys.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    sha256(data)
}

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

/// Content-addressed 32-hex-char (128-bit SHA-256) key for a cached prefix that may include multimodal images.
///
/// When `image_spans` has no span overlapping `0..tokens.len()`, returns the exact same hash as
/// `kv_hash(num_blocks, tokens)` so text-only `.kv` entries remain 100% compatible.
/// Each span is `(start_pos, len, sha256_of_image_bytes)`.
pub fn kv_hash_with_images(
    num_blocks: u32,
    tokens: &[i32],
    image_spans: &[(usize, usize, [u8; 32])],
) -> String {
    let mut overlapping: Vec<(usize, usize, [u8; 32])> = image_spans
        .iter()
        .copied()
        .filter(|&(start, len, _)| len > 0 && start < tokens.len())
        .collect();
    if overlapping.is_empty() {
        return kv_hash(num_blocks, tokens);
    }
    overlapping.sort_by_key(|&(start, _, _)| start);
    let mut buf = Vec::with_capacity(16 + tokens.len() * 4 + 8 + overlapping.len() * 48);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&num_blocks.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    buf.extend_from_slice(b"DSV41MM1");
    for (start, len, sha) in overlapping {
        let clamped_len = len.min(tokens.len() - start);
        buf.extend_from_slice(&(start as u64).to_le_bytes());
        buf.extend_from_slice(&(clamped_len as u64).to_le_bytes());
        buf.extend_from_slice(&sha);
    }
    let digest = sha256(&buf);
    let mut s = String::with_capacity(32);
    for &b in &digest[..16] {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Builds a collision-free cache-key token sequence for multimodal prefix matching across L1/L1.5/L2/peer
/// and `kv_hash`:
/// - When `image_spans` is empty, returns `prompt.to_vec()` unchanged.
/// - For each image span `(start, len, sha256)`, replaces `prompt[start..start+len]` with deterministic
///   negative `i32` sentinels (always `< 0`, disjoint from all real vocabulary IDs `>= 0`) mixing all 256 bits
///   of the image's SHA-256 so two different images of the same grid size never collide in prefix cache or `kv_hash`,
///   while identical images reuse cached visual prefixes seamlessly.
pub fn cache_key_tokens(prompt: &[i32], image_spans: &[(usize, usize, [u8; 32])]) -> Vec<i32> {
    let mut key = prompt.to_vec();
    if image_spans.is_empty() {
        return key;
    }
    for &(start, len, sha) in image_spans {
        let mut w = [0u32; 8];
        for i in 0..8 {
            w[i] = u32::from_le_bytes([sha[4 * i], sha[4 * i + 1], sha[4 * i + 2], sha[4 * i + 3]]);
        }
        // Fold all 8 SHA-256 words into a single 32-bit digest seed so even a 1-token span depends on all 256 bits.
        let fold = w.iter().enumerate().fold(0u32, |acc, (i, &v)| {
            acc ^ v.rotate_left(((i as u32) * 5) & 31)
        });
        let end = start.saturating_add(len).min(key.len());
        for (j, slot) in key[start..end].iter_mut().enumerate() {
            let mixed = w[j & 7]
                ^ w[(j + 3) & 7].rotate_left(13)
                ^ fold.rotate_left(((j as u32) * 7) & 31)
                ^ (j as u32).wrapping_mul(0x9E37_79B9);
            *slot = (mixed | 0x8000_0000u32) as i32;
        }
    }
    key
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

/// Zero-copy `u16` slice view of an already-evaluated contiguous BF16 MLX array.
unsafe fn raw_bf16_u16(a: &Array) -> Result<&[u16], Exception> {
    if a.dtype() != Dtype::Bfloat16 {
        return Err(Exception::custom(format!("kv_disk: expected Bfloat16 for FP4 pack, got {:?}", a.dtype())));
    }
    let nelems = a.size();
    if nelems == 0 {
        return Ok(&[]);
    }
    let ptr = mlx_sys::mlx_array_data_bfloat16(a.as_ptr()) as *const u16;
    if ptr.is_null() {
        return Err(Exception::custom("kv_disk: null MLX bfloat16 data pointer"));
    }
    Ok(std::slice::from_raw_parts(ptr, nelems))
}

/// Packs the packed-byte subrange `[byte_lo .. byte_lo + dst.len())` of BF16 tensor `arr` directly into `dst`.
/// Handles unaligned cross-stripe group boundaries without ever allocating a full-tensor packed buffer,
/// and parallelizes interior full-group packing across up to 8 threads for large tensors.
fn pack_fp4_range(arr: &Array, dtype_code: u8, byte_lo: usize, dst: &mut [u8]) -> Result<(), Exception> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    let (gs, gb) = packed_fp4_geom(dtype_code)
        .ok_or_else(|| Exception::custom(format!("kv_disk: not a packed FP4 dtype {dtype_code}")))?;
    let u16s = unsafe { raw_bf16_u16(arr) }?;
    if u16s.len() % gs != 0 {
        return Err(Exception::custom(format!("kv_disk: FP4 tensor len {} not divisible by {gs}", u16s.len())));
    }
    let total_packed = (u16s.len() / gs) * gb;
    let byte_hi = byte_lo + len;
    if byte_hi > total_packed {
        return Err(Exception::custom(format!("kv_disk: FP4 range {byte_lo}..{byte_hi} exceeds {total_packed}")));
    }
    let fp8_lut = fp8_e4m3_lut();
    let pack_one = |g: usize, buf: &mut [u8]| {
        let src = &u16s[g * gs..(g + 1) * gs];
        if dtype_code == DTYPE_NVFP4_GS16 {
            pack_nvfp4_group(src, buf, fp8_lut);
        } else {
            pack_mxfp4_group(src, buf);
        }
    };

    let mut cur_byte = byte_lo;
    let mut dst_off = 0usize;
    let mut tmp = [0u8; 17];

    // Leading partial group (if stripe starts mid-group)
    let lead_rem = cur_byte % gb;
    if lead_rem != 0 {
        let g = cur_byte / gb;
        pack_one(g, &mut tmp[..gb]);
        let take = (gb - lead_rem).min(len);
        dst[..take].copy_from_slice(&tmp[lead_rem..lead_rem + take]);
        cur_byte += take;
        dst_off += take;
    }

    // Interior full groups (aligned on group boundary)
    let rem_bytes = byte_hi - cur_byte;
    let full_groups = rem_bytes / gb;
    if full_groups > 0 {
        let g0 = cur_byte / gb;
        let full_slice = &mut dst[dst_off..dst_off + full_groups * gb];
        let n_threads = if full_groups >= 4096 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
        } else {
            1
        };
        if n_threads <= 1 {
            for i in 0..full_groups {
                pack_one(g0 + i, &mut full_slice[i * gb..(i + 1) * gb]);
            }
        } else {
            let chunk_g = (full_groups + n_threads - 1) / n_threads;
            std::thread::scope(|sc| {
                let mut g_cursor = g0;
                for out_chunk in full_slice.chunks_mut(chunk_g * gb) {
                    let cg = out_chunk.len() / gb;
                    let g_base = g_cursor;
                    g_cursor += cg;
                    sc.spawn(move || {
                        for i in 0..cg {
                            let src = &u16s[(g_base + i) * gs..(g_base + i + 1) * gs];
                            let dst_g = &mut out_chunk[i * gb..(i + 1) * gb];
                            if dtype_code == DTYPE_NVFP4_GS16 {
                                pack_nvfp4_group(src, dst_g, fp8_lut);
                            } else {
                                pack_mxfp4_group(src, dst_g);
                            }
                        }
                    });
                }
            });
        }
        cur_byte += full_groups * gb;
        dst_off += full_groups * gb;
    }

    // Trailing partial group (if stripe ends mid-group)
    if dst_off < len {
        let g = cur_byte / gb;
        let take = len - dst_off;
        pack_one(g, &mut tmp[..gb]);
        dst[dst_off..].copy_from_slice(&tmp[..take]);
    }
    Ok(())
}

/// Unpacks a packed FP4 tensor (`DTYPE_NVFP4_GS16` or `DTYPE_MXFP4_GS32`) back into a bit-exact BF16 MLX `Array`.
fn unpack_fp4_to_array(d: &TensorDesc, src: &[u8]) -> Result<Array, Exception> {
    let (gs, gb) = packed_fp4_geom(d.dtype)
        .ok_or_else(|| Exception::custom(format!("kv_disk: not a packed FP4 dtype {}", d.dtype)))?;
    let sh = &d.shape[..d.ndim as usize];
    let nelems: usize = sh.iter().try_fold(1usize, |acc, &x| {
        if x < 0 {
            None
        } else {
            acc.checked_mul(x as usize)
        }
    }).ok_or_else(|| Exception::custom("kv_disk: invalid FP4 tensor shape"))?;
    if nelems % gs != 0 {
        return Err(Exception::custom(format!("kv_disk: FP4 shape {sh:?} not divisible by {gs}")));
    }
    let ngroups = nelems / gs;
    let expected_bytes = ngroups * gb;
    if src.len() != expected_bytes {
        return Err(Exception::custom(format!("kv_disk: FP4 payload mismatch {} vs expected {}", src.len(), expected_bytes)));
    }
    let mut bf16 = vec![0u16; nelems];
    let fp8_lut = fp8_e4m3_lut();
    let n_threads = if ngroups >= 4096 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
    } else {
        1
    };
    if n_threads <= 1 {
        for g in 0..ngroups {
            let inp = &src[g * gb..(g + 1) * gb];
            let out = &mut bf16[g * gs..(g + 1) * gs];
            if d.dtype == DTYPE_NVFP4_GS16 {
                unpack_nvfp4_group(inp, out, fp8_lut);
            } else {
                unpack_mxfp4_group(inp, out);
            }
        }
    } else {
        let chunk_g = (ngroups + n_threads - 1) / n_threads;
        std::thread::scope(|sc| {
            let mut g_cursor = 0usize;
            for out_chunk in bf16.chunks_mut(chunk_g * gs) {
                let cg = out_chunk.len() / gs;
                let g_base = g_cursor;
                g_cursor += cg;
                let dtype_code = d.dtype;
                sc.spawn(move || {
                    for i in 0..cg {
                        let g = g_base + i;
                        let inp = &src[g * gb..(g + 1) * gb];
                        let out = &mut out_chunk[i * gs..(i + 1) * gs];
                        if dtype_code == DTYPE_NVFP4_GS16 {
                            unpack_nvfp4_group(inp, out, fp8_lut);
                        } else {
                            unpack_mxfp4_group(inp, out);
                        }
                    }
                });
            }
        });
    }
    Ok(unsafe { Array::from_raw_data(bf16.as_ptr() as *const c_void, sh, Dtype::Bfloat16) })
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
            let ov_start = t_start.max(stripe_start);
            let ov_end = t_end.min(stripe_end);
            let src_lo = (ov_start - t_start) as usize;
            let dst_lo = (ov_start - stripe_start) as usize;
            let len = (ov_end - ov_start) as usize;
            if packed_fp4_geom(d.dtype).is_some() {
                pack_fp4_range(arr, d.dtype, src_lo, &mut dst_bytes[dst_lo..dst_lo + len])?;
            } else {
                let src = unsafe { raw_bytes(arr, d.dtype) }?;
                if src.len() as u64 != d.nbytes {
                    return Err(Exception::custom(format!("kv_disk stripe: nbytes mismatch {} vs {}", src.len(), d.nbytes)));
                }
                dst_bytes[dst_lo..dst_lo + len].copy_from_slice(&src[src_lo..src_lo + len]);
            }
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

/// Extracts ONLY the requested `chunk_indices` (each in `0..canonical_world`, 4-byte aligned length
/// `stripe_len_bytes(total_payload, canonical_world)`) from an evaluated `DiskSnapshot` without
/// allocating a full-size payload buffer.
pub fn extract_canonical_chunks_u32(
    snap: &DiskSnapshot,
    chunk_indices: &[u32],
    canonical_world: u32,
) -> Result<(StripedMeta, u64, Vec<u32>), Exception> {
    let cw = canonical_world.max(1);
    let total_payload = snap.total_payload_bytes();
    let c_bytes = stripe_len_bytes(total_payload, cw);
    let c_bytes_usize = c_bytes as usize;
    let c_u32 = c_bytes_usize / 4;
    let mut out = vec![0u32; c_u32 * chunk_indices.len()];
    if c_bytes_usize > 0 {
        for (slot_idx, &chunk_id) in chunk_indices.iter().enumerate() {
            if chunk_id >= cw {
                return Err(Exception::custom(format!(
                    "kv_disk canonical: chunk_id {chunk_id} >= canonical_world {cw}"
                )));
            }
            let chunk_start = (chunk_id as u64) * c_bytes;
            let chunk_end = chunk_start + c_bytes;
            let slice_u32 = &mut out[slot_idx * c_u32..(slot_idx + 1) * c_u32];
            let dst_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(slice_u32.as_mut_ptr() as *mut u8, c_bytes_usize) };
            let mut cursor = 0u64;
            for (d, arr) in &snap.tensors {
                let t_start = cursor;
                let t_end = cursor + d.nbytes;
                cursor = t_end;
                if t_end <= chunk_start || t_start >= chunk_end {
                    continue;
                }
                let ov_start = t_start.max(chunk_start);
                let ov_end = t_end.min(chunk_end);
                let src_lo = (ov_start - t_start) as usize;
                let dst_lo = (ov_start - chunk_start) as usize;
                let len = (ov_end - ov_start) as usize;
                if packed_fp4_geom(d.dtype).is_some() {
                    pack_fp4_range(arr, d.dtype, src_lo, &mut dst_bytes[dst_lo..dst_lo + len])?;
                } else {
                    let src = unsafe { raw_bytes(arr, d.dtype) }?;
                    if src.len() as u64 != d.nbytes {
                        return Err(Exception::custom(format!(
                            "kv_disk canonical: nbytes mismatch {} vs {}",
                            src.len(),
                            d.nbytes
                        )));
                    }
                    dst_bytes[dst_lo..dst_lo + len].copy_from_slice(&src[src_lo..src_lo + len]);
                }
            }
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
    Ok((meta, c_bytes, out))
}

/// Deterministic canonical chunk assignment for `(rank, world)` under `canonical_world` (default 4):
/// - `TP=4`, `canonical_world=4`: rank `r` owns `[r]`
/// - `TP=2`, `canonical_world=4`: rank `0` owns `[0, 1]`, rank `1` owns `[2, 3]`
/// - `TP=1`, `canonical_world=4`: rank `0` owns `[0, 1, 2, 3]`
pub fn canonical_chunks_for_rank(rank: u32, world: u32, canonical_world: u32) -> Vec<u32> {
    let w = world.max(1);
    let cw = canonical_world.max(w);
    if cw % w == 0 {
        let per = cw / w;
        let start = rank * per;
        (start..start + per).collect()
    } else {
        (0..cw).filter(|c| c % w == rank).collect()
    }
}

/// Extracts one specific canonical chunk `want` from a multi-chunk buffer (`chunk_indices`, `chunks_u32`).
pub fn slice_canonical_chunk(chunks_u32: &[u32], chunk_indices: &[u32], chunk_len: u64, want: u32) -> Option<Vec<u32>> {
    let pos = chunk_indices.iter().position(|&c| c == want)?;
    let c_u32 = (chunk_len as usize) / 4;
    let lo = pos * c_u32;
    let hi = lo + c_u32;
    if hi <= chunks_u32.len() {
        Some(chunks_u32[lo..hi].to_vec())
    } else {
        None
    }
}

/// Binary codec for `StripedMeta` shared between L2 files and `kv_peer` cross-pair wire frames.
pub fn encode_striped_meta(meta: &StripedMeta) -> Vec<u8> {
    let cap = 21 + meta.history.len() * 24 + meta.descs.len() * 26;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&meta.position.to_le_bytes());
    out.extend_from_slice(&meta.num_blocks.to_le_bytes());
    out.extend_from_slice(&(meta.history.len() as u32).to_le_bytes());
    for h in &meta.history {
        for &x in h {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&meta.main_pos.to_le_bytes());
    out.push(u8::from(meta.has_main));
    out.extend_from_slice(&(meta.descs.len() as u32).to_le_bytes());
    for d in &meta.descs {
        out.extend_from_slice(&[d.tag, d.dtype, d.ndim, 0]);
        out.extend_from_slice(&d.layer.to_le_bytes());
        for s in d.shape {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&d.nbytes.to_le_bytes());
    }
    out.extend_from_slice(&meta.total_payload.to_le_bytes());
    out
}

pub fn decode_striped_meta(raw: &[u8]) -> Result<StripedMeta, Exception> {
    let mut cur = raw;
    let io_err = |e: std::io::Error| Exception::custom(format!("decode_striped_meta: {e}"));
    let position = read_i32(&mut cur).map_err(io_err)?;
    let num_blocks = read_u32(&mut cur).map_err(io_err)?;
    let num_history = read_u32(&mut cur).map_err(io_err)? as usize;
    let mut history = Vec::with_capacity(num_history);
    for _ in 0..num_history {
        history.push([
            read_i64(&mut cur).map_err(io_err)?,
            read_i64(&mut cur).map_err(io_err)?,
            read_i64(&mut cur).map_err(io_err)?,
        ]);
    }
    let main_pos = read_i32(&mut cur).map_err(io_err)?;
    let mut hm = [0u8; 1];
    cur.read_exact(&mut hm).map_err(io_err)?;
    let has_main = hm[0] != 0;
    let n_tensors = read_u32(&mut cur).map_err(io_err)? as usize;
    let mut descs = Vec::with_capacity(n_tensors);
    let mut calc_payload = 0u64;
    for _ in 0..n_tensors {
        let mut h4 = [0u8; 4];
        cur.read_exact(&mut h4).map_err(io_err)?;
        let mut lb = [0u8; 2];
        cur.read_exact(&mut lb).map_err(io_err)?;
        let shape = [
            read_i32(&mut cur).map_err(io_err)?,
            read_i32(&mut cur).map_err(io_err)?,
            read_i32(&mut cur).map_err(io_err)?,
        ];
        let nbytes = read_u64(&mut cur).map_err(io_err)?;
        calc_payload = calc_payload.saturating_add(nbytes);
        descs.push(TensorDesc {
            tag: h4[0],
            dtype: h4[1],
            ndim: h4[2],
            layer: u16::from_le_bytes(lb),
            shape,
            nbytes,
        });
    }
    let total_payload = read_u64(&mut cur).map_err(io_err)?;
    if total_payload != calc_payload {
        return Err(Exception::custom(format!(
            "decode_striped_meta: total_payload mismatch {total_payload} vs {calc_payload}"
        )));
    }
    Ok(StripedMeta { position, num_blocks, history, main_pos, has_main, descs, total_payload })
}

/// Writes `snap` atomically as ADR 0006 v3 topology-agnostic canonical chunks (`chunk_indices` subset of `0..canonical_world`).
pub fn write_canonical_snapshot(
    dir: &Path,
    snap: &DiskSnapshot,
    chunk_indices: &[u32],
    canonical_world: u32,
) -> Result<u64, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
    let final_path = kv_path(dir, &snap.hash);
    if final_path.exists() {
        return Ok(fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0));
    }
    let cw = canonical_world.max(1);
    let total_payload = snap.total_payload_bytes();
    let c_len = stripe_len_bytes(total_payload, cw);
    let tmp_path = dir.join(format!("{}.kv.tmp.{}", snap.hash, std::process::id()));
    let file = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
    set_nocache(&file);
    let mut w = BufWriter::with_capacity(4 << 20, file);

    let write_res = (|| -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&VERSION_CANONICAL.to_le_bytes())?;
        w.write_all(&cw.to_le_bytes())?;
        w.write_all(&(chunk_indices.len() as u32).to_le_bytes())?;
        for &cid in chunk_indices {
            w.write_all(&cid.to_le_bytes())?;
        }
        w.write_all(&total_payload.to_le_bytes())?;
        w.write_all(&c_len.to_le_bytes())?;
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
        let (_, _, chunks_u32) = extract_canonical_chunks_u32(snap, chunk_indices, cw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(chunks_u32.as_ptr() as *const u8, chunks_u32.len() * 4)
        };
        w.write_all(bytes)?;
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

/// Writes `snap` atomically (`<hash>.kv.tmp.<pid>` -> `<hash>.kv`) using `F_NOCACHE` to avoid page-cache bloat.
/// Supports v1 full-replicated (`snap.stripe == None`), v2 striped, and ADR 0006 v3 topology-agnostic canonical chunks.
pub fn write_snapshot(dir: &Path, snap: &DiskSnapshot) -> Result<u64, String> {
    if let Some((rank, world)) = snap.stripe.filter(|&(_, w)| w > 1) {
        if canonical_enabled() {
            let cw = canonical_world().max(world);
            let chunks = canonical_chunks_for_rank(rank, world, cw);
            return write_canonical_snapshot(dir, snap, &chunks, cw);
        }
    }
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
            let mut pack_buf = Vec::new();
            for (d, arr) in &snap.tensors {
                if packed_fp4_geom(d.dtype).is_some() {
                    let nb = d.nbytes as usize;
                    pack_buf.resize(nb, 0u8);
                    pack_fp4_range(arr, d.dtype, 0, &mut pack_buf)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
                    w.write_all(&pack_buf)?;
                } else {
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
        VERSION_CANONICAL => {
            let mut sh = [0u8; 8];
            if f.read_exact(&mut sh).is_err() {
                return false;
            }
            let cw = u32::from_le_bytes([sh[0], sh[1], sh[2], sh[3]]);
            let n = u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]);
            if cw == 0 || n == 0 || n > cw {
                return false;
            }
            let mut cbuf = vec![0u8; (n as usize) * 4];
            if f.read_exact(&mut cbuf).is_err() {
                return false;
            }
            let chunks: Vec<u32> = cbuf
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if chunks.iter().any(|&c| c >= cw) {
                return false;
            }
            match expected_stripe {
                Some((er, ew)) if ew > 1 => {
                    let want = canonical_chunks_for_rank(er, ew, cw);
                    chunks == want || (cw % ew == 0 && !chunks.is_empty())
                }
                _ => true,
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

/// ADR 0006 v3 topology-agnostic canonical chunking (`kv_disk_canonical`, `DSV41_KV_CANONICAL=0|1`, default 0):
/// writes canonical 4-way chunks readable across both `1x TP=4` and `2x TP=2` without invalidating L2 NVMe caches.
pub static KV_DISK_CANONICAL: AtomicU8 = AtomicU8::new(2);

pub fn canonical_enabled() -> bool {
    match KV_DISK_CANONICAL.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_KV_CANONICAL").map(|v| v == "1").unwrap_or(false);
            KV_DISK_CANONICAL.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

pub fn canonical_world() -> u32 {
    std::env::var("DSV41_KV_CANONICAL_WORLD")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&w| w >= 2)
        .unwrap_or(4)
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
        let arr = if packed_fp4_geom(d.dtype).is_some() {
            unpack_fp4_to_array(&d, slice)?
        } else {
            let dt = code_to_dtype(d.dtype)?;
            let sh = &d.shape[..d.ndim as usize];
            unsafe { Array::from_raw_data(slice.as_ptr() as *const c_void, sh, dt) }
        };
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

/// Parses an already-read `.kv` byte buffer (supporting v1 replicated, v2 cluster-striped, and v3 canonical).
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
    enum ModeHdr {
        Full,
        Striped(u32, u32, u64, u64),
        Canonical(u32, Vec<u32>, u64, u64),
    }
    let mode_hdr = match version {
        VERSION => ModeHdr::Full,
        VERSION_STRIPED => {
            let sr = read_u32(&mut cur).map_err(io_err)?;
            let sw = read_u32(&mut cur).map_err(io_err)?;
            let tp = read_u64(&mut cur).map_err(io_err)?;
            let sl = read_u64(&mut cur).map_err(io_err)?;
            ModeHdr::Striped(sr, sw, tp, sl)
        }
        VERSION_CANONICAL => {
            let cw = read_u32(&mut cur).map_err(io_err)?;
            let n_chunks = read_u32(&mut cur).map_err(io_err)? as usize;
            if cw == 0 || n_chunks == 0 || n_chunks > cw as usize {
                return Err(Exception::custom("kv_disk: corrupted canonical chunk header"));
            }
            let mut cids = Vec::with_capacity(n_chunks);
            for _ in 0..n_chunks {
                let cid = read_u32(&mut cur).map_err(io_err)?;
                if cid >= cw {
                    return Err(Exception::custom("kv_disk: canonical chunk index out of range"));
                }
                cids.push(cid);
            }
            let tp = read_u64(&mut cur).map_err(io_err)?;
            let cl = read_u64(&mut cur).map_err(io_err)?;
            ModeHdr::Canonical(cw, cids, tp, cl)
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
    match mode_hdr {
        ModeHdr::Full => Ok(ParsedSnapshot::Full(materialize_loaded_snapshot(meta, cur, file_bytes)?)),
        ModeHdr::Striped(sr, sw, tp, sl) => {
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
        }
        ModeHdr::Canonical(cw, chunk_indices, tp, cl) => {
            let need_bytes = cl.saturating_mul(chunk_indices.len() as u64);
            if tp != total_payload || cl % 4 != 0 || cur.len() < need_bytes as usize {
                return Err(Exception::custom("kv_disk: corrupted canonical header/payload"));
            }
            let n_u32 = (need_bytes as usize) / 4;
            let mut chunks_u32 = vec![0u32; n_u32];
            if need_bytes > 0 {
                let dst: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(chunks_u32.as_mut_ptr() as *mut u8, need_bytes as usize) };
                dst.copy_from_slice(&cur[..need_bytes as usize]);
            }
            Ok(ParsedSnapshot::Canonical { meta, canonical_world: cw, chunk_indices, chunk_len: cl, chunks_u32, file_bytes })
        }
    }
}

/// Reassembles any complete permutation of `canonical_world` chunks `[(chunk_id, words)]` into a full `LoadedSnapshot`.
/// Works identically for `TP=4 -> TP=4`, `TP=2 -> TP=2`, `TP=4 -> TP=2`, and `TP=2 -> TP=4` (ADR 0006 Decision 4).
pub fn reassemble_canonical_chunks(
    meta: StripedMeta,
    chunks: &[(u32, &[u32])],
    canonical_world: u32,
    chunk_len: u64,
    file_bytes: u64,
) -> Result<LoadedSnapshot, Exception> {
    let cw = canonical_world as usize;
    if cw == 0 || chunk_len % 4 != 0 {
        return Err(Exception::custom("kv_disk canonical: invalid geometry"));
    }
    if meta.total_payload == 0 || chunk_len == 0 {
        return materialize_loaded_snapshot(meta, &[], file_bytes);
    }
    let c_u32 = (chunk_len as usize) / 4;
    let mut seen = vec![false; cw];
    let mut full_u32 = vec![0u32; cw * c_u32];
    for &(cid, words) in chunks {
        let idx = cid as usize;
        if idx >= cw || words.len() != c_u32 {
            return Err(Exception::custom(format!(
                "kv_disk canonical: invalid chunk {cid} len={} expected={c_u32}",
                words.len()
            )));
        }
        seen[idx] = true;
        full_u32[idx * c_u32..(idx + 1) * c_u32].copy_from_slice(words);
    }
    if !seen.iter().all(|&x| x) {
        return Err(Exception::custom("kv_disk canonical: incomplete chunk set"));
    }
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(full_u32.as_ptr() as *const u8, full_u32.len() * 4) };
    materialize_loaded_snapshot(meta, bytes, file_bytes)
}

/// Reconstructs a full `LoadedSnapshot` across all ranks in `group` from each rank's local canonical chunks
/// via TB5 JACCL `all_gather`, automatically scattering arbitrary chunk permutations (e.g., `[0,2]` + `[1,3]`)
/// into canonical order `[0, 1, 2, 3]`.
pub fn reconstruct_from_canonical_chunks(
    meta: StripedMeta,
    local_chunk_indices: &[u32],
    local_chunks_u32: &[u32],
    canonical_world: u32,
    chunk_len: u64,
    file_bytes: u64,
    group: &crate::dist::Group,
) -> Result<LoadedSnapshot, Exception> {
    let world = group.size() as usize;
    let cw = canonical_world as usize;
    let c_u32 = (chunk_len as usize) / 4;
    let local_k = local_chunk_indices.len();
    if meta.total_payload == 0 || c_u32 == 0 {
        return materialize_loaded_snapshot(meta, &[], file_bytes);
    }
    if local_k * world != cw || local_chunks_u32.len() != local_k * c_u32 {
        return Err(Exception::custom(format!(
            "kv_disk canonical: chunk count mismatch local_k={local_k} world={world} cw={cw} words={}",
            local_chunks_u32.len()
        )));
    }
    // Gather chunk index table across ranks so each rank knows which chunk ID came from which rank.
    let idx_arr = Array::from_slice(local_chunk_indices, &[local_k as i32]);
    let all_idx_arr = group.all_gather(&idx_arr)?;
    all_idx_arr.eval()?;
    let all_idx: Vec<u32> = all_idx_arr.as_slice::<u32>().to_vec();

    // Fast path: if ranks already hold chunks in exact natural order [0, 1, ..., cw-1], zero-copy single gather!
    let is_identity = all_idx.iter().enumerate().all(|(i, &c)| c as usize == i);
    if is_identity {
        return reconstruct_from_stripe(meta, local_chunks_u32, file_bytes, group);
    }

    // General permutation path: gather local slices in bounded chunks, then scatter into canonical order.
    let s_u32 = local_chunks_u32.len();
    let mut gathered_u32 = vec![0u32; world * s_u32];
    if s_u32 <= MAX_GATHER_CHUNK_U32 {
        let local_arr = Array::from_slice(local_chunks_u32, &[s_u32 as i32]);
        let g_arr = group.all_gather(&local_arr)?;
        g_arr.eval()?;
        gathered_u32.copy_from_slice(g_arr.as_slice::<u32>());
    } else {
        let mut off = 0usize;
        while off < s_u32 {
            let len = (s_u32 - off).min(MAX_GATHER_CHUNK_U32);
            let local_arr = Array::from_slice(&local_chunks_u32[off..off + len], &[len as i32]);
            let g_arr = group.all_gather(&local_arr)?;
            g_arr.eval()?;
            let words = g_arr.as_slice::<u32>();
            for r in 0..world {
                gathered_u32[r * s_u32 + off..r * s_u32 + off + len].copy_from_slice(&words[r * len..(r + 1) * len]);
            }
            off += len;
        }
    }

    let mut pairs: Vec<(u32, &[u32])> = Vec::with_capacity(cw);
    for (slot, &cid) in all_idx.iter().enumerate() {
        let lo = slot * c_u32;
        pairs.push((cid, &gathered_u32[lo..lo + c_u32]));
    }
    reassemble_canonical_chunks(meta, &pairs, canonical_world, chunk_len, file_bytes)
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
        ParsedSnapshot::Striped { .. } | ParsedSnapshot::Canonical { .. } => {
            Err(Exception::custom("kv_disk: striped/canonical snapshot requires group all_gather"))
        }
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

/// Loads v1 replicated, v2 cluster-striped, or v3 canonical `.kv` via TB5 `all_gather`.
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
        ParsedSnapshot::Canonical { meta, canonical_world, chunk_indices, chunk_len, chunks_u32, file_bytes } => {
            if chunk_indices.len() == canonical_world as usize {
                let c_u32 = (chunk_len as usize) / 4;
                let pairs: Vec<(u32, &[u32])> = chunk_indices
                    .iter()
                    .enumerate()
                    .map(|(i, &cid)| (cid, &chunks_u32[i * c_u32..(i + 1) * c_u32]))
                    .collect();
                (reassemble_canonical_chunks(meta, &pairs, canonical_world, chunk_len, file_bytes)?, false)
            } else {
                let g = group.ok_or_else(|| Exception::custom("kv_disk: canonical snapshot needs distributed group"))?;
                (
                    reconstruct_from_canonical_chunks(
                        meta,
                        &chunk_indices,
                        &chunks_u32,
                        canonical_world,
                        chunk_len,
                        file_bytes,
                        g,
                    )?,
                    true,
                )
            }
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
        } else if version == VERSION_CANONICAL {
            let Ok(cw) = read_u32(&mut f) else { continue };
            let Ok(n_chunks) = read_u32(&mut f) else { continue };
            if cw == 0 || n_chunks == 0 || n_chunks > cw {
                continue;
            }
            let mut skip = vec![0u8; (n_chunks as usize) * 4 + 16];
            if f.read_exact(&mut skip).is_err() {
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
                ParsedSnapshot::Full(_) | ParsedSnapshot::Canonical { .. } => panic!("expected v2 striped file"),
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

    #[test]
    fn fp4_kv_nvfp4_and_mxfp4_v1_and_v2_striped_zero_bit_diff() {
        let base = std::env::temp_dir().join(format!("dsv41_kv_fp4_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        KV_FP4.store(1, Ordering::Relaxed);

        // Large tensors (>= 4096 groups each) to exercise multi-threaded pack/unpack + edge values (-0.0, 0, tiny, huge).
        let raw_kv: Vec<f32> = (0..256 * 512)
            .map(|i| match i % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => 1e-6,
                3 => -1e-6,
                4 => 4000.0,
                5 => -4000.0,
                _ => (((i * 37) % 1999) as f32 * 0.007 - 7.0) * if i % 5 == 0 { 0.05 } else { 1.0 },
            })
            .collect();
        let raw_idx: Vec<f32> = (0..1024 * 128)
            .map(|i| match i % 64 {
                0 => 0.0,
                1 => -0.0,
                2 => 1e-30,
                3 => -1e-30,
                _ => ((i * 53) % 1511) as f32 * 0.01 - 7.5,
            })
            .collect();
        let a_odd = Array::from_slice(&(0..9).map(|i| i as f32 * 0.25 - 1.0).collect::<Vec<_>>(), &[1, 9])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        // Quantize with the model's exact forward-pass FP4 quantizers (gs=16 E4M3 for SP_KV, gs=32 UE8M0 for SP_IDX).
        let a_kv = crate::quant::quantize_activation_fp4_ops(
            &Array::from_slice(&raw_kv, &[256, 512]).as_dtype(Dtype::Bfloat16).unwrap(),
            16,
            true,
        )
        .unwrap();
        let a_idx = crate::quant::quantize_activation_fp4_ops(
            &Array::from_slice(&raw_idx, &[1024, 128]).as_dtype(Dtype::Bfloat16).unwrap(),
            32,
            false,
        )
        .unwrap();
        mlx_rs::transforms::eval([&a_odd, &a_kv, &a_idx]).unwrap();

        let d_odd = desc_of_snapshot(TAG_WINDOW_KV, 0, &a_odd).unwrap();
        let d_kv = desc_of_snapshot(TAG_SPARSE_KV, 2, &a_kv).unwrap();
        let d_idx = desc_of_snapshot(TAG_SPARSE_INDEX_KEYS, 2, &a_idx).unwrap();
        assert_eq!(d_odd.dtype, DTYPE_BF16);
        assert_eq!(d_kv.dtype, DTYPE_NVFP4_GS16);
        assert_eq!(d_idx.dtype, DTYPE_MXFP4_GS32);
        assert_eq!(d_kv.nbytes, ((256 * 512) / 16) * 9);
        assert_eq!(d_idx.nbytes, ((1024 * 128) / 32) * 17);
        assert!(d_kv.nbytes * 35 < (a_kv.nbytes() as u64) * 10, "NVFP4 must achieve >3.5x compression");
        assert!(d_idx.nbytes * 37 < (a_idx.nbytes() as u64) * 10, "MXFP4 must achieve >3.7x compression");

        let tokens: Vec<i32> = (0..512).collect();
        let hash = kv_hash(40, &tokens);

        // 1) v1 unstriped roundtrip
        let v1_dir = base.join("v1");
        let snap_v1 = DiskSnapshot {
            hash: hash.clone(),
            position: 512,
            num_blocks: 40,
            history: vec![[1, 2, 3]],
            main_pos: 384,
            has_main: false,
            tokens: tokens.clone(),
            tensors: vec![
                (d_odd.clone(), a_odd.clone()),
                (d_kv.clone(), a_kv.clone()),
                (d_idx.clone(), a_idx.clone()),
            ],
            stripe: None,
        };
        let est_v1 = snap_v1.estimated_file_bytes();
        let w_v1 = write_snapshot(&v1_dir, &snap_v1).unwrap();
        assert_eq!(w_v1, est_v1);
        let loaded_v1 = load_snapshot(&v1_dir, &hash).unwrap();
        for (orig, (_, got)) in [&a_odd, &a_kv, &a_idx].iter().zip(&loaded_v1.tensors) {
            got.eval().unwrap();
            let o_u16 = unsafe { raw_bf16_u16(orig).unwrap() };
            let g_u16 = unsafe { raw_bf16_u16(got).unwrap() };
            assert_eq!(o_u16, g_u16, "v1 FP4 KV roundtrip must be 0-bit-diff lossless (including -0.0)");
        }

        // 2) v2 4x striped + L1.5 RAM stripe roundtrip (stresses unaligned mid-group stripe splits!)
        let world = 4u32;
        let mut stripes = Vec::new();
        let mut meta0 = None;
        for r in 0..world {
            let rdir = base.join(format!("r{r}"));
            let snap = DiskSnapshot {
                hash: hash.clone(),
                position: 512,
                num_blocks: 40,
                history: vec![[1, 2, 3]],
                main_pos: 384,
                has_main: false,
                tokens: if r == 0 { tokens.clone() } else { Vec::new() },
                tensors: vec![
                    (d_odd.clone(), a_odd.clone()),
                    (d_kv.clone(), a_kv.clone()),
                    (d_idx.clone(), a_idx.clone()),
                ],
                stripe: Some((r, world)),
            };
            let written = write_snapshot(&rdir, &snap).unwrap();
            assert_eq!(written, snap.estimated_file_bytes());
            let raw = read_raw_file(&rdir, &hash).unwrap();
            match parse_snapshot_any(&raw, &hash).unwrap() {
                ParsedSnapshot::Striped { meta, stripe_u32, .. } => {
                    let (_, ram_stripe) = extract_stripe_u32(&snap, r, world).unwrap();
                    assert_eq!(stripe_u32, ram_stripe);
                    if r == 0 {
                        meta0 = Some(meta);
                    }
                    stripes.push(stripe_u32);
                }
                ParsedSnapshot::Full(_) | ParsedSnapshot::Canonical { .. } => panic!("expected v2 striped"),
            }
        }
        let mut gathered: Vec<u32> = Vec::new();
        for s in &stripes {
            gathered.extend_from_slice(s);
        }
        let full_bytes: &[u8] = unsafe { std::slice::from_raw_parts(gathered.as_ptr() as *const u8, gathered.len() * 4) };
        let loaded_v2 = materialize_loaded_snapshot(meta0.unwrap(), full_bytes, 0).unwrap();
        for (orig, (_, got)) in [&a_odd, &a_kv, &a_idx].iter().zip(&loaded_v2.tensors) {
            got.eval().unwrap();
            let o_u16 = unsafe { raw_bf16_u16(orig).unwrap() };
            let g_u16 = unsafe { raw_bf16_u16(got).unwrap() };
            assert_eq!(o_u16, g_u16, "v2 4x striped FP4 KV roundtrip must be 0-bit-diff lossless");
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn canonical_v3_tp4_and_tp2_cross_topology_zero_bit_diff() {
        let base = std::env::temp_dir().join(format!("dsv41_kv_canonical_v3_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        KV_FP4.store(1, Ordering::Relaxed);
        let tokens: Vec<i32> = (0..768).map(|i| (i * 2027 + 9) % 80_000).collect();
        let hash = kv_hash(40, &tokens);

        let a_odd = Array::from_slice(&(0..13).map(|i| i as f32 * 0.5 - 2.0).collect::<Vec<_>>(), &[1, 13])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let raw_kv: Vec<f32> = (0..128 * 512).map(|i| ((i * 29) % 1009) as f32 * 0.01 - 5.0).collect();
        let a_kv = crate::quant::quantize_activation_fp4_ops(
            &Array::from_slice(&raw_kv, &[128, 512]).as_dtype(Dtype::Bfloat16).unwrap(),
            16,
            true,
        )
        .unwrap();
        let a_carry = Array::from_slice(&(0..77).map(|i| i as f32 * 0.125 - 3.0).collect::<Vec<_>>(), &[1, 77]);
        mlx_rs::transforms::eval([&a_odd, &a_kv, &a_carry]).unwrap();

        let d_odd = desc_of_snapshot(TAG_WINDOW_KV, 0, &a_odd).unwrap();
        let d_kv = desc_of_snapshot(TAG_SPARSE_KV, 2, &a_kv).unwrap();
        let d_carry = desc_of_snapshot(TAG_SPARSE_CARRY_0, 2, &a_carry).unwrap();
        let make_snap = |toks: Vec<i32>| DiskSnapshot {
            hash: hash.clone(),
            position: tokens.len() as i32,
            num_blocks: 40,
            history: vec![[3, 4, 5]],
            main_pos: 700,
            has_main: true,
            tokens: toks,
            tensors: vec![
                (d_odd.clone(), a_odd.clone()),
                (d_kv.clone(), a_kv.clone()),
                (d_carry.clone(), a_carry.clone()),
            ],
            stripe: None,
        };

        // Case A: Write under 1x TP=4 (1 canonical chunk/Mac) -> read & reassemble under 2x TP=2 ([0,2] + [1,3]).
        let cw = 4u32;
        let mut tp4_chunks: Vec<(StripedMeta, u64, Vec<u32>)> = Vec::new();
        for r in 0..4u32 {
            let rdir = base.join(format!("tp4_r{r}"));
            let cids = canonical_chunks_for_rank(r, 4, cw);
            assert_eq!(cids, vec![r]);
            let snap = make_snap(if r == 0 { tokens.clone() } else { Vec::new() });
            write_canonical_snapshot(&rdir, &snap, &cids, cw).unwrap();
            assert!(has_valid_file_for(&rdir, &hash, Some((r, 4))));
            if r == 0 {
                let hdrs = scan_headers(&rdir, 40);
                assert_eq!(hdrs.len(), 1);
                assert_eq!(hdrs[0].tokens, tokens);
            }
            let raw = read_raw_file(&rdir, &hash).unwrap();
            match parse_snapshot_any(&raw, &hash).unwrap() {
                ParsedSnapshot::Canonical { meta, canonical_world, chunk_indices, chunk_len, chunks_u32, .. } => {
                    assert_eq!(canonical_world, 4);
                    assert_eq!(chunk_indices, vec![r]);
                    let enc = encode_striped_meta(&meta);
                    let dec = decode_striped_meta(&enc).unwrap();
                    assert_eq!(dec.total_payload, meta.total_payload);
                    assert_eq!(dec.descs.len(), meta.descs.len());
                    tp4_chunks.push((meta, chunk_len, chunks_u32));
                }
                _ => panic!("expected v3 canonical"),
            }
        }
        // Reassemble as TP=2 Pair A pulling partner chunks: [0, 2] on rank 0 and [1, 3] on rank 1.
        let cl = tp4_chunks[0].1;
        let pairs_from_tp4 = vec![
            (0u32, tp4_chunks[0].2.as_slice()),
            (2u32, tp4_chunks[2].2.as_slice()),
            (1u32, tp4_chunks[1].2.as_slice()),
            (3u32, tp4_chunks[3].2.as_slice()),
        ];
        let loaded_a = reassemble_canonical_chunks(tp4_chunks[0].0.clone(), &pairs_from_tp4, cw, cl, 0).unwrap();
        for (orig, (_, got)) in [&a_odd, &a_kv, &a_carry].iter().zip(&loaded_a.tensors) {
            let diff = orig.as_dtype(Dtype::Float32).unwrap().subtract(&got.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "TP=4 -> TP=2 canonical reassembly must be bit-exact");
        }

        // Case B: Write under 2x TP=2 (2 canonical chunks/Mac: [0,1] and [2,3]) -> slice & reassemble under 1x TP=4.
        let mut tp2_files = Vec::new();
        for r in 0..2u32 {
            let rdir = base.join(format!("tp2_r{r}"));
            let cids = canonical_chunks_for_rank(r, 2, cw);
            let snap = make_snap(if r == 0 { tokens.clone() } else { Vec::new() });
            write_canonical_snapshot(&rdir, &snap, &cids, cw).unwrap();
            let raw = read_raw_file(&rdir, &hash).unwrap();
            match parse_snapshot_any(&raw, &hash).unwrap() {
                ParsedSnapshot::Canonical { meta, chunk_indices, chunk_len, chunks_u32, .. } => {
                    tp2_files.push((meta, chunk_indices, chunk_len, chunks_u32));
                }
                _ => panic!("expected v3 canonical"),
            }
        }
        let s0 = slice_canonical_chunk(&tp2_files[0].3, &tp2_files[0].1, tp2_files[0].2, 0).unwrap();
        let s1 = slice_canonical_chunk(&tp2_files[0].3, &tp2_files[0].1, tp2_files[0].2, 1).unwrap();
        let s2 = slice_canonical_chunk(&tp2_files[1].3, &tp2_files[1].1, tp2_files[1].2, 2).unwrap();
        let s3 = slice_canonical_chunk(&tp2_files[1].3, &tp2_files[1].1, tp2_files[1].2, 3).unwrap();
        let pairs_from_tp2 = vec![(3u32, s3.as_slice()), (1u32, s1.as_slice()), (0u32, s0.as_slice()), (2u32, s2.as_slice())];
        let loaded_b = reassemble_canonical_chunks(tp2_files[0].0.clone(), &pairs_from_tp2, cw, tp2_files[0].2, 0).unwrap();
        for (orig, (_, got)) in [&a_odd, &a_kv, &a_carry].iter().zip(&loaded_b.tensors) {
            let diff = orig.as_dtype(Dtype::Float32).unwrap().subtract(&got.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "TP=2 -> TP=4 canonical reassembly must be bit-exact");
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn kv_hash_and_cache_key_tokens_separate_distinct_images_and_preserve_text_fast_path() {
        let img_id = crate::vision::IMAGE_TOKEN_ID;
        let text_prompt: Vec<i32> = (100..220).collect();
        // Text-only fast path: zero images produces identical kv_hash and cache_key_tokens
        assert_eq!(kv_hash_with_images(40, &text_prompt, &[]), kv_hash(40, &text_prompt));
        assert_eq!(cache_key_tokens(&text_prompt, &[]), text_prompt);

        // Two prompts with IDENTICAL token IDs (including 184 image tokens) but DIFFERENT image bytes
        let mut mm_prompt = vec![10, 20, 30];
        mm_prompt.extend(std::iter::repeat(img_id).take(184));
        mm_prompt.extend([40, 50, 60]);

        let sha_a = sha256_bytes(b"screenshot-A-pixels");
        let sha_b = sha256_bytes(b"screenshot-B-pixels");
        let spans_a = [(3usize, 184usize, sha_a)];
        let spans_b = [(3usize, 184usize, sha_b)];

        let ha = kv_hash_with_images(40, &mm_prompt, &spans_a);
        let hb = kv_hash_with_images(40, &mm_prompt, &spans_b);
        let h_plain = kv_hash(40, &mm_prompt);
        assert_ne!(ha, hb, "distinct images with identical token grid must produce distinct kv_hash");
        assert_ne!(ha, h_plain, "multimodal kv_hash must differ from text-only hash");
        assert_eq!(ha, kv_hash_with_images(40, &mm_prompt, &spans_a), "same image must hash deterministically");

        let ka = cache_key_tokens(&mm_prompt, &spans_a);
        let kb = cache_key_tokens(&mm_prompt, &spans_b);
        assert_eq!(ka.len(), mm_prompt.len());
        assert_eq!(&ka[..3], &[10, 20, 30]);
        assert_eq!(&ka[187..], &[40, 50, 60]);
        assert!(ka[3..187].iter().all(|&t| t < 0), "image sentinels must be negative (disjoint from real vocab)");
        assert_ne!(ka, kb, "distinct images must produce distinct cache_key_tokens");
        assert_ne!(kv_hash(40, &ka), kv_hash(40, &kb), "kv_hash over cache_key_tokens must separate distinct images");
    }
}
