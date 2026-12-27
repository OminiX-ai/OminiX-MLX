//! ADR 0007: Active Sparse-Gather Tiered KV Cache (Compressed RAM + Paged NVMe)
//! for Multi-Session 1M-Context MLA Serving on Unified-Memory Apple Silicon Clusters.
//!
//! Shared across `deepseek-v41-mlx`, `glm54-mlx`, and `glm53-mlx`:
//! - **Bit-Exact NVFP4 `gs=16` (`288 B / 512-dim row`) & MXFP4 `gs=32` (`17 B / 32 elems`)**
//!   CPU codecs + fused Metal GPU kernels (`ominix_pack_nvfp4_gs16`, `ominix_unpack_nvfp4_gs16`,
//!   `ominix_sparse_gather_nvfp4_hybrid_bf16`).
//! - **Canonical [`ActiveGatherPlan`]** (`build_active_gather_plan`), aligned with `OminiX-Ascend`
//!   `ram_kv.rs` (`49f731d0`): verbatim regime (`min_pos <= topk`), causal future masking,
//!   deterministic first-appearance deduplication, and hybrid L1 / Tier-A / Tier-B remapping.
//! - **Tier A (`ActiveTieredRows`)**: Active compressed NVFP4 unified RAM + hot L1 BF16 tail
//!   for O(1) append & lossless MTP rollback, gathered in ONE Metal launch with ZERO CPU sync!
//! - **Tier B (`PagedNvmeKvStore` + `HotPageCache` + `CpuIoPool`)**: Indexer-group co-located
//!   NVMe-aligned pages (`F_NOCACHE`), Clock/second-chance hot-page working-set RAM cache, and
//!   dedicated CPU-only I/O worker pool with async lookahead group prefetching (strictly keeping
//!   all Metal/MLX calls single-threaded on the rank-0 scheduler thread).

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};
use serde_json::{json, Value};

use crate::fastk::{Launch, MetalKernel};

/// Elements per NVFP4 quantization group (`gs=16`, matching DS4F `TAG_SPARSE_KV`).
pub const NVFP4_GROUP_SIZE: usize = 16;
/// Packed wire/RAM bytes per NVFP4 group (`1` E4M3FN scale + `8` nibble bytes = `9` bytes).
pub const NVFP4_GROUP_BYTES: usize = 9;
/// Packed bytes per 512-dim MLA latent row (`32 * 9 = 288 B`, `3.556×` smaller than `1,024 B` BF16).
pub const NVFP4_ROW_BYTES_512: usize = (512 / NVFP4_GROUP_SIZE) * NVFP4_GROUP_BYTES;

/// Elements per MXFP4 quantization group (`gs=32`, matching DS4F `TAG_SPARSE_INDEX_KEYS`).
pub const MXFP4_GROUP_SIZE: usize = 32;
/// Packed bytes per MXFP4 group (`1` UE8M0 scale + `16` nibble bytes = `17` bytes).
pub const MXFP4_GROUP_BYTES: usize = 17;

/// Default NVMe page alignment (4 KiB).
pub const NVME_PAGE_ALIGN: usize = 4096;

#[cfg(target_os = "macos")]
const F_NOCACHE: i32 = 48;

#[cfg(target_os = "macos")]
extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

pub fn set_file_nocache(file: &File) {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1i32);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
}

// ============================================================================
// 1. Runtime Configuration & Telemetry (Operator Env Overrides — Zero Hardcoded Model Limits)
// ============================================================================

/// Runtime override for Tier A Active FP4 RAM (`0` = off, `1` = on, `2` = read env).
pub static ACTIVE_FP4_KV_SWITCH: AtomicU8 = AtomicU8::new(2);
/// Force active sparse KV packing even on short contexts (`OMINIX_FORCE_ACTIVE_SPARSE_KV=1`
/// or `DSV41_FORCE_ACTIVE_SPARSE_KV=1`, for parity testing and hardware probes).
pub static FORCE_ACTIVE_SPARSE_SWITCH: AtomicU8 = AtomicU8::new(2);

/// Returns `true` when Tier A Active Compressed FP4 KV is enabled via env or runtime switch.
/// Checked env vars (first set wins): `OMINIX_ACTIVE_FP4_KV`, `DSV41_ACTIVE_FP4_KV`,
/// `GLM54_ACTIVE_FP4_KV`, `GLM53_ACTIVE_FP4_KV`, or `*_ACTIVE_FP4_KV_GB > 0`, or force flag.
pub fn active_fp4_enabled() -> bool {
    if force_active_sparse_kv() {
        return true;
    }
    match ACTIVE_FP4_KV_SWITCH.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = read_bool_env(&[
                "OMINIX_ACTIVE_FP4_KV",
                "DSV41_ACTIVE_FP4_KV",
                "GLM54_ACTIVE_FP4_KV",
                "GLM53_ACTIVE_FP4_KV",
            ])
            .unwrap_or_else(|| active_fp4_budget_bytes() > 0);
            ACTIVE_FP4_KV_SWITCH.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

pub fn force_active_sparse_kv() -> bool {
    match FORCE_ACTIVE_SPARSE_SWITCH.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = read_bool_env(&[
                "OMINIX_FORCE_ACTIVE_SPARSE_KV",
                "DSV41_FORCE_ACTIVE_SPARSE_KV",
                "GLM54_FORCE_ACTIVE_SPARSE_KV",
                "GLM53_FORCE_ACTIVE_SPARSE_KV",
            ])
            .unwrap_or(false);
            FORCE_ACTIVE_SPARSE_SWITCH.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

pub fn active_fp4_budget_bytes() -> u64 {
    read_usize_env(&[
        "OMINIX_ACTIVE_FP4_KV_GB",
        "DSV41_ACTIVE_FP4_KV_GB",
        "GLM54_ACTIVE_FP4_KV_GB",
        "GLM53_ACTIVE_FP4_KV_GB",
    ])
    .map(|gb| (gb as u64).saturating_mul(1u64 << 30))
    .unwrap_or(0)
}

/// Recent BF16 hot-tail rows retained uncompressed in L1 for O(1) append & lossless MTP rollback.
pub fn active_hot_tail_rows() -> i32 {
    if force_active_sparse_kv() {
        return read_usize_env(&["OMINIX_ACTIVE_HOT_TAIL_ROWS"])
            .map(|v| v as i32)
            .unwrap_or(64);
    }
    read_usize_env(&[
        "OMINIX_ACTIVE_HOT_TAIL_ROWS",
        "DSV41_ACTIVE_HOT_TAIL_ROWS",
        "GLM54_ACTIVE_HOT_TAIL_ROWS",
    ])
    .map(|v| (v as i32).max(64))
    .unwrap_or(1024)
}

/// Block granularity (rows) packed per Tier A spill commit (`64` or `128` rows).
pub fn active_spill_block_rows() -> i32 {
    read_usize_env(&["OMINIX_ACTIVE_BLOCK_ROWS"])
        .map(|v| (v as i32).max(16))
        .unwrap_or(64)
}

pub fn active_nvme_dir() -> Option<PathBuf> {
    for key in &[
        "OMINIX_ACTIVE_NVME_KV_DIR",
        "DSV41_ACTIVE_NVME_KV_DIR",
        "GLM54_ACTIVE_NVME_KV_DIR",
        "GLM53_ACTIVE_NVME_KV_DIR",
    ] {
        if let Ok(v) = std::env::var(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

pub fn active_nvme_budget_bytes() -> u64 {
    read_usize_env(&[
        "OMINIX_ACTIVE_NVME_KV_GB",
        "DSV41_ACTIVE_NVME_KV_GB",
        "GLM54_ACTIVE_NVME_KV_GB",
        "GLM53_ACTIVE_NVME_KV_GB",
    ])
    .map(|gb| (gb as u64).saturating_mul(1u64 << 30))
    .unwrap_or(256u64 << 30)
}

pub fn active_hot_cache_bytes() -> u64 {
    read_usize_env(&[
        "OMINIX_ACTIVE_HOT_CACHE_GB",
        "DSV41_ACTIVE_HOT_CACHE_GB",
        "GLM54_ACTIVE_HOT_CACHE_GB",
        "GLM53_ACTIVE_HOT_CACHE_GB",
    ])
    .map(|gb| (gb as u64).saturating_mul(1u64 << 30))
    .unwrap_or(4u64 << 30)
}

fn read_bool_env(keys: &[&str]) -> Option<bool> {
    for &k in keys {
        if let Ok(v) = std::env::var(k) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes"));
            }
        }
    }
    None
}

fn read_usize_env(keys: &[&str]) -> Option<usize> {
    for &k in keys {
        if let Ok(v) = std::env::var(k) {
            if let Ok(n) = v.trim().parse::<usize>() {
                return Some(n);
            }
        }
    }
    None
}

/// Global atomic telemetry for ADR 0007 Active Sparse-Gather KV tiers (exposed via `/v1/oasp/kv/stats`).
pub struct ActiveKvTelemetry {
    pub tier_a_packs: AtomicU64,
    pub tier_a_rows_packed: AtomicU64,
    pub tier_a_gathers: AtomicU64,
    pub tier_a_bytes_resident: AtomicU64,
    pub tier_b_pages_written: AtomicU64,
    pub tier_b_bytes_written: AtomicU64,
    pub tier_b_pages_read: AtomicU64,
    pub tier_b_bytes_read: AtomicU64,
    pub tier_b_gathers: AtomicU64,
    pub tier_b_gather_ns: AtomicU64,
    pub hot_cache_hits: AtomicU64,
    pub hot_cache_misses: AtomicU64,
    pub hot_cache_evictions: AtomicU64,
    pub hot_cache_bytes_resident: AtomicU64,
    pub prefetch_submitted: AtomicU64,
    pub prefetch_completed: AtomicU64,
}

pub static ACTIVE_KV_TELEMETRY: ActiveKvTelemetry = ActiveKvTelemetry {
    tier_a_packs: AtomicU64::new(0),
    tier_a_rows_packed: AtomicU64::new(0),
    tier_a_gathers: AtomicU64::new(0),
    tier_a_bytes_resident: AtomicU64::new(0),
    tier_b_pages_written: AtomicU64::new(0),
    tier_b_bytes_written: AtomicU64::new(0),
    tier_b_pages_read: AtomicU64::new(0),
    tier_b_bytes_read: AtomicU64::new(0),
    tier_b_gathers: AtomicU64::new(0),
    tier_b_gather_ns: AtomicU64::new(0),
    hot_cache_hits: AtomicU64::new(0),
    hot_cache_misses: AtomicU64::new(0),
    hot_cache_evictions: AtomicU64::new(0),
    hot_cache_bytes_resident: AtomicU64::new(0),
    prefetch_submitted: AtomicU64::new(0),
    prefetch_completed: AtomicU64::new(0),
};

pub fn active_kv_stats_json() -> Value {
    let hits = ACTIVE_KV_TELEMETRY.hot_cache_hits.load(Ordering::Relaxed);
    let misses = ACTIVE_KV_TELEMETRY.hot_cache_misses.load(Ordering::Relaxed);
    let hit_rate = if hits + misses > 0 {
        (hits as f64) / ((hits + misses) as f64)
    } else {
        0.0
    };
    let b_gathers = ACTIVE_KV_TELEMETRY.tier_b_gathers.load(Ordering::Relaxed);
    let b_ns = ACTIVE_KV_TELEMETRY.tier_b_gather_ns.load(Ordering::Relaxed);
    let avg_nvme_ms = if b_gathers > 0 {
        (b_ns as f64) / (b_gathers as f64) / 1e6
    } else {
        0.0
    };
    json!({
        "adr": "0007",
        "tier_a_enabled": active_fp4_enabled(),
        "tier_b_enabled": active_nvme_dir().is_some(),
        "force_active_sparse_kv": force_active_sparse_kv(),
        "tier_a_fp4_ram": {
            "packs": ACTIVE_KV_TELEMETRY.tier_a_packs.load(Ordering::Relaxed),
            "rows_packed": ACTIVE_KV_TELEMETRY.tier_a_rows_packed.load(Ordering::Relaxed),
            "gathers": ACTIVE_KV_TELEMETRY.tier_a_gathers.load(Ordering::Relaxed),
            "bytes_resident": ACTIVE_KV_TELEMETRY.tier_a_bytes_resident.load(Ordering::Relaxed),
            "budget_bytes": active_fp4_budget_bytes(),
        },
        "tier_b_nvme": {
            "dir": active_nvme_dir().map(|p| p.display().to_string()),
            "budget_bytes": active_nvme_budget_bytes(),
            "pages_written": ACTIVE_KV_TELEMETRY.tier_b_pages_written.load(Ordering::Relaxed),
            "bytes_written": ACTIVE_KV_TELEMETRY.tier_b_bytes_written.load(Ordering::Relaxed),
            "pages_read": ACTIVE_KV_TELEMETRY.tier_b_pages_read.load(Ordering::Relaxed),
            "bytes_read": ACTIVE_KV_TELEMETRY.tier_b_bytes_read.load(Ordering::Relaxed),
            "gathers": b_gathers,
            "avg_gather_ms": (avg_nvme_ms * 1000.0).round() / 1000.0,
            "prefetch_submitted": ACTIVE_KV_TELEMETRY.prefetch_submitted.load(Ordering::Relaxed),
            "prefetch_completed": ACTIVE_KV_TELEMETRY.prefetch_completed.load(Ordering::Relaxed),
        },
        "hot_page_cache": {
            "budget_bytes": active_hot_cache_bytes(),
            "bytes_resident": ACTIVE_KV_TELEMETRY.hot_cache_bytes_resident.load(Ordering::Relaxed),
            "hits": hits,
            "misses": misses,
            "evictions": ACTIVE_KV_TELEMETRY.hot_cache_evictions.load(Ordering::Relaxed),
            "hit_rate": (hit_rate * 10000.0).round() / 10000.0,
        },
    })
}

// ============================================================================
// 2. Bit-Exact NVFP4 gs=16 & MXFP4 gs=32 CPU Codecs
// ============================================================================

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0F) as u32;
    let man = (b & 0x07) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let v = (man as f32) * (1.0f32 / 512.0f32);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && man == 7 {
        return 0.0;
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256 {
            t[i] = fp8_e4m3_to_f32(i as u8);
        }
        t
    })
}

#[inline]
pub fn bf16_bits_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Bit-exact match of `dsv41_fp8_roundtrip` (`f32 -> FP8 E4M3FN byte`).
#[inline]
pub fn f32_to_fp8_e4m3_code(f: f32) -> u8 {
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
pub fn pack_nvfp4_group(src: &[u16], out: &mut [u8]) {
    const LOWEST: f32 = 6.0 * (1.0 / 512.0);
    let lut = fp8_e4m3_lut();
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
    let inv = 1.0 / lut[sc_code as usize];
    out[0] = sc_code;
    for k in 0..8 {
        let lo = encode_e2m1_nibble(vals[2 * k] * inv, src[2 * k]);
        let hi = encode_e2m1_nibble(vals[2 * k + 1] * inv, src[2 * k + 1]);
        out[1 + k] = lo | (hi << 4);
    }
}

#[inline]
pub fn unpack_nvfp4_group(inp: &[u8], out: &mut [u16]) {
    let sc = fp8_e4m3_lut()[inp[0] as usize];
    for k in 0..8 {
        let b = inp[1 + k];
        out[2 * k] = f32_to_bf16_bits(E2M1_LUT[(b & 0x0F) as usize] * sc);
        out[2 * k + 1] = f32_to_bf16_bits(E2M1_LUT[(b >> 4) as usize] * sc);
    }
}

/// Packs BF16 rows (`src.len() % 16 == 0`) into contiguous NVFP4 `gs=16` bytes (`9 B / 16 elems`).
pub fn pack_nvfp4_bf16_rows(src: &[u16], out: &mut Vec<u8>) {
    debug_assert_eq!(src.len() % NVFP4_GROUP_SIZE, 0);
    let ng = src.len() / NVFP4_GROUP_SIZE;
    let base = out.len();
    out.resize(base + ng * NVFP4_GROUP_BYTES, 0);
    for g in 0..ng {
        pack_nvfp4_group(
            &src[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE],
            &mut out[base + g * NVFP4_GROUP_BYTES..base + (g + 1) * NVFP4_GROUP_BYTES],
        );
    }
}

/// Unpacks NVFP4 `gs=16` bytes (`inp.len() % 9 == 0`) back to BF16 `u16` bits (0-bit-diff roundtrip).
pub fn unpack_nvfp4_bf16_rows(inp: &[u8], out: &mut [u16]) {
    debug_assert_eq!(inp.len() % NVFP4_GROUP_BYTES, 0);
    let ng = inp.len() / NVFP4_GROUP_BYTES;
    debug_assert_eq!(out.len(), ng * NVFP4_GROUP_SIZE);
    for g in 0..ng {
        unpack_nvfp4_group(
            &inp[g * NVFP4_GROUP_BYTES..(g + 1) * NVFP4_GROUP_BYTES],
            &mut out[g * NVFP4_GROUP_SIZE..(g + 1) * NVFP4_GROUP_SIZE],
        );
    }
}

/// Packs per-row symmetric INT8 + F16 scale (`dim + 2` bytes per row, e.g. `130 B` for `D=128`).
pub fn pack_int8_row_bf16(src: &[u16], out_q: &mut [i8], out_scale: &mut u16) {
    let mut amax = 1e-6f32;
    for &b in src {
        let a = bf16_bits_to_f32(b).abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax / 127.0f32;
    let inv = 1.0f32 / scale;
    *out_scale = f32_to_bf16_bits(scale);
    let sc_eff = bf16_bits_to_f32(*out_scale).max(1e-12);
    let inv_eff = 1.0f32 / sc_eff;
    let _ = inv;
    for (i, &b) in src.iter().enumerate() {
        let q = (bf16_bits_to_f32(b) * inv_eff).round().clamp(-127.0, 127.0) as i8;
        out_q[i] = q;
    }
}

pub fn unpack_int8_row_bf16(in_q: &[i8], in_scale: u16, out: &mut [u16]) {
    let sc = bf16_bits_to_f32(in_scale);
    for (i, &q) in in_q.iter().enumerate() {
        out[i] = f32_to_bf16_bits((q as f32) * sc);
    }
}

// ============================================================================
// 3. Fused Metal GPU Kernels (`pack`, `unpack`, `sparse_gather_nvfp4_hybrid_bf16`)
// ============================================================================

const NVFP4_METAL_HEADER: &str = include_str!("../metal/sparse_gather_nvfp4.metal");

const PACK_NVFP4_SRC: &str = r"
const uint g = thread_position_in_grid.x; // 0 .. (D/16)-1
const uint r = thread_position_in_grid.y; // 0 .. M-1
const uint G = uint(D) / 16u;
if (g >= G || r >= uint(M)) return;
const device ushort* src = (const device ushort*)x + size_t(r) * uint(D) + g * 16u;
device uchar* dst = out + (size_t(r) * G + g) * 9u;
float vals[16];
ushort bits[16];
float amax = 6.0f * (1.0f / 512.0f);
for (uint j = 0; j < 16u; ++j) {
    ushort b = src[j];
    bits[j] = b;
    float v = as_type<float>(uint(b) << 16);
    vals[j] = v;
    amax = metal::max(amax, metal::fabs(v));
}
uchar sc_code = ominix_f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
float inv = 1.0f / ominix_fp8_e4m3_to_float(sc_code);
dst[0] = sc_code;
for (uint k = 0; k < 8u; ++k) {
    uchar lo = ominix_encode_e2m1(vals[2u * k] * inv, bits[2u * k]);
    uchar hi = ominix_encode_e2m1(vals[2u * k + 1u] * inv, bits[2u * k + 1u]);
    dst[1u + k] = lo | (hi << 4);
}
";

const UNPACK_NVFP4_SRC: &str = r"
const uint g = thread_position_in_grid.x; // 0 .. (D/16)-1
const uint r = thread_position_in_grid.y; // 0 .. M-1
const uint G = uint(D) / 16u;
if (g >= G || r >= uint(M)) return;
const device uchar* src = packed + (size_t(r) * G + g) * 9u;
device bfloat16_t* dst = out + size_t(r) * uint(D) + g * 16u;
float sc = ominix_fp8_e4m3_to_float(src[0]);
for (uint k = 0; k < 8u; ++k) {
    uchar b = src[1u + k];
    dst[2u * k]      = static_cast<bfloat16_t>(ominix_decode_e2m1(b & 0x0Fu, sc));
    dst[2u * k + 1u] = static_cast<bfloat16_t>(ominix_decode_e2m1(b >> 4, sc));
}
";

/// Fused Tier-A + L1-tail Hybrid Active Sparse-Gather kernel.
/// Grid: `[K * G, Q, 1]`, threadgroup: `[G, 1, 1]` where `G = D / 16` (`32` for `D = 512` = 1 SIMD group/row!).
const SPARSE_GATHER_HYBRID_SRC: &str = r"
const uint lane = thread_position_in_threadgroup.x; // 0 .. G-1 (32 for D=512)
const uint j    = threadgroup_position_in_grid.x;   // 0 .. K-1
const uint q    = threadgroup_position_in_grid.y;   // 0 .. Q-1
const uint G    = uint(D) / 16u;
if (lane >= G || j >= uint(K) || q >= uint(Q)) return;

const int packed_rows = meta[0];
const int total_rows  = meta[1];
const uint flat_out   = q * uint(K) + j;
const int idx         = topk[flat_out];

device bfloat16_t* dst = out_kv + size_t(flat_out) * uint(D) + lane * 16u;

if (idx < 0 || idx >= total_rows) {
    if (lane == 0u) {
        remapped[flat_out] = -1;
    }
    for (uint e = 0; e < 16u; ++e) {
        dst[e] = static_cast<bfloat16_t>(0.0f);
    }
    return;
}

if (lane == 0u) {
    remapped[flat_out] = int(flat_out);
}

if (idx < packed_rows) {
    const device uchar* src = packed_pool + (size_t(idx) * G + lane) * 9u;
    float sc = ominix_fp8_e4m3_to_float(src[0]);
    for (uint k = 0; k < 8u; ++k) {
        uchar b = src[1u + k];
        dst[2u * k]      = static_cast<bfloat16_t>(ominix_decode_e2m1(b & 0x0Fu, sc));
        dst[2u * k + 1u] = static_cast<bfloat16_t>(ominix_decode_e2m1(b >> 4, sc));
    }
} else {
    const uint t_row = uint(idx - packed_rows);
    const device bfloat16_t* src = tail_bf16 + size_t(t_row) * uint(D) + lane * 16u;
    for (uint e = 0; e < 16u; ++e) {
        dst[e] = src[e];
    }
}
";

pub struct ActiveKvKernels {
    pack: MetalKernel,
    unpack: MetalKernel,
    gather_hybrid: MetalKernel,
}

impl ActiveKvKernels {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            pack: MetalKernel::new(
                "ominix_pack_nvfp4_gs16",
                &["x"],
                &["out"],
                PACK_NVFP4_SRC,
                NVFP4_METAL_HEADER,
            )?,
            unpack: MetalKernel::new(
                "ominix_unpack_nvfp4_gs16",
                &["packed"],
                &["out"],
                UNPACK_NVFP4_SRC,
                NVFP4_METAL_HEADER,
            )?,
            gather_hybrid: MetalKernel::new(
                "ominix_sparse_gather_nvfp4_hybrid_bf16",
                &["packed_pool", "tail_bf16", "topk", "meta"],
                &["out_kv", "remapped"],
                SPARSE_GATHER_HYBRID_SRC,
                NVFP4_METAL_HEADER,
            )?,
        })
    }

    /// Pack contiguous BF16 `[M, D]` (`D % 16 == 0`) -> `uint8 [M, (D/16)*9]` on Metal GPU.
    pub fn pack_nvfp4(&self, x: &Array) -> Result<Array, Exception> {
        let sh = x.shape();
        if sh.len() != 2 || sh[1] % 16 != 0 {
            return Err(Exception::custom(format!(
                "pack_nvfp4 expects 2D [M, D] with D%16==0, got {sh:?}"
            )));
        }
        let (m, d) = (sh[0], sh[1]);
        let g = d / 16;
        let row_bytes = g * 9;
        if m == 0 {
            return mlx_rs::ops::zeros_dtype(&[0, row_bytes], Dtype::Uint8);
        }
        let x_bf = if x.dtype() == Dtype::Bfloat16 {
            x.clone()
        } else {
            x.as_dtype(Dtype::Bfloat16)?
        };
        let x_c = if x_bf.is_contiguous() { x_bf } else { x_bf.contiguous()? };
        let tg_x = g.min(256);
        let grid_x = ((g + tg_x - 1) / tg_x) * tg_x;
        let outs = self.pack.apply(
            &[&x_c],
            &Launch {
                outputs: &[(&[m, row_bytes], Dtype::Uint8)],
                grid: [grid_x, m, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[("M", m), ("D", d)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(outs[0].clone())
    }

    /// Unpack `uint8 [M, (D/16)*9]` -> BF16 `[M, D]` on Metal GPU.
    pub fn unpack_nvfp4(&self, packed: &Array, d: i32) -> Result<Array, Exception> {
        let sh = packed.shape();
        let g = d / 16;
        if sh.len() != 2 || d % 16 != 0 || sh[1] != g * 9 {
            return Err(Exception::custom(format!(
                "unpack_nvfp4 shape mismatch: got {sh:?} for D={d}"
            )));
        }
        let m = sh[0];
        if m == 0 {
            return mlx_rs::ops::zeros_dtype(&[0, d], Dtype::Bfloat16);
        }
        let p_c = if packed.is_contiguous() { packed.clone() } else { packed.contiguous()? };
        let tg_x = g.min(256);
        let grid_x = ((g + tg_x - 1) / tg_x) * tg_x;
        let outs = self.unpack.apply(
            &[&p_c],
            &Launch {
                outputs: &[(&[m, d], Dtype::Bfloat16)],
                grid: [grid_x, m, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[("M", m), ("D", d)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(outs[0].clone())
    }

    /// Single-launch hybrid sparse gather from Tier-A packed NVFP4 `[N_packed, (D/16)*9]`
    /// and hot L1 BF16 tail `[N_tail, D]` indexed by `topk [Q, K]` int32.
    ///
    /// Returns `(gathered_bf16 [Q*K, D], remapped_topk [Q, K] int32)` with zero CPU-GPU sync!
    pub fn sparse_gather_hybrid(
        &self,
        packed_pool: &Array,
        tail_bf16: &Array,
        topk: &Array,
        packed_rows: i32,
        total_rows: i32,
        d: i32,
    ) -> Result<(Array, Array), Exception> {
        let tsh = topk.shape();
        if tsh.len() != 2 || d % 16 != 0 {
            return Err(Exception::custom(format!(
                "sparse_gather_hybrid expects topk [Q, K] and D%16==0, got topk={tsh:?} D={d}"
            )));
        }
        let (q, k) = (tsh[0], tsh[1]);
        let g = d / 16;
        let topk_i32 = if topk.dtype() == Dtype::Int32 {
            topk.clone()
        } else {
            topk.as_dtype(Dtype::Int32)?
        };
        let topk_c = if topk_i32.is_contiguous() { topk_i32 } else { topk_i32.contiguous()? };
        let p_c = if packed_pool.is_contiguous() {
            packed_pool.clone()
        } else {
            packed_pool.contiguous()?
        };
        let t_bf = if tail_bf16.dtype() == Dtype::Bfloat16 {
            tail_bf16.clone()
        } else {
            tail_bf16.as_dtype(Dtype::Bfloat16)?
        };
        let t_c = if t_bf.is_contiguous() { t_bf } else { t_bf.contiguous()? };
        let meta = Array::from_slice(&[packed_rows, total_rows], &[2]);
        let outs = self.gather_hybrid.apply(
            &[&p_c, &t_c, &topk_c, &meta],
            &Launch {
                outputs: &[(&[q * k, d], Dtype::Bfloat16), (&[q, k], Dtype::Int32)],
                grid: [k * g, q, 1],
                threadgroup: [g, 1, 1],
                ints: &[("Q", q), ("K", k), ("D", d)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        ACTIVE_KV_TELEMETRY
            .tier_a_gathers
            .fetch_add(1, Ordering::Relaxed);
        Ok((outs[0].clone(), outs[1].clone()))
    }
}

thread_local! {
    static ACTIVE_KV_KERNELS: std::cell::RefCell<Option<ActiveKvKernels>> = const { std::cell::RefCell::new(None) };
}

pub fn with_active_kv_kernels<R>(
    f: impl FnOnce(&ActiveKvKernels) -> Result<R, Exception>,
) -> Result<R, Exception> {
    ACTIVE_KV_KERNELS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(ActiveKvKernels::new()?);
        }
        f(guard.as_ref().expect("ActiveKvKernels initialized"))
    })
}

// ============================================================================
// 4. Canonical ActiveGatherPlan (Aligned with OminiX-Ascend `ram_kv.rs`)
// ============================================================================

/// Logical location of a KV row across the 3 active tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowTierLocation {
    /// Resident in L1 BF16 tail at relative row `tail_row`.
    L1Tail { tail_row: usize },
    /// Resident in Tier A compressed NVFP4 RAM at relative row `tier_a_row`.
    TierAFp4 { tier_a_row: usize },
    /// Resident in Tier B NVMe page `page_idx` at intra-page offset `page_row`.
    TierBNvme { page_idx: usize, page_row: usize },
}

/// Deduplicated gather plan for one query batch against a hybrid L1 / Tier-A / Tier-B session.
///
/// Mirrors `OminiX-Ascend/deepseek-v41-ascend/src/ram_kv.rs::RamGatherPlan`:
/// - Handles verbatim regime (`min_pos <= topk`) and boundary-straddling prefill chunks without
///   sparse remapping corruption.
/// - Applies strict causal masking (`idx > q_pos` or `idx < 0` -> `-1`).
/// - Deduplicates selected logical rows across `(Q × K)` (amortizing MTP `K+1` verify tokens!)
///   in deterministic first-appearance order into compact `[0..total_unique)` scratch rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveGatherPlan {
    /// True when the batch falls in the verbatim regime (`min_q_pos <= topk` or boundary-straddling).
    pub is_verbatim: bool,
    /// Total unique rows to materialize into the compact scratch buffer (`[total_unique, D]`).
    pub total_unique: usize,
    /// `(tail_row, dst_scratch_row)` pairs sourced from L1 BF16 tail.
    pub l1_copies: Vec<(usize, usize)>,
    /// `(tier_a_row, dst_scratch_row)` pairs sourced from Tier A packed NVFP4 RAM.
    pub tier_a_gathers: Vec<(usize, usize)>,
    /// `(page_idx, page_row, dst_scratch_row)` triples sourced from Tier B NVMe / HotPageCache.
    pub tier_b_gathers: Vec<(usize, usize, usize)>,
    /// Deduplicated sorted list of unique Tier B `page_idx` pages required for this step.
    pub tier_b_unique_pages: Vec<usize>,
    /// Remapped `[Q * K]` indices pointing into `[0..total_unique)` (or `-1` where masked).
    pub remapped_topk: Vec<i32>,
}

/// Builds a deterministic, deduplicated [`ActiveGatherPlan`] for a single session's query batch.
///
/// Row address layout for the session (`0 .. total_rows`):
/// - `[0 .. nvme_rows)`: Tier B NVMe pages of `page_rows` rows each
/// - `[nvme_rows .. nvme_rows + tier_a_rows)`: Tier A packed NVFP4 RAM
/// - `[nvme_rows + tier_a_rows .. total_rows)`: L1 BF16 hot tail
#[allow(clippy::too_many_arguments)]
pub fn build_active_gather_plan(
    topk_idx: &[i32],
    q_count: usize,
    topk_k: usize,
    q_positions: Option<&[i32]>,
    total_rows: usize,
    nvme_rows: usize,
    tier_a_rows: usize,
    page_rows: usize,
    force_sparse: bool,
) -> ActiveGatherPlan {
    debug_assert_eq!(topk_idx.len(), q_count * topk_k);
    let cold_rows = nvme_rows + tier_a_rows;

    // Boundary check matching OminiX-Ascend `build_ram_gather_plan`:
    // If query positions are provided and `min_pos <= topk_k` (including boundary-straddling prefills
    // `0..N` crossing `topk_k`), fall back to exact verbatim materialization of `[0..total_rows)`.
    let verbatim = if !force_sparse {
        if let Some(pos) = q_positions {
            let min_p = pos.iter().copied().min().unwrap_or(0);
            (min_p as usize) <= topk_k && total_rows <= topk_k.saturating_mul(2)
        } else {
            total_rows <= topk_k
        }
    } else {
        false
    };

    if verbatim {
        let mut l1_copies = Vec::new();
        let mut tier_a_gathers = Vec::new();
        let mut tier_b_gathers = Vec::new();
        let mut page_set = Vec::new();
        let mut last_page = usize::MAX;
        let pr = page_rows.max(1);
        for row in 0..total_rows {
            if row < nvme_rows {
                let p = row / pr;
                tier_b_gathers.push((p, row % pr, row));
                if p != last_page {
                    page_set.push(p);
                    last_page = p;
                }
            } else if row < cold_rows {
                tier_a_gathers.push((row - nvme_rows, row));
            } else {
                l1_copies.push((row - cold_rows, row));
            }
        }
        return ActiveGatherPlan {
            is_verbatim: true,
            total_unique: total_rows,
            l1_copies,
            tier_a_gathers,
            tier_b_gathers,
            tier_b_unique_pages: page_set,
            remapped_topk: topk_idx.to_vec(),
        };
    }

    let mut remapped = vec![-1i32; topk_idx.len()];
    let mut row_to_local: HashMap<usize, usize> = HashMap::with_capacity(topk_k.min(4096));
    let mut l1_copies = Vec::new();
    let mut tier_a_gathers = Vec::new();
    let mut tier_b_gathers = Vec::new();
    let mut unique_pages = Vec::new();
    let mut page_seen: HashMap<usize, ()> = HashMap::new();
    let pr = page_rows.max(1);
    let mut next_local = 0usize;

    for q in 0..q_count {
        let max_valid_row = q_positions
            .and_then(|ps| ps.get(q).copied())
            .map(|p| (p.max(0) as usize).min(total_rows.saturating_sub(1)))
            .unwrap_or_else(|| total_rows.saturating_sub(1));
        let base = q * topk_k;
        for j in 0..topk_k {
            let raw = topk_idx[base + j];
            if raw < 0 {
                continue;
            }
            let r = raw as usize;
            if r >= total_rows || (q_positions.is_some() && r > max_valid_row) {
                continue;
            }
            let local = match row_to_local.get(&r) {
                Some(&loc) => loc,
                None => {
                    let loc = next_local;
                    next_local += 1;
                    row_to_local.insert(r, loc);
                    if r < nvme_rows {
                        let p = r / pr;
                        tier_b_gathers.push((p, r % pr, loc));
                        if page_seen.insert(p, ()).is_none() {
                            unique_pages.push(p);
                        }
                    } else if r < cold_rows {
                        tier_a_gathers.push((r - nvme_rows, loc));
                    } else {
                        l1_copies.push((r - cold_rows, loc));
                    }
                    loc
                }
            };
            remapped[base + j] = local as i32;
        }
    }
    unique_pages.sort_unstable();

    ActiveGatherPlan {
        is_verbatim: false,
        total_unique: next_local,
        l1_copies,
        tier_a_gathers,
        tier_b_gathers,
        tier_b_unique_pages: unique_pages,
        remapped_topk: remapped,
    }
}

// ============================================================================
// 5. Tier B: Hot-Page Working-Set RAM Cache + Paged NVMe Store + CPU I/O Pool
// ============================================================================

/// Unique key identifying an indexer-group co-located NVMe page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupPageKey {
    pub session_id: u64,
    pub group_idx: u16,
    pub page_idx: u32,
}

struct HotEntry {
    data: Arc<Vec<u8>>,
    referenced: bool,
}

/// Bounded in-RAM Clock (second-chance) working-set cache absorbing ~85-95% of step-to-step
/// Top-K page accesses before hitting Tier B NVMe SSD.
pub struct HotPageCache {
    budget_bytes: u64,
    inner: Mutex<HotPageCacheInner>,
}

struct HotPageCacheInner {
    map: HashMap<GroupPageKey, HotEntry>,
    ring: VecDeque<GroupPageKey>,
    resident_bytes: u64,
}

impl HotPageCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes: budget_bytes.max(16 * 1024 * 1024),
            inner: Mutex::new(HotPageCacheInner {
                map: HashMap::new(),
                ring: VecDeque::new(),
                resident_bytes: 0,
            }),
        }
    }

    pub fn get(&self, key: GroupPageKey) -> Option<Arc<Vec<u8>>> {
        let mut g = self.inner.lock().unwrap();
        if let Some(entry) = g.map.get_mut(&key) {
            entry.referenced = true;
            ACTIVE_KV_TELEMETRY
                .hot_cache_hits
                .fetch_add(1, Ordering::Relaxed);
            return Some(Arc::clone(&entry.data));
        }
        ACTIVE_KV_TELEMETRY
            .hot_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn insert(&self, key: GroupPageKey, data: Arc<Vec<u8>>) {
        let sz = data.len() as u64;
        if sz > self.budget_bytes {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        if let Some(old_len) = g.map.get_mut(&key).map(|old| {
            let l = old.data.len() as u64;
            old.data = data.clone();
            old.referenced = true;
            l
        }) {
            g.resident_bytes = g.resident_bytes.saturating_sub(old_len) + sz;
            ACTIVE_KV_TELEMETRY
                .hot_cache_bytes_resident
                .store(g.resident_bytes, Ordering::Relaxed);
            return;
        }
        while g.resident_bytes + sz > self.budget_bytes {
            let Some(cand) = g.ring.pop_front() else {
                break;
            };
            let evict = match g.map.get_mut(&cand) {
                Some(e) if e.referenced => {
                    e.referenced = false;
                    g.ring.push_back(cand);
                    false
                }
                Some(_) => true,
                None => false,
            };
            if evict {
                if let Some(removed) = g.map.remove(&cand) {
                    g.resident_bytes = g.resident_bytes.saturating_sub(removed.data.len() as u64);
                    ACTIVE_KV_TELEMETRY
                        .hot_cache_evictions
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        g.map.insert(
            key,
            HotEntry {
                data,
                referenced: true,
            },
        );
        g.ring.push_back(key);
        g.resident_bytes += sz;
        ACTIVE_KV_TELEMETRY
            .hot_cache_bytes_resident
            .store(g.resident_bytes, Ordering::Relaxed);
    }

    pub fn evict_session(&self, session_id: u64) {
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<GroupPageKey> = g
            .map
            .keys()
            .copied()
            .filter(|k| k.session_id == session_id)
            .collect();
        for k in keys {
            if let Some(removed) = g.map.remove(&k) {
                g.resident_bytes = g.resident_bytes.saturating_sub(removed.data.len() as u64);
            }
        }
        g.ring.retain(|k| k.session_id != session_id);
        ACTIVE_KV_TELEMETRY
            .hot_cache_bytes_resident
            .store(g.resident_bytes, Ordering::Relaxed);
    }

    pub fn resident_bytes(&self) -> u64 {
        self.inner.lock().unwrap().resident_bytes
    }
}

/// Dedicated CPU-only I/O worker pool (ADR 0004): executes parallel `pread` calls and
/// lookahead group prefetches with ZERO Metal/MLX thread interaction.
pub struct CpuIoPool {
    tx: Mutex<mpsc::Sender<Box<dyn FnOnce() + Send>>>,
    _workers: Vec<JoinHandle<()>>,
}

impl CpuIoPool {
    pub fn new(num_threads: usize) -> Self {
        let n = num_threads.clamp(2, 16);
        let (tx, rx) = mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(n);
        for i in 0..n {
            let rx_c = Arc::clone(&rx);
            workers.push(
                thread::Builder::new()
                    .name(format!("ominix-kv-io-{i}"))
                    .spawn(move || loop {
                        let job = {
                            let guard = rx_c.lock().unwrap();
                            guard.recv()
                        };
                        match job {
                            Ok(f) => f(),
                            Err(_) => break,
                        }
                    })
                    .expect("spawn ominix-kv-io worker"),
            );
        }
        Self {
            tx: Mutex::new(tx),
            _workers: workers,
        }
    }

    pub fn submit<F: FnOnce() + Send + 'static>(&self, f: F) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Box::new(f));
        }
    }
}

/// Non-blocking lookahead prefetch handle resolved right before the target group's attention.
pub struct PrefetchTicket {
    rx: mpsc::Receiver<Vec<(u32, Result<Arc<Vec<u8>>, String>)>>,
}

impl PrefetchTicket {
    pub fn wait(self) -> HashMap<u32, Result<Arc<Vec<u8>>, String>> {
        let mut out = HashMap::new();
        if let Ok(items) = self.rx.recv() {
            ACTIVE_KV_TELEMETRY
                .prefetch_completed
                .fetch_add(1, Ordering::Relaxed);
            for (p, r) in items {
                out.insert(p, r);
            }
        }
        out
    }
}

struct SessionGroupFile {
    file: Arc<File>,
    path: PathBuf,
    page_stride_bytes: usize,
    payload_bytes: usize,
    pages_written: u32,
}

/// Indexer-group co-located NVMe paged backing store for Tier B Active Sparse-Gather.
///
/// Layout: each `(session_id, group_idx)` maps to one append-only NVMe-aligned file
/// (`<dir>/s<session_id>_g<group_idx>.akv`) where page `p` lives at byte offset
/// `p * page_stride_bytes` (aligned to `4096 B`) and stores all `G` co-located layers
/// for `page_rows` tokens in one single `pread`!
pub struct PagedNvmeKvStore {
    dir: PathBuf,
    budget_bytes: u64,
    hot_cache: Arc<HotPageCache>,
    io_pool: Arc<CpuIoPool>,
    files: RwLock<HashMap<(u64, u16), Arc<SessionGroupFile>>>,
    total_disk_bytes: AtomicU64,
    next_session_id: AtomicU64,
    cleanup_on_drop: AtomicBool,
}

impl PagedNvmeKvStore {
    pub fn new(
        dir: impl AsRef<Path>,
        budget_bytes: u64,
        hot_cache_bytes: u64,
        io_threads: usize,
    ) -> Result<Arc<Self>, String> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| format!("create active nvme dir {:?}: {e}", dir))?;
        Ok(Arc::new(Self {
            dir,
            budget_bytes,
            hot_cache: Arc::new(HotPageCache::new(hot_cache_bytes)),
            io_pool: Arc::new(CpuIoPool::new(io_threads)),
            files: RwLock::new(HashMap::new()),
            total_disk_bytes: AtomicU64::new(0),
            next_session_id: AtomicU64::new(1),
            cleanup_on_drop: AtomicBool::new(false),
        }))
    }

    pub fn alloc_session_id(&self) -> u64 {
        self.next_session_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn hot_cache(&self) -> &Arc<HotPageCache> {
        &self.hot_cache
    }

    #[inline]
    pub fn align_page_stride(payload_bytes: usize) -> usize {
        ((payload_bytes + NVME_PAGE_ALIGN - 1) / NVME_PAGE_ALIGN) * NVME_PAGE_ALIGN
    }

    /// Writes one immutable co-located group page `(session_id, group_idx, page_idx)` to NVMe
    /// and populates the HotPageCache (write-through to disk, warm in cache).
    pub fn write_page(
        &self,
        session_id: u64,
        group_idx: u16,
        page_idx: u32,
        payload: &[u8],
    ) -> Result<(), String> {
        let stride = Self::align_page_stride(payload.len());
        let cur = self.total_disk_bytes.load(Ordering::Relaxed);
        if self.budget_bytes > 0 && cur + (stride as u64) > self.budget_bytes {
            return Err(format!(
                "active NVMe KV quota exceeded ({cur} + {stride} > {})",
                self.budget_bytes
            ));
        }

        let sgf = {
            let key = (session_id, group_idx);
            let existing = self.files.read().unwrap().get(&key).cloned();
            match existing {
                Some(f) => f,
                None => {
                    let path = self.dir.join(format!("s{session_id}_g{group_idx}.akv"));
                    let file = OpenOptions::new()
                        .create(true)
                        .read(true)
                        .write(true)
                        .truncate(true)
                        .open(&path)
                        .map_err(|e| format!("open {:?}: {e}", path))?;
                    set_file_nocache(&file);
                    let f = Arc::new(SessionGroupFile {
                        file: Arc::new(file),
                        path,
                        page_stride_bytes: stride,
                        payload_bytes: payload.len(),
                        pages_written: 0,
                    });
                    self.files.write().unwrap().insert(key, Arc::clone(&f));
                    f
                }
            }
        };

        let offset = (page_idx as u64) * (sgf.page_stride_bytes as u64);
        if payload.len() == sgf.page_stride_bytes {
            sgf.file
                .write_all_at(payload, offset)
                .map_err(|e| format!("pwrite {:?}@{offset}: {e}", sgf.path))?;
        } else {
            let mut padded = vec![0u8; sgf.page_stride_bytes];
            padded[..payload.len()].copy_from_slice(payload);
            sgf.file
                .write_all_at(&padded, offset)
                .map_err(|e| format!("pwrite {:?}@{offset}: {e}", sgf.path))?;
        }
        let _ = sgf.pages_written;
        self.total_disk_bytes
            .fetch_add(sgf.page_stride_bytes as u64, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_b_pages_written
            .fetch_add(1, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_b_bytes_written
            .fetch_add(payload.len() as u64, Ordering::Relaxed);

        self.hot_cache.insert(
            GroupPageKey {
                session_id,
                group_idx,
                page_idx,
            },
            Arc::new(payload.to_vec()),
        );
        Ok(())
    }

    /// Reads a batch of unique `page_indices` for `(session_id, group_idx)`:
    /// serves hits directly from `HotPageCache` and dispatches cold misses in parallel
    /// across `CpuIoPool` (`F_NOCACHE pread`).
    pub fn read_pages_batch(
        &self,
        session_id: u64,
        group_idx: u16,
        page_indices: &[u32],
    ) -> Result<HashMap<u32, Arc<Vec<u8>>>, String> {
        let mut out = HashMap::with_capacity(page_indices.len());
        let mut misses = Vec::new();
        for &p in page_indices {
            let key = GroupPageKey {
                session_id,
                group_idx,
                page_idx: p,
            };
            if let Some(hit) = self.hot_cache.get(key) {
                out.insert(p, hit);
            } else {
                misses.push(p);
            }
        }
        if misses.is_empty() {
            return Ok(out);
        }
        let sgf = self
            .files
            .read()
            .unwrap()
            .get(&(session_id, group_idx))
            .cloned()
            .ok_or_else(|| format!("missing Tier B file for session={session_id} group={group_idx}"))?;

        if misses.len() <= 2 {
            for p in misses {
                let data = Self::pread_one(&sgf, p)?;
                let arc = Arc::new(data);
                self.hot_cache.insert(
                    GroupPageKey {
                        session_id,
                        group_idx,
                        page_idx: p,
                    },
                    Arc::clone(&arc),
                );
                out.insert(p, arc);
            }
            return Ok(out);
        }

        // Fan out cold misses across dedicated CPU I/O worker pool!
        let (tx, rx) = mpsc::channel();
        let n_miss = misses.len();
        let chunk_sz = (n_miss + 7) / 8;
        let mut chunks_sent = 0usize;
        for chunk in misses.chunks(chunk_sz.max(1)) {
            let pages: Vec<u32> = chunk.to_vec();
            let sgf_c = Arc::clone(&sgf);
            let hc_c = Arc::clone(&self.hot_cache);
            let tx_c = tx.clone();
            chunks_sent += 1;
            self.io_pool.submit(move || {
                let mut local = Vec::with_capacity(pages.len());
                for p in pages {
                    let res = Self::pread_one(&sgf_c, p).map(|buf| {
                        let arc = Arc::new(buf);
                        hc_c.insert(
                            GroupPageKey {
                                session_id,
                                group_idx,
                                page_idx: p,
                            },
                            Arc::clone(&arc),
                        );
                        arc
                    });
                    local.push((p, res));
                }
                let _ = tx_c.send(local);
            });
        }
        drop(tx);
        for _ in 0..chunks_sent {
            let batch = rx
                .recv()
                .map_err(|e| format!("Tier B CPU I/O recv failed: {e}"))?;
            for (p, r) in batch {
                out.insert(p, r?);
            }
        }
        Ok(out)
    }

    /// Submits a non-blocking lookahead group prefetch onto `CpuIoPool` while Metal executes MoE.
    pub fn prefetch_group_async(
        self: &Arc<Self>,
        session_id: u64,
        group_idx: u16,
        page_indices: Vec<u32>,
    ) -> PrefetchTicket {
        ACTIVE_KV_TELEMETRY
            .prefetch_submitted
            .fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        let store = Arc::clone(self);
        self.io_pool.submit(move || {
            let mut results = Vec::with_capacity(page_indices.len());
            match store.read_pages_batch(session_id, group_idx, &page_indices) {
                Ok(map) => {
                    for (p, data) in map {
                        results.push((p, Ok(data)));
                    }
                }
                Err(e) => {
                    for p in page_indices {
                        results.push((p, Err(e.clone())));
                    }
                }
            }
            let _ = tx.send(results);
        });
        PrefetchTicket { rx }
    }

    fn pread_one(sgf: &SessionGroupFile, page_idx: u32) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; sgf.payload_bytes];
        let offset = (page_idx as u64) * (sgf.page_stride_bytes as u64);
        sgf.file
            .read_exact_at(&mut buf, offset)
            .map_err(|e| format!("pread {:?}@{offset}: {e}", sgf.path))?;
        ACTIVE_KV_TELEMETRY
            .tier_b_pages_read
            .fetch_add(1, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_b_bytes_read
            .fetch_add(sgf.payload_bytes as u64, Ordering::Relaxed);
        Ok(buf)
    }

    /// Reclaims all HotPageCache entries and `.akv` backing files belonging to `session_id`.
    pub fn release_session(&self, session_id: u64) {
        self.hot_cache.evict_session(session_id);
        let mut guard = self.files.write().unwrap();
        let keys: Vec<(u64, u16)> = guard
            .keys()
            .copied()
            .filter(|&(sid, _)| sid == session_id)
            .collect();
        for k in keys {
            if let Some(sgf) = guard.remove(&k) {
                let _ = fs::remove_file(&sgf.path);
            }
        }
    }
}

impl Drop for PagedNvmeKvStore {
    fn drop(&mut self) {
        if self.cleanup_on_drop.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

/// Global lazy Tier-B NVMe store configured via `OMINIX_ACTIVE_NVME_KV_DIR`.
pub fn global_active_nvme_store() -> Option<Arc<PagedNvmeKvStore>> {
    static STORE: OnceLock<Option<Arc<PagedNvmeKvStore>>> = OnceLock::new();
    STORE
        .get_or_init(|| {
            let dir = active_nvme_dir()?;
            match PagedNvmeKvStore::new(dir, active_nvme_budget_bytes(), active_hot_cache_bytes(), 8)
            {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[ominix-active-kv] Tier B NVMe init failed (falling back to Tier A): {e}");
                    None
                }
            }
        })
        .clone()
}

// ============================================================================
// 6. ActiveTieredRows: Reusable Tier-A (NVFP4 RAM) + Tier-B (NVMe) Row Backing
// ============================================================================

/// Hybrid Active Sparse-Gather row buffer (`[used, dim]`, `dim % 16 == 0`) with:
/// - `[0 .. nvme_rows)`: Tier B NVMe pages (`page_rows` rows/page, NVFP4-packed + optional `k_pe` BF16)
/// - `[nvme_rows .. nvme_rows + tier_a_rows)`: Tier A compressed NVFP4 unified RAM (`uint8`)
/// - `[nvme_rows + tier_a_rows .. used)`: Hot L1 BF16 tail (`[cap, dim]`) for O(1) append & MTP `cut()`
///
/// When `nvme_rows == 0 && tier_a_rows == 0`, this is 100% Pure-L1 BF16 with ZERO overhead!
#[derive(Clone)]
pub struct ActiveTieredRows {
    pub dim: i32,
    pub kpe_dim: i32,
    pub used: i32,
    pub nvme_rows: i32,
    pub tier_a_rows: i32,
    pub page_rows: i32,
    pub group_idx: u16,
    pub session_id: u64,
    /// Tier A packed NVFP4 `[tier_a_rows, (dim/16)*9]` (`Dtype::Uint8`).
    pub tier_a_packed: Option<Array>,
    /// Optional lossless BF16 `k_pe` for Tier A `[tier_a_rows, kpe_dim]` (GLM-5.4 / GLM-5.3).
    pub tier_a_kpe: Option<Array>,
    /// Hot L1 BF16 tail `[cap_tail, dim]` holding rows `[nvme_rows + tier_a_rows .. used)`.
    pub hot_tail: Option<Array>,
    /// Optional hot L1 BF16 `k_pe` tail `[cap_tail, kpe_dim]`.
    pub hot_tail_kpe: Option<Array>,
    /// Optional Tier B NVMe backing store handle.
    pub nvme_store: Option<Arc<PagedNvmeKvStore>>,
}

impl ActiveTieredRows {
    pub fn new(dim: i32, kpe_dim: i32, group_idx: u16, nvme_store: Option<Arc<PagedNvmeKvStore>>) -> Self {
        let session_id = nvme_store.as_ref().map_or(0, |s| s.alloc_session_id());
        Self {
            dim,
            kpe_dim,
            used: 0,
            nvme_rows: 0,
            tier_a_rows: 0,
            page_rows: 16,
            group_idx,
            session_id,
            tier_a_packed: None,
            tier_a_kpe: None,
            hot_tail: None,
            hot_tail_kpe: None,
            nvme_store,
        }
    }

    #[inline]
    pub fn is_pure_l1(&self) -> bool {
        self.nvme_rows == 0 && self.tier_a_rows == 0
    }

    #[inline]
    pub fn cold_rows(&self) -> i32 {
        self.nvme_rows + self.tier_a_rows
    }

    #[inline]
    pub fn packed_row_bytes(&self) -> usize {
        ((self.dim as usize) / NVFP4_GROUP_SIZE) * NVFP4_GROUP_BYTES
    }

    #[inline]
    pub fn nvme_row_bytes(&self) -> usize {
        self.packed_row_bytes() + (self.kpe_dim as usize) * 2
    }

    /// Resident unified RAM bytes (Tier A packed + L1 hot tail; Tier B NVMe counts 0 RAM).
    pub fn ram_bytes(&self) -> usize {
        let mut n = 0usize;
        if let Some(a) = &self.tier_a_packed {
            n += a.nbytes();
        }
        if let Some(a) = &self.tier_a_kpe {
            n += a.nbytes();
        }
        if let Some(a) = &self.hot_tail {
            n += a.nbytes();
        }
        if let Some(a) = &self.hot_tail_kpe {
            n += a.nbytes();
        }
        n
    }

    /// Appends BF16 rows `x [m, dim]` (and optional `kpe [m, kpe_dim]`) to the hot L1 tail.
    pub fn append(&mut self, x: &Array, kpe: Option<&Array>) -> Result<(), Exception> {
        let m = x.shape()[0];
        if m == 0 {
            return Ok(());
        }
        let x_bf = if x.dtype() == Dtype::Bfloat16 {
            x.clone()
        } else {
            x.as_dtype(Dtype::Bfloat16)?
        };
        let tail_used = self.used - self.cold_rows();
        self.hot_tail = Some(append_rows_buf(self.hot_tail.take(), tail_used, &x_bf, self.dim)?);
        if let Some(kp) = kpe {
            let kp_bf = if kp.dtype() == Dtype::Bfloat16 {
                kp.clone()
            } else {
                kp.as_dtype(Dtype::Bfloat16)?
            };
            self.hot_tail_kpe = Some(append_rows_buf(
                self.hot_tail_kpe.take(),
                tail_used,
                &kp_bf,
                self.kpe_dim,
            )?);
        }
        self.used += m;
        Ok(())
    }

    /// O(1) rollback used after MTP speculative verification (or prefix truncation).
    pub fn cut(&mut self, new_used: i32) {
        let clamped = new_used.clamp(0, self.used);
        if clamped >= self.cold_rows() {
            self.used = clamped;
            return;
        }
        // Cutting back into Tier A / Tier B: trim Tier A rows cleanly, keep NVMe prefix intact.
        if clamped >= self.nvme_rows {
            let keep_a = clamped - self.nvme_rows;
            if keep_a == 0 {
                self.tier_a_packed = None;
                self.tier_a_kpe = None;
            } else {
                if let Some(p) = &self.tier_a_packed {
                    self.tier_a_packed = Some(p.index((..keep_a, ..)));
                }
                if let Some(kp) = &self.tier_a_kpe {
                    self.tier_a_kpe = Some(kp.index((..keep_a, ..)));
                }
            }
            self.tier_a_rows = keep_a;
            self.hot_tail = None;
            self.hot_tail_kpe = None;
            self.used = clamped;
        } else {
            // Rollback past NVMe boundary: drop Tier A & tail; align nvme_rows down to page boundary.
            let keep_pages = clamped / self.page_rows;
            self.nvme_rows = keep_pages * self.page_rows;
            self.tier_a_rows = 0;
            self.tier_a_packed = None;
            self.tier_a_kpe = None;
            self.hot_tail = None;
            self.hot_tail_kpe = None;
            self.used = self.nvme_rows;
        }
    }

    /// Spills completed blocks from the L1 hot tail into Tier A NVFP4 RAM (on Metal GPU, zero CPU
    /// sync!) whenever `tail_used >= hot_tail_limit + block_rows`.
    pub fn maybe_spill_to_tier_a(
        &mut self,
        hot_tail_limit: i32,
        block_rows: i32,
    ) -> Result<i32, Exception> {
        let tail_used = self.used - self.cold_rows();
        let spill_excess = tail_used - hot_tail_limit;
        if spill_excess < block_rows {
            return Ok(0);
        }
        let n_spill = (spill_excess / block_rows) * block_rows;
        let Some(tail) = self.hot_tail.take() else {
            return Ok(0);
        };
        let to_pack = tail.index((..n_spill, ..));
        let rem_rows = tail_used - n_spill;
        let new_tail = if rem_rows > 0 {
            Some(tail.index((n_spill..tail_used, ..)).contiguous()?)
        } else {
            None
        };
        let packed_chunk = with_active_kv_kernels(|k| k.pack_nvfp4(&to_pack))?;
        let new_tier_a = match self.tier_a_packed.take() {
            Some(prev) if self.tier_a_rows > 0 => {
                let prev_valid = prev.index((..self.tier_a_rows, ..));
                mlx_rs::ops::concatenate_axis(&[&prev_valid, &packed_chunk], 0)?
            }
            _ => packed_chunk,
        };
        if self.kpe_dim > 0 {
            if let Some(tail_kp) = self.hot_tail_kpe.take() {
                let kp_spill = tail_kp.index((..n_spill, ..));
                let new_tail_kp = if rem_rows > 0 {
                    Some(tail_kp.index((n_spill..tail_used, ..)).contiguous()?)
                } else {
                    None
                };
                let new_tier_a_kp = match self.tier_a_kpe.take() {
                    Some(prev) if self.tier_a_rows > 0 => {
                        let pv = prev.index((..self.tier_a_rows, ..));
                        mlx_rs::ops::concatenate_axis(&[&pv, &kp_spill], 0)?
                    }
                    _ => kp_spill.contiguous()?,
                };
                self.tier_a_kpe = Some(new_tier_a_kp);
                self.hot_tail_kpe = new_tail_kp;
            }
        }
        self.tier_a_packed = Some(new_tier_a);
        self.hot_tail = new_tail;
        self.tier_a_rows += n_spill;
        ACTIVE_KV_TELEMETRY
            .tier_a_packs
            .fetch_add(1, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_a_rows_packed
            .fetch_add(n_spill as u64, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_a_bytes_resident
            .fetch_add((n_spill as u64) * (self.packed_row_bytes() as u64), Ordering::Relaxed);
        Ok(n_spill)
    }

    /// Spills oldest `n_pages` from Tier A packed NVFP4 RAM into Tier B Paged NVMe (`PagedNvmeKvStore`).
    pub fn spill_tier_a_to_nvme(&mut self, max_tier_a_rows: i32) -> Result<i32, Exception> {
        let Some(store) = self.nvme_store.as_ref() else {
            return Ok(0);
        };
        let excess = self.tier_a_rows - max_tier_a_rows;
        if excess < self.page_rows {
            return Ok(0);
        }
        let n_pages = (excess / self.page_rows) as usize;
        let n_rows = (n_pages as i32) * self.page_rows;
        let Some(packed) = self.tier_a_packed.take() else {
            return Ok(0);
        };
        let spill_slice = packed.index((..n_rows, ..)).contiguous()?;
        spill_slice.eval()?;
        let row_pbytes = self.packed_row_bytes();
        let total_pbytes = (n_rows as usize) * row_pbytes;
        let packed_bytes: &[u8] = unsafe {
            let ptr = mlx_sys::mlx_array_data_uint8(spill_slice.as_ptr());
            if ptr.is_null() {
                return Err(Exception::custom("null uint8 ptr on Tier A NVMe spill"));
            }
            std::slice::from_raw_parts(ptr, total_pbytes)
        };

        let kpe_slice_opt = if self.kpe_dim > 0 {
            if let Some(kp) = self.tier_a_kpe.as_ref() {
                let s = kp.index((..n_rows, ..)).contiguous()?;
                s.eval()?;
                Some(s)
            } else {
                None
            }
        } else {
            None
        };
        let kpe_bytes_opt: Option<&[u8]> = if let Some(ref ks) = kpe_slice_opt {
            let klen = (n_rows as usize) * (self.kpe_dim as usize) * 2;
            unsafe {
                let ptr = mlx_sys::mlx_array_data_bfloat16(ks.as_ptr()) as *const u8;
                if ptr.is_null() {
                    return Err(Exception::custom("null bf16 ptr on k_pe NVMe spill"));
                }
                Some(std::slice::from_raw_parts(ptr, klen))
            }
        } else {
            None
        };

        let pr = self.page_rows as usize;
        let row_kbytes = (self.kpe_dim as usize) * 2;
        let page_payload_bytes = pr * (row_pbytes + row_kbytes);
        let base_page = (self.nvme_rows / self.page_rows) as u32;
        let mut page_buf = vec![0u8; page_payload_bytes];

        for pi in 0..n_pages {
            let r0 = pi * pr;
            let p_src = &packed_bytes[r0 * row_pbytes..(r0 + pr) * row_pbytes];
            page_buf[..pr * row_pbytes].copy_from_slice(p_src);
            if let Some(kb) = kpe_bytes_opt {
                let k_src = &kb[r0 * row_kbytes..(r0 + pr) * row_kbytes];
                page_buf[pr * row_pbytes..].copy_from_slice(k_src);
            }
            store
                .write_page(self.session_id, self.group_idx, base_page + (pi as u32), &page_buf)
                .map_err(Exception::custom)?;
        }

        let rem_a = self.tier_a_rows - n_rows;
        self.tier_a_packed = if rem_a > 0 {
            Some(packed.index((n_rows..self.tier_a_rows, ..)).contiguous()?)
        } else {
            None
        };
        if self.kpe_dim > 0 {
            if let Some(kp) = self.tier_a_kpe.take() {
                self.tier_a_kpe = if rem_a > 0 {
                    Some(kp.index((n_rows..self.tier_a_rows, ..)).contiguous()?)
                } else {
                    None
                };
            }
        }
        self.nvme_rows += n_rows;
        self.tier_a_rows = rem_a;
        Ok(n_rows)
    }

    /// Gathers ONLY the selected rows for `topk [Q, K]` int32 into a compact contiguous BF16
    /// scratch buffer `(kv_scratch [M, dim], optional kpe_scratch [M, kpe_dim], remapped_topk [Q, K])`.
    ///
    /// - **Tier A only (`nvme_rows == 0`)**: runs ONE fused Metal kernel with **ZERO CPU sync**!
    /// - **Tier B active (`nvme_rows > 0`)**: runs deduplicated [`ActiveGatherPlan`] pulling cold
    ///   pages via `HotPageCache` + parallel `CpuIoPool` `pread`s and unpacking only unique rows.
    pub fn gather_sparse(
        &self,
        topk: &Array,
        q_positions: Option<&[i32]>,
    ) -> Result<(Array, Option<Array>, Array), Exception> {
        let tsh = topk.shape();
        let (q, k) = (tsh[0], tsh[1]);
        if self.nvme_rows == 0 {
            // Wide prompt chunks (q > 1 && q * k > used) without external causal remasking:
            // unpacking the `used` unique rows once on GPU (ZERO CPU sync) is both strictly
            // smaller and faster than expanding `q * k` duplicate scratch rows.
            let total_slots = (q as usize).saturating_mul(k as usize);
            if q > 1 && q_positions.is_none() && self.used > 0 && total_slots > (self.used as usize) {
                let full_kv = match self.materialize_bf16()? {
                    Some(a) => a,
                    None => mlx_rs::ops::zeros_dtype(&[0, self.dim], Dtype::Bfloat16)?,
                };
                let full_kpe = if self.kpe_dim > 0 {
                    Some(self.materialize_kpe_bf16()?)
                } else {
                    None
                };
                ACTIVE_KV_TELEMETRY
                    .tier_a_gathers
                    .fetch_add(1, Ordering::Relaxed);
                return Ok((full_kv, full_kpe, topk.clone()));
            }
            // Fast Tier-A pure-GPU path (zero host-device synchronization!)
            let packed_ref = match &self.tier_a_packed {
                Some(p) if self.tier_a_rows > 0 => p.clone(),
                _ => mlx_rs::ops::zeros_dtype(&[1, self.packed_row_bytes() as i32], Dtype::Uint8)?,
            };
            let tail_ref = match &self.hot_tail {
                Some(t) if self.used > self.tier_a_rows => t.clone(),
                _ => mlx_rs::ops::zeros_dtype(&[1, self.dim], Dtype::Bfloat16)?,
            };
            let (kv_sc, remapped) = with_active_kv_kernels(|ker| {
                ker.sparse_gather_hybrid(
                    &packed_ref,
                    &tail_ref,
                    topk,
                    self.tier_a_rows,
                    self.used,
                    self.dim,
                )
            })?;
            let kpe_sc = if self.kpe_dim > 0 {
                let all_kpe = self.materialize_kpe_bf16()?;
                let safe = mlx_rs::ops::maximum(topk, &Array::from_int(0))?
                    .reshape(&[q * k])?;
                Some(all_kpe.take_axis(&safe, 0)?)
            } else {
                None
            };
            return Ok((kv_sc, kpe_sc, remapped));
        }

        // Tier B active: evaluate compact topk [Q, K] int32 -> deduplicated ActiveGatherPlan -> CPU I/O
        let t0 = Instant::now();
        let topk_i32 = if topk.dtype() == Dtype::Int32 {
            topk.clone()
        } else {
            topk.as_dtype(Dtype::Int32)?
        };
        let topk_c = if topk_i32.is_contiguous() { topk_i32 } else { topk_i32.contiguous()? };
        topk_c.eval()?;
        let topk_slice: Vec<i32> = unsafe {
            let ptr = mlx_sys::mlx_array_data_int32(topk_c.as_ptr());
            std::slice::from_raw_parts(ptr, (q * k) as usize).to_vec()
        };

        let plan = build_active_gather_plan(
            &topk_slice,
            q as usize,
            k as usize,
            q_positions,
            self.used as usize,
            self.nvme_rows as usize,
            self.tier_a_rows as usize,
            self.page_rows as usize,
            true,
        );
        let n_uniq = plan.total_unique.max(1);
        let dim = self.dim as usize;
        let kpe_dim = self.kpe_dim as usize;
        let mut out_kv_u16 = vec![0u16; n_uniq * dim];
        let mut out_kpe_u16 = if kpe_dim > 0 {
            vec![0u16; n_uniq * kpe_dim]
        } else {
            Vec::new()
        };

        // 1. Tier B NVMe / HotPageCache gathers (parallel CPU I/O)
        if !plan.tier_b_unique_pages.is_empty() {
            let store = self
                .nvme_store
                .as_ref()
                .ok_or_else(|| Exception::custom("Tier B rows present without PagedNvmeKvStore"))?;
            let page_u32: Vec<u32> = plan.tier_b_unique_pages.iter().map(|&p| p as u32).collect();
            let pages = store
                .read_pages_batch(self.session_id, self.group_idx, &page_u32)
                .map_err(Exception::custom)?;
            let row_pbytes = self.packed_row_bytes();
            let pr = self.page_rows as usize;
            let kpe_off = pr * row_pbytes;
            let row_kbytes = kpe_dim * 2;
            for &(p_idx, p_row, dst_row) in &plan.tier_b_gathers {
                if let Some(pbuf) = pages.get(&(p_idx as u32)) {
                    let src_p = &pbuf[p_row * row_pbytes..(p_row + 1) * row_pbytes];
                    unpack_nvfp4_bf16_rows(src_p, &mut out_kv_u16[dst_row * dim..(dst_row + 1) * dim]);
                    if kpe_dim > 0 {
                        let ksrc = &pbuf[kpe_off + p_row * row_kbytes..kpe_off + (p_row + 1) * row_kbytes];
                        let dst_k = &mut out_kpe_u16[dst_row * kpe_dim..(dst_row + 1) * kpe_dim];
                        for (di, ch) in ksrc.chunks_exact(2).enumerate() {
                            dst_k[di] = u16::from_le_bytes([ch[0], ch[1]]);
                        }
                    }
                }
            }
        }

        // 2. Tier A packed NVFP4 RAM gathers (zero-copy unified-memory read on CPU)
        if !plan.tier_a_gathers.is_empty() {
            if let Some(p_arr) = &self.tier_a_packed {
                let p_c = if p_arr.is_contiguous() { p_arr.clone() } else { p_arr.contiguous()? };
                p_c.eval()?;
                let row_pbytes = self.packed_row_bytes();
                let p_slice: &[u8] = unsafe {
                    let ptr = mlx_sys::mlx_array_data_uint8(p_c.as_ptr());
                    std::slice::from_raw_parts(ptr, (self.tier_a_rows as usize) * row_pbytes)
                };
                for &(src_a, dst_row) in &plan.tier_a_gathers {
                    let src_p = &p_slice[src_a * row_pbytes..(src_a + 1) * row_pbytes];
                    unpack_nvfp4_bf16_rows(src_p, &mut out_kv_u16[dst_row * dim..(dst_row + 1) * dim]);
                }
            }
            if kpe_dim > 0 {
                if let Some(kp_arr) = &self.tier_a_kpe {
                    let k_c = if kp_arr.is_contiguous() { kp_arr.clone() } else { kp_arr.contiguous()? };
                    k_c.eval()?;
                    let k_slice: &[u16] = unsafe {
                        let ptr = mlx_sys::mlx_array_data_bfloat16(k_c.as_ptr()) as *const u16;
                        std::slice::from_raw_parts(ptr, (self.tier_a_rows as usize) * kpe_dim)
                    };
                    for &(src_a, dst_row) in &plan.tier_a_gathers {
                        out_kpe_u16[dst_row * kpe_dim..(dst_row + 1) * kpe_dim]
                            .copy_from_slice(&k_slice[src_a * kpe_dim..(src_a + 1) * kpe_dim]);
                    }
                }
            }
        }

        // 3. L1 hot BF16 tail copies
        if !plan.l1_copies.is_empty() {
            let tail_used = (self.used - self.cold_rows()) as usize;
            if let Some(t_arr) = &self.hot_tail {
                let t_c = t_arr.index((..tail_used as i32, ..)).contiguous()?;
                t_c.eval()?;
                let t_slice: &[u16] = unsafe {
                    let ptr = mlx_sys::mlx_array_data_bfloat16(t_c.as_ptr()) as *const u16;
                    std::slice::from_raw_parts(ptr, tail_used * dim)
                };
                for &(src_t, dst_row) in &plan.l1_copies {
                    out_kv_u16[dst_row * dim..(dst_row + 1) * dim]
                        .copy_from_slice(&t_slice[src_t * dim..(src_t + 1) * dim]);
                }
            }
            if kpe_dim > 0 {
                if let Some(tk_arr) = &self.hot_tail_kpe {
                    let tk_c = tk_arr.index((..tail_used as i32, ..)).contiguous()?;
                    tk_c.eval()?;
                    let tk_slice: &[u16] = unsafe {
                        let ptr = mlx_sys::mlx_array_data_bfloat16(tk_c.as_ptr()) as *const u16;
                        std::slice::from_raw_parts(ptr, tail_used * kpe_dim)
                    };
                    for &(src_t, dst_row) in &plan.l1_copies {
                        out_kpe_u16[dst_row * kpe_dim..(dst_row + 1) * kpe_dim]
                            .copy_from_slice(&tk_slice[src_t * kpe_dim..(src_t + 1) * kpe_dim]);
                    }
                }
            }
        }

        let kv_arr = unsafe {
            Array::from_raw_data(
                out_kv_u16.as_ptr() as *const c_void,
                &[n_uniq as i32, self.dim],
                Dtype::Bfloat16,
            )
        };
        let kpe_arr = if kpe_dim > 0 {
            Some(unsafe {
                Array::from_raw_data(
                    out_kpe_u16.as_ptr() as *const c_void,
                    &[n_uniq as i32, self.kpe_dim],
                    Dtype::Bfloat16,
                )
            })
        } else {
            None
        };
        let remapped = Array::from_slice(&plan.remapped_topk, &[q, k]);
        ACTIVE_KV_TELEMETRY
            .tier_b_gathers
            .fetch_add(1, Ordering::Relaxed);
        ACTIVE_KV_TELEMETRY
            .tier_b_gather_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok((kv_arr, kpe_arr, remapped))
    }

    /// Reconstructs the complete contiguous `[used, dim]` BF16 array across Tier B + Tier A + L1 tail.
    pub fn materialize_bf16(&self) -> Result<Option<Array>, Exception> {
        if self.used == 0 {
            return Ok(None);
        }
        let mut parts: Vec<Array> = Vec::new();
        if self.nvme_rows > 0 {
            let store = self
                .nvme_store
                .as_ref()
                .ok_or_else(|| Exception::custom("Tier B rows present without PagedNvmeKvStore"))?;
            let n_pages = (self.nvme_rows / self.page_rows) as u32;
            let page_ids: Vec<u32> = (0..n_pages).collect();
            let pages = store
                .read_pages_batch(self.session_id, self.group_idx, &page_ids)
                .map_err(Exception::custom)?;
            let dim = self.dim as usize;
            let pr = self.page_rows as usize;
            let row_pbytes = self.packed_row_bytes();
            let mut u16_buf = vec![0u16; (self.nvme_rows as usize) * dim];
            for pi in 0..n_pages {
                if let Some(pbuf) = pages.get(&pi) {
                    let r0 = (pi as usize) * pr;
                    unpack_nvfp4_bf16_rows(
                        &pbuf[..pr * row_pbytes],
                        &mut u16_buf[r0 * dim..(r0 + pr) * dim],
                    );
                }
            }
            let nvme_arr = unsafe {
                Array::from_raw_data(
                    u16_buf.as_ptr() as *const c_void,
                    &[self.nvme_rows, self.dim],
                    Dtype::Bfloat16,
                )
            };
            parts.push(nvme_arr);
        }
        if self.tier_a_rows > 0 {
            if let Some(packed) = &self.tier_a_packed {
                let p_valid = packed.index((..self.tier_a_rows, ..));
                let unpacked = with_active_kv_kernels(|k| k.unpack_nvfp4(&p_valid, self.dim))?;
                parts.push(unpacked);
            }
        }
        let tail_used = self.used - self.cold_rows();
        if tail_used > 0 {
            if let Some(t) = &self.hot_tail {
                parts.push(t.index((..tail_used, ..)));
            }
        }
        if parts.is_empty() {
            return Ok(None);
        }
        if parts.len() == 1 {
            return Ok(Some(parts.remove(0)));
        }
        let refs: Vec<&Array> = parts.iter().collect();
        Ok(Some(mlx_rs::ops::concatenate_axis(&refs, 0)?))
    }

    pub fn materialize_kpe_bf16(&self) -> Result<Array, Exception> {
        let mut parts: Vec<Array> = Vec::new();
        if self.nvme_rows > 0 {
            let store = self
                .nvme_store
                .as_ref()
                .ok_or_else(|| Exception::custom("Tier B rows present without PagedNvmeKvStore"))?;
            let n_pages = (self.nvme_rows / self.page_rows) as u32;
            let page_ids: Vec<u32> = (0..n_pages).collect();
            let pages = store
                .read_pages_batch(self.session_id, self.group_idx, &page_ids)
                .map_err(Exception::custom)?;
            let kdim = self.kpe_dim as usize;
            let pr = self.page_rows as usize;
            let kpe_off = pr * self.packed_row_bytes();
            let mut u16_buf = vec![0u16; (self.nvme_rows as usize) * kdim];
            for pi in 0..n_pages {
                if let Some(pbuf) = pages.get(&pi) {
                    let r0 = (pi as usize) * pr;
                    let ksrc = &pbuf[kpe_off..kpe_off + pr * kdim * 2];
                    for (i, ch) in ksrc.chunks_exact(2).enumerate() {
                        u16_buf[r0 * kdim + i] = u16::from_le_bytes([ch[0], ch[1]]);
                    }
                }
            }
            parts.push(unsafe {
                Array::from_raw_data(
                    u16_buf.as_ptr() as *const c_void,
                    &[self.nvme_rows, self.kpe_dim],
                    Dtype::Bfloat16,
                )
            });
        }
        if self.tier_a_rows > 0 {
            if let Some(kp) = &self.tier_a_kpe {
                parts.push(kp.index((..self.tier_a_rows, ..)));
            }
        }
        let tail_used = self.used - self.cold_rows();
        if tail_used > 0 {
            if let Some(tk) = &self.hot_tail_kpe {
                parts.push(tk.index((..tail_used, ..)));
            }
        }
        if parts.is_empty() {
            return mlx_rs::ops::zeros_dtype(&[0, self.kpe_dim], Dtype::Bfloat16);
        }
        if parts.len() == 1 {
            return Ok(parts.remove(0));
        }
        let refs: Vec<&Array> = parts.iter().collect();
        mlx_rs::ops::concatenate_axis(&refs, 0)
    }
}

fn append_rows_buf(
    buf: Option<Array>,
    used: i32,
    x: &Array,
    width: i32,
) -> Result<Array, Exception> {
    let m = x.shape()[0];
    let end = used + m;
    let fits = buf
        .as_ref()
        .is_some_and(|b| b.shape()[0] >= end && b.shape()[1] == width && b.dtype() == x.dtype());
    let base = if fits {
        buf.unwrap()
    } else {
        let cap = buf.as_ref().map_or(0, |b| b.shape()[0]);
        let new_cap = ((cap + cap / 4).max(end).max(256) + 255) / 256 * 256;
        let mut z = mlx_rs::ops::zeros_dtype(&[new_cap, width], x.dtype())?;
        if used > 0 {
            if let Some(old) = buf {
                let valid = old.index((..used, ..));
                z = slice_rows_2d(&z, &valid, 0)?;
            }
        }
        z
    };
    slice_rows_2d(&base, x, used)
}

fn slice_rows_2d(buf: &Array, x: &Array, at: i32) -> Result<Array, Exception> {
    let (m, w) = (x.shape()[0], x.shape()[1]);
    let (start, stop, strides) = ([at, 0], [at + m, w], [1i32, 1]);
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        if mlx_sys::mlx_slice_update(
            &mut res,
            buf.as_ptr(),
            x.as_ptr(),
            start.as_ptr(),
            2,
            stop.as_ptr(),
            2,
            strides.as_ptr(),
            2,
            stream.as_ptr(),
        ) != 0
        {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("ominix-ops: slice_rows_2d failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

// ============================================================================
// 7. Comprehensive Unit & Hardware-Equivalence Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_nvfp4_quantized_bf16(rows: usize, dim: usize, seed: u64) -> Vec<u16> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut raw = Vec::with_capacity(rows * dim);
        for _ in 0..(rows * dim) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((state >> 40) as i32 - (1 << 23)) as f32) / ((1 << 22) as f32) * 3.5;
            raw.push(f32_to_bf16_bits(f));
        }
        // Snap once to NVFP4 grid (matching DS4F's forward `quantize_activation_fp4(..., 16, true)`)
        let mut packed = Vec::new();
        pack_nvfp4_bf16_rows(&raw, &mut packed);
        let mut snapped = vec![0u16; rows * dim];
        unpack_nvfp4_bf16_rows(&packed, &mut snapped);
        snapped
    }

    #[test]
    fn cpu_nvfp4_roundtrip_is_zero_bit_diff() {
        let snapped = synthetic_nvfp4_quantized_bf16(64, 512, 42);
        let mut packed = Vec::new();
        pack_nvfp4_bf16_rows(&snapped, &mut packed);
        assert_eq!(packed.len(), 64 * NVFP4_ROW_BYTES_512);
        let mut decoded = vec![0u16; snapped.len()];
        unpack_nvfp4_bf16_rows(&packed, &mut decoded);
        assert_eq!(snapped, decoded, "NVFP4 gs=16 roundtrip must be 0-bit-diff");
    }

    #[test]
    fn build_active_gather_plan_dedups_hybrid_tiers_and_handles_verbatim_boundary() {
        // 640 rows total: [0..256) in Tier B NVMe (16 pages of 16), [256..512) in Tier A, [512..640) in L1
        let topk_k = 8usize;
        let mut topk = vec![-1i32; 2 * topk_k];
        // Query 0 (pos=600): row 10 (Tier B p=0,r=10), row 300 (Tier A r=44), row 620 (future > 600 masked!), row 300 (dup)
        topk[0] = 10;
        topk[1] = 300;
        topk[2] = 620;
        topk[3] = 300;
        // Query 1 (pos=601): row 300 (shared Tier A), row 550 (L1 tail r=38), row 10 (shared Tier B), row 200 (Tier B p=12,r=8)
        topk[topk_k] = 300;
        topk[topk_k + 1] = 550;
        topk[topk_k + 2] = 10;
        topk[topk_k + 3] = 200;

        let plan = build_active_gather_plan(
            &topk,
            2,
            topk_k,
            Some(&[600, 601]),
            640,
            256,
            256,
            16,
            false,
        );
        assert!(!plan.is_verbatim);
        assert_eq!(plan.total_unique, 4);
        assert_eq!(plan.tier_b_gathers, vec![(0, 10, 0), (12, 8, 3)]);
        assert_eq!(plan.tier_b_unique_pages, vec![0, 12]);
        assert_eq!(plan.tier_a_gathers, vec![(44, 1)]);
        assert_eq!(plan.l1_copies, vec![(38, 2)]);
        assert_eq!(plan.remapped_topk[0], 0);
        assert_eq!(plan.remapped_topk[1], 1);
        assert_eq!(plan.remapped_topk[2], -1); // future masked!
        assert_eq!(plan.remapped_topk[3], 1);  // deduped!
        assert_eq!(plan.remapped_topk[topk_k], 1);
        assert_eq!(plan.remapped_topk[topk_k + 1], 2);
        assert_eq!(plan.remapped_topk[topk_k + 2], 0);
        assert_eq!(plan.remapped_topk[topk_k + 3], 3);

        // Verbatim boundary-straddling prefill (min_pos = 0 <= topk_k)
        let vplan = build_active_gather_plan(&topk, 2, topk_k, Some(&[0, 12]), 14, 0, 8, 16, false);
        assert!(vplan.is_verbatim);
        assert_eq!(vplan.total_unique, 14);
        assert_eq!(vplan.tier_a_gathers.len(), 8);
        assert_eq!(vplan.l1_copies.len(), 6);
    }

    #[test]
    fn metal_tier_a_and_tier_b_nvme_gather_match_bf16_zero_bit_diff() {
        let dir = std::env::temp_dir().join(format!(
            "ominix_active_kv_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = PagedNvmeKvStore::new(&dir, 64 << 20, 4 << 20, 4).unwrap();

        let total_rows = 256usize;
        let dim = 512usize;
        let snapped = synthetic_nvfp4_quantized_bf16(total_rows, dim, 777);
        let ref_arr = unsafe {
            Array::from_raw_data(
                snapped.as_ptr() as *const c_void,
                &[total_rows as i32, dim as i32],
                Dtype::Bfloat16,
            )
        };
        ref_arr.eval().unwrap();

        let mut tiered = ActiveTieredRows::new(dim as i32, 0, 0, Some(Arc::clone(&store)));
        tiered.append(&ref_arr, None).unwrap();

        // Spill [0..192) to Tier A NVFP4 RAM, leaving [192..256) in L1 hot tail
        let spilled_a = tiered.maybe_spill_to_tier_a(64, 64).unwrap();
        assert_eq!(spilled_a, 192);
        assert_eq!(tiered.tier_a_rows, 192);
        assert_eq!(tiered.nvme_rows, 0);

        // Query across Tier A + L1 tail + masked (-1) via single-launch Metal kernel
        let topk_vals: Vec<i32> = vec![
            0, 15, 64, 191, 192, 220, 255, -1,
            3, 100, 191, 193, 254, 0, -1, -1,
        ];
        let topk = Array::from_slice(&topk_vals, &[2, 8]);
        let (g_a, _, rem_a) = tiered.gather_sparse(&topk, None).unwrap();
        mlx_rs::transforms::eval([&g_a, &rem_a]).unwrap();
        let g_a_u16: &[u16] = unsafe {
            let ptr = mlx_sys::mlx_array_data_bfloat16(g_a.as_ptr()) as *const u16;
            std::slice::from_raw_parts(ptr, 16 * dim)
        };
        for (slot, &idx) in topk_vals.iter().enumerate() {
            let got = &g_a_u16[slot * dim..(slot + 1) * dim];
            if idx < 0 {
                assert!(got.iter().all(|&b| b == 0), "masked slot {slot} must be zero");
            } else {
                let expected = &snapped[(idx as usize) * dim..((idx as usize) + 1) * dim];
                assert_eq!(got, expected, "Tier A Metal gather mismatch at slot {slot} idx {idx}");
            }
        }

        // Now spill [0..128) from Tier A into Tier B Paged NVMe!
        let spilled_b = tiered.spill_tier_a_to_nvme(64).unwrap();
        assert_eq!(spilled_b, 128);
        assert_eq!(tiered.nvme_rows, 128);
        assert_eq!(tiered.tier_a_rows, 64);

        // Evict hot cache to force true NVMe F_NOCACHE pread!
        store.hot_cache().evict_session(tiered.session_id);

        let (g_b, _, rem_b) = tiered.gather_sparse(&topk, Some(&[255, 255])).unwrap();
        mlx_rs::transforms::eval([&g_b, &rem_b]).unwrap();
        let rem_slice: &[i32] = unsafe {
            let ptr = mlx_sys::mlx_array_data_int32(rem_b.as_ptr());
            std::slice::from_raw_parts(ptr, 16)
        };
        let n_uniq = g_b.shape()[0] as usize;
        let g_b_u16: &[u16] = unsafe {
            let ptr = mlx_sys::mlx_array_data_bfloat16(g_b.as_ptr()) as *const u16;
            std::slice::from_raw_parts(ptr, n_uniq * dim)
        };
        for (slot, &idx) in topk_vals.iter().enumerate() {
            let loc = rem_slice[slot];
            if idx < 0 {
                assert_eq!(loc, -1);
            } else {
                assert!(loc >= 0 && (loc as usize) < n_uniq);
                let got = &g_b_u16[(loc as usize) * dim..((loc as usize) + 1) * dim];
                let expected = &snapped[(idx as usize) * dim..((idx as usize) + 1) * dim];
                assert_eq!(got, expected, "Tier B NVMe+TierA+L1 gather mismatch at slot {slot} idx {idx}");
            }
        }

        // Full materialize_bf16 roundtrip check across Tier B + Tier A + L1!
        let full = tiered.materialize_bf16().unwrap().unwrap();
        full.eval().unwrap();
        let full_u16: &[u16] = unsafe {
            let ptr = mlx_sys::mlx_array_data_bfloat16(full.as_ptr()) as *const u16;
            std::slice::from_raw_parts(ptr, total_rows * dim)
        };
        assert_eq!(full_u16, snapped.as_slice(), "full 3-tier materialize_bf16 must be 0-bit-diff");

        store.release_session(tiered.session_id);
        let _ = fs::remove_dir_all(&dir);
    }
}
