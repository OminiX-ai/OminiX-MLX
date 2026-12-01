// SPDX-License-Identifier: Apache-2.0
//! The sorted gathered quantized product on the matrix units (M5 and newer) for a prompt's expert rows: oMLX's
//! `m5_gather_qmm_nax` (jundot/omlx, Apache-2.0) as mlx-serve 26.11.3 ships it (`sdk/blocks/moe/gather_qmm_nax.zig`,
//! `kernels/moe/gather_qmm_nax*.metal`, copied unchanged): a scan of the sorted expert ids into row tiles, then each
//! tile's product with its expert's rows. The plain sorted variant only (no row map, no paired SwiGLU): the caller
//! copies the rows in expert order first.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = include_str!("kernels/gather_qmm_nax_header.metal");
const MAPPED_HEADER: &str = include_str!("kernels/gather_qmm_nax_mapped_header.metal");

/// The row-map product (`sorted_mapped`, mlx-serve's `sortedGatherMappedPrompt`, Codex's lead 2026-11-30): 0 off, 1 on,
/// 2 not decided yet (read on first use: ON unless `DSV41_MOE_MAPPED=0`, since e15); the server's `moe_mapped` switch.
/// Exact (0 values differ from the copied rows' product at every plan); live on e14 (2026-12-01): cold reads -1.2% at
/// ~72K tokens and -1.8% at ~202K.
pub static MOE_MAPPED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn moe_mapped() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match MOE_MAPPED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MOE_MAPPED").map(|v| v != "0").unwrap_or(true);
            MOE_MAPPED.store(on as u8, Relaxed);
            on
        }
    }
}

/// The tile configuration (mlx-serve's `plan` for an unpaired call): schedule (db: double-buffered weights), row
/// tile, contraction tile, the grid's column groups and the threadgroup padding.
#[derive(Clone, Copy, Debug)]
struct Plan {
    db: bool,
    bm: i32,
    bk: i32,
    gx: i32,
    pad: i32,
}

fn plan(rows: i32, experts: i32, k: i32, n: i32) -> Plan {
    if k % 64 != 0 || n % 64 != 0 {
        return Plan { db: false, bm: 64, bk: 64, gx: 0, pad: 0 };
    }
    let per_expert = rows / experts.max(1);
    if per_expert < 4 {
        return Plan { db: true, bm: 32, bk: 64, gx: 0, pad: 0 };
    }
    if per_expert < 36 || (k < 1024 && per_expert < 120) {
        return Plan { db: true, bm: 64, bk: 64, gx: 0, pad: 0 };
    }
    if k >= 1024 && per_expert < 48 {
        return Plan { db: true, bm: 64, bk: 64, gx: 32, pad: 0 };
    }
    // (an unpaired call never takes the seg 128 rung)
    Plan { db: true, bm: 96, bk: 64, gx: 32, pad: 0 }
}

pub struct GatherNax {
    scan: MetalKernel,
    mm: MetalKernel,
    /// The row-map variant (mlx-serve's `msv_gqmm_affine_map`): each tile's rows loaded through the map from the
    /// original token rows, so the caller's copy of the rows in expert order goes.
    map: MetalKernel,
    /// An MXFP4 bank has no biases; the kernel still binds the slot (16 elements: MLX binds fewer in `constant`).
    no_bias: Array,
}

impl GatherNax {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            scan: MetalKernel::new("msv_gqmm_tile_scan", &["idx", "params"], &["tiles", "tile_count"], include_str!("kernels/gather_qmm_nax_scan.metal"), HEADER)?,
            mm: MetalKernel::new("msv_gqmm_affine", &["x", "w", "scales", "biases", "tiles", "tile_count", "params"], &["y"], include_str!("kernels/gather_qmm_nax.metal"), HEADER)?,
            map: MetalKernel::new(
                "msv_gqmm_affine_map",
                &["x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap"],
                &["y"],
                include_str!("kernels/gather_qmm_nax_mapped.metal"),
                &format!("{HEADER}\n{MAPPED_HEADER}"),
            )?,
            no_bias: Array::from_slice(&[0.0f32; 16], &[16]).as_dtype(Dtype::Bfloat16)?,
        })
    }

    /// `y` [m, 1, n] bf16 = the rows `x` [m, 1, k] (bf16, in expert order) times expert `idx[i]`'s rows of the
    /// MXFP4 bank `w` [e, n, k / 8] (scales [e, n, k / group], uint8, e8m0). None where the kernel does not serve
    /// the call (mlx-serve's `supported`).
    pub fn sorted(&self, x: &Array, w: &Array, scales: &Array, idx: &Array, group: i32) -> Result<Option<Array>, Exception> {
        let (xs, ws, ss) = (x.shape().to_vec(), w.shape().to_vec(), scales.shape().to_vec());
        if xs.len() != 3 || ws.len() != 3 || ss.len() != 3 || idx.ndim() != 1 || x.dtype() != Dtype::Bfloat16 || w.dtype() != Dtype::Uint32 || scales.dtype() != Dtype::Uint8 {
            return Ok(None);
        }
        let (m, k, e, n) = (xs[0], xs[2], ws[0], ws[1]);
        let bits = 4;
        if xs[1] != 1 || k % 32 != 0 || k % group != 0 || (group != 32 && group != 16) || e > 2048 || n % 32 != 0 || ws[2] * 32 != k * bits || m < 16 || idx.shape()[0] != m || ss != [e, n, k / group] {
            return Ok(None);
        }
        let idx = if idx.dtype() == Dtype::Uint32 { idx.clone() } else { idx.as_dtype(Dtype::Uint32)? };
        let p = plan(m, e, k, n);
        // the tile scan: each expert's run of rows cut into row tiles
        let max_tiles = (m + p.bm - 1) / p.bm + e.min(m);
        let params = Array::from_slice(&[m, e, max_tiles], &[3]);
        let t = self.scan.apply(
            &[&idx, &params],
            &Launch { outputs: &[(&[max_tiles * 4], Dtype::Uint32), (&[1], Dtype::Uint32)], grid: [1024, 1, 1], threadgroup: [1024, 1, 1], ints: &[("BM", p.bm), ("MAXE", 2048)], dtypes: &[], bools: &[] },
        )?;
        let cols = (n + 63) / 64;
        let (gx, gy) = if p.gx > 0 { (p.gx, (max_tiles + p.gx - 1) / p.gx * cols) } else { (cols, max_tiles) };
        let params = Array::from_slice(&[n, k], &[2]);
        let y = self.mm.apply(
            &[x, w, scales, &self.no_bias, &t[0], &t[1], &params],
            &Launch {
                outputs: &[(&[m, 1, n], Dtype::Bfloat16)],
                grid: [gx * 32, gy * 2, p.bm / 32],
                threadgroup: [32, 2, p.bm / 32],
                ints: &[("GS", group), ("BITS", bits), ("MX", 1), ("SCHED", p.db as i32), ("BM", p.bm), ("BK", p.bk), ("GX", p.gx), ("PAD", p.pad)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[("ALIGN_N", n % 64 == 0), ("ALIGN_K", k % p.bk == 0)],
            },
        )?;
        Ok(Some(y[0].clone()))
    }

    /// `sorted` with the rows loaded through `rmap` (uint32 [m]: the token row of each sorted entry) from the original
    /// token rows `x` ([t, 1, k] or [t, k], bf16), so no copy of the rows in expert order is made first (mlx-serve's
    /// `sortedGatherMappedPrompt`). Same tiles, plan and launch shape as `sorted`; `EPI` 0 (no paired epilogue).
    pub fn sorted_mapped(&self, x: &Array, rmap: &Array, w: &Array, scales: &Array, idx: &Array, group: i32) -> Result<Option<Array>, Exception> {
        let (xs, ws, ss) = (x.shape().to_vec(), w.shape().to_vec(), scales.shape().to_vec());
        if !(xs.len() == 2 || (xs.len() == 3 && xs[1] == 1)) || ws.len() != 3 || ss.len() != 3 || idx.ndim() != 1 || rmap.ndim() != 1 {
            return Ok(None);
        }
        if x.dtype() != Dtype::Bfloat16 || w.dtype() != Dtype::Uint32 || scales.dtype() != Dtype::Uint8 {
            return Ok(None);
        }
        let (m, k, e, n) = (idx.shape()[0], *xs.last().expect("k"), ws[0], ws[1]);
        let bits = 4;
        if k % 32 != 0 || k % group != 0 || (group != 32 && group != 16) || e > 2048 || n % 32 != 0 || ws[2] * 32 != k * bits || m < 16 || rmap.shape()[0] != m || ss != [e, n, k / group] {
            return Ok(None);
        }
        let idx = if idx.dtype() == Dtype::Uint32 { idx.clone() } else { idx.as_dtype(Dtype::Uint32)? };
        let rmap = if rmap.dtype() == Dtype::Uint32 { rmap.clone() } else { rmap.as_dtype(Dtype::Uint32)? };
        let x3 = if xs.len() == 3 { x.clone() } else { x.reshape(&[xs[0], 1, k])? };
        let p = plan(m, e, k, n);
        let max_tiles = (m + p.bm - 1) / p.bm + e.min(m);
        let params = Array::from_slice(&[m, e, max_tiles], &[3]);
        let t = self.scan.apply(
            &[&idx, &params],
            &Launch { outputs: &[(&[max_tiles * 4], Dtype::Uint32), (&[1], Dtype::Uint32)], grid: [1024, 1, 1], threadgroup: [1024, 1, 1], ints: &[("BM", p.bm), ("MAXE", 2048)], dtypes: &[], bools: &[] },
        )?;
        let cols = (n + 63) / 64;
        let (gx, gy) = if p.gx > 0 { (p.gx, (max_tiles + p.gx - 1) / p.gx * cols) } else { (cols, max_tiles) };
        let params = Array::from_slice(&[n, k, 0], &[3]);
        let y = self.map.apply(
            &[&x3, w, scales, &self.no_bias, w, scales, &self.no_bias, &t[0], &t[1], &params, &self.no_bias, &rmap],
            &Launch {
                outputs: &[(&[m, 1, n], Dtype::Bfloat16)],
                grid: [gx * 32, gy * 2, p.bm / 32],
                threadgroup: [32, 2, p.bm / 32],
                ints: &[("GS", group), ("BITS", bits), ("MX", 1), ("SCHED", p.db as i32), ("BM", p.bm), ("BK", p.bk), ("GX", p.gx), ("PAD", p.pad), ("EPI", 0)],
                dtypes: &[("T", Dtype::Bfloat16)],
                bools: &[("ALIGN_N", n % 64 == 0), ("ALIGN_K", k % p.bk == 0)],
            },
        )?;
        Ok(Some(y[0].clone()))
    }
}
