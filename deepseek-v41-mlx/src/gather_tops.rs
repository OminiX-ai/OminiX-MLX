//! Native scaled MXFP4 on the M5 matrix units (Metal TensorOps, macOS 27) for a prompt's expert rows in expert order:
//! the same tile scan as `gather_nax` (oMLX's, rows cut into tiles of one expert), then for each (row tile, column
//! block) one `matmul2d` of the tile's rows (fp16) against its expert's MXFP4 rows given to the hardware as a
//! block-scaled tensor (E2M1 values, an E8M0 scale per 32 along K), so the weights are never unpacked by the lanes.
//! A lab path for prompt reads (`DSV41_MOE_TOPS=1` or the server's `moe_tops` switch; off by default): the rows are
//! fp16 here (the SDK pairs E2M1 with half, not bfloat), so results are not bit-identical to the bf16 matrix-unit path.
//! Facts it rests on (2026-11-30, `--tensorops-check`): a scaled operand must be the transposed right one (the bank's
//! [n, k] rows as stored), its data and scale handles are byte pointers, and MLX's MXFP4 packing is read as is.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

/// Rows a tile (the scan's tile height), columns a threadgroup block, simdgroups a threadgroup: 64 / 64 / 4, or
/// `DSV41_TOPS_TILE=bm,tn,sg` (a lab switch; bm x tn floats of threadgroup memory must fit 32 KB).
fn tile() -> (i32, i32, i32) {
    static T: std::sync::OnceLock<(i32, i32, i32)> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let v: Vec<i32> = std::env::var("DSV41_TOPS_TILE").ok().map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect()).unwrap_or_default();
        if v.len() == 3 && v[0] * v[1] * 4 <= 32768 { (v[0], v[1], v[2]) } else { (64, 64, 4) }
    })
}

/// 0 off, 1 on, 2 not decided yet (`DSV41_MOE_TOPS` read on first use).
pub static MOE_TOPS: AtomicU8 = AtomicU8::new(2);

pub fn moe_tops() -> bool {
    match MOE_TOPS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_MOE_TOPS").map(|v| v == "1").unwrap_or(false);
            MOE_TOPS.store(on as u8, Relaxed);
            on
        }
    }
}

const SCAN_HEADER: &str = include_str!("kernels/gather_qmm_nax_header.metal");
const MM_HEADER: &str = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
const MM_SOURCE: &str = r"
const uint c = threadgroup_position_in_grid.x;
const uint t = threadgroup_position_in_grid.y;
if (t >= tile_count[0]) return;
const uint4 d = ((const device uint4*)tiles)[t];
const int r0 = int(d.x), e = int(d.y), rc = int(d.z);
using scales_plane = metal::tensor_blockwise<metal::tensor_plane_scales, device metal::metal_fp8_ue8m0_format, 32, 1>;
using w_tensor = metal::tensor<device metal::metal_fp4_e2m1_format, metal::dextents<int, 2>, metal::tensor_inline, scales_plane>;
using x_tensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
using y_tensor = metal::tensor<threadgroup float, metal::dextents<int, 2>, metal::tensor_inline>;
threadgroup float ys[BM * TN];
w_tensor W((device uchar*)w + size_t(e) * N * (K / 2), metal::dextents<int, 2>(K, N), metal::array<int, 2>({1, K}), scales_plane((device uchar*)scales + size_t(e) * N * (K / 32)));
x_tensor X((device half*)x + size_t(r0) * K, metal::dextents<int, 2>(K, BM), metal::array<int, 2>({1, K}));
y_tensor Y(ys, metal::dextents<int, 2>(TN, BM), metal::array<int, 2>({1, TN}));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(BM, TN, mpp::tensor_ops::dynamic_length_v<int>, false, true);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<SG>> op;
auto tX = X.slice(0, 0);
auto tW = W.slice(0, int(c) * TN);
auto tY = Y.slice(0, 0);
op.run(tX, tW, tY);
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
for (uint i = thread_index_in_threadgroup; i < uint(rc) * uint(TN); i += uint(32 * SG)) {
  const uint r = i / uint(TN), col = i % uint(TN);
  y[size_t(r0 + int(r)) * N + c * TN + col] = static_cast<bfloat16_t>(ys[r * TN + col]);
}
";

pub struct GatherTops {
    scan: MetalKernel,
    mm: MetalKernel,
}

impl GatherTops {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            scan: MetalKernel::new("msv_gqmm_tile_scan", &["idx", "params"], &["tiles", "tile_count"], include_str!("kernels/gather_qmm_nax_scan.metal"), SCAN_HEADER)?,
            mm: MetalKernel::new("dsv41_gqmm_tops", &["x", "w", "scales", "tiles", "tile_count"], &["y"], MM_SOURCE, MM_HEADER)?,
        })
    }

    /// `y` [m, 1, n] bf16 = the rows `x` [m, 1, k] (bf16, in expert order) times expert `idx[i]`'s rows of the MXFP4
    /// bank `w` [e, n, k / 8] (scales [e, n, k / 32], uint8, E8M0), as `GatherNax::sorted`. None where it does not
    /// serve the call.
    pub fn sorted(&self, x: &Array, w: &Array, scales: &Array, idx: &Array, group: i32) -> Result<Option<Array>, Exception> {
        let (xs, ws, ss) = (x.shape().to_vec(), w.shape().to_vec(), scales.shape().to_vec());
        if xs.len() != 3 || ws.len() != 3 || ss.len() != 3 || idx.ndim() != 1 || x.dtype() != Dtype::Bfloat16 || w.dtype() != Dtype::Uint32 || scales.dtype() != Dtype::Uint8 {
            return Ok(None);
        }
        let (m, k, e, n) = (xs[0], xs[2], ws[0], ws[1]);
        let (bm, tn, sg) = tile();
        if group != 32 || xs[1] != 1 || k % 64 != 0 || n % tn != 0 || e > 2048 || ws[2] * 8 != k || ss != [e, n, k / 32] || m < 16 || idx.shape()[0] != m {
            return Ok(None);
        }
        let idx = if idx.dtype() == Dtype::Uint32 { idx.clone() } else { idx.as_dtype(Dtype::Uint32)? };
        let max_tiles = (m + bm - 1) / bm + e.min(m);
        let params = Array::from_slice(&[m, e, max_tiles], &[3]);
        let t = self.scan.apply(
            &[&idx, &params],
            &Launch { outputs: &[(&[max_tiles * 4], Dtype::Uint32), (&[1], Dtype::Uint32)], grid: [1024, 1, 1], threadgroup: [1024, 1, 1], ints: &[("BM", bm), ("MAXE", 2048)], dtypes: &[], bools: &[] },
        )?;
        // the rows as fp16, with a tile's worth of zero rows after them so every tile reads inside the buffer
        let xh = mlx_rs::ops::concatenate_axis(&[x.reshape(&[m, k])?.as_dtype(Dtype::Float16)?, Array::zeros::<f32>(&[bm, k])?.as_dtype(Dtype::Float16)?], 0)?;
        let y = self.mm.apply(
            &[&xh, w, scales, &t[0], &t[1]],
            &Launch {
                outputs: &[(&[m, 1, n], Dtype::Bfloat16)],
                grid: [n / tn * 32 * sg, max_tiles, 1],
                threadgroup: [32 * sg, 1, 1],
                ints: &[("BM", bm), ("TN", tn), ("N", n), ("K", k), ("SG", sg)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(Some(y[0].clone()))
    }
}
