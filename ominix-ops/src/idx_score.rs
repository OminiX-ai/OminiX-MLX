//! Shared Metal 4 NAX 32-head x 128-dim Sparse / Lightning Indexer scorer.
//!
//! Unifies the identical `dec_idx_score.metal` + `dec_idx_score_shared.metal` + `mpp_tensor_ops.metal`
//! NAX kernels previously duplicated across `deepseek-v41-mlx` and `glm53-mlx`:
//! - Single-row / standard NAX scorer (`GATHER=0`)
//! - Multi-row threadgroup-shared NAX scorer (`dec_idx_score_shared`, 3-4x less key DRAM traffic)
//! - Candidate-block gathered NAX scorer (`GATHER=1`, for DeepSeek k4 block-candidate path)

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = concat!("#define GATHER 0\n", include_str!("../metal/mpp_tensor_ops.metal"));
const GATHER_HEADER: &str =
    concat!("#define GATHER 1\n", include_str!("../metal/mpp_tensor_ops.metal"));
const SHARED_HEADER: &str = include_str!("../metal/mpp_tensor_ops.metal");

pub const IDX_HEADS: i32 = 32;
pub const IDX_CHANNELS: i32 = 128;
const SG_PER_TG: i32 = 4;
pub const IDX_MAX_TILE_ROWS: i32 = 16;

/// Shared Metal 4 NAX 32-head Sparse Indexer kernel bundle.
pub struct SparseIdxScore {
    single: MetalKernel,
    shared: MetalKernel,
    gather: MetalKernel,
}

impl SparseIdxScore {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            single: MetalKernel::new(
                "ominix_dec_idx_score",
                &["q", "keys", "w", "meta", "wsc"],
                &["scores"],
                include_str!("../metal/dec_idx_score.metal"),
                HEADER,
            )?,
            shared: MetalKernel::new(
                "ominix_dec_idx_score_shared",
                &["q", "keys", "w", "meta", "wsc"],
                &["scores"],
                include_str!("../metal/dec_idx_score_shared.metal"),
                SHARED_HEADER,
            )?,
            gather: MetalKernel::new(
                "ominix_dec_idx_gather",
                &["q", "keys", "w", "meta", "wsc", "cand"],
                &["scores"],
                include_str!("../metal/dec_idx_score.metal"),
                GATHER_HEADER,
            )?,
        })
    }

    /// Score queries `q [rows, 32, 128]` (F32/BF16) with head weights `w [rows, 32]` (BF16)
    /// against `keys [nkeys, 128]` (BF16) at causal positions `p0..p0+rows` with pooling `ratio`.
    ///
    /// - `tile_rows`: max rows per dispatch (`1..=16`, typically `16`).
    /// - `use_shared`: when `true` and `rows >= 2`, dispatches the multi-row TG-shared NAX kernel.
    /// Returns `Ok(None)` when shapes/dtypes are outside the 32x128 NAX fast path.
    pub fn scores(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
        ratio: i32,
        tile_rows: i32,
        use_shared: bool,
    ) -> Result<Option<Array>, Exception> {
        let rows = q.shape().first().copied().unwrap_or(0);
        let lim = tile_rows.clamp(1, IDX_MAX_TILE_ROWS);
        if rows > lim {
            let tiles = (rows + lim - 1) / lim;
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut lo = 0;
            for i in 0..tiles {
                let n = rows / tiles + i32::from(i < rows % tiles);
                match self.launch(
                    &q.index((lo..lo + n, .., ..)),
                    &w.index((lo..lo + n, ..)),
                    keys,
                    p0 + lo,
                    ratio,
                    None,
                    lim,
                    use_shared,
                )? {
                    Some(s) => parts.push(s),
                    None => return Ok(None),
                }
                lo += n;
            }
            let refs: Vec<&Array> = parts.iter().collect();
            return Ok(Some(mlx_rs::ops::concatenate_axis(&refs, 0)?));
        }
        self.launch(q, w, keys, p0, ratio, None, lim, use_shared)
    }

    /// Score `q` gathered strictly to candidate blocks `cand [rows, n]` (`int32`, `n` even; each
    /// entry selects an 8-key block, `-1` padded). Output shape `[rows, 8 * n]` F32.
    pub fn scores_gather(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
        ratio: i32,
        cand: &Array,
        max_rows: i32,
    ) -> Result<Option<Array>, Exception> {
        let cs = cand.shape();
        let rows = q.shape().first().copied().unwrap_or(0);
        if cand.dtype() != Dtype::Int32 || cs.len() != 2 || cs[0] != rows || cs[1] % 2 != 0 {
            return Ok(None);
        }
        self.launch(
            q,
            w,
            keys,
            p0,
            ratio,
            Some(cand),
            max_rows.clamp(1, IDX_MAX_TILE_ROWS),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
        ratio: i32,
        cand: Option<&Array>,
        max_rows: i32,
        use_shared: bool,
    ) -> Result<Option<Array>, Exception> {
        let (qs, ks, ws) = (q.shape(), keys.shape(), w.shape());
        let rows = qs.first().copied().unwrap_or(0);
        if !(1..=max_rows).contains(&rows)
            || ratio < 1
            || qs.len() != 3
            || qs[1] != IDX_HEADS
            || qs[2] != IDX_CHANNELS
            || ks.len() != 2
            || ks[1] != IDX_CHANNELS
            || ks[0] == 0
            || ws != [rows, IDX_HEADS]
        {
            return Ok(None);
        }
        if !matches!(q.dtype(), Dtype::Float32 | Dtype::Bfloat16) {
            return Ok(None);
        }

        let q = mlx_rs::ops::contiguous(q)?;
        let w = if w.dtype() == Dtype::Bfloat16 {
            mlx_rs::ops::contiguous(w)?
        } else {
            mlx_rs::ops::contiguous(&w.as_dtype(Dtype::Bfloat16)?)?
        };
        let keys = if keys.dtype() == Dtype::Bfloat16 {
            mlx_rs::ops::contiguous(keys)?
        } else {
            mlx_rs::ops::contiguous(&keys.as_dtype(Dtype::Bfloat16)?)?
        };

        let n = cand.map_or(ks[0], |c| c.shape()[1] * 8);
        let tiles = (n + 15) / 16;
        let cap = if rows == 1 { 160 } else { 320 };
        let ranges = cap.min((tiles + SG_PER_TG - 1) / SG_PER_TG).max(1);
        let meta = Array::from_slice(&[p0, ratio], &[2]);
        let wsc = Array::from_slice(
            &[(1.0 / (IDX_CHANNELS as f64).sqrt() / (IDX_HEADS as f64).sqrt()) as f32],
            &[1],
        );

        if cand.is_none() && use_shared && rows >= 2 {
            let g = if rows % 4 == 0 {
                4
            } else if rows % 3 == 0 {
                3
            } else if rows >= 4 {
                4
            } else {
                rows
            };
            let ng = (rows + g - 1) / g;
            let ranges = (320 / ng.max(1)).max(80).min(tiles.max(1));
            let out = self.shared.apply(
                &[&q, &keys, &w, &meta, &wsc],
                &Launch {
                    outputs: &[(&[rows, n], Dtype::Float32)],
                    grid: [ranges * ng * g * 32, 1, 1],
                    threadgroup: [g * 32, 1, 1],
                    ints: &[("G", g)],
                    dtypes: &[("QT", q.dtype())],
                    bools: &[],
                },
            )?;
            return Ok(Some(out[0].clone()));
        }

        let ins: Vec<&Array> = match cand {
            Some(c) => vec![&q, &keys, &w, &meta, &wsc, c],
            None => vec![&q, &keys, &w, &meta, &wsc],
        };
        let out = (if cand.is_some() { &self.gather } else { &self.single }).apply(
            &ins,
            &Launch {
                outputs: &[(&[rows, n], Dtype::Float32)],
                grid: [ranges * rows * SG_PER_TG * 32, 1, 1],
                threadgroup: [SG_PER_TG * 32, 1, 1],
                ints: &[],
                dtypes: &[("QT", q.dtype())],
                bools: &[],
            },
        )?;
        Ok(Some(out[0].clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_idx_shared_matches_single_exact() {
        let idx = SparseIdxScore::new().unwrap();
        let nkeys = 512i32;
        let mut s = 0xDEAD_BEEF_4242_1337u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let kv: Vec<f32> = (0..(nkeys * IDX_CHANNELS) as usize)
            .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
            .collect();
        let keys = Array::from_slice(&kv, &[nkeys, IDX_CHANNELS])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        keys.eval().unwrap();
        for rows in [2i32, 3, 4, 9] {
            let qv: Vec<f32> = (0..(rows * IDX_HEADS * IDX_CHANNELS) as usize)
                .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
                .collect();
            let wv: Vec<f32> = (0..(rows * IDX_HEADS) as usize)
                .map(|_| (next() % 1001) as f32 / 1000.0)
                .collect();
            let q = Array::from_slice(&qv, &[rows, IDX_HEADS, IDX_CHANNELS]);
            let w = Array::from_slice(&wv, &[rows, IDX_HEADS])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let s0 = idx.scores(&q, &w, &keys, 400, 1, 16, false).unwrap().unwrap();
            let s1 = idx.scores(&q, &w, &keys, 400, 1, 16, true).unwrap().unwrap();
            mlx_rs::transforms::eval([&s0, &s1]).unwrap();
            let (a, b) = (s0.as_slice::<f32>(), s1.as_slice::<f32>());
            assert_eq!(a.len(), b.len());
            for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
                if u.is_infinite() {
                    assert!(
                        v.is_infinite() && u.is_sign_negative() == v.is_sign_negative(),
                        "rows={rows} i={i}: {u} vs {v}"
                    );
                } else {
                    assert!((u - v).abs() < 1e-6, "rows={rows} i={i}: {u} vs {v}");
                }
            }
        }
    }
}
