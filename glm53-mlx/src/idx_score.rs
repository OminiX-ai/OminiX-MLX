//! Metal 4 NAX Lightning Indexer scoring (`32` heads x `128` dim, exact FP32 scores + causal mask).
//! Falls back seamlessly to exact FP32 MLX ops for synthetic non-32x128 test configs.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = concat!("#define GATHER 0\n", include_str!("kernels/mpp_tensor_ops.metal"));
const SHARED_HEADER: &str = include_str!("kernels/mpp_tensor_ops.metal");
const HEADS: i32 = 32;
const CHANNELS: i32 = 128;
const SG_PER_TG: i32 = 4;
const TILE_ROWS: i32 = 16;

pub struct IdxScoreKernel {
    single: MetalKernel,
    shared: MetalKernel,
}

impl IdxScoreKernel {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            single: MetalKernel::new(
                "glm53_dec_idx_score",
                &["q", "keys", "w", "meta", "wsc"],
                &["scores"],
                include_str!("kernels/dec_idx_score.metal"),
                HEADER,
            )?,
            shared: MetalKernel::new(
                "glm53_dec_idx_score_shared",
                &["q", "keys", "w", "meta", "wsc"],
                &["scores"],
                include_str!("kernels/dec_idx_score_shared.metal"),
                SHARED_HEADER,
            )?,
        })
    }

    /// Compute exact FP32 indexer scores `[rows, nkeys]` with causal mask (`key_pos <= p0 + row`).
    /// - `q`: `[rows, n_heads, head_dim]` (BF16 or F32)
    /// - `w`: `[rows, n_heads]` (BF16, raw output of `weights_proj`, before `1/sqrt(H*D)` scale)
    /// - `keys`: `[nkeys, head_dim]` (BF16)
    /// Returns `Ok(Some(scores))` when handled by the Metal 4 NAX kernel (`32 x 128`), or `Ok(None)` to use MLX fallback.
    pub fn scores(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
    ) -> Result<Option<Array>, Exception> {
        let (qs, ks, ws) = (q.shape(), keys.shape(), w.shape());
        let rows = qs.first().copied().unwrap_or(0);
        if rows <= 0
            || qs.len() != 3
            || qs[1] != HEADS
            || qs[2] != CHANNELS
            || ks.len() != 2
            || ks[1] != CHANNELS
            || ks[0] == 0
            || ws != [rows, HEADS]
        {
            return Ok(None);
        }

        let q = mlx_rs::ops::contiguous(q)?;
        let w = mlx_rs::ops::contiguous(&if w.dtype() == Dtype::Bfloat16 {
            w.clone()
        } else {
            w.as_dtype(Dtype::Bfloat16)?
        })?;
        let keys = mlx_rs::ops::contiguous(&if keys.dtype() == Dtype::Bfloat16 {
            keys.clone()
        } else {
            keys.as_dtype(Dtype::Bfloat16)?
        })?;

        if rows > TILE_ROWS {
            let tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut lo = 0;
            for i in 0..tiles {
                let n = rows / tiles + i32::from(i < rows % tiles);
                let sub = self.launch_tile(
                    &q.index((lo..lo + n, .., ..)),
                    &w.index((lo..lo + n, ..)),
                    &keys,
                    p0 + lo,
                )?;
                parts.push(sub);
                lo += n;
            }
            let refs: Vec<&Array> = parts.iter().collect();
            return Ok(Some(mlx_rs::ops::concatenate_axis(&refs, 0)?));
        }

        Ok(Some(self.launch_tile(&q, &w, &keys, p0)?))
    }

    fn launch_tile(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
    ) -> Result<Array, Exception> {
        let rows = q.shape()[0];
        let n = keys.shape()[0];
        let tiles = (n + 15) / 16;
        let meta = Array::from_slice(&[p0, 1i32], &[2]);
        let wsc = Array::from_slice(&[(1.0 / ((CHANNELS as f64).sqrt() * (HEADS as f64).sqrt())) as f32], &[1]);

        if rows >= 2 {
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
            let outs = self.shared.apply(
                &[q, keys, w, &meta, &wsc],
                &Launch {
                    outputs: &[(&[rows, n], Dtype::Float32)],
                    grid: [ranges * ng * g * 32, 1, 1],
                    threadgroup: [g * 32, 1, 1],
                    ints: &[("G", g)],
                    dtypes: &[("QT", q.dtype())],
                    bools: &[],
                },
            )?;
            return Ok(outs.into_iter().next().unwrap());
        }

        let ranges = 160i32.min((tiles + SG_PER_TG - 1) / SG_PER_TG).max(1);
        let outs = self.single.apply(
            &[q, keys, w, &meta, &wsc],
            &Launch {
                outputs: &[(&[rows, n], Dtype::Float32)],
                grid: [ranges * rows * SG_PER_TG * 32, 1, 1],
                threadgroup: [SG_PER_TG * 32, 1, 1],
                ints: &[("SG", SG_PER_TG)],
                dtypes: &[("QT", q.dtype())],
                bools: &[],
            },
        )?;
        Ok(outs.into_iter().next().unwrap())
    }
}
