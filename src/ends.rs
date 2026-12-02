//! The two ends of the trunk (reference `language.py`): tokens enter as their embedding repeated over the stream
//! copies, with the first sublayer's mix one-hot on copy 0; the last stream leaves through the collapse with the last
//! mix, the final norm and the output head.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::hc::{hc_pre, rms_norm};

/// Single-pass 16-row NAX `lm_head` (`head_nax` switch, `DSV41_HEAD_NAX=0|1|2|3`, e21 default 2):
/// 0 = scalar `head_rows` (tiled above 10 rows), 1 = NAX for R >= 11 (eliminates 2-pass head read),
/// 2 = NAX for R >= 4 (+2.04% wall / +3.86% own on 5x73K ABBA), 3 = NAX for R >= 2.
pub static HEAD_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(4);

pub fn head_nax_mode() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match HEAD_NAX.load(Relaxed) {
        v @ 0..=3 => v,
        _ => {
            let v = std::env::var("DSV41_HEAD_NAX").ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(2).min(3);
            HEAD_NAX.store(v, Relaxed);
            v
        }
    }
}

pub fn head_nax_kernel() -> Result<crate::fastk::MetalKernel, Exception> {
    crate::fastk::MetalKernel::new(
        "dsv41_head_rows_nax",
        &["x", "w"],
        &["logits"],
        include_str!("kernels/head_rows_nax.metal"),
        include_str!("kernels/mpp_tensor_ops.metal"),
    )
}

pub struct Ends {
    /// [vocabulary, dim], as stored.
    pub embed: Array,
    pub norm_weight: Array,
    /// The output head [vocabulary, dim] in float32: the reference's plain path multiplies in float32 (its bf16
    /// storage is exact in float32, so this is the same matrix).
    pub head_f32: Array,
    /// mlx-serve's row-dot launch (`gate.metal`) and the head as stored (bf16): at decode width the logits are the
    /// same products summed in float32, read from half the bytes (the head is 2.6 GB in float32, and reading it is
    /// most of a decode step's fixed cost).
    pub head16: Option<(crate::fastk::MetalKernel, Array)>,
    /// `head16`'s launch for 2 to 16 rows (`kernels/head_rows.metal`): one pass over the head for every row.
    pub head_rows: Option<crate::fastk::MetalKernel>,
    /// Single-pass NAX launch for 2 to 16 rows (`kernels/head_rows_nax.metal`): no 2-pass tiling above 10 rows.
    pub head_nax: Option<crate::fastk::MetalKernel>,
    /// Where `head16` holds a share of the vocabulary (`shard_head`): its first row and the ranks that share it
    /// (1: the whole head). Decode-width logits are then this share's columns only.
    pub vocab_lo: i32,
    pub vocab_shards: i32,
    pub norm_eps: f32,
    /// Stream copies (4).
    pub copies: i32,
}

impl Ends {
    /// The stream [tokens, copies, dim] and the first mix [tokens, copies] for token ids.
    pub fn begin(&self, ids: &[i32]) -> Result<(Array, Array), Exception> {
        let t = ids.len() as i32;
        let n = self.copies;
        let rows = self.embed.take_axis(Array::from_slice(ids, &[t]), 0)?;
        let dim = rows.shape()[1];
        let h = mlx_rs::ops::broadcast_to(rows.expand_dims(-2)?, &[t, n, dim])?;
        let mut first = vec![0.0f32; (t * n) as usize];
        for r in 0..t as usize {
            first[r * n as usize] = 1.0;
        }
        Ok((h, Array::from_slice(&first, &[t, n])))
    }

    /// The final norm's output [tokens, dim] for the last stream and mix.
    pub fn hidden(&self, h: &Array, pre: &Array) -> Result<Array, Exception> {
        rms_norm(&hc_pre(h, pre)?, &self.norm_weight, self.norm_eps)
    }

    /// Keeps rank `rank` of `size`'s share of the bf16 head's rows (mlx-serve splits the output layer's vocabulary
    /// the same way): decode-width logits are then [tokens, vocabulary / size], for the vocabulary from `vocab_lo`.
    pub fn shard_head(&mut self, rank: i32, size: i32) -> Result<(), Exception> {
        if size <= 1 {
            return Ok(());
        }
        let Some((kernel, w)) = self.head16.take() else {
            return Err(Exception::custom("the head splits only from its bf16 rows"));
        };
        let vocab = w.shape()[0];
        if vocab % size != 0 {
            self.head16 = Some((kernel, w));
            return Err(Exception::custom(format!("a vocabulary of {vocab} does not split over {size} ranks")));
        }
        let per = vocab / size;
        let part = w.index((rank * per..(rank + 1) * per, ..)).contiguous()?;
        part.eval()?;
        self.head16 = Some((kernel, part));
        self.vocab_lo = rank * per;
        self.vocab_shards = size;
        Ok(())
    }

    /// Logits [tokens, vocabulary] in float32 (the reference's plain path: a float32 matmul with the head).
    pub fn logits(&self, h: &Array, pre: &Array) -> Result<Array, Exception> {
        self.logits_with(h, pre, &self.norm_weight)
    }

    /// `logits` through another final norm (DSpark's last stage has its own).
    /// The multi-row head launch over the normed rows `hidden` (2 to 16 rows, bf16) and the head `w`: [rows, vocab] f32.
    pub fn logits_with_rows(&self, hidden: &Array, w: &Array) -> Result<Array, Exception> {
        let (rows, vocab, sgs) = (hidden.shape()[0], w.shape()[0], 8);
        let k2 = self.head_rows.as_ref().ok_or_else(|| Exception::custom("no multi-row head launch"))?;
        let out = k2.apply(
            &[hidden, w],
            &crate::fastk::Launch { outputs: &[(&[rows, vocab], Dtype::Float32)], grid: [(vocab + sgs - 1) / sgs * 32, sgs, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("R", rows)], dtypes: &[], bools: &[] },
        )?;
        Ok(out[0].clone())
    }

    /// Single-pass NAX multi-row head launch over normed bf16 rows `hidden` [2..=16, D] and `w` [E, D] bf16 -> [R, E] f32.
    pub fn logits_with_nax(&self, hidden: &Array, w: &Array) -> Result<Array, Exception> {
        let (rows, vocab, nsg) = (hidden.shape()[0], w.shape()[0], 4);
        let kn = self.head_nax.as_ref().ok_or_else(|| Exception::custom("no NAX head launch"))?;
        let tiles = (vocab + nsg * 32 - 1) / (nsg * 32);
        let out = kn.apply(
            &[hidden, w],
            &crate::fastk::Launch {
                outputs: &[(&[rows, vocab], Dtype::Float32)],
                grid: [tiles * nsg * 32, 1, 1],
                threadgroup: [nsg * 32, 1, 1],
                ints: &[("NSG", nsg), ("R", rows)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(out[0].clone())
    }

    pub fn logits_with(&self, h: &Array, pre: &Array, norm: &Array) -> Result<Array, Exception> {
        let collapsed = hc_pre(h, pre)?;
        self.logits_from_collapsed(&collapsed, norm)
    }

    /// `logits_with` when the caller already collapsed the stream (`hc_pre(h, pre)`), avoiding a duplicate collapse.
    pub fn logits_from_collapsed(&self, collapsed: &Array, norm: &Array) -> Result<Array, Exception> {
        let hidden = rms_norm(collapsed, norm, self.norm_eps)?;
        if let (Some((kernel, w)), true) = (&self.head16, hidden.shape()[0] <= 16 && hidden.dtype() == Dtype::Bfloat16 && std::env::var("DSV41_HEAD_F32").is_err()) {
            let (rows, vocab, dim, sgs) = (hidden.shape()[0], w.shape()[0], w.shape()[1], 8);
            // Single-pass 16-row NAX path (`head_nax` switch: 1 => R >= 11, 2 => R >= 4, 3 => R >= 2)
            let nax_min = match head_nax_mode() {
                1 => 11,
                2 => 4,
                3 => 2,
                _ => 99,
            };
            if self.head_nax.is_some() && rows >= nax_min && rows <= 16 && vocab % 32 == 0 && dim % 64 == 0 {
                return self.logits_with_nax(&hidden, w);
            }
            // 2 to 16 rows (a draft's, a verify's): one pass over the head (`DSV41_HEAD_ROWS=0`: a pass a row)
            static ROWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            // More rows than `DSV41_HEAD_TILE` (2-16, default 10; 16 = always one launch) go as balanced launches of at most
            // that many rows, each a pass over the head; every row's logits are unchanged (each row's sum is its own;
            // `--head-split-check`). One launch of 11-16 rows ran slower than two (ms002 lab 2026-11-30: a 15-row group
            // step 5.72 -> 5.38-5.43 ms at 6 layers; 10 rows unchanged at tile 10, +0.3 ms at tile 8).
            static TILE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let tile = *TILE.get_or_init(|| std::env::var("DSV41_HEAD_TILE").ok().and_then(|v| v.parse().ok()).unwrap_or(10).clamp(2, 16));
            if let (Some(_), true) = (&self.head_rows, rows > tile && *ROWS.get_or_init(|| std::env::var("DSV41_HEAD_ROWS").map(|v| v != "0").unwrap_or(true))) {
                use mlx_rs::ops::indexing::IndexOp;
                let tiles = (rows + tile - 1) / tile;
                let mut parts = Vec::with_capacity(tiles as usize);
                let mut lo = 0;
                for t in 0..tiles {
                    let n = rows / tiles + i32::from(t < rows % tiles);
                    parts.push(self.logits_with_rows(&hidden.index((lo..lo + n, ..)), w)?);
                    lo += n;
                }
                return mlx_rs::ops::concatenate_axis(&parts, 0);
            }
            if let (Some(k2), true) = (&self.head_rows, rows >= 2 && *ROWS.get_or_init(|| std::env::var("DSV41_HEAD_ROWS").map(|v| v != "0").unwrap_or(true))) {
                let out = k2.apply(
                    &[&hidden, w],
                    &crate::fastk::Launch { outputs: &[(&[rows, vocab], Dtype::Float32)], grid: [(vocab + sgs - 1) / sgs * 32, sgs, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs), ("R", rows)], dtypes: &[], bools: &[] },
                )?;
                return Ok(out[0].clone());
            }
            let out = kernel.apply(
                &[&hidden, w],
                &crate::fastk::Launch { outputs: &[(&[rows, vocab], Dtype::Float32)], grid: [(vocab + sgs - 1) / sgs * 32, sgs * rows, 1], threadgroup: [32, sgs, 1], ints: &[("SGS", sgs)], dtypes: &[], bools: &[] },
            )?;
            return Ok(out[0].clone());
        }
        let x = hidden.as_dtype(Dtype::Float32)?;
        if x.shape()[0] <= 16 && std::env::var("DSV41_HEAD_T").is_err() {
            // Decode width: the head as it is stored ([vocabulary, dim], contiguous) times the rows as columns. The
            // other form hands MLX a transposed view of the 2.6 GB head for every token (8.5 ms a token measured,
            // more than ten fused layers); the dot products are the same ones.
            return self.head_f32.matmul(x.t())?.t().contiguous();
        }
        x.matmul(self.head_f32.t())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_rows_nax_matches_scalar() {
        let (vocab, dim) = (384i32, 512i32);
        let mut s = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let w_f32: Vec<f32> = (0..(vocab * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let w = Array::from_slice(&w_f32, &[vocab, dim]).as_dtype(Dtype::Bfloat16).unwrap();
        w.eval().unwrap();
        let k_rows = crate::fastk::MetalKernel::new("dsv41_head_rows", &["x", "w"], &["logits"], include_str!("kernels/head_rows.metal"), "").unwrap();
        let k_nax = head_nax_kernel().unwrap();
        let ends = Ends {
            embed: Array::zeros::<f32>(&[1, dim]).unwrap(),
            norm_weight: Array::ones::<f32>(&[dim]).unwrap(),
            head_f32: w.as_dtype(Dtype::Float32).unwrap(),
            head16: None,
            head_rows: Some(k_rows),
            head_nax: Some(k_nax),
            vocab_lo: 0,
            vocab_shards: 1,
            norm_eps: 1e-6,
            copies: 4,
        };
        for rows in [2i32, 4, 6, 10, 11, 15, 16] {
            let x_f32: Vec<f32> = (0..(rows * dim) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let x = Array::from_slice(&x_f32, &[rows, dim]).as_dtype(Dtype::Bfloat16).unwrap();
            x.eval().unwrap();
            let r_scalar = ends.logits_with_rows(&x, &w).unwrap();
            let r_nax = ends.logits_with_nax(&x, &w).unwrap();
            r_scalar.eval().unwrap();
            r_nax.eval().unwrap();
            let a = r_scalar.as_slice::<f32>();
            let b = r_nax.as_slice::<f32>();
            let max_err = a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
            let max_mag = a.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(max_err / max_mag < 1e-5, "head_rows_nax rows={rows}: rel err {:.3e} (max {max_err:.3e})", max_err / max_mag);
        }
    }
}
