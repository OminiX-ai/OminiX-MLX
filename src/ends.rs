//! The two ends of the trunk (reference `language.py`): tokens enter as their embedding repeated over the stream
//! copies, with the first sublayer's mix one-hot on copy 0; the last stream leaves through the collapse with the last
//! mix, the final norm and the output head.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::hc::{hc_pre, rms_norm};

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

    pub fn logits_with(&self, h: &Array, pre: &Array, norm: &Array) -> Result<Array, Exception> {
        let hidden = rms_norm(&hc_pre(h, pre)?, norm, self.norm_eps)?;
        if let (Some((kernel, w)), true) = (&self.head16, hidden.shape()[0] <= 16 && hidden.dtype() == Dtype::Bfloat16 && std::env::var("DSV41_HEAD_F32").is_err()) {
            let (rows, vocab, sgs) = (hidden.shape()[0], w.shape()[0], 8);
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
