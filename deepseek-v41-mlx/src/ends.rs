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

/// Split-K (SK=4, NSG=1, RM=8|16) NAX `lm_head` (`head_sk` switch, `DSV41_HEAD_SK=0|1`, default 0):
/// launches E/32 = 1,010 TGs x 4 SGs (no 253%80 wave tail, skips xp1 for RM<=8, zero per-R PSO compiles).
pub static HEAD_SK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn head_sk() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match HEAD_SK.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_HEAD_SK").map(|v| v != "0").unwrap_or(false);
            HEAD_SK.store(on as u8, Relaxed);
            on
        }
    }
}

/// Draft-only MXFP8 quantized `lm_head` (`draft_head_fp8` switch, `DSV41_DRAFT_HEAD_FP8=0|1`, default 0):
/// halves draft head DRAM reads (331 MB -> 171 MB/rank) via Split-K NAX with 0% target distribution impact under spec_ratio=1.
pub static DRAFT_HEAD_FP8: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn draft_head_fp8() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match DRAFT_HEAD_FP8.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_DRAFT_HEAD_FP8").map(|v| v != "0").unwrap_or(false);
            DRAFT_HEAD_FP8.store(on as u8, Relaxed);
            on
        }
    }
}

pub fn head_nax_kernel() -> Result<crate::fastk::MetalKernel, Exception> {
    crate::fastk::MetalKernel::new(
        "dsv41_head_rows_nax",
        &["x", "w"],
        &["logits"],
        include_str!("kernels/head_rows_nax.metal"),
        ominix_ops::metal_headers::MPP_TENSOR_OPS,
    )
}

pub fn head_nax_sk_kernel() -> Result<crate::fastk::MetalKernel, Exception> {
    crate::fastk::MetalKernel::new(
        "dsv41_head_rows_nax_sk",
        &["x", "w"],
        &["logits"],
        include_str!("kernels/head_rows_nax_sk.metal"),
        ominix_ops::metal_headers::MPP_TENSOR_OPS,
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
    /// Split-K RM-bucketed NAX launch (`kernels/head_rows_nax_sk.metal`).
    pub head_nax_sk: Option<crate::fastk::MetalKernel>,
    /// Lazily quantized draft-only MXFP8 copy of `head16` (171 MB/rank; created on first `draft_head_fp8=1` call).
    pub head_fp8: std::sync::OnceLock<Option<crate::moe::Packed>>,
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

    /// Like `begin`, injecting precomputed vision embeddings `[N_img, dim]` at every `IMAGE_TOKEN_ID` (129264)
    /// position prior to hyper-connection stream expansion. Text-only calls (`vision: None`) take `begin` directly.
    pub fn begin_with_vision(&self, ids: &[i32], vision: Option<&Array>) -> Result<(Array, Array), Exception> {
        let Some(vis) = vision else {
            return self.begin(ids);
        };
        if vis.ndim() != 2 {
            return Err(Exception::custom(format!(
                "begin_with_vision: vision embeddings must be 2D [N_img, dim], got {:?}",
                vis.shape()
            )));
        }
        let t = ids.len() as i32;
        let n = self.copies;
        let text_rows = self.embed.take_axis(Array::from_slice(ids, &[t]), 0)?;
        let dim = text_rows.shape()[1];
        if vis.shape()[1] != dim {
            return Err(Exception::custom(format!(
                "begin_with_vision: vision dim {} != model hidden_size {dim}",
                vis.shape()[1]
            )));
        }
        let n_img = vis.shape()[0] as usize;
        let mut gather_idx = Vec::with_capacity(ids.len());
        let mut cursor = 0usize;
        for (pos, &id) in ids.iter().enumerate() {
            if id == crate::vision::IMAGE_TOKEN_ID {
                if cursor >= n_img {
                    return Err(Exception::custom(format!(
                        "begin_with_vision: more IMAGE_TOKEN_ID ({}) tokens than vision rows ({n_img})",
                        crate::vision::IMAGE_TOKEN_ID
                    )));
                }
                gather_idx.push(t + cursor as i32);
                cursor += 1;
            } else {
                gather_idx.push(pos as i32);
            }
        }
        if cursor != n_img {
            return Err(Exception::custom(format!(
                "begin_with_vision: found {cursor} IMAGE_TOKEN_ID tokens, expected {n_img} vision rows"
            )));
        }
        let vis_cast = vis.as_dtype(text_rows.dtype())?;
        let combined = mlx_rs::ops::concatenate_axis(&[&text_rows, &vis_cast], 0)?;
        let rows = combined.take_axis(Array::from_slice(&gather_idx, &[t]), 0)?;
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
        let (rows, vocab, dim) = (hidden.shape()[0], w.shape()[0], w.shape()[1]);
        if head_sk() && dim % 256 == 0 {
            if let Some(ksk) = &self.head_nax_sk {
                let sk = 4;
                let rm = if rows <= 8 { 8 } else { 16 };
                let tiles = vocab / 32;
                let hc = hidden.contiguous()?;
                let out = ksk.apply(
                    &[&hc, w],
                    &crate::fastk::Launch {
                        outputs: &[(&[rows, vocab], Dtype::Float32)],
                        grid: [tiles * sk * 32, 1, 1],
                        threadgroup: [sk * 32, 1, 1],
                        ints: &[("RM", rm), ("SK", sk)],
                        dtypes: &[],
                        bools: &[],
                    },
                )?;
                return Ok(out[0].clone());
            }
        }
        let nsg = 4;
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

    /// Draft-only head projection: uses lazily quantized MXFP8 `head_fp8` via Split-K NAX when `draft_head_fp8=1`
    /// and `rows >= 4` (halving 331 -> 171 MB read; 0% target distribution error under `spec_ratio=1`), else bf16.
    pub fn logits_from_collapsed_draft(&self, collapsed: &Array, norm: &Array) -> Result<Array, Exception> {
        if draft_head_fp8() && collapsed.shape()[0] >= 4 && collapsed.shape()[0] <= 16 {
            if let Some((_, w)) = &self.head16 {
                let vocab = w.shape()[0];
                let dim = w.shape()[1];
                if vocab % 32 == 0 && dim % 256 == 0 {
                    let packed = self.head_fp8.get_or_init(|| {
                        crate::ffi::quantize_mxfp8(w).ok().and_then(|(qw, qs)| {
                            let _ = mlx_rs::transforms::eval([&qw, &qs]);
                            Some(crate::moe::Packed { weight: qw, scales: qs, group_size: 32, bits: 8, mode: "mxfp8" })
                        })
                    });
                    if let Some(p) = packed {
                        let hidden = rms_norm(collapsed, norm, self.norm_eps)?;
                        if hidden.dtype() == Dtype::Bfloat16 {
                            return p.project_dec_nax_dtype(&hidden, Dtype::Float32);
                        }
                    }
                }
            }
        }
        self.logits_from_collapsed(collapsed, norm)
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
            head_nax_sk: Some(head_nax_sk_kernel().unwrap()),
            head_fp8: std::sync::OnceLock::new(),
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
            HEAD_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            let r_nax = ends.logits_with_nax(&x, &w).unwrap();
            HEAD_SK.store(1, std::sync::atomic::Ordering::Relaxed);
            let r_sk = ends.logits_with_nax(&x, &w).unwrap();
            HEAD_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            mlx_rs::transforms::eval([&r_scalar, &r_nax, &r_sk]).unwrap();
            let a = r_scalar.as_slice::<f32>();
            let b = r_nax.as_slice::<f32>();
            let c = r_sk.as_slice::<f32>();
            let max_err = a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
            let max_err_sk = a.iter().zip(c).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
            let max_mag = a.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            assert!(max_err / max_mag < 1e-5, "head_rows_nax rows={rows}: rel err {:.3e} (max {max_err:.3e})", max_err / max_mag);
            assert!(max_err_sk / max_mag < 1e-5, "head_rows_nax_sk rows={rows}: rel err {:.3e} (max {max_err_sk:.3e})", max_err_sk / max_mag);
        }
    }

    #[test]
    #[ignore]
    fn bench_lm_head_bf16_vs_sk_vs_fp8() {
        // Exact DS4F-1214 TP=4 per-rank lm_head: [32320, 5120] (331 MB bf16 vs 171 MB MXFP8)
        let (vocab, dim) = (32_320i32, 5120i32);
        let w = mlx_rs::random::uniform::<_, f32>(-0.1, 0.1, &[vocab, dim], None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let norm_w = Array::ones::<f32>(&[dim]).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
        mlx_rs::transforms::eval([&w, &norm_w]).unwrap();

        let k_rows = crate::fastk::MetalKernel::new("dsv41_head_rows", &["x", "w"], &["logits"], include_str!("kernels/head_rows.metal"), "").unwrap();
        let k_gate = crate::fastk::MetalKernel::new("dsv41_head", &["x", "w"], &["logits"], include_str!("kernels/gate.metal"), "").unwrap();
        let ends = Ends {
            embed: Array::zeros::<f32>(&[1, dim]).unwrap(),
            norm_weight: norm_w.clone(),
            head_f32: Array::zeros::<f32>(&[1, dim]).unwrap(),
            head16: Some((k_gate, w.clone())),
            head_rows: Some(k_rows),
            head_nax: Some(head_nax_kernel().unwrap()),
            head_nax_sk: Some(head_nax_sk_kernel().unwrap()),
            head_fp8: std::sync::OnceLock::new(),
            vocab_lo: 0,
            vocab_shards: 4,
            norm_eps: 1e-6,
            copies: 4,
        };

        // Pipelined GPU measurement (no per-call host sync overhead).
        let measure_ms = |iters: usize, f: &dyn Fn() -> Array| -> f64 {
            for _ in 0..5 {
                f().eval().unwrap();
            }
            let t0 = std::time::Instant::now();
            let mut outs = Vec::with_capacity(iters);
            for _ in 0..iters {
                outs.push(f());
            }
            mlx_rs::transforms::eval(outs.iter()).unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };

        eprintln!("=== M5 Ultra TP=4 lm_head [32320, 5120] Bench (BF16 NAX vs Split-K NAX vs MXFP8 Draft) ===");
        for &rows in &[4i32, 5, 6, 10, 12] {
            let x = mlx_rs::random::uniform::<_, f32>(-1.0, 1.0, &[rows, dim], None)
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            x.eval().unwrap();

            HEAD_NAX.store(2, std::sync::atomic::Ordering::Relaxed);
            HEAD_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            DRAFT_HEAD_FP8.store(0, std::sync::atomic::Ordering::Relaxed);
            let bf16_nax = measure_ms(40, &|| ends.logits_from_collapsed(&x, &norm_w).unwrap());

            HEAD_SK.store(1, std::sync::atomic::Ordering::Relaxed);
            let bf16_sk = measure_ms(40, &|| ends.logits_from_collapsed(&x, &norm_w).unwrap());

            HEAD_SK.store(0, std::sync::atomic::Ordering::Relaxed);
            DRAFT_HEAD_FP8.store(1, std::sync::atomic::Ordering::Relaxed);
            // Warm lazy FP8 quantization once before timing
            ends.logits_from_collapsed_draft(&x, &norm_w).unwrap().eval().unwrap();
            let fp8_draft = measure_ms(40, &|| ends.logits_from_collapsed_draft(&x, &norm_w).unwrap());

            // Check top-1 agreement between BF16 and MXFP8 logits
            let l_bf16 = ends.logits_from_collapsed(&x, &norm_w).unwrap();
            let l_fp8 = ends.logits_from_collapsed_draft(&x, &norm_w).unwrap();
            let t_bf = mlx_rs::ops::indexing::argmax_axis(&l_bf16, -1, false).unwrap();
            let t_fp = mlx_rs::ops::indexing::argmax_axis(&l_fp8, -1, false).unwrap();
            mlx_rs::transforms::eval([&t_bf, &t_fp]).unwrap();
            let match_top1 = t_bf.as_slice::<u32>().iter().zip(t_fp.as_slice::<u32>()).filter(|(a, b)| a == b).count();

            eprintln!(
                "rows={rows:>2}: bf16_nax={bf16_nax:.3}ms | bf16_sk={bf16_sk:.3}ms | fp8_draft={fp8_draft:.3}ms (delta {:+.3}ms, {:.2}x, top1={match_top1}/{rows})",
                bf16_nax - fp8_draft,
                bf16_nax / fp8_draft
            );
        }
        DRAFT_HEAD_FP8.store(0, std::sync::atomic::Ordering::Relaxed);
        HEAD_SK.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn begin_with_vision_injects_exact_rows_at_image_token_ids() {
        let (vocab, dim) = (16i32, 8i32);
        // Distinct embed row per token id (row r has values r*10 + c)
        let mut emb_data = vec![0.0f32; (vocab * dim) as usize];
        for r in 0..vocab as usize {
            for c in 0..dim as usize {
                emb_data[r * dim as usize + c] = (r * 10 + c) as f32;
            }
        }
        // Build an embedding table big enough to index IMAGE_TOKEN_ID? Wait: embed table in prod has 129280 rows;
        // for lightweight unit test, allocate 129280 x 8 (~2 MB BF16) so real IMAGE_TOKEN_ID=129264 works verbatim!
        let big_vocab = (crate::vision::IMAGE_TOKEN_ID + 16) as i32;
        let mut big_emb = vec![0.0f32; (big_vocab * dim) as usize];
        big_emb[..emb_data.len()].copy_from_slice(&emb_data);
        let embed = Array::from_slice(&big_emb, &[big_vocab, dim]).as_dtype(Dtype::Bfloat16).unwrap();
        embed.eval().unwrap();
        let ends = Ends {
            embed,
            norm_weight: Array::ones::<f32>(&[dim]).unwrap(),
            head_f32: Array::zeros::<f32>(&[1, dim]).unwrap(),
            head16: None,
            head_rows: None,
            head_nax: None,
            head_nax_sk: None,
            head_fp8: std::sync::OnceLock::new(),
            vocab_lo: 0,
            vocab_shards: 1,
            norm_eps: 1e-6,
            copies: 4,
        };

        let img_id = crate::vision::IMAGE_TOKEN_ID;
        let ids = [2i32, img_id, img_id, 5, img_id, 9];
        // Vision embeddings [3, 8] with distinct negative markers (exact in BF16)
        let mut vis_data = vec![0.0f32; 3 * dim as usize];
        for r in 0..3 {
            for c in 0..dim as usize {
                vis_data[r * dim as usize + c] = -(((r + 1) * 16 + c) as f32);
            }
        }
        let vis = Array::from_slice(&vis_data, &[3, dim]).as_dtype(Dtype::Bfloat16).unwrap();

        let (h, pre) = ends.begin_with_vision(&ids, Some(&vis)).unwrap();
        let h_f32 = h.as_dtype(Dtype::Float32).unwrap().contiguous().unwrap();
        mlx_rs::transforms::eval([&h_f32, &pre]).unwrap();
        assert_eq!(h_f32.shape(), &[6, 4, dim]);
        assert_eq!(pre.shape(), &[6, 4]);
        let sl = h_f32.as_slice::<f32>();

        let expect_row = |tok_idx: usize, expected: &[f32]| {
            for copy in 0..4usize {
                let off = (tok_idx * 4 + copy) * dim as usize;
                assert_eq!(&sl[off..off + dim as usize], expected, "mismatch at tok={tok_idx} copy={copy}");
            }
        };
        expect_row(0, &emb_data[2 * 8..3 * 8]);
        expect_row(1, &vis_data[0..8]);
        expect_row(2, &vis_data[8..16]);
        expect_row(3, &emb_data[5 * 8..6 * 8]);
        expect_row(4, &vis_data[16..24]);
        expect_row(5, &emb_data[9 * 8..10 * 8]);

        // Text-only (vision: None) equals begin() identically
        let (h_txt, pre_txt) = ends.begin_with_vision(&[2, 5, 9], None).unwrap();
        let (h_ref, pre_ref) = ends.begin(&[2, 5, 9]).unwrap();
        let d = h_txt.as_dtype(Dtype::Float32).unwrap().subtract(&h_ref.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
        mlx_rs::transforms::eval([&d, &pre_txt, &pre_ref]).unwrap();
        assert_eq!(d.item::<f32>(), 0.0);
        assert_eq!(pre_txt.as_slice::<f32>(), pre_ref.as_slice::<f32>());

        // Count mismatch must return an error
        assert!(ends.begin_with_vision(&[2, img_id, 5], Some(&vis)).is_err());
    }
}
