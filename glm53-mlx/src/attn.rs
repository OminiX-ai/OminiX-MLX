//! GLM-5.3 Multi-Head Latent Attention (MLA) + 21-full / 57-shared DSA Lightning Indexer (v2 fused).
//!
//! Optimizations:
//! - Load-time fused `qkv_a_proj` combining `q_a_proj` + padded `kv_a_proj_with_mqa` (+ `indexer.wk`
//!   on full layers!) into ONE single `fp8_qmv` launch reading `x` ONCE!
//! - Pre-transposed contiguous `embed_q_t [H, 192, 512]` and `unembed_out_t [H, 512, 256]`.
//! - Zero-overhead short-context indexer skip: when `S <= index_topk` (2048), still populates
//!   `cache.idx_k` from the fused `qkv_a_proj` output, while skipping `indexer.wq_b` & `weights_proj`!
//! - Absorb-mode MLA for L <= 16 (covers both 1-tok decode AND K-tok MTP verify) with O(L * 2048)
//!   batched sparse gather when S > 2048; FlashAttention-256 for prefill (L > 16).

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::LayerCache;
use crate::config::Glm53Config;
use crate::dist::{maybe_all_sum, Group};
use crate::fp8::{Fp8Kernels, Fp8Linear};
use crate::idx_score::IdxScoreKernel;

pub struct Indexer {
    pub wq_b: Fp8Linear,
    pub k_norm_weight: Array,
    pub k_norm_bias: Array,
    pub weights_proj_t: Array, // [hidden_size, index_n_heads] BF16 pre-transposed
    pub n_heads: i32,
    pub head_dim: i32,
    pub rope_head_dim: i32,
    pub index_topk: i32,
    pub rope_theta: f32,
    pub rope_traditional: bool,
}

impl Indexer {
    /// Update indexer key cache from already LayerNorm+RoPE'd `k_ready [B, 1, L, D_idx]` (from fused `mla_prep`)
    /// OR raw `k_raw`. Only runs `wq_b`, `weights_proj`, and Metal 4 NAX scoring when `S > index_topk`!
    pub fn forward_from_kready(
        &self,
        x: &Array,       // [B, L, D]
        qr: &Array,      // [B, L, q_lora_rank]
        k_ready: &Array, // [B, 1, L, D_idx]
        cache: &mut LayerCache,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
    ) -> Result<Option<Array>, Exception> {
        let b = x.shape()[0];
        let l = x.shape()[1];
        let offset = cache.idx_offset;

        let all_k = cache.update_indexer(k_ready)?; // [B, 1, S, D_idx]
        let s = all_k.shape()[2];

        if let Some(ov) = reuse_topk_override {
            return Ok(Some(ov.clone()));
        }
        if s <= self.index_topk {
            return Ok(None);
        }

        // Only compute q and weights_proj when sparse selection is actually needed (S > index_topk)
        let q = fp8
            .linear(qr, &self.wq_b)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = fast_rope(&q, self.rope_head_dim, self.rope_traditional, self.rope_theta, offset)?;
        let w = mlx_rs::ops::matmul(x, &self.weights_proj_t)?;

        let scores_2d = if b == 1 {
            let q_rows = q.index((0, .., .., ..)).transpose_axes(&[1, 0, 2])?; // [L, 32, 128]
            let w_rows = w.index((0, .., ..)); // [L, 32]
            let k_rows = all_k.index((0, 0, .., ..)); // [S, 128]
            if let Some(sc) = idx_kernel.scores(&q_rows, &w_rows, &k_rows, offset)? {
                Some(sc.reshape(&[1, 1, l, s])?)
            } else {
                None
            }
        } else {
            None
        };

        let scores = match scores_2d {
            Some(sc) => sc,
            None => {
                let q32 = q.as_dtype(Dtype::Float32)?;
                let k32 = all_k.as_dtype(Dtype::Float32)?;
                let dots = mlx_rs::ops::matmul(&q32, &k32.swap_axes(-1, -2)?)?;
                let relu = mlx_rs::ops::maximum(&dots, Array::from_f32(0.0))?;
                let scale = ((self.n_heads as f32).powf(-0.5)) * ((self.head_dim as f32).powf(-0.5));
                let w32 = w
                    .as_dtype(Dtype::Float32)?
                    .multiply(Array::from_f32(scale))?
                    .swap_axes(-1, -2)?
                    .reshape(&[b, self.n_heads, l, 1])?;
                let weighted = relu.multiply(&w32)?.sum_axis(1, true)?;
                apply_causal_mask_f32(&weighted, offset, l, s)?
            }
        };

        let neg = scores.negative()?;
        let topk = mlx_rs::ops::argpartition_axis(&neg, self.index_topk - 1, -1)?
            .index((.., .., .., ..self.index_topk))
            .as_dtype(Dtype::Int32)?;
        Ok(Some(topk))
    }
}

pub struct MlaAttention {
    /// Fused `[q_a_proj (q_lora) ; kv_a_padded (ceil_128(kv_lora+rope)) ; optional indexer.wk (128)]`
    pub qkv_a_proj: Fp8Linear,
    pub kv_a_padded_rows: i32,
    pub q_a_layernorm: Array,
    pub q_b_proj: Fp8Linear,
    pub kv_a_layernorm: Array,
    /// Unpacked BF16 `[H_local, kv_lora_rank (512), qk_nope_head_dim (192)]` (used in prefill)
    pub embed_q: Array,
    /// Pre-transposed contiguous `[H_local, qk_nope_head_dim (192), kv_lora_rank (512)]` (absorb decode)
    pub embed_q_t: Array,
    /// Pre-transposed contiguous `[H_local, kv_lora_rank (512), v_head_dim (256)]` (both decode & prefill!)
    pub unembed_out_t: Array,
    pub o_proj: Fp8Linear,
    pub indexer: Option<Indexer>,

    pub num_heads_local: i32,
    pub q_lora_rank: i32,
    pub kv_lora_rank: i32,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub scale: f32,
    pub rope_theta: f32,
    pub rope_traditional: bool,
}

impl MlaAttention {
    /// Fuse `q_a_proj` + `kv_a_proj_with_mqa` (padded to multiple of 128) + optional `indexer.wk`
    /// along axis 0 into a single bit-exact FP8 `[128,128]` linear weight!
    pub fn fuse_qkv_a(
        q_a: Fp8Linear,
        kv_a: Fp8Linear,
        wk: Option<Fp8Linear>,
    ) -> Result<(Fp8Linear, i32), Exception> {
        let k = q_a.weight.shape()[1];
        let kv_rows = kv_a.weight.shape()[0];
        let kv_padded = ((kv_rows + 127) / 128) * 128;
        let pad_rows = kv_padded - kv_rows;

        let kv_w = if pad_rows > 0 {
            let z = mlx_rs::ops::zeros_dtype(&[pad_rows, k], Dtype::Uint8)?;
            mlx_rs::ops::concatenate_axis(&[&kv_a.weight, &z], 0)?
        } else {
            kv_a.weight
        };

        let (w_all, s_all) = if let Some(wk_lin) = wk {
            let w = mlx_rs::ops::concatenate_axis(&[&q_a.weight, &kv_w, &wk_lin.weight], 0)?;
            let s = mlx_rs::ops::concatenate_axis(
                &[&q_a.scale_inv, &kv_a.scale_inv, &wk_lin.scale_inv],
                0,
            )?;
            (w, s)
        } else {
            let w = mlx_rs::ops::concatenate_axis(&[&q_a.weight, &kv_w], 0)?;
            let s = mlx_rs::ops::concatenate_axis(&[&q_a.scale_inv, &kv_a.scale_inv], 0)?;
            (w, s)
        };
        let w_all = mlx_rs::ops::contiguous(&w_all)?;
        let s_all = mlx_rs::ops::contiguous(&s_all)?;
        w_all.eval()?;
        s_all.eval()?;
        Ok((
            Fp8Linear {
                weight: w_all,
                scale_inv: s_all,
            },
            kv_padded,
        ))
    }

    /// Unpack rank-local `kv_b_proj` (`[H_local * (192 + 256), 512]` FP8) once at load time
    /// into contiguous BF16 `(embed_q [H, 512, 192], embed_q_t [H, 192, 512], unembed_out_t [H, 512, 256])`.
    pub fn unpack_kv_b(
        kv_b: &Fp8Linear,
        num_heads_local: i32,
        qk_nope: i32,
        v_dim: i32,
        kv_lora: i32,
        fp8: &Fp8Kernels,
    ) -> Result<(Array, Array, Array), Exception> {
        let bf = fp8.dequant_to_bf16(kv_b)?;
        let v = bf.reshape(&[num_heads_local, qk_nope + v_dim, kv_lora])?;
        let wk_t = mlx_rs::ops::contiguous(&v.index((.., ..qk_nope, ..)))?; // [H, 192, 512]
        let wk = mlx_rs::ops::contiguous(&wk_t.swap_axes(-1, -2)?)?; // [H, 512, 192]
        let wv_t = mlx_rs::ops::contiguous(&v.index((.., qk_nope.., ..)).swap_axes(-1, -2)?)?; // [H, 512, 256]
        Ok((wk, wk_t, wv_t))
    }

    /// Forward MLA + optional Lightning Indexer.
    pub fn forward(
        &self,
        x: &Array, // [B, L, D]
        cache: &mut LayerCache,
        prev_topk: Option<&Array>,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>), Exception> {
        let b = x.shape()[0];
        let l = x.shape()[1];
        let h = self.num_heads_local;
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;

        // 1. Single fused projection for q_a + kv_a (+ indexer.wk on full layers!)
        let qkv = fp8.linear(x, &self.qkv_a_proj)?;
        let offset = cache.offset;

        // 2. Native MLX fast_rms_norm + fast_rope (much higher GPU occupancy than 3-TG custom prep!)
        let qr_raw = qkv.index((.., .., ..self.q_lora_rank));
        let kv_start = self.q_lora_rank;
        let kv_mid = kv_start + self.kv_lora_rank;
        let kv_end = kv_mid + self.qk_rope_head_dim;
        let compressed_kv = qkv.index((.., .., kv_start..kv_mid));
        let k_pe_raw = qkv
            .index((.., .., kv_mid..kv_end))
            .reshape(&[b, l, 1, self.qk_rope_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let qr = fast_rms_norm(&qr_raw, &self.q_a_layernorm, 1e-6)?;
        let kv_latent_cur = fast_rms_norm(&compressed_kv, &self.kv_a_layernorm, 1e-6)?
            .reshape(&[b, 1, l, self.kv_lora_rank])?;
        let k_pe = fast_rope(&k_pe_raw, self.qk_rope_head_dim, self.rope_traditional, self.rope_theta, offset)?;
        let idx_k_ready = if let Some(ref idx) = self.indexer {
            let wk_start = self.q_lora_rank + self.kv_a_padded_rows;
            let k_raw = qkv.index((.., .., wk_start..));
            let kn = fast_layer_norm(&k_raw, &idx.k_norm_weight, &idx.k_norm_bias, 1e-6)?;
            let kr = fast_rope(
                &kn.reshape(&[b, 1, l, idx.head_dim])?,
                idx.rope_head_dim,
                idx.rope_traditional,
                idx.rope_theta,
                offset,
            )?;
            Some(kr)
        } else {
            None
        };

        // 3. q_b_proj + RoPE(q_pe) + KV Cache update
        let q = fp8
            .linear(&qr, &self.q_b_proj)?
            .reshape(&[b, l, h, q_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, H, L, 256]
        let q_nope = q.index((.., .., .., ..self.qk_nope_head_dim));
        let q_pe_raw = q.index((.., .., .., self.qk_nope_head_dim..));
        let q_pe = fast_rope(&q_pe_raw, self.qk_rope_head_dim, self.rope_traditional, self.rope_theta, offset)?;

        let l1_full = cache.update_mla_tiered(&kv_latent_cur, &k_pe)?;
        let s = cache.offset;

        // 4. Lightning Indexer (uses fused pre-normed+RoPE'd idx_k_ready; skips wq_b when S <= 2048!)
        let topk_out = if let Some(ref idx) = self.indexer {
            idx.forward_from_kready(
                x,
                &qr,
                idx_k_ready.as_ref().unwrap(),
                cache,
                reuse_topk_override,
                fp8,
                idx_kernel,
            )?
        } else {
            prev_topk.cloned()
        };

        // 5. MLA Attention: Absorb Mode (L <= 16) vs Expanded Flash-256 Prefill Mode (L > 16)
        let attn_out = if l <= 16 {
            let tiered_gather = if l1_full.is_none() {
                if let Some(ref tk) = topk_out {
                    let k_sel = tk.shape()[3];
                    let idx_2d = tk.reshape(&[l, k_sel])?;
                    Some(cache.gather_sparse_mla(
                        &idx_2d,
                        l,
                        k_sel,
                        self.kv_lora_rank,
                        self.qk_rope_head_dim,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((ref kv_sel, ref kpe_sel)) = tiered_gather {
                self.attention_absorb_pre_gathered(
                    l,
                    &q_nope,
                    &q_pe,
                    kv_sel,
                    kpe_sel,
                    offset,
                    topk_out.as_ref().unwrap(),
                )?
            } else {
                let (all_kv, all_kpe) = match l1_full {
                    Some(pair) => pair,
                    None => cache
                        .materialize_mla_4d()?
                        .ok_or_else(|| Exception::custom("missing MLA cache after update"))?,
                };
                self.attention_absorb(b, l, s, &q_nope, &q_pe, &all_kv, &all_kpe, offset, topk_out.as_ref())?
            }
        } else {
            let (all_kv, all_kpe) = match l1_full {
                Some(pair) => pair,
                None => cache
                    .materialize_mla_4d()?
                    .ok_or_else(|| Exception::custom("missing MLA cache after prefill update"))?,
            };
            self.attention_prefill(b, l, s, &q_nope, &q_pe, &all_kv, &all_kpe, offset, topk_out.as_ref())?
        };

        let flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, h * self.v_head_dim])?;
        let y = fp8.linear(&flat, &self.o_proj)?;
        let y = maybe_all_sum(group, y)?;
        Ok((y, topk_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_absorb(
        &self,
        b: i32,
        l: i32,
        s: i32,
        q_nope: &Array,
        q_pe: &Array,
        all_kv: &Array,
        all_kpe: &Array,
        offset: i32,
        topk: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = self.num_heads_local;
        let q_abs = mlx_rs::ops::matmul(q_nope, &self.embed_q_t)?; // [B, H, L, 512]

        let out_latent = if let Some(tk) = topk {
            let k_sel = tk.shape()[3];
            if b == 1 {
                let idx_2d = tk.reshape(&[l, k_sel])?;
                let kv_2d = all_kv.index((0, 0, .., ..));
                let kpe_2d = all_kpe.index((0, 0, .., ..));
                let kv_sel = kv_2d.take_axis(&idx_2d, 0)?.reshape(&[l, 1, k_sel, self.kv_lora_rank])?;
                let kpe_sel = kpe_2d.take_axis(&idx_2d, 0)?.reshape(&[l, 1, k_sel, self.qk_rope_head_dim])?;

                let qa_b = q_abs.index((0, .., .., ..)).transpose_axes(&[1, 0, 2])?.reshape(&[l, h, 1, self.kv_lora_rank])?;
                let qp_b = q_pe.index((0, .., .., ..)).transpose_axes(&[1, 0, 2])?.reshape(&[l, h, 1, self.qk_rope_head_dim])?;

                let scale_bf = Array::from_f32(self.scale).as_dtype(qp_b.dtype())?;
                let mut pe_scores = mlx_rs::ops::matmul(
                    &qp_b.multiply(&scale_bf)?,
                    &kpe_sel.swap_axes(-1, -2)?,
                )?
                .as_dtype(qa_b.dtype())?;

                if l > 1 {
                    let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[l, 1, 1, 1])?;
                    let valid = idx_2d.reshape(&[l, 1, 1, k_sel])?.le(&q_pos)?;
                    let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(pe_scores.dtype())?;
                    pe_scores = mlx_rs::ops::r#where(&valid, &pe_scores, &neg_inf)?;
                }

                let sdpa = fast_sdpa(&qa_b, &kv_sel, &kv_sel, self.scale, Some(&pe_scores), false)?;
                sdpa.reshape(&[l, h, self.kv_lora_rank])?
                    .transpose_axes(&[1, 0, 2])?
                    .reshape(&[1, h, l, self.kv_lora_rank])?
            } else {
                return Err(Exception::custom("sparse absorb MLA expects B == 1"));
            }
        } else {
            let scale_bf = Array::from_f32(self.scale).as_dtype(q_pe.dtype())?;
            let mut pe_scores = mlx_rs::ops::matmul(
                &q_pe.multiply(&scale_bf)?,
                &all_kpe.swap_axes(-1, -2)?,
            )?
            .as_dtype(q_abs.dtype())?;
            if l > 1 {
                let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[1, 1, l, 1])?;
                let k_pos = mlx_rs::ops::arange::<_, i32>(0, s, 1)?.reshape(&[1, 1, 1, s])?;
                let valid = k_pos.le(&q_pos)?;
                let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(pe_scores.dtype())?;
                pe_scores = mlx_rs::ops::r#where(&valid, &pe_scores, &neg_inf)?;
            }
            fast_sdpa(&q_abs, all_kv, all_kv, self.scale, Some(&pe_scores), false)?
        };

        mlx_rs::ops::matmul(&out_latent, &self.unembed_out_t)
    }

    /// ADR 0007 Tier A/B sparse absorb attention using pre-gathered `(kv_sel, kpe_sel)` rows.
    #[allow(clippy::too_many_arguments)]
    fn attention_absorb_pre_gathered(
        &self,
        l: i32,
        q_nope: &Array,
        q_pe: &Array,
        kv_sel: &Array,
        kpe_sel: &Array,
        offset: i32,
        tk: &Array,
    ) -> Result<Array, Exception> {
        let h = self.num_heads_local;
        let k_sel = tk.shape()[3];
        let idx_2d = tk.reshape(&[l, k_sel])?;
        let q_abs = mlx_rs::ops::matmul(q_nope, &self.embed_q_t)?;
        let qa_b = q_abs
            .index((0, .., .., ..))
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[l, h, 1, self.kv_lora_rank])?;
        let qp_b = q_pe
            .index((0, .., .., ..))
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[l, h, 1, self.qk_rope_head_dim])?;
        let scale_bf = Array::from_f32(self.scale).as_dtype(qp_b.dtype())?;
        let mut pe_scores = mlx_rs::ops::matmul(
            &qp_b.multiply(&scale_bf)?,
            &kpe_sel.swap_axes(-1, -2)?,
        )?
        .as_dtype(qa_b.dtype())?;
        if l > 1 {
            let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[l, 1, 1, 1])?;
            let valid = idx_2d.reshape(&[l, 1, 1, k_sel])?.le(&q_pos)?;
            let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(pe_scores.dtype())?;
            pe_scores = mlx_rs::ops::r#where(&valid, &pe_scores, &neg_inf)?;
        }
        let sdpa = fast_sdpa(&qa_b, kv_sel, kv_sel, self.scale, Some(&pe_scores), false)?;
        let out_latent = sdpa
            .reshape(&[l, h, self.kv_lora_rank])?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, h, l, self.kv_lora_rank])?;
        mlx_rs::ops::matmul(&out_latent, &self.unembed_out_t)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill(
        &self,
        b: i32,
        l: i32,
        s: i32,
        q_nope: &Array,
        q_pe: &Array,
        all_kv: &Array,
        all_kpe: &Array,
        offset: i32,
        topk: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = self.num_heads_local;
        let k_nope = mlx_rs::ops::matmul(all_kv, &self.embed_q)?;
        let v = mlx_rs::ops::matmul(all_kv, &self.unembed_out_t)?;

        let k_pe_b = mlx_rs::ops::broadcast_to(all_kpe, &[b, h, s, self.qk_rope_head_dim])?;
        let q_full = mlx_rs::ops::concatenate_axis(&[q_nope, q_pe], -1)?;
        let k_full = mlx_rs::ops::concatenate_axis(&[&k_nope, &k_pe_b], -1)?;

        if let Some(tk) = topk {
            let zeros = mlx_rs::ops::zeros_dtype(&[b, 1, l, s], Dtype::Bool)?;
            let trues = Array::from_bool(true);
            let mut sparse_mask = put_along_axis_bool(&zeros, tk, &trues, -1)?;
            let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[1, 1, l, 1])?;
            let k_pos = mlx_rs::ops::arange::<_, i32>(0, s, 1)?.reshape(&[1, 1, 1, s])?;
            let causal = k_pos.le(&q_pos)?;
            sparse_mask = mlx_rs::ops::logical_and(&sparse_mask, &causal)?;
            fast_sdpa(&q_full, &k_full, &v, self.scale, Some(&sparse_mask), false)
        } else {
            fast_sdpa(&q_full, &k_full, &v, self.scale, None, true)
        }
    }
}

fn put_along_axis_bool(a: &Array, indices: &Array, values: &Array, axis: i32) -> Result<Array, Exception> {
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_put_along_axis(
            &mut out,
            a.as_ptr(),
            indices.as_ptr(),
            values.as_ptr(),
            axis,
            stream.as_ptr(),
        );
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_put_along_axis failed"));
        }
        Ok(Array::from_ptr(out))
    }
}

fn apply_causal_mask_f32(scores: &Array, offset: i32, l: i32, s: i32) -> Result<Array, Exception> {
    let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[1, 1, l, 1])?;
    let k_pos = mlx_rs::ops::arange::<_, i32>(0, s, 1)?.reshape(&[1, 1, 1, s])?;
    let valid = k_pos.le(&q_pos)?;
    let neg_inf = Array::from_f32(f32::NEG_INFINITY);
    mlx_rs::ops::r#where(&valid, scores, &neg_inf)
}

pub fn fast_rms_norm(x: &Array, w: &Array, eps: f32) -> Result<Array, Exception> {
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_fast_rms_norm(&mut out, x.as_ptr(), w.as_ptr(), eps, stream.as_ptr());
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_fast_rms_norm failed"));
        }
        Ok(Array::from_ptr(out))
    }
}

pub fn fast_layer_norm(x: &Array, w: &Array, b: &Array, eps: f32) -> Result<Array, Exception> {
    let stream = mlx_rs::Stream::task_local_or_default();
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_fast_layer_norm(&mut out, x.as_ptr(), w.as_ptr(), b.as_ptr(), eps, stream.as_ptr());
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_fast_layer_norm failed"));
        }
        Ok(Array::from_ptr(out))
    }
}

pub fn fast_rope(
    x: &Array,
    dims: i32,
    traditional: bool,
    base: f32,
    offset: i32,
) -> Result<Array, Exception> {
    let stream = mlx_rs::Stream::task_local_or_default();
    let opt_base = mlx_sys::mlx_optional_float {
        value: base,
        has_value: true,
    };
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_fast_rope(
            &mut out,
            x.as_ptr(),
            dims,
            traditional,
            opt_base,
            1.0f32,
            offset,
            mlx_sys::mlx_array_new(),
            stream.as_ptr(),
        );
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_fast_rope failed"));
        }
        Ok(Array::from_ptr(out))
    }
}

pub fn fast_sdpa(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
    causal: bool,
) -> Result<Array, Exception> {
    if causal {
        mlx_rs::fast::scaled_dot_product_attention(
            q,
            k,
            v,
            scale,
            mlx_rs::fast::ScaledDotProductAttentionMask::Causal,
        )
    } else if let Some(m) = mask {
        mlx_rs::fast::scaled_dot_product_attention(
            q,
            k,
            v,
            scale,
            mlx_rs::fast::ScaledDotProductAttentionMask::Array(m),
        )
    } else {
        mlx_rs::fast::scaled_dot_product_attention(q, k, v, scale, None)
    }
}

pub fn make_indexer(
    cfg: &Glm53Config,
    wq_b: Fp8Linear,
    k_norm_weight: Array,
    k_norm_bias: Array,
    weights_proj: Array,
) -> Result<Indexer, Exception> {
    let weights_proj_t = mlx_rs::ops::contiguous(&weights_proj.t())?;
    weights_proj_t.eval()?;
    Ok(Indexer {
        wq_b,
        k_norm_weight,
        k_norm_bias,
        weights_proj_t,
        n_heads: cfg.index_n_heads,
        head_dim: cfg.index_head_dim,
        rope_head_dim: cfg.qk_rope_head_dim,
        index_topk: cfg.index_topk,
        rope_theta: cfg.effective_rope_theta(),
        rope_traditional: cfg.indexer_rope_interleave,
    })
}
