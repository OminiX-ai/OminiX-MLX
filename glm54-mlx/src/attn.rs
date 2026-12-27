//! GLM-5.4 Multi-Head Latent Attention (MLA) + WHT Lightning Indexer + Dual-Bank Cycle-1 SWA.
//!
//! Key architectural features vs GLM-5.3:
//! - Interleaved 3-axis MRoPE (`mrope_section = [8, 12, 12]`) via `ominix_ops::glm_loop_ops`.
//! - Single-launch fused MRoPE + 128-dim orthonormal Walsh-Hadamard Transform (`mrope_wht_128`)
//!   for Lightning Indexer Q and K (bit-exact to HF `GlmLoopIndexer`).
//! - Dual-Bank Cycle-1 Attention:
//!   - Bank A (Global Sparse): Cycle-0's full KV bank masked strictly to Cycle-0's `topk_indices`.
//!   - Bank B (Local SWA): Cycle-1's compact SWA KV bank (`loop_swa_window = 128`, ~5 MB RAM).
//!   - Single concatenated softmax over `[Bank A, Bank B]` (overlapping positions intentionally occur twice,
//!     exact match to Transformers / TokenSpeed / TensorFold).
//!   - Absorb mode (`L <= 16`) gathers `<= 2048` Bank A + `<= 143` Bank B compressed vectors into ONE SDPA!
//! - Strictly respects `cfg.text.rms_norm_eps` (`1e-5`) for MLA RMSNorms and `1e-6` for `indexer.k_norm`.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::cache::{LayerCache, SwaLayerCache};
use crate::config::Glm54Config;
use crate::dist::{maybe_all_sum, Group};
use crate::fp8::{Fp8Kernels, Fp8Linear};
use crate::glm_loop_ops::GlmLoopOps;
use crate::idx_score::IdxScoreKernel;

/// Precomputed MRoPE tables (`inv_freq [rope_dim/2]` F32, `axis_map [rope_dim/2]` Int32).
pub struct MropeTables {
    pub inv_freq: Array,
    pub axis_map: Array,
    pub rope_dim: i32,
}

pub struct Indexer {
    pub wq_b: Fp8Linear,
    pub k_norm_weight: Array,
    pub k_norm_bias: Array,
    /// Pre-transposed BF16 `[hidden_size, index_n_heads]` (half DRAM, FP32-accumulated Metal GEMM).
    pub weights_proj_t: Array,
    pub n_heads: i32,
    pub head_dim: i32,
    pub rope_head_dim: i32,
    pub index_topk: i32,
}

/// Bank A KV handoff from Loop Cycle 0 to Cycle 1+, carrying both the full Bank A views
/// and (during sparse absorb decode/verify `L <= 16`) the already-gathered top-k rows so
/// Cycle 1 avoids 100% of redundant `take_axis` random gathers across all 28 loop layers!
pub struct Cycle0KvHandoff {
    /// Full `[1, 1, S, D]` Bank A views (`None` during ADR 0007 Tier A/B sparse decode where
    /// `gathered` already supplies the exact Top-K rows without materializing full BF16 KV!).
    pub full: Option<(Array, Array)>,
    pub gathered: Option<(Array, Array)>,
}

impl Indexer {
    /// Update WHT indexer key cache from already LayerNorm+MRoPE+WHT'd `k_ready [B, 1, L, D_idx]`.
    /// Only computes `wq_b`, `weights_proj`, and Metal 4 NAX scoring when `S > index_topk`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_kready(
        &self,
        x: &Array,        // [B, L, D]
        qr: &Array,       // [B, L, q_lora_rank]
        k_ready: &Array,  // [B, 1, L, D_idx] (already MRoPE + WHT!)
        pos_ids: &Array,  // [3, L] Int32
        mrope: &MropeTables,
        cache: &mut LayerCache,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        loop_ops: &GlmLoopOps,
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

        // q: wq_b(qr) -> [B, H_idx, L, D_idx] -> fused MRoPE + WHT!
        let q_raw = fp8
            .linear(qr, &self.wq_b)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = loop_ops.mrope_wht(
            &q_raw,
            pos_ids,
            &mrope.inv_freq,
            &mrope.axis_map,
            self.rope_head_dim,
        )?;

        // BF16 matmul accumulates in FP32 inside Metal GEMM (4.3x faster & half DRAM vs F32 cast)
        let w_bf = mlx_rs::ops::matmul(x, &self.weights_proj_t)?;

        let scores_2d = if b == 1 {
            let q_rows = q.index((0, .., .., ..)).transpose_axes(&[1, 0, 2])?; // [L, 32, 128]
            let w_rows = w_bf.index((0, .., ..)); // [L, 32] BF16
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
                let w32 = w_bf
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
    /// Fused `[q_a_proj ; kv_a_padded ; optional indexer.wk]` along axis 0.
    pub qkv_a_proj: Fp8Linear,
    pub kv_a_padded_rows: i32,
    pub q_a_layernorm: Array,
    pub q_b_proj: Fp8Linear,
    pub kv_a_layernorm: Array,
    /// Unpacked BF16 `[H_local, kv_lora_rank, qk_nope_head_dim]` (prefill).
    pub embed_q: Array,
    /// Pre-transposed contiguous `[H_local, qk_nope_head_dim, kv_lora_rank]` (absorb decode).
    pub embed_q_t: Array,
    /// Pre-transposed contiguous `[H_local, kv_lora_rank, v_head_dim]`.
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
    pub rms_norm_eps: f32,
    pub loop_swa_window: i32,
}

impl MlaAttention {
    /// Fuse `q_a_proj` + `kv_a_proj_with_mqa` (padded to multiple of 128) + optional `indexer.wk`.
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
        let wk_t = mlx_rs::ops::contiguous(&v.index((.., ..qk_nope, ..)))?;
        let wk = mlx_rs::ops::contiguous(&wk_t.swap_axes(-1, -2)?)?;
        let wv_t = mlx_rs::ops::contiguous(&v.index((.., qk_nope.., ..)).swap_axes(-1, -2)?)?;
        Ok((wk, wk_t, wv_t))
    }

    /// Standard single-bank forward (Prelude, Loop Cycle 0, Coda, and Layer 78 MTP).
    /// Returns `(attn_out, topk_out, (all_kv, all_kpe))` so Loop Cycle 0 can hand its KV bank
    /// and top-k selection to Cycle 1+.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full(
        &self,
        x: &Array,       // [B, L, D]
        pos_ids: &Array, // [3, L] Int32
        mrope: &MropeTables,
        cache: &mut LayerCache,
        prev_topk: Option<&Array>,
        reuse_topk_override: Option<&Array>,
        fp8: &Fp8Kernels,
        idx_kernel: &IdxScoreKernel,
        loop_ops: &GlmLoopOps,
        group: Option<&Group>,
    ) -> Result<(Array, Option<Array>, Cycle0KvHandoff), Exception> {
        let b = x.shape()[0];
        let l = x.shape()[1];
        let h = self.num_heads_local;
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let offset = cache.offset;

        let qkv = fp8.linear(x, &self.qkv_a_proj)?;

        let qr_raw = qkv.index((.., .., ..self.q_lora_rank));
        let kv_start = self.q_lora_rank;
        let kv_mid = kv_start + self.kv_lora_rank;
        let kv_end = kv_mid + self.qk_rope_head_dim;
        let compressed_kv = qkv.index((.., .., kv_start..kv_mid));
        let k_pe_raw = qkv
            .index((.., .., kv_mid..kv_end))
            .reshape(&[b, l, 1, self.qk_rope_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let qr = fast_rms_norm(&qr_raw, &self.q_a_layernorm, self.rms_norm_eps)?;
        let kv_latent_cur = fast_rms_norm(&compressed_kv, &self.kv_a_layernorm, self.rms_norm_eps)?
            .reshape(&[b, 1, l, self.kv_lora_rank])?;
        let k_pe = loop_ops.mrope_interleave(
            &k_pe_raw,
            pos_ids,
            &mrope.inv_freq,
            &mrope.axis_map,
            self.qk_rope_head_dim,
        )?;

        let idx_k_ready = if let Some(ref idx) = self.indexer {
            let wk_start = self.q_lora_rank + self.kv_a_padded_rows;
            let k_raw = qkv.index((.., .., wk_start..));
            // GlmLoopIndexerLayerNorm explicitly uses eps=1e-6 in FP32
            let kn = fast_layer_norm_f32(&k_raw, &idx.k_norm_weight, &idx.k_norm_bias, 1e-6)?;
            let kn4 = kn.reshape(&[b, 1, l, idx.head_dim])?;
            let kr = loop_ops.mrope_wht(
                &kn4,
                pos_ids,
                &mrope.inv_freq,
                &mrope.axis_map,
                idx.rope_head_dim,
            )?;
            Some(kr)
        } else {
            None
        };

        let q = fp8
            .linear(&qr, &self.q_b_proj)?
            .reshape(&[b, l, h, q_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q_nope = q.index((.., .., .., ..self.qk_nope_head_dim));
        let q_pe_raw = q.index((.., .., .., self.qk_nope_head_dim..));
        let q_pe = loop_ops.mrope_interleave(
            &q_pe_raw,
            pos_ids,
            &mrope.inv_freq,
            &mrope.axis_map,
            self.qk_rope_head_dim,
        )?;

        let l1_full = cache.update_mla_tiered(&kv_latent_cur, &k_pe)?;
        let s = cache.offset;

        let topk_out = if let Some(ref idx) = self.indexer {
            idx.forward_from_kready(
                x,
                &qr,
                idx_k_ready.as_ref().unwrap(),
                pos_ids,
                mrope,
                cache,
                reuse_topk_override,
                fp8,
                idx_kernel,
                loop_ops,
            )?
        } else {
            prev_topk.cloned()
        };

        let (attn_out, gathered, handoff_full) = if l <= 16 {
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
            if let Some((kv_sel, kpe_sel)) = tiered_gather {
                let ao = self.attention_absorb_single_pre_gathered(
                    l,
                    &q_nope,
                    &q_pe,
                    &kv_sel,
                    &kpe_sel,
                    offset,
                    topk_out.as_ref().unwrap(),
                )?;
                (ao, Some((kv_sel, kpe_sel)), None)
            } else {
                let (all_kv, all_kpe) = match l1_full {
                    Some(pair) => pair,
                    None => cache
                        .materialize_mla_4d()?
                        .ok_or_else(|| Exception::custom("missing MLA cache after update"))?,
                };
                let (ao, g) = self.attention_absorb_single(
                    b,
                    l,
                    s,
                    &q_nope,
                    &q_pe,
                    &all_kv,
                    &all_kpe,
                    offset,
                    topk_out.as_ref(),
                )?;
                (ao, g, Some((all_kv, all_kpe)))
            }
        } else {
            let (all_kv, all_kpe) = match l1_full {
                Some(pair) => pair,
                None => cache
                    .materialize_mla_4d()?
                    .ok_or_else(|| Exception::custom("missing MLA cache after prefill update"))?,
            };
            let ao = self.attention_prefill_single(
                b,
                l,
                s,
                &q_nope,
                &q_pe,
                &all_kv,
                &all_kpe,
                offset,
                topk_out.as_ref(),
            )?;
            (ao, None, Some((all_kv, all_kpe)))
        };

        let flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, h * self.v_head_dim])?;
        let y = fp8.linear(&flat, &self.o_proj)?;
        let y = maybe_all_sum(group, y)?;
        Ok((
            y,
            topk_out,
            Cycle0KvHandoff {
                full: handoff_full,
                gathered,
            },
        ))
    }

    /// Dual-Bank forward for Loop Cycle 1+:
    /// - Skips indexer completely (reuses `prefix_topk` from Cycle 0).
    /// - Reuses Cycle 0's already-gathered Bank A rows during sparse absorb decode/verify!
    /// - Writes new KV into compact `swa_cache` (`loop_swa_window = 128`).
    /// - Performs ONE single softmax over `CONCAT(Bank A [Cycle 0 top-k], Bank B [Cycle 1 SWA])`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dual_bank(
        &self,
        x: &Array,       // [B, L, D]
        pos_ids: &Array, // [3, L] Int32
        mrope: &MropeTables,
        swa_cache: &mut SwaLayerCache,
        prefix_handoff: &Cycle0KvHandoff,
        prefix_topk: Option<&Array>,
        fp8: &Fp8Kernels,
        loop_ops: &GlmLoopOps,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let b = x.shape()[0];
        let l = x.shape()[1];
        let h = self.num_heads_local;
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let offset = swa_cache.offset;

        let qkv = fp8.linear(x, &self.qkv_a_proj)?;

        let qr_raw = qkv.index((.., .., ..self.q_lora_rank));
        let kv_start = self.q_lora_rank;
        let kv_mid = kv_start + self.kv_lora_rank;
        let kv_end = kv_mid + self.qk_rope_head_dim;
        let compressed_kv = qkv.index((.., .., kv_start..kv_mid));
        let k_pe_raw = qkv
            .index((.., .., kv_mid..kv_end))
            .reshape(&[b, l, 1, self.qk_rope_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let qr = fast_rms_norm(&qr_raw, &self.q_a_layernorm, self.rms_norm_eps)?;
        let kv_latent_cur = fast_rms_norm(&compressed_kv, &self.kv_a_layernorm, self.rms_norm_eps)?
            .reshape(&[b, 1, l, self.kv_lora_rank])?;
        let k_pe = loop_ops.mrope_interleave(
            &k_pe_raw,
            pos_ids,
            &mrope.inv_freq,
            &mrope.axis_map,
            self.qk_rope_head_dim,
        )?;

        let q = fp8
            .linear(&qr, &self.q_b_proj)?
            .reshape(&[b, l, h, q_head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q_nope = q.index((.., .., .., ..self.qk_nope_head_dim));
        let q_pe_raw = q.index((.., .., .., self.qk_nope_head_dim..));
        let q_pe = loop_ops.mrope_interleave(
            &q_pe_raw,
            pos_ids,
            &mrope.inv_freq,
            &mrope.axis_map,
            self.qk_rope_head_dim,
        )?;

        let (win_kv_b, win_kpe_b, win_start_pos) = swa_cache.update_swa(&kv_latent_cur, &k_pe)?;

        let attn_out = if l <= 16 {
            self.attention_absorb_dual(
                b,
                l,
                &q_nope,
                &q_pe,
                prefix_handoff.full.as_ref(),
                prefix_handoff.gathered.as_ref(),
                &win_kv_b,
                &win_kpe_b,
                win_start_pos,
                offset,
                prefix_topk,
            )?
        } else {
            let (ref all_kv_a, ref all_kpe_a) = prefix_handoff
                .full
                .as_ref()
                .ok_or_else(|| Exception::custom("prefill_dual requires full Bank A handoff"))?;
            self.attention_prefill_dual(
                b,
                l,
                &q_nope,
                &q_pe,
                all_kv_a,
                all_kpe_a,
                &win_kv_b,
                &win_kpe_b,
                win_start_pos,
                offset,
                prefix_topk,
            )?
        };

        let flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, h * self.v_head_dim])?;
        let y = fp8.linear(&flat, &self.o_proj)?;
        maybe_all_sum(group, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_absorb_single(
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
    ) -> Result<(Array, Option<(Array, Array)>), Exception> {
        let h = self.num_heads_local;
        let q_abs = mlx_rs::ops::matmul(q_nope, &self.embed_q_t)?; // [B, H, L, kv_lora]

        let (out_latent, gathered) = if let Some(tk) = topk {
            let k_sel = tk.shape()[3];
            if b == 1 {
                let idx_2d = tk.reshape(&[l, k_sel])?;
                let kv_2d = all_kv.index((0, 0, .., ..));
                let kpe_2d = all_kpe.index((0, 0, .., ..));
                let kv_sel = kv_2d.take_axis(&idx_2d, 0)?.reshape(&[l, 1, k_sel, self.kv_lora_rank])?;
                let kpe_sel = kpe_2d.take_axis(&idx_2d, 0)?.reshape(&[l, 1, k_sel, self.qk_rope_head_dim])?;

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

                let sdpa = fast_sdpa(&qa_b, &kv_sel, &kv_sel, self.scale, Some(&pe_scores), false)?;
                let lat = sdpa
                    .reshape(&[l, h, self.kv_lora_rank])?
                    .transpose_axes(&[1, 0, 2])?
                    .reshape(&[1, h, l, self.kv_lora_rank])?;
                (lat, Some((kv_sel, kpe_sel)))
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
            (
                fast_sdpa(&q_abs, all_kv, all_kv, self.scale, Some(&pe_scores), false)?,
                None,
            )
        };

        Ok((mlx_rs::ops::matmul(&out_latent, &self.unembed_out_t)?, gathered))
    }

    /// ADR 0007 Tier A/B sparse absorb single-bank attention on pre-gathered `(kv_sel, kpe_sel)`.
    #[allow(clippy::too_many_arguments)]
    fn attention_absorb_single_pre_gathered(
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
    fn attention_absorb_dual(
        &self,
        b: i32,
        l: i32,
        q_nope: &Array,
        q_pe: &Array,
        full_a: Option<&(Array, Array)>,
        pre_gathered_a: Option<&(Array, Array)>,
        win_kv_b: &Array,
        win_kpe_b: &Array,
        win_start_pos: i32,
        offset: i32,
        prefix_topk: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = self.num_heads_local;
        let s_b = win_kv_b.shape()[2];
        let q_abs = mlx_rs::ops::matmul(q_nope, &self.embed_q_t)?; // [B, H, L, kv_lora]
        let swa_win = Array::from_int(self.loop_swa_window);
        let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(q_abs.dtype())?;

        let out_latent = if let Some(tk) = prefix_topk {
            if b != 1 {
                return Err(Exception::custom("sparse dual-bank absorb MLA expects B == 1"));
            }
            let k_sel = tk.shape()[3];
            let idx_2d = tk.reshape(&[l, k_sel])?;
            // Reuse Cycle 0's already-gathered Bank A rows (eliminates 28x take_axis random gather!)
            let (kv_a_sel, kpe_a_sel) = if let Some((ref gkv, ref gpe)) = pre_gathered_a {
                (gkv.clone(), gpe.clone())
            } else {
                let (ref all_kv_a, ref all_kpe_a) = full_a.ok_or_else(|| {
                    Exception::custom("dual-bank sparse absorb needs pre_gathered_a or full_a")
                })?;
                let kv_a_2d = all_kv_a.index((0, 0, .., ..));
                let kpe_a_2d = all_kpe_a.index((0, 0, .., ..));
                (
                    kv_a_2d
                        .take_axis(&idx_2d, 0)?
                        .reshape(&[l, 1, k_sel, self.kv_lora_rank])?,
                    kpe_a_2d
                        .take_axis(&idx_2d, 0)?
                        .reshape(&[l, 1, k_sel, self.qk_rope_head_dim])?,
                )
            };

            let qa_b = q_abs
                .index((0, .., .., ..))
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[l, h, 1, self.kv_lora_rank])?;
            let qp_b = q_pe
                .index((0, .., .., ..))
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[l, h, 1, self.qk_rope_head_dim])?;

            let scale_bf = Array::from_f32(self.scale).as_dtype(qp_b.dtype())?;
            let qp_scaled = qp_b.multiply(&scale_bf)?;

            // Bank A PE scores + causal mask on gathered indices
            let mut pe_a = mlx_rs::ops::matmul(&qp_scaled, &kpe_a_sel.swap_axes(-1, -2)?)?
                .as_dtype(qa_b.dtype())?;
            let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[l, 1, 1, 1])?;
            if l > 1 {
                let valid_a = idx_2d.reshape(&[l, 1, 1, k_sel])?.le(&q_pos)?;
                pe_a = mlx_rs::ops::r#where(&valid_a, &pe_a, &neg_inf)?;
            }

            // Bank B PE scores + strict SWA causal mask: (k_pos <= q_pos) & (q_pos - k_pos < swa_window)
            let kv_b_rep = mlx_rs::ops::broadcast_to(win_kv_b, &[l, 1, s_b, self.kv_lora_rank])?;
            let kpe_b_rep = mlx_rs::ops::broadcast_to(win_kpe_b, &[l, 1, s_b, self.qk_rope_head_dim])?;
            let mut pe_b = mlx_rs::ops::matmul(&qp_scaled, &kpe_b_rep.swap_axes(-1, -2)?)?
                .as_dtype(qa_b.dtype())?;
            let k_pos_b = mlx_rs::ops::arange::<_, i32>(win_start_pos, win_start_pos + s_b, 1)?
                .reshape(&[1, 1, 1, s_b])?;
            let valid_b = mlx_rs::ops::logical_and(
                &k_pos_b.le(&q_pos)?,
                &q_pos.subtract(&k_pos_b)?.lt(&swa_win)?,
            )?;
            pe_b = mlx_rs::ops::r#where(&valid_b, &pe_b, &neg_inf)?;

            // Single concatenated softmax over [Bank A (<=2048), Bank B (<=143)]
            let kv_cat = mlx_rs::ops::concatenate_axis(&[&kv_a_sel, &kv_b_rep], 2)?;
            let pe_cat = mlx_rs::ops::concatenate_axis(&[&pe_a, &pe_b], 3)?;
            let sdpa = fast_sdpa(&qa_b, &kv_cat, &kv_cat, self.scale, Some(&pe_cat), false)?;
            sdpa.reshape(&[l, h, self.kv_lora_rank])?
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[1, h, l, self.kv_lora_rank])?
        } else {
            // S_a <= index_topk: all causal Bank A positions are active
            let (ref all_kv_a, ref all_kpe_a) = full_a.ok_or_else(|| {
                Exception::custom("dual-bank dense absorb needs full Bank A handoff")
            })?;
            let s_a = all_kv_a.shape()[2];
            let scale_bf = Array::from_f32(self.scale).as_dtype(q_pe.dtype())?;
            let qp_scaled = q_pe.multiply(&scale_bf)?;

            let mut pe_a = mlx_rs::ops::matmul(&qp_scaled, &all_kpe_a.swap_axes(-1, -2)?)?
                .as_dtype(q_abs.dtype())?;
            let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[1, 1, l, 1])?;
            if l > 1 {
                let k_pos_a = mlx_rs::ops::arange::<_, i32>(0, s_a, 1)?.reshape(&[1, 1, 1, s_a])?;
                let valid_a = k_pos_a.le(&q_pos)?;
                pe_a = mlx_rs::ops::r#where(&valid_a, &pe_a, &neg_inf)?;
            }

            let mut pe_b = mlx_rs::ops::matmul(&qp_scaled, &win_kpe_b.swap_axes(-1, -2)?)?
                .as_dtype(q_abs.dtype())?;
            let k_pos_b = mlx_rs::ops::arange::<_, i32>(win_start_pos, win_start_pos + s_b, 1)?
                .reshape(&[1, 1, 1, s_b])?;
            let valid_b = mlx_rs::ops::logical_and(
                &k_pos_b.le(&q_pos)?,
                &q_pos.subtract(&k_pos_b)?.lt(&swa_win)?,
            )?;
            pe_b = mlx_rs::ops::r#where(&valid_b, &pe_b, &neg_inf)?;

            let kv_cat = mlx_rs::ops::concatenate_axis(&[all_kv_a, win_kv_b], 2)?;
            let pe_cat = mlx_rs::ops::concatenate_axis(&[&pe_a, &pe_b], 3)?;
            fast_sdpa(&q_abs, &kv_cat, &kv_cat, self.scale, Some(&pe_cat), false)?
        };

        mlx_rs::ops::matmul(&out_latent, &self.unembed_out_t)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_single(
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

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_dual(
        &self,
        b: i32,
        l: i32,
        q_nope: &Array,
        q_pe: &Array,
        all_kv_a: &Array,
        all_kpe_a: &Array,
        win_kv_b: &Array,
        win_kpe_b: &Array,
        win_start_pos: i32,
        offset: i32,
        prefix_topk: Option<&Array>,
    ) -> Result<Array, Exception> {
        let h = self.num_heads_local;
        let s_a = all_kv_a.shape()[2];
        let s_b = win_kv_b.shape()[2];

        // Expand Bank A and Bank B in one concatenated KV expansion to minimize matmul launches
        let kv_cat = mlx_rs::ops::concatenate_axis(&[all_kv_a, win_kv_b], 2)?;
        let kpe_cat = mlx_rs::ops::concatenate_axis(&[all_kpe_a, win_kpe_b], 2)?;
        let k_nope = mlx_rs::ops::matmul(&kv_cat, &self.embed_q)?;
        let v = mlx_rs::ops::matmul(&kv_cat, &self.unembed_out_t)?;
        let k_pe_b = mlx_rs::ops::broadcast_to(&kpe_cat, &[b, h, s_a + s_b, self.qk_rope_head_dim])?;
        let q_full = mlx_rs::ops::concatenate_axis(&[q_nope, q_pe], -1)?;
        let k_full = mlx_rs::ops::concatenate_axis(&[&k_nope, &k_pe_b], -1)?;

        let q_pos = mlx_rs::ops::arange::<_, i32>(offset, offset + l, 1)?.reshape(&[1, 1, l, 1])?;
        let k_pos_a = mlx_rs::ops::arange::<_, i32>(0, s_a, 1)?.reshape(&[1, 1, 1, s_a])?;
        let causal_a = k_pos_a.le(&q_pos)?;
        let mask_a = if let Some(tk) = prefix_topk {
            let zeros = mlx_rs::ops::zeros_dtype(&[b, 1, l, s_a], Dtype::Bool)?;
            let trues = Array::from_bool(true);
            let sparse = put_along_axis_bool(&zeros, tk, &trues, -1)?;
            mlx_rs::ops::logical_and(&sparse, &causal_a)?
        } else {
            mlx_rs::ops::broadcast_to(&causal_a, &[b, 1, l, s_a])?
        };

        let k_pos_b = mlx_rs::ops::arange::<_, i32>(win_start_pos, win_start_pos + s_b, 1)?
            .reshape(&[1, 1, 1, s_b])?;
        let swa_win = Array::from_int(self.loop_swa_window);
        let mask_b_1 = mlx_rs::ops::logical_and(
            &k_pos_b.le(&q_pos)?,
            &q_pos.subtract(&k_pos_b)?.lt(&swa_win)?,
        )?;
        let mask_b = mlx_rs::ops::broadcast_to(&mask_b_1, &[b, 1, l, s_b])?;

        let mask_full = mlx_rs::ops::concatenate_axis(&[&mask_a, &mask_b], -1)?;
        fast_sdpa(&q_full, &k_full, &v, self.scale, Some(&mask_full), false)
    }
}

pub fn make_indexer(
    cfg: &Glm54Config,
    wq_b: Fp8Linear,
    k_norm_weight: Array,
    k_norm_bias: Array,
    weights_proj: Array,
) -> Result<Indexer, Exception> {
    let weights_proj_t =
        mlx_rs::ops::contiguous(&weights_proj.as_dtype(Dtype::Bfloat16)?.t())?;
    Ok(Indexer {
        wq_b,
        k_norm_weight: k_norm_weight.as_dtype(Dtype::Float32)?,
        k_norm_bias: k_norm_bias.as_dtype(Dtype::Float32)?,
        weights_proj_t,
        n_heads: cfg.text.index_n_heads,
        head_dim: cfg.text.index_head_dim,
        rope_head_dim: cfg.text.qk_rope_head_dim,
        index_topk: cfg.text.index_topk,
    })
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

/// Official `GlmLoopIndexerLayerNorm`: computes LayerNorm in FP32 with `eps`, then casts back to `x.dtype()`.
pub fn fast_layer_norm_f32(x: &Array, w_f32: &Array, b_f32: &Array, eps: f32) -> Result<Array, Exception> {
    let orig_dtype = x.dtype();
    let x32 = x.as_dtype(Dtype::Float32)?;
    let stream = mlx_rs::Stream::task_local_or_default();
    let out32 = unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let st = mlx_sys::mlx_fast_layer_norm(
            &mut out,
            x32.as_ptr(),
            w_f32.as_ptr(),
            b_f32.as_ptr(),
            eps,
            stream.as_ptr(),
        );
        if st != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Exception::custom("mlx_fast_layer_norm failed"));
        }
        Array::from_ptr(out)
    };
    out32.as_dtype(orig_dtype)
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
