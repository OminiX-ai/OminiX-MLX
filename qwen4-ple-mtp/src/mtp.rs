//! 1-layer hybrid Multi-Token Prediction (MTP) speculative drafter + verification loop
//! for Qwen4-35B-A3B.
//!
//! Matches `mtp.*` in both `Qwen/Qwen4-35B-A3B` and `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`:
//! - `mtp.num_hidden_layers = 1`, `layer_types = ["full_attention"]`, `rope_theta = 1e7`
//! - Input fusion across all `hc_count` residual streams:
//!   `fc_embedding(pre_fc_norm_embedding(tok_emb))[:, :, None, :] + fc_hidden(pre_fc_norm_hidden(hc_hidden).reshape(..., HC, H))`
//! - 1 decoder layer with:
//!   - `attn_hyper_connection` (`Qwen4GatedResidual`, 4 streams)
//!   - `self_attn` (double-width gated `q_proj`, `k_proj`, `v_proj`, `o_proj`, zero-centered `q_norm`/`k_norm`,
//!     partial RoPE `rope_theta = 1e7`, optional QSA sparse indexer when `kv_len > indexer_budget`)
//!   - `mlp_hyper_connection` (`Qwen4GatedResidual`, 4 streams)
//!   - `mlp` (`Qwen4SparseMoeBlock`: top-k router + `switch_mlp` quantized/dense experts + gated `shared_expert`)
//! - Final `hyper_connection_mixer` (`Qwen4GatedResidual` without `block_inject_weight`) -> shared `lm_head`
//! - [`MtpSpeculativeDecoder`]: multi-step autoregressive MTP drafting, single-pass batched target
//!   verification, exact greedy & lossless stochastic rejection sampling, and synchronized target + MTP
//!   KV cache rollback / re-sync.

use std::collections::HashMap;

use mlx_rs::{
    argmax_axis,
    builder::Builder,
    module::Module,
    nn,
    ops::{
        argpartition_axis, concatenate_axis, expand_dims, gather_mm, gather_qmm, matmul, maximum,
        sigmoid, softmax_axis, zeros_dtype,
    },
    ops::indexing::{take_along_axis, Ellipsis, IndexMutOp, IndexOp, NewAxis},
    quantization::MaybeQuantized,
    transforms::eval,
    Array, Dtype,
};
use mlx_rs_core::utils::{initialize_rope, scaled_dot_product_attention, SdpaMask};

use crate::config::{QuantConfig, Qwen4TextConfig};
use crate::error::{Error, Result};
use crate::norm::Qwen4RmsNorm;
use crate::weights::{get_weight, infer_affine_quant_spec, load_maybe_quantized_linear};

// ---------------------------------------------------------------------------
// 4-Stream GatedResidual Hyper-Connection
// ---------------------------------------------------------------------------

/// Qwen4 multi-stream `GatedResidual` hyper-connection mixer (and optional block injector).
///
/// Matches `Qwen4MoeTextGatedResidual` (HF) and `Qwen4ExpGatedResidual` (oMLX).
#[derive(Debug)]
pub struct Qwen4GatedResidual {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub hc_lowrank: usize,
    pub hc_norm: Qwen4RmsNorm,
    pub input_mix_weight_down: MaybeQuantized<nn::Linear>,
    pub input_mix_weight_up: MaybeQuantized<nn::Linear>,
    /// Present for `attn_hyper_connection` and `mlp_hyper_connection`; `None` for final `hyper_connection_mixer`.
    pub block_inject_weight: Option<MaybeQuantized<nn::Linear>>,
}

impl Qwen4GatedResidual {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        hc_count: usize,
        hidden_size: usize,
        hc_lowrank: usize,
        eps: f32,
        use_combine: bool,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let hc_hidden = hc_count * hidden_size;
        let hc_norm = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.hc_norm.weight"))?,
            Some(hidden_size),
            eps,
        )?;
        let input_mix_weight_down = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.input_mix_weight_down"),
            hc_hidden,
            quant,
        )?;
        let input_mix_weight_up = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.input_mix_weight_up"),
            hc_lowrank,
            quant,
        )?;
        let block_inject_weight = if use_combine {
            Some(load_maybe_quantized_linear(
                weights,
                &format!("{prefix}.block_inject_weight"),
                hc_hidden,
                quant,
            )?)
        } else {
            None
        };
        Ok(Self {
            hc_count,
            hidden_size,
            hc_lowrank,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// Mix `hc_count` streams (`[B, L, HC * H]`) into `[B, L, H]`, plus optional
    /// per-stream injection weights `[B, L, HC]` when `block_inject_weight` is present.
    pub fn forward(&mut self, hyper_input: &Array) -> Result<(Array, Option<Array>)> {
        let shape = hyper_input.shape();
        let expected = self.hc_count * self.hidden_size;
        if shape.len() != 3 || shape[2] as usize != expected {
            return Err(Error::Mtp(format!(
                "GatedResidual expects [B, L, {expected}], got {shape:?}"
            )));
        }
        let b = shape[0];
        let l = shape[1];
        let hc = self.hc_count as i32;
        let h = self.hidden_size as i32;
        let normed = self.hc_norm.forward(hyper_input)?;
        let inv_hc = Array::from_f32(1.0 / (self.hc_count as f32)).as_dtype(normed.dtype())?;
        let down = self.input_mix_weight_down.forward(&normed)?;
        let mix_mid = nn::silu(down.multiply(&inv_hc)?)?;
        let mix_w = sigmoid(&self.input_mix_weight_up.forward(&mix_mid)?)?
            .reshape(&[b, l, hc, h])?;
        let streams = normed.reshape(&[b, l, hc, h])?;
        let mixed = mix_w.multiply(&streams)?.mean_axes(&[-2], false)?;

        let inject = match self.block_inject_weight.as_mut() {
            Some(proj) => {
                let raw = proj.forward(&normed)?.multiply(&inv_hc)?;
                let two = Array::from_f32(2.0).as_dtype(raw.dtype())?;
                let w = sigmoid(&raw)?.multiply(&two)?;
                Some(w)
            }
            None => None,
        };
        Ok((mixed, inject))
    }

    /// Inject a block's output (`[B, L, H]`) back into all `hc_count` streams (`[B, L, HC * H]`).
    pub fn inject(hyper_input: &Array, branch: &Array, injection_weights: &Array) -> Result<Array> {
        let b_exp = branch.index((.., .., NewAxis, ..)); // [B, L, 1, H]
        let w_exp = injection_weights.index((.., .., .., NewAxis)); // [B, L, HC, 1]
        let delta = b_exp.multiply(&w_exp)?.reshape(hyper_input.shape())?;
        Ok(hyper_input.add(&delta)?)
    }
}

// ---------------------------------------------------------------------------
// Trimmable KV + QSA Indexer Cache
// ---------------------------------------------------------------------------

/// Trimmable KV cache with optional QSA indexer key history for speculative rollback.
#[derive(Debug, Clone)]
pub struct TrimmableKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: usize,
    step: usize,
    /// Uncompressed indexer keys (`[B, kv_len, index_head_dim]`) retained for QSA scoring.
    index_keys: Option<Array>,
}

impl Default for TrimmableKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TrimmableKvCache {
    pub fn new() -> Self {
        Self::with_step(256)
    }

    pub fn with_step(step: usize) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            step: step.max(1),
            index_keys: None,
        }
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.keys = None;
        self.values = None;
        self.index_keys = None;
    }

    /// Evaluate cached KV/indexer tensors so prefix snapshots never retain lazy prefill graphs.
    pub fn materialize_for_snapshot(&mut self) -> Result<()> {
        let mut to_eval: Vec<&Array> = Vec::new();
        if let Some(ref k) = self.keys {
            to_eval.push(k);
        }
        if let Some(ref v) = self.values {
            to_eval.push(v);
        }
        if let Some(ref idx) = self.index_keys {
            to_eval.push(idx);
        }
        if !to_eval.is_empty() {
            eval(to_eval)?;
        }
        Ok(())
    }

    /// Append `[B, n_kv_heads, L, head_dim]` keys/values and return full `[B, n_kv_heads, offset, head_dim]`.
    pub fn update_and_fetch(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        let prev = self.offset;
        let k_shape = keys.shape();
        let v_shape = values.shape();
        let num_new = k_shape[2] as usize;

        let needs_grow = match &self.keys {
            None => true,
            Some(k) => prev + num_new > k.shape()[2] as usize,
        };

        if needs_grow {
            let b = k_shape[0];
            let n_kv = k_shape[1];
            let k_dim = k_shape[3];
            let v_dim = v_shape[3];
            let alloc_steps = num_new.div_ceil(self.step);
            let grow_len = (alloc_steps * self.step) as i32;

            let new_k = zeros_dtype(&[b, n_kv, grow_len, k_dim], keys.dtype())?;
            let new_v = zeros_dtype(&[b, n_kv, grow_len, v_dim], values.dtype())?;

            match (self.keys.take(), self.values.take()) {
                (Some(old_k), Some(old_v)) => {
                    let prev_i32 = prev as i32;
                    let old_k_valid = old_k.index((Ellipsis, ..prev_i32, ..));
                    let old_v_valid = old_v.index((Ellipsis, ..prev_i32, ..));
                    self.keys = Some(concatenate_axis(&[&old_k_valid, &new_k], 2)?);
                    self.values = Some(concatenate_axis(&[&old_v_valid, &new_v], 2)?);
                }
                _ => {
                    self.keys = Some(new_k);
                    self.values = Some(new_v);
                }
            }
        }

        let new_offset = prev + num_new;
        let prev_i32 = prev as i32;
        let end_i32 = new_offset as i32;

        let k_buf = self.keys.as_mut().unwrap();
        let v_buf = self.values.as_mut().unwrap();
        k_buf.index_mut((Ellipsis, prev_i32..end_i32, ..), &keys);
        v_buf.index_mut((Ellipsis, prev_i32..end_i32, ..), &values);
        self.offset = new_offset;

        Ok((
            k_buf.index((Ellipsis, ..end_i32, ..)),
            v_buf.index((Ellipsis, ..end_i32, ..)),
        ))
    }

    /// Append raw QSA indexer keys `[B, L, index_head_dim]` and return `[B, total_len, index_head_dim]`.
    pub fn update_index_keys(&mut self, new_k: Array) -> Result<Array> {
        let updated = match self.index_keys.take() {
            Some(prev) => concatenate_axis(&[&prev, &new_k], 1)?,
            None => new_k,
        };
        self.index_keys = Some(updated.clone());
        Ok(updated)
    }

    /// Trim `n` trailing tokens from the cache; returns actual number of tokens trimmed.
    pub fn trim(&mut self, n: usize) -> usize {
        let trimmed = n.min(self.offset);
        self.offset -= trimmed;
        if let Some(ik) = self.index_keys.take() {
            if self.offset == 0 {
                self.index_keys = None;
            } else {
                let keep = (self.offset as i32).min(ik.shape()[1]);
                self.index_keys = Some(ik.index((.., ..keep, ..)));
            }
        }
        trimmed
    }

    /// Roll back cache length to `target_offset`.
    pub fn rollback_to(&mut self, target_offset: usize) {
        if target_offset < self.offset {
            let delta = self.offset - target_offset;
            self.trim(delta);
        }
    }
}

// ---------------------------------------------------------------------------
// QSA Indexer + Gated Full Attention (rope_theta = 1e7)
// ---------------------------------------------------------------------------

/// Apply partial NeoX-style RoPE (`rotate_half` on first `rotary_dim` dimensions)
/// using explicit 1D integer `positions` `[S]`.
fn apply_partial_rope_positions(
    x: &Array,
    positions: &[i32],
    rotary_dim: usize,
    rope_theta: f32,
) -> Result<Array> {
    if rotary_dim == 0 {
        return Ok(x.clone());
    }
    let half = rotary_dim / 2;
    let seq_len = positions.len();
    let mut cos_vals = Vec::with_capacity(seq_len * rotary_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * rotary_dim);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / (rotary_dim as f32)))
        .collect();

    for &pos in positions {
        let p = pos as f32;
        for &inv in &inv_freq {
            cos_vals.push((p * inv).cos());
        }
        for &inv in &inv_freq {
            cos_vals.push((p * inv).cos());
        }
        for &inv in &inv_freq {
            sin_vals.push((p * inv).sin());
        }
        for &inv in &inv_freq {
            sin_vals.push((p * inv).sin());
        }
    }

    // x shape is [B, S, D] or [B, S, H, D]. Broadcast cos/sin over leading/head dims.
    let orig_dtype = x.dtype();
    let x_f32 = x.as_dtype(Dtype::Float32)?;
    let cos_shape: Vec<i32> = if x.ndim() == 4 {
        vec![1, seq_len as i32, 1, rotary_dim as i32]
    } else {
        vec![1, seq_len as i32, rotary_dim as i32]
    };
    let cos_arr = Array::from_slice(&cos_vals, &cos_shape);
    let sin_arr = Array::from_slice(&sin_vals, &cos_shape);

    let r = rotary_dim as i32;
    let h = half as i32;
    let x_rope = x_f32.index((Ellipsis, ..r));
    let x_nope = x_f32.index((Ellipsis, r..));
    let x1 = x_rope.index((Ellipsis, ..h));
    let x2 = x_rope.index((Ellipsis, h..));
    let rot_half = concatenate_axis(&[&x2.negative()?, &x1], -1)?;
    let rotated = x_rope.multiply(&cos_arr)?.add(&rot_half.multiply(&sin_arr)?)?;
    let out = if (x.shape()[x.ndim() - 1] as usize) > rotary_dim {
        concatenate_axis(&[&rotated, &x_nope], -1)?
    } else {
        rotated
    };
    Ok(out.as_dtype(orig_dtype)?)
}

/// Qwen Sparse Attention (QSA) block indexer matching `mtp.layers.0.self_attn.indexer.*`.
#[derive(Debug)]
pub struct Qwen4QsaIndexer {
    pub index_n_heads: usize,
    pub index_kv_heads: usize,
    pub index_head_dim: usize,
    pub token_budget: usize,
    pub compress_ratio: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub index_qk_proj: MaybeQuantized<nn::Linear>,
    pub q_layernorm: Qwen4RmsNorm,
    pub k_layernorm: Qwen4RmsNorm,
}

impl Qwen4QsaIndexer {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        cfg: &Qwen4TextConfig,
        rope_theta: f32,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let index_qk_proj = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.index_qk_proj"),
            cfg.hidden_size,
            quant,
        )?;
        let q_layernorm = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.q_layernorm.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;
        let k_layernorm = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.k_layernorm.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;
        Ok(Self {
            index_n_heads: cfg.indexer_n_heads,
            index_kv_heads: cfg.indexer_kv_heads,
            index_head_dim: cfg.indexer_head_dim,
            token_budget: cfg.indexer_budget,
            compress_ratio: cfg.indexer_compress_ratio,
            rotary_dim: cfg.rotary_dim().min(cfg.indexer_head_dim),
            rope_theta,
            index_qk_proj,
            q_layernorm,
            k_layernorm,
        })
    }

    /// Update indexer key history and, when `kv_len > token_budget`, return an additive
    /// `[B, 1, L, kv_len]` sparse causal attention mask selecting the top-k compressed
    /// groups plus the causal tail. Returns `Ok(None)` when `kv_len <= token_budget`
    /// (every causal token fits in budget, so dense causal SDPA is exact).
    pub fn build_sparse_mask(
        &mut self,
        hidden_states: &Array,
        past_len: usize,
        cache: Option<&mut TrimmableKvCache>,
    ) -> Result<Option<Array>> {
        let shape = hidden_states.shape();
        let b = shape[0] as usize;
        let l = shape[1] as usize;
        let q_width = (self.index_n_heads * self.index_head_dim) as i32;

        let qk = self.index_qk_proj.forward(hidden_states)?;
        let q_raw = qk
            .index((.., .., ..q_width))
            .reshape(&[b as i32, l as i32, self.index_n_heads as i32, self.index_head_dim as i32])?;
        let k_raw = qk
            .index((.., .., q_width..))
            .reshape(&[b as i32, l as i32, self.index_head_dim as i32])?;

        let all_k = match cache {
            Some(c) => c.update_index_keys(k_raw)?,
            None => k_raw,
        };
        let kv_len = all_k.shape()[1] as usize;
        if kv_len <= self.token_budget {
            return Ok(None);
        }

        let g = self.compress_ratio;
        let num_groups = kv_len / g;
        if num_groups == 0 {
            return Ok(None);
        }

        let q_positions: Vec<i32> = (past_len..past_len + l).map(|p| p as i32).collect();
        let q_normed = self.q_layernorm.forward(&q_raw)?;
        let q_rot = apply_partial_rope_positions(&q_normed, &q_positions, self.rotary_dim, self.rope_theta)?;

        // Mean-pool complete groups of size `compress_ratio`, norm, then apply group-start RoPE.
        let complete_tokens = (num_groups * g) as i32;
        let grouped = all_k
            .index((.., ..complete_tokens, ..))
            .as_dtype(Dtype::Float32)?
            .reshape(&[b as i32, num_groups as i32, g as i32, self.index_head_dim as i32])?;
        let k_mean = grouped.mean_axes(&[2], false)?.as_dtype(all_k.dtype())?;
        let k_normed = self.k_layernorm.forward(&k_mean)?;
        let group_starts: Vec<i32> = (0..num_groups).map(|idx| (idx * g) as i32).collect();
        let k_rot = apply_partial_rope_positions(&k_normed, &group_starts, self.rotary_dim, self.rope_theta)?;

        // Score groups: sum_heads(relu(q @ k^T)) / sqrt(index_head_dim) -> [B, L, num_groups]
        let q_f = q_rot.as_dtype(Dtype::Float32)?;
        let k_t = k_rot
            .as_dtype(Dtype::Float32)?
            .swap_axes(-1, -2)?
            .index((.., NewAxis, .., ..)); // [B, 1, D, G]
        let raw_scores = matmul(&q_f, &k_t)?; // [B, L, H_idx, G]
        let relu_scores = maximum(&raw_scores, Array::from_f32(0.0))?;
        let inv_sqrt = Array::from_f32((self.index_head_dim as f32).sqrt().recip());
        let scores = relu_scores.sum_axes(&[-2], false)?.multiply(&inv_sqrt)?; // [B, L, G]
        eval([&scores])?;
        let score_vals = scores.as_slice::<f32>();

        let group_budget = (self.token_budget / g).max(1);
        let mut mask_vals = vec![-1e9f32; b * l * kv_len];

        for bi in 0..b {
            for qi in 0..l {
                let q_pos = past_len + qi;
                let complete_for_q = (q_pos + 1) / g;
                let base_score = (bi * l + qi) * num_groups;
                let mut cand: Vec<(usize, f32)> = (0..complete_for_q.min(num_groups))
                    .map(|gi| (gi, score_vals[base_score + gi]))
                    .collect();
                cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                let row_off = (bi * l + qi) * kv_len;
                for &(gi, _) in cand.iter().take(group_budget) {
                    let s = gi * g;
                    let e = (s + g).min(kv_len);
                    for tok in s..e {
                        mask_vals[row_off + tok] = 0.0;
                    }
                }
                // Always include the current unfinished tail group up to `q_pos` inclusive.
                let tail_start = complete_for_q * g;
                let tail_end = (q_pos + 1).min(kv_len);
                for tok in tail_start..tail_end {
                    mask_vals[row_off + tok] = 0.0;
                }
            }
        }

        let mask = Array::from_slice(&mask_vals, &[b as i32, 1, l as i32, kv_len as i32])
            .as_dtype(hidden_states.dtype())?;
        Ok(Some(mask))
    }
}

/// Full / QSA gated attention for the Qwen4 MTP layer (`rope_theta = 1e7`).
#[derive(Debug)]
pub struct Qwen4MtpAttention {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub rope_theta: f32,
    pub q_proj: MaybeQuantized<nn::Linear>,
    pub k_proj: MaybeQuantized<nn::Linear>,
    pub v_proj: MaybeQuantized<nn::Linear>,
    pub o_proj: MaybeQuantized<nn::Linear>,
    pub q_norm: Qwen4RmsNorm,
    pub k_norm: Qwen4RmsNorm,
    pub rope: nn::Rope,
    pub indexer: Option<Qwen4QsaIndexer>,
}

impl Qwen4MtpAttention {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        cfg: &Qwen4TextConfig,
        rope_theta: f32,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let n_heads = cfg.num_attention_heads;
        let n_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let hidden = cfg.hidden_size;
        let scale = (head_dim as f32).sqrt().recip();

        let q_proj =
            load_maybe_quantized_linear(weights, &format!("{prefix}.q_proj"), hidden, quant)?;
        let k_proj =
            load_maybe_quantized_linear(weights, &format!("{prefix}.k_proj"), hidden, quant)?;
        let v_proj =
            load_maybe_quantized_linear(weights, &format!("{prefix}.v_proj"), hidden, quant)?;
        let o_proj = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.o_proj"),
            n_heads * head_dim,
            quant,
        )?;
        let q_norm = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.q_norm.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;
        let k_norm = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.k_norm.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;

        let rotary_dim = cfg.rotary_dim() as i32;
        let rope = initialize_rope(
            rotary_dim,
            rope_theta,
            false,
            &None,
            cfg.max_position_embeddings as i32,
        )?;

        let idx_prefix = format!("{prefix}.indexer");
        let indexer = if weights.contains_key(&format!("{idx_prefix}.index_qk_proj.weight")) {
            Some(Qwen4QsaIndexer::load(
                weights,
                &idx_prefix,
                cfg,
                rope_theta,
                quant,
            )?)
        } else {
            None
        };

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            rope_theta,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            rope,
            indexer,
        })
    }

    pub fn forward(
        &mut self,
        x: &Array,
        cache: Option<&mut TrimmableKvCache>,
    ) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];
        let nh = self.n_heads as i32;
        let nkv = self.n_kv_heads as i32;
        let hd = self.head_dim as i32;
        let past_len = cache.as_deref().map(TrimmableKvCache::offset).unwrap_or(0);

        // Double-width Q projection: [B, L, n_heads, head_dim * 2] -> (queries, gate)
        let q_and_gate = self.q_proj.forward(x)?.reshape(&[b, l, nh, hd * 2])?;
        let queries = q_and_gate.index((.., .., .., ..hd));
        let gate = q_and_gate.index((.., .., .., hd..)).reshape(&[b, l, nh * hd])?;

        let keys = self.k_proj.forward(x)?.reshape(&[b, l, nkv, hd])?;
        let values = self.v_proj.forward(x)?.reshape(&[b, l, nkv, hd])?;

        let mut queries = self.q_norm.forward(&queries)?.transpose_axes(&[0, 2, 1, 3])?;
        let mut keys = self.k_norm.forward(&keys)?.transpose_axes(&[0, 2, 1, 3])?;
        let mut values = values.transpose_axes(&[0, 2, 1, 3])?;

        // Apply partial RoPE at `past_len` offset.
        let q_in = nn::RopeInputBuilder::new(&queries)
            .offset(past_len as i32)
            .build()
            .unwrap();
        queries = self.rope.forward(q_in)?;
        let k_in = nn::RopeInputBuilder::new(&keys)
            .offset(past_len as i32)
            .build()
            .unwrap();
        keys = self.rope.forward(k_in)?;

        // Update KV cache and compute optional QSA sparse mask.
        let sparse_mask = match cache {
            Some(c) => {
                let (k_all, v_all) = c.update_and_fetch(keys, values)?;
                keys = k_all;
                values = v_all;
                match self.indexer.as_mut() {
                    Some(idx) => idx.build_sparse_mask(x, past_len, Some(c))?,
                    None => None,
                }
            }
            None => match self.indexer.as_mut() {
                Some(idx) => idx.build_sparse_mask(x, 0, None)?,
                None => None,
            },
        };

        let sdpa_mask = match sparse_mask.as_ref() {
            Some(m) => Some(SdpaMask::Array(m)),
            None if l > 1 => Some(SdpaMask::Causal),
            None => None,
        };

        let attn_out = scaled_dot_product_attention::<mlx_rs_core::cache::KVCache>(
            queries,
            keys,
            values,
            None,
            self.scale,
            sdpa_mask,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, l, nh * hd])?;

        let gated = attn_out.multiply(&sigmoid(&gate)?)?;
        Ok(self.o_proj.forward(&gated)?)
    }
}

// ---------------------------------------------------------------------------
// Sparse MoE Block (Quantized switch_mlp OR Dense experts + Shared Expert)
// ---------------------------------------------------------------------------

/// 3D batched expert linear supporting both MLX quantized `gather_qmm` and dense `gather_mm`.
#[derive(Debug)]
pub enum Qwen4SwitchLinear {
    Quantized {
        weight: Array, // [E, out, packed_in]
        scales: Array, // [E, out, groups]
        biases: Array, // [E, out, groups]
        group_size: i32,
        bits: i32,
    },
    Dense {
        /// Stored transposed as `[E, in, out]` for direct `gather_mm`.
        weight_t: Array,
    },
}

impl Qwen4SwitchLinear {
    pub fn from_dense_weight(weight: Array) -> Result<Self> {
        if weight.ndim() != 3 {
            return Err(Error::Mtp(format!(
                "SwitchLinear dense weight must be 3D [E, out, in], got {:?}",
                weight.shape()
            )));
        }
        let weight_t = weight.swap_axes(-1, -2)?;
        Ok(Self::Dense { weight_t })
    }

    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        in_dim: usize,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let w = get_weight(weights, &format!("{prefix}.weight"))?;
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        match (weights.get(&s_key), weights.get(&b_key)) {
            (Some(scales), Some(biases)) => {
                let fallback = quant.map(|q| q.quant_for(prefix));
                let spec = infer_affine_quant_spec(w.shape(), scales.shape(), in_dim)
                    .or_else(|e| fallback.ok_or(e))?;
                Ok(Self::Quantized {
                    weight: w,
                    scales: scales.clone(),
                    biases: biases.clone(),
                    group_size: spec.group_size,
                    bits: spec.bits,
                })
            }
            (None, None) => Self::from_dense_weight(w),
            _ => Err(Error::Mtp(format!(
                "incomplete quantized switch_mlp tensors for {prefix}"
            ))),
        }
    }

    /// Apply expert projections: `x` `[B, L, 1, 1, in_dim]` (or `[B, L, k, 1, in_dim]`)
    /// with `indices` `[B, L, k]` -> `[B, L, k, 1, out_dim]`.
    pub fn apply(&self, x: &Array, indices: &Array) -> Result<Array> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => Ok(gather_qmm(
                x,
                weight,
                scales,
                biases,
                None::<&Array>,
                Some(indices),
                true,
                *group_size,
                *bits,
                Some("affine"),
                false,
            )?),
            Self::Dense { weight_t } => Ok(gather_mm(
                x,
                weight_t,
                None::<&Array>,
                Some(indices),
                false,
            )?),
        }
    }
}

/// Shared SwiGLU MLP inside `Qwen4SparseMoeBlock`.
#[derive(Debug)]
pub struct Qwen4SwiGluMlp {
    pub gate_proj: MaybeQuantized<nn::Linear>,
    pub up_proj: MaybeQuantized<nn::Linear>,
    pub down_proj: MaybeQuantized<nn::Linear>,
}

impl Qwen4SwiGluMlp {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        hidden_size: usize,
        intermediate_size: usize,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: load_maybe_quantized_linear(
                weights,
                &format!("{prefix}.gate_proj"),
                hidden_size,
                quant,
            )?,
            up_proj: load_maybe_quantized_linear(
                weights,
                &format!("{prefix}.up_proj"),
                hidden_size,
                quant,
            )?,
            down_proj: load_maybe_quantized_linear(
                weights,
                &format!("{prefix}.down_proj"),
                intermediate_size,
                quant,
            )?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let g = nn::silu(self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&g.multiply(&u)?)?)
    }
}

/// Sparse MoE block matching `mtp.layers.0.mlp.*` (both MLX `switch_mlp` and HF `experts`).
#[derive(Debug)]
pub struct Qwen4SparseMoeBlock {
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub gate: MaybeQuantized<nn::Linear>,
    pub gate_proj: Qwen4SwitchLinear,
    pub up_proj: Qwen4SwitchLinear,
    pub down_proj: Qwen4SwitchLinear,
    pub shared_expert: Qwen4SwiGluMlp,
    pub shared_expert_gate: MaybeQuantized<nn::Linear>,
}

impl Qwen4SparseMoeBlock {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        hidden_size: usize,
        moe_intermediate_size: usize,
        shared_intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let gate = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.gate"),
            hidden_size,
            quant,
        )?;

        // Support MLX `switch_mlp.{gate,up,down}_proj` AND HF `experts.{gate_up_proj,down_proj}`.
        let (gate_proj, up_proj, down_proj) =
            if weights.contains_key(&format!("{prefix}.switch_mlp.gate_proj.weight")) {
                let gp = Qwen4SwitchLinear::load(
                    weights,
                    &format!("{prefix}.switch_mlp.gate_proj"),
                    hidden_size,
                    quant,
                )?;
                let up = Qwen4SwitchLinear::load(
                    weights,
                    &format!("{prefix}.switch_mlp.up_proj"),
                    hidden_size,
                    quant,
                )?;
                let dp = Qwen4SwitchLinear::load(
                    weights,
                    &format!("{prefix}.switch_mlp.down_proj"),
                    moe_intermediate_size,
                    quant,
                )?;
                (gp, up, dp)
            } else {
                let gate_up = get_weight(weights, &format!("{prefix}.experts.gate_up_proj"))?;
                let inter = moe_intermediate_size as i32;
                let g_w = gate_up.index((.., ..inter, ..));
                let u_w = gate_up.index((.., inter.., ..));
                let d_w = get_weight(weights, &format!("{prefix}.experts.down_proj"))?;
                (
                    Qwen4SwitchLinear::from_dense_weight(g_w)?,
                    Qwen4SwitchLinear::from_dense_weight(u_w)?,
                    Qwen4SwitchLinear::from_dense_weight(d_w)?,
                )
            };

        let shared_expert = Qwen4SwiGluMlp::load(
            weights,
            &format!("{prefix}.shared_expert"),
            hidden_size,
            shared_intermediate_size,
            quant,
        )?;
        let shared_expert_gate = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.shared_expert_gate"),
            hidden_size,
            quant,
        )?;

        Ok(Self {
            num_experts,
            top_k,
            norm_topk_prob,
            gate,
            gate_proj,
            up_proj,
            down_proj,
            shared_expert,
            shared_expert_gate,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let orig_dtype = x.dtype();
        let router_logits = self.gate.forward(x)?; // [B, L, E]
        let router_probs = softmax_axis(&router_logits.as_dtype(Dtype::Float32)?, -1, None)?;

        // Select top_k experts via argpartition on negated probabilities.
        let k = self.top_k as i32;
        let inds = argpartition_axis(&router_probs.negative()?, k - 1, -1)?;
        let top_indices = inds.index((.., .., ..k)).as_dtype(Dtype::Uint32)?; // [B, L, k]
        let mut top_scores = take_along_axis(&router_probs, &top_indices, -1)?; // [B, L, k]
        if self.norm_topk_prob {
            let denom = top_scores.sum_axes(&[-1], true)?;
            top_scores = top_scores.divide(&denom)?;
        }
        let top_scores = top_scores.as_dtype(orig_dtype)?;

        // Routed experts: x_exp [B, L, 1, 1, H] -> gate/up [B, L, k, 1, I] -> down [B, L, k, 1, H]
        let x_exp = expand_dims(&expand_dims(x, -2)?, -2)?;
        let g = self.gate_proj.apply(&x_exp, &top_indices)?;
        let u = self.up_proj.apply(&x_exp, &top_indices)?;
        let act = nn::silu(g)?.multiply(&u)?;
        let down = self.down_proj.apply(&act, &top_indices)?; // [B, L, k, 1, H]
        let down_squeezed = down.squeeze_axes(&[-2])?; // [B, L, k, H]
        let routed = down_squeezed
            .multiply(top_scores.index((.., .., .., NewAxis)))?
            .sum_axes(&[-2], false)?; // [B, L, H]

        // Shared expert with sigmoid scalar gate
        let shared = self.shared_expert.forward(x)?;
        let shared_gate = sigmoid(&self.shared_expert_gate.forward(x)?)?;
        let shared_out = shared.multiply(&shared_gate)?;

        Ok(routed.add(&shared_out)?)
    }
}

// ---------------------------------------------------------------------------
// 1-Layer Qwen4 MTP Layer & Module
// ---------------------------------------------------------------------------

/// Single Qwen4 MTP decoder layer (`full_attention` + `SparseMoeBlock` + 4-stream GatedResidual).
#[derive(Debug)]
pub struct Qwen4MtpLayer {
    pub attn_hyper_connection: Qwen4GatedResidual,
    pub self_attn: Qwen4MtpAttention,
    pub mlp_hyper_connection: Qwen4GatedResidual,
    pub mlp: Qwen4SparseMoeBlock,
}

impl Qwen4MtpLayer {
    pub fn load(
        weights: &HashMap<String, Array>,
        prefix: &str,
        cfg: &Qwen4TextConfig,
        rope_theta: f32,
        num_experts: usize,
        top_k: usize,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let attn_hyper_connection = Qwen4GatedResidual::load(
            weights,
            &format!("{prefix}.attn_hyper_connection"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.hc_lowrank,
            cfg.rms_norm_eps,
            true,
            quant,
        )?;
        let self_attn = Qwen4MtpAttention::load(
            weights,
            &format!("{prefix}.self_attn"),
            cfg,
            rope_theta,
            quant,
        )?;
        let mlp_hyper_connection = Qwen4GatedResidual::load(
            weights,
            &format!("{prefix}.mlp_hyper_connection"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.hc_lowrank,
            cfg.rms_norm_eps,
            true,
            quant,
        )?;
        let mlp = Qwen4SparseMoeBlock::load(
            weights,
            &format!("{prefix}.mlp"),
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.shared_expert_intermediate_size,
            num_experts,
            top_k,
            cfg.norm_topk_prob,
            quant,
        )?;
        Ok(Self {
            attn_hyper_connection,
            self_attn,
            mlp_hyper_connection,
            mlp,
        })
    }

    pub fn forward(
        &mut self,
        hidden_states: &Array,
        cache: Option<&mut TrimmableKvCache>,
    ) -> Result<Array> {
        let (attn_in, attn_inject) = self.attn_hyper_connection.forward(hidden_states)?;
        let attn_out = self.self_attn.forward(&attn_in, cache)?;
        let h_after_attn = Qwen4GatedResidual::inject(
            hidden_states,
            &attn_out,
            attn_inject.as_ref().expect("attn_hyper_connection has block_inject_weight"),
        )?;

        let (mlp_in, mlp_inject) = self.mlp_hyper_connection.forward(&h_after_attn)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        Qwen4GatedResidual::inject(
            &h_after_attn,
            &mlp_out,
            mlp_inject.as_ref().expect("mlp_hyper_connection has block_inject_weight"),
        )
    }
}

/// Embedded 1-layer hybrid Multi-Token Prediction (MTP) head for Qwen4-35B-A3B.
#[derive(Debug)]
pub struct Qwen4MtpModule {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub rope_theta: f32,
    pub pre_fc_norm_embedding: Qwen4RmsNorm,
    pub pre_fc_norm_hidden: Qwen4RmsNorm,
    pub fc_embedding: MaybeQuantized<nn::Linear>,
    pub fc_hidden: MaybeQuantized<nn::Linear>,
    pub layers: Vec<Qwen4MtpLayer>,
    pub hyper_connection_mixer: Qwen4GatedResidual,
}

impl Qwen4MtpModule {
    /// Load `mtp.*` (or `language_model.mtp.*`) from a weight map.
    pub fn load_from_weights(
        cfg: &Qwen4TextConfig,
        weights: &HashMap<String, Array>,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let prefix = if weights.contains_key("mtp.fc_embedding.weight") {
            "mtp"
        } else if weights.contains_key("language_model.mtp.fc_embedding.weight") {
            "language_model.mtp"
        } else {
            return Err(Error::WeightNotFound(
                "mtp.fc_embedding.weight | language_model.mtp.fc_embedding.weight".into(),
            ));
        };

        let mtp_cfg = cfg.effective_mtp().unwrap_or_default();
        let num_layers = mtp_cfg.num_hidden_layers.max(1);
        let rope_theta = mtp_cfg.rope_theta;
        let num_experts = mtp_cfg.num_experts.unwrap_or(cfg.num_experts);
        let top_k = mtp_cfg.num_experts_per_tok.unwrap_or(cfg.num_experts_per_tok);

        let pre_fc_norm_embedding = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.pre_fc_norm_embedding.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;
        let pre_fc_norm_hidden = Qwen4RmsNorm::from_weight(
            get_weight(weights, &format!("{prefix}.pre_fc_norm_hidden.weight"))?,
            None,
            cfg.rms_norm_eps,
        )?;
        let fc_embedding = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.fc_embedding"),
            cfg.hidden_size,
            quant,
        )?;
        let fc_hidden = load_maybe_quantized_linear(
            weights,
            &format!("{prefix}.fc_hidden"),
            cfg.hidden_size,
            quant,
        )?;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(Qwen4MtpLayer::load(
                weights,
                &format!("{prefix}.layers.{i}"),
                cfg,
                rope_theta,
                num_experts,
                top_k,
                quant,
            )?);
        }

        let hyper_connection_mixer = Qwen4GatedResidual::load(
            weights,
            &format!("{prefix}.hyper_connection_mixer"),
            cfg.hc_count,
            cfg.hidden_size,
            cfg.hc_lowrank,
            cfg.rms_norm_eps,
            false,
            quant,
        )?;

        Ok(Self {
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            rope_theta,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layers,
            hyper_connection_mixer,
        })
    }

    /// Create a fresh set of trimmable KV caches (one per MTP layer).
    pub fn make_cache(&self) -> Vec<TrimmableKvCache> {
        vec![TrimmableKvCache::new(); self.layers.len()]
    }

    /// Fuse next-token embeddings (`[B, L, H]`) with multi-stream residual hidden states
    /// (`[B, L, HC * H]` or `[B, L, HC, H]`), matching `Qwen4ExpMTPModule.fuse_inputs`.
    pub fn fuse_inputs(&mut self, token_embeddings: &Array, hidden_states: &Array) -> Result<Array> {
        let expected_width = self.hc_count * self.hidden_size;
        let hs = if hidden_states.ndim() == 4 {
            let s = hidden_states.shape();
            hidden_states.reshape(&[s[0], s[1], expected_width as i32])?
        } else {
            hidden_states.clone()
        };
        if hs.ndim() != 3 || hs.shape()[2] as usize != expected_width {
            return Err(Error::Mtp(format!(
                "MTP expects hidden_states [B, L, {expected_width}], got {:?}",
                hs.shape()
            )));
        }
        let b = hs.shape()[0];
        let l = hs.shape()[1];
        let hc = self.hc_count as i32;
        let h = self.hidden_size as i32;

        let norm_emb = self.pre_fc_norm_embedding.forward(token_embeddings)?;
        let proj_emb = self.fc_embedding.forward(&norm_emb)?; // [B, L, H]

        let norm_h = self.pre_fc_norm_hidden.forward(&hs)?.reshape(&[b, l, hc, h])?;
        let proj_h = self.fc_hidden.forward(&norm_h)?; // [B, L, HC, H]

        let fused = proj_emb
            .index((.., .., NewAxis, ..))
            .add(&proj_h)?
            .reshape(&[b, l, expected_width as i32])?;
        Ok(fused)
    }

    /// Forward pass through the MTP module.
    ///
    /// Returns `(mixed_hidden, hc_hidden)`:
    /// - `mixed_hidden` (`[B, L, H]`): post-mixer output to pass to shared `lm_head`
    /// - `hc_hidden` (`[B, L, HC * H]`): pre-mixer multi-stream residual for chaining the next draft step.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        token_embeddings: &Array,
        cache: &mut [TrimmableKvCache],
    ) -> Result<(Array, Array)> {
        if !cache.is_empty() && cache.len() != self.layers.len() {
            return Err(Error::Mtp(format!(
                "MTP cache len ({}) != num_layers ({})",
                cache.len(),
                self.layers.len()
            )));
        }
        let mut h = self.fuse_inputs(token_embeddings, hidden_states)?;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let layer_cache = cache.get_mut(idx);
            h = layer.forward(&h, layer_cache)?;
        }
        let (mixed, _) = self.hyper_connection_mixer.forward(&h)?;
        Ok((mixed, h))
    }
}

// ---------------------------------------------------------------------------
// Speculative Verification Loop
// ---------------------------------------------------------------------------

/// Output returned by a target model forward pass for MTP verification.
#[derive(Debug, Clone)]
pub struct TargetForwardOutput {
    /// Target vocabulary logits `[B, L, V]`.
    pub logits: Array,
    /// Target multi-stream hidden states BEFORE the final `hyper_connection_mixer`,
    /// shape `[B, L, hc_count * hidden_size]`.
    pub hc_hidden: Array,
}

/// Interface implemented by the main Qwen4 target model (`qwen4-mlx`) to plug into
/// [`MtpSpeculativeDecoder`].
pub trait MtpTargetModel {
    /// Target model cache bundle (hybrid DeltaNet + QSA KV + PLE caches).
    type Cache;

    /// Embed token IDs `[B, L]` -> `[B, L, hidden_size]`.
    fn embed_tokens(&mut self, token_ids: &Array) -> Result<Array>;

    /// Project mixed hidden states `[B, L, hidden_size]` -> vocabulary logits `[B, L, vocab_size]`.
    fn lm_head(&mut self, hidden: &Array) -> Result<Array>;

    /// Run target model on `input_ids` (`[B, L]`) returning logits and pre-mixer `hc_hidden`.
    fn forward_with_hidden(
        &mut self,
        input_ids: &Array,
        cache: &mut Self::Cache,
    ) -> Result<TargetForwardOutput>;

    /// Roll back target model caches after a verify window of length `num_drafts + 1` in which
    /// `accepted` draft tokens (`0..=num_drafts`) were accepted (trimming `num_drafts - accepted`
    /// rejected tokens from KV caches and restoring DeltaNet/PLE states to `accepted + 1`).
    fn rollback_cache(
        &mut self,
        cache: &mut Self::Cache,
        accepted: usize,
        num_drafts: usize,
    ) -> Result<()>;
}

/// Configuration for MTP speculative decoding.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Number of draft tokens `K` proposed by the MTP head per verify round (default: 3).
    pub num_draft_tokens: usize,
    /// Sampling temperature (`0.0` = exact greedy decoding; `> 0.0` = lossless rejection sampling).
    pub temperature: f32,
    /// Nucleus sampling cutoff `top_p` in `(0.0, 1.0]` when `temperature > 0.0`.
    pub top_p: f32,
    /// Deterministic PRNG seed for stochastic sampling / rejection draws.
    pub seed: u64,
    /// Prime MTP KV cache on prompt `(hc_hidden[0..P-1], prompt[1..P])` during prefill.
    pub prime_mtp_on_prefill: bool,
    /// Stop token IDs (default: `<|im_end|>` 248046, `<|endoftext|>` 248044).
    pub stop_token_ids: Vec<u32>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            num_draft_tokens: 3,
            temperature: 0.0,
            top_p: 1.0,
            seed: 42,
            prime_mtp_on_prefill: true,
            stop_token_ids: vec![248_046, 248_044],
        }
    }
}

/// Cumulative speculative decoding telemetry.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub total_emitted: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_drafted as f64
        }
    }

    pub fn tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.total_emitted as f64 / self.rounds as f64
        }
    }
}

/// Outcome of one draft + target-verify speculative round.
#[derive(Debug, Clone)]
pub struct SpeculativeRoundResult {
    /// Emitted tokens in order (`accepted` accepted draft tokens + `1` target correction/bonus token).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed this round.
    pub drafted: usize,
    /// Number of draft tokens accepted by the target model (`0..=drafted`).
    pub accepted: usize,
    /// Per emitted token flag indicating whether it came from the draft (`true`) or target (`false`).
    pub from_draft: Vec<bool>,
    /// True if any emitted token is in `stop_token_ids`.
    pub hit_stop: bool,
}

/// Lightweight deterministic SplitMix64 PRNG for reproducible speculative sampling.
#[derive(Debug, Clone)]
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for exact IEEE f64 mantissa precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Compute probability distribution from raw logits slice `[V]` with temperature and optional top_p.
fn logits_to_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&v| ((v - max_val) * inv_t).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut cum = 0.0f32;
        let mut keep = vec![false; probs.len()];
        for &idx in &order {
            keep[idx] = true;
            cum += probs[idx];
            if cum >= top_p {
                break;
            }
        }
        let mut renorm = 0.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep[i] {
                *p = 0.0;
            } else {
                renorm += *p;
            }
        }
        if renorm > 0.0 {
            for p in &mut probs {
                *p /= renorm;
            }
        }
    }
    probs
}

#[allow(dead_code)]
fn argmax_slice(vals: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn sample_categorical(probs: &[f32], rng: &mut SimpleRng) -> u32 {
    let u = rng.next_f64();
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p as f64;
        if u < acc {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

fn extract_logits_f32(logits: &Array) -> Result<(usize, usize, Vec<f32>)> {
    if logits.ndim() != 3 || logits.shape()[0] != 1 {
        return Err(Error::Mtp(format!(
            "speculative verifier expects logits shape [1, L, V], got {:?}",
            logits.shape()
        )));
    }
    let l = logits.shape()[1] as usize;
    let v = logits.shape()[2] as usize;
    let f = logits.as_dtype(Dtype::Float32)?;
    eval([&f])?;
    Ok((l, v, f.as_slice::<f32>().to_vec()))
}

/// Serializable/clonable snapshot of [`MtpSpeculativeDecoder`]'s recurrent MTP cache state
/// for O(1) multi-turn prefix cache save/restore.
#[derive(Debug, Clone)]
pub struct MtpDecoderSnapshot {
    pub mtp_cache: Vec<TrimmableKvCache>,
    pub last_hc_hidden: Option<Array>,
}

impl MtpDecoderSnapshot {
    /// Materialize all MTP cache tensors and detach `last_hc_hidden` into a fresh `[1, 1, H]`
    /// buffer so storing a snapshot in a prefix cache never pins the full prefill graph/buffer.
    pub fn materialize_for_snapshot(&mut self) -> Result<()> {
        for c in &mut self.mtp_cache {
            c.materialize_for_snapshot()?;
        }
        if let Some(h) = self.last_hc_hidden.take() {
            let z = zeros_dtype(&[1], h.dtype())?;
            let fresh = h.add(&z)?;
            eval([&fresh])?;
            self.last_hc_hidden = Some(fresh);
        }
        Ok(())
    }
}

/// Complete MTP speculative drafter + verifier orchestrator.
pub struct MtpSpeculativeDecoder {
    pub mtp: Qwen4MtpModule,
    pub mtp_cache: Vec<TrimmableKvCache>,
    pub config: SpeculativeConfig,
    pub stats: SpeculativeStats,
    last_token: Option<u32>,
    last_hc_hidden: Option<Array>,
    rng: SimpleRng,
}

impl MtpSpeculativeDecoder {
    pub fn new(mtp: Qwen4MtpModule, config: SpeculativeConfig) -> Self {
        let mtp_cache = mtp.make_cache();
        let rng = SimpleRng::new(config.seed);
        Self {
            mtp,
            mtp_cache,
            config,
            stats: SpeculativeStats::default(),
            last_token: None,
            last_hc_hidden: None,
            rng,
        }
    }

    /// Reset MTP cache and decoder state for a new sequence.
    pub fn reset(&mut self) {
        for c in &mut self.mtp_cache {
            c.reset();
        }
        self.stats = SpeculativeStats::default();
        self.last_token = None;
        self.last_hc_hidden = None;
        self.rng = SimpleRng::new(self.config.seed);
    }

    /// Snapshot current MTP KV cache and last target `hc_hidden` for prefix caching.
    pub fn snapshot_state(&self) -> MtpDecoderSnapshot {
        MtpDecoderSnapshot {
            mtp_cache: self.mtp_cache.clone(),
            last_hc_hidden: self.last_hc_hidden.clone(),
        }
    }

    /// Restore an exact post-prefill snapshot and sampled first token for zero-prefill
    /// exact-prompt repeat hits (temperature <= 0).
    pub fn restore_snapshot(&mut self, snap: &MtpDecoderSnapshot, first_token: u32) {
        self.mtp_cache = snap.mtp_cache.clone();
        self.last_hc_hidden = snap.last_hc_hidden.clone();
        self.last_token = Some(first_token);
        self.stats = SpeculativeStats::default();
        self.rng = SimpleRng::new(self.config.seed);
    }

    pub fn mtp_cache_offset(&self) -> usize {
        self.mtp_cache.first().map(TrimmableKvCache::offset).unwrap_or(0)
    }

    /// Prefill prompt tokens `[p_0..p_{P-1}]` on target model, optionally prime the MTP cache
    /// on `(hc_hidden[0..P-1], prompt[1..P])`, and emit the first token `t_0`.
    pub fn prefill<T: MtpTargetModel>(
        &mut self,
        target: &mut T,
        target_cache: &mut T::Cache,
        prompt_ids: &[u32],
    ) -> Result<u32> {
        if prompt_ids.is_empty() {
            return Err(Error::Mtp("prompt_ids must be non-empty".into()));
        }
        self.reset();

        let p_len = prompt_ids.len() as i32;
        let prompt_arr = Array::from_slice(prompt_ids, &[1, p_len]);
        let out = target.forward_with_hidden(&prompt_arr, target_cache)?;

        // Prime MTP KV cache on (hc_hidden[:, 0..P-1, :], prompt[:, 1..P]) so MTP sees full prompt context.
        if self.config.prime_mtp_on_prefill && prompt_ids.len() > 1 {
            let prime_h = out.hc_hidden.index((.., ..(p_len - 1), ..));
            let prime_toks = Array::from_slice(&prompt_ids[1..], &[1, p_len - 1]);
            let prime_emb = target.embed_tokens(&prime_toks)?;
            let _ = self.mtp.forward(&prime_h, &prime_emb, &mut self.mtp_cache)?;
        }

        // Sample first token `t_0` from the last prompt position's logits.
        let last_logits = out.logits.index((.., (p_len - 1)..p_len, ..));
        let first_tok = if self.config.temperature <= 0.0 {
            let tok_gpu = argmax_axis!(&last_logits, -1)?.as_dtype(Dtype::Uint32)?;
            eval([&tok_gpu])?;
            tok_gpu.item::<u32>()
        } else {
            let (_, _, logit_vals) = extract_logits_f32(&last_logits)?;
            let probs = logits_to_probs(&logit_vals, self.config.temperature, self.config.top_p);
            sample_categorical(&probs, &mut self.rng)
        };

        self.last_token = Some(first_tok);
        let tail_hc = out.hc_hidden.index((.., (p_len - 1)..p_len, ..));
        let z = zeros_dtype(&[1], tail_hc.dtype())?;
        let fresh_hc = tail_hc.add(&z)?;
        eval([&fresh_hc])?;
        self.last_hc_hidden = Some(fresh_hc);
        Ok(first_tok)
    }

    /// Resume from a saved prefix snapshot and prefill only the uncached `suffix_ids` (`len >= 1`).
    ///
    /// Expects `target_cache` to have been restored to the matching prefix state and `snap` to
    /// hold the matching MTP KV cache + `last_hc_hidden` from the last cached prefix token.
    pub fn prefill_from_snapshot<T: MtpTargetModel>(
        &mut self,
        target: &mut T,
        target_cache: &mut T::Cache,
        snap: &MtpDecoderSnapshot,
        suffix_ids: &[u32],
    ) -> Result<u32> {
        if suffix_ids.is_empty() {
            return Err(Error::Mtp("suffix_ids must be non-empty".into()));
        }
        self.mtp_cache = snap.mtp_cache.clone();
        self.stats = SpeculativeStats::default();
        self.rng = SimpleRng::new(self.config.seed);

        let s_len = suffix_ids.len() as i32;
        let suffix_arr = Array::from_slice(suffix_ids, &[1, s_len]);
        let out = target.forward_with_hidden(&suffix_arr, target_cache)?;

        // Prime MTP KV cache on the suffix pairs:
        // (prev_last_hc, suffix[0]), (out.hc[0], suffix[1]), ..., (out.hc[S-2], suffix[S-1])
        if self.config.prime_mtp_on_prefill {
            if let Some(ref prev_hc) = snap.last_hc_hidden {
                let prime_h = if s_len == 1 {
                    prev_hc.clone()
                } else {
                    let tail_h = out.hc_hidden.index((.., ..(s_len - 1), ..));
                    concatenate_axis(&[prev_hc, &tail_h], 1)?
                };
                let prime_toks = Array::from_slice(suffix_ids, &[1, s_len]);
                let prime_emb = target.embed_tokens(&prime_toks)?;
                let _ = self.mtp.forward(&prime_h, &prime_emb, &mut self.mtp_cache)?;
            }
        }

        let last_logits = out.logits.index((.., (s_len - 1)..s_len, ..));
        let first_tok = if self.config.temperature <= 0.0 {
            let tok_gpu = argmax_axis!(&last_logits, -1)?.as_dtype(Dtype::Uint32)?;
            eval([&tok_gpu])?;
            tok_gpu.item::<u32>()
        } else {
            let (_, _, logit_vals) = extract_logits_f32(&last_logits)?;
            let probs = logits_to_probs(&logit_vals, self.config.temperature, self.config.top_p);
            sample_categorical(&probs, &mut self.rng)
        };

        self.last_token = Some(first_tok);
        let tail_hc = out.hc_hidden.index((.., (s_len - 1)..s_len, ..));
        let z = zeros_dtype(&[1], tail_hc.dtype())?;
        let fresh_hc = tail_hc.add(&z)?;
        eval([&fresh_hc])?;
        self.last_hc_hidden = Some(fresh_hc);
        Ok(first_tok)
    }

    /// Execute one speculative draft + verify + rollback/re-sync round.
    pub fn step_round<T: MtpTargetModel>(
        &mut self,
        target: &mut T,
        target_cache: &mut T::Cache,
    ) -> Result<SpeculativeRoundResult> {
        let last_tok = self
            .last_token
            .ok_or_else(|| Error::Mtp("step_round called before prefill".into()))?;
        let last_h = self
            .last_hc_hidden
            .clone()
            .ok_or_else(|| Error::Mtp("missing last_hc_hidden before step_round".into()))?;

        let k = self.config.num_draft_tokens.max(1);
        let mtp_offset_before = self.mtp_cache_offset();

        if self.config.temperature <= 0.0 {
            static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let prof = *PROFILE.get_or_init(|| std::env::var("QWEN4_PROFILE").as_deref() == Ok("1"));
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };

            // Fast zero-sync GPU-resident greedy path:
            // 1. Chain all K MTP draft steps on GPU with GPU argmax (ZERO intermediate evals, ZERO 1MB logits copies!).
            let mut cur_tok_arr = Array::from_slice(&[last_tok], &[1, 1]);
            let mut cur_h = last_h;
            let mut draft_gpu_toks: Vec<Array> = Vec::with_capacity(k);

            for _ in 0..k {
                let tok_emb = target.embed_tokens(&cur_tok_arr)?;
                let (mixed, next_h) = self.mtp.forward(&cur_h, &tok_emb, &mut self.mtp_cache)?;
                let logits = target.lm_head(&mixed)?;
                let d_gpu = argmax_axis!(&logits, -1)?.as_dtype(Dtype::Uint32)?;
                draft_gpu_toks.push(d_gpu.clone());
                cur_tok_arr = d_gpu;
                cur_h = next_h;
            }

            let draft_ids_gpu = if draft_gpu_toks.len() == 1 {
                draft_gpu_toks.pop().unwrap()
            } else {
                let refs: Vec<&Array> = draft_gpu_toks.iter().collect();
                concatenate_axis(&refs, 1)?
            };
            eval([&draft_ids_gpu])?;
            let draft_tokens: Vec<u32> = draft_ids_gpu.as_slice::<u32>().to_vec();
            let t1 = if prof { Some(std::time::Instant::now()) } else { None };

            // 2. Verify [last_tok, d_0, ..., d_{K-1}] in ONE batched target forward + GPU argmax!
            //    Copies only 4*(K+1) bytes (12-16 B) from GPU instead of (K+1) MB of FP32 logits.
            let mut verify_ids = Vec::with_capacity(k + 1);
            verify_ids.push(last_tok);
            verify_ids.extend_from_slice(&draft_tokens);
            let verify_arr = Array::from_slice(&verify_ids, &[1, (k + 1) as i32]);
            let verify_out = target.forward_with_hidden(&verify_arr, target_cache)?;
            let target_ids_gpu =
                argmax_axis!(&verify_out.logits, -1)?.as_dtype(Dtype::Uint32)?;
            eval([&target_ids_gpu])?;
            let target_tokens = target_ids_gpu.as_slice::<u32>();
            let t2 = if prof { Some(std::time::Instant::now()) } else { None };

            // 3. Exact greedy match check
            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(k + 1);
            let mut from_draft = Vec::with_capacity(k + 1);
            let mut final_token: Option<u32> = None;

            for i in 0..k {
                let d_tok = draft_tokens[i];
                let t_tok = target_tokens[i];
                if d_tok == t_tok {
                    emitted.push(d_tok);
                    from_draft.push(true);
                    accepted += 1;
                } else {
                    final_token = Some(t_tok);
                    break;
                }
            }
            let final_tok = final_token.unwrap_or(target_tokens[k]);
            emitted.push(final_tok);
            from_draft.push(false);

            // 4. Roll back target model caches to committed prefix (`accepted + 1` tokens kept).
            target.rollback_cache(target_cache, accepted, k)?;

            // 5. Synchronize MTP KV cache with exact target hidden states (chains lazily into next round!).
            for c in &mut self.mtp_cache {
                c.rollback_to(mtp_offset_before + 1);
            }
            if accepted > 0 {
                let acc_i32 = accepted as i32;
                let sync_h = verify_out.hc_hidden.index((.., ..acc_i32, ..));
                let sync_toks = Array::from_slice(&draft_tokens[..accepted], &[1, acc_i32]);
                let sync_emb = target.embed_tokens(&sync_toks)?;
                let _ = self.mtp.forward(&sync_h, &sync_emb, &mut self.mtp_cache)?;
            }
            if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
                let t3 = std::time::Instant::now();
                if self.stats.rounds < 15 || self.stats.rounds % 25 == 0 {
                    eprintln!(
                        "[qwen4-prof rnd={}] draft={:.2}ms verify={:.2}ms rb+sync={:.2}ms acc={}/{}",
                        self.stats.rounds,
                        (t1 - t0).as_secs_f64() * 1000.0,
                        (t2 - t1).as_secs_f64() * 1000.0,
                        (t3 - t2).as_secs_f64() * 1000.0,
                        accepted,
                        k
                    );
                }
            }

            // 6. Advance state for next round
            let next_h_idx = accepted as i32;
            self.last_token = Some(final_tok);
            self.last_hc_hidden =
                Some(verify_out.hc_hidden.index((.., next_h_idx..(next_h_idx + 1), ..)));

            let hit_stop = emitted
                .iter()
                .any(|t| self.config.stop_token_ids.contains(t));

            self.stats.rounds += 1;
            self.stats.total_drafted += k;
            self.stats.total_accepted += accepted;
            self.stats.total_emitted += emitted.len();

            return Ok(SpeculativeRoundResult {
                tokens: emitted,
                drafted: k,
                accepted,
                from_draft,
                hit_stop,
            });
        }

        // Stochastic (temperature > 0.0) lossless rejection sampling path:
        // 1. Autoregressively draft K candidate tokens using the 1-layer MTP head.
        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut cur_h = last_h;
        let mut cur_tok = last_tok;

        for _ in 0..k {
            let tok_arr = Array::from_slice(&[cur_tok], &[1, 1]);
            let tok_emb = target.embed_tokens(&tok_arr)?;
            let (mixed, next_h) = self.mtp.forward(&cur_h, &tok_emb, &mut self.mtp_cache)?;
            let logits = target.lm_head(&mixed)?;
            let (_, _, logit_vals) = extract_logits_f32(&logits)?;

            let q = logits_to_probs(&logit_vals, self.config.temperature, self.config.top_p);
            let d_tok = sample_categorical(&q, &mut self.rng);
            draft_probs.push(q);

            draft_tokens.push(d_tok);
            cur_h = next_h;
            cur_tok = d_tok;
        }

        // 2. Verify [last_tok, d_0, ..., d_{K-1}] in ONE batched forward on the target model.
        let mut verify_ids = Vec::with_capacity(k + 1);
        verify_ids.push(last_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let verify_arr = Array::from_slice(&verify_ids, &[1, (k + 1) as i32]);
        let verify_out = target.forward_with_hidden(&verify_arr, target_cache)?;
        let (_, vocab, target_logits_flat) = extract_logits_f32(&verify_out.logits)?;

        // 3. Verify each draft token with lossless rejection sampling.
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(k + 1);
        let mut from_draft = Vec::with_capacity(k + 1);
        let mut final_token: Option<u32> = None;

        for i in 0..k {
            let t_logits = &target_logits_flat[i * vocab..(i + 1) * vocab];
            let d_tok = draft_tokens[i];
            let p = logits_to_probs(t_logits, self.config.temperature, self.config.top_p);
            let q = &draft_probs[i];
            let p_d = p[d_tok as usize] as f64;
            let q_d = q[d_tok as usize] as f64;
            let accept_prob = if q_d <= 0.0 {
                if p_d > 0.0 { 1.0 } else { 0.0 }
            } else {
                (p_d / q_d).min(1.0)
            };
            if self.rng.next_f64() < accept_prob {
                emitted.push(d_tok);
                from_draft.push(true);
                accepted += 1;
            } else {
                // Sample correction token from norm(max(0, p - q)).
                let mut residual: Vec<f32> = p
                    .iter()
                    .zip(q.iter())
                    .map(|(&pi, &qi)| (pi - qi).max(0.0))
                    .collect();
                let r_sum: f32 = residual.iter().sum();
                let corr = if r_sum > 0.0 {
                    for r in &mut residual {
                        *r /= r_sum;
                    }
                    sample_categorical(&residual, &mut self.rng)
                } else {
                    sample_categorical(&p, &mut self.rng)
                };
                final_token = Some(corr);
                break;
            }
        }

        // If all K draft tokens were accepted, sample the bonus token from position K.
        let final_tok = match final_token {
            Some(tok) => tok,
            None => {
                let bonus_logits = &target_logits_flat[k * vocab..(k + 1) * vocab];
                let p = logits_to_probs(bonus_logits, self.config.temperature, self.config.top_p);
                sample_categorical(&p, &mut self.rng)
            }
        };
        emitted.push(final_tok);
        from_draft.push(false);

        // 4. Roll back target model caches to committed prefix (`accepted + 1` tokens kept).
        target.rollback_cache(target_cache, accepted, k)?;

        // 5. Synchronize MTP KV cache with exact target hidden states:
        //    - Slot `mtp_offset_before` already holds exact `(last_h, last_tok)` from draft step 0.
        //    - Trim MTP cache back to `mtp_offset_before + 1`.
        //    - For any accepted drafts `0..accepted`, re-feed exact `(verify_hc[:, 0..accepted], draft_tokens[0..accepted])`
        //      in a single batched MTP pass so MTP cache has zero drift from target hidden states.
        for c in &mut self.mtp_cache {
            c.rollback_to(mtp_offset_before + 1);
        }
        if accepted > 0 {
            let acc_i32 = accepted as i32;
            let sync_h = verify_out.hc_hidden.index((.., ..acc_i32, ..));
            let sync_toks = Array::from_slice(&draft_tokens[..accepted], &[1, acc_i32]);
            let sync_emb = target.embed_tokens(&sync_toks)?;
            let _ = self.mtp.forward(&sync_h, &sync_emb, &mut self.mtp_cache)?;
        }

        // 6. Advance state for next round: `last_token = final_tok`, `last_hc_hidden = verify_hc[:, accepted]`.
        let next_h_idx = accepted as i32;
        self.last_token = Some(final_tok);
        self.last_hc_hidden = Some(verify_out.hc_hidden.index((.., next_h_idx..(next_h_idx + 1), ..)));

        let hit_stop = emitted
            .iter()
            .any(|t| self.config.stop_token_ids.contains(t));

        self.stats.rounds += 1;
        self.stats.total_drafted += k;
        self.stats.total_accepted += accepted;
        self.stats.total_emitted += emitted.len();

        Ok(SpeculativeRoundResult {
            tokens: emitted,
            drafted: k,
            accepted,
            from_draft,
            hit_stop,
        })
    }

    /// Generate up to `max_new_tokens` tokens using MTP speculative decoding.
    pub fn generate<T: MtpTargetModel>(
        &mut self,
        target: &mut T,
        target_cache: &mut T::Cache,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<(Vec<u32>, SpeculativeStats)> {
        if max_new_tokens == 0 {
            return Ok((Vec::new(), self.stats.clone()));
        }
        let first = self.prefill(target, target_cache, prompt_ids)?;
        let mut generated = vec![first];
        if self.config.stop_token_ids.contains(&first) || generated.len() >= max_new_tokens {
            return Ok((generated, self.stats.clone()));
        }

        while generated.len() < max_new_tokens {
            let round = self.step_round(target, target_cache)?;
            for tok in round.tokens {
                generated.push(tok);
                if self.config.stop_token_ids.contains(&tok) || generated.len() >= max_new_tokens {
                    return Ok((generated, self.stats.clone()));
                }
            }
        }
        Ok((generated, self.stats.clone()))
    }
}
