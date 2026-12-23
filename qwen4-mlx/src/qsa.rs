//! Qwen Sparse Attention (QSA) and MQA Lightning Indexer for Qwen4 (`Qwen4MoeTextAttention`).
//!
//! Qwen4-35B-A3B uses 10 QSA layers (every 4th layer: indices 3, 7, ..., 39) with:
//! - 16 query heads, 2 KV heads (`head_dim = 256`, GQA ratio 8)
//! - Double-width `q_proj` producing `[query | output_gate]` per head (`output * sigmoid(gate)`)
//! - Per-head zero-centered Q/K RMSNorm (`q_norm`, `k_norm`)
//! - Partial NeoX RoPE (`partial_rotary_factor = 0.25` -> `rotary_dim = 64`, `rope_theta = 1e7`)
//! - **MQA Lightning Indexer**:
//!   - 4 query heads, 1 key head (`indexer_head_dim = 128`) via fused `index_qk_proj`
//!   - Compresses consecutive `indexer_compress_ratio` (4) raw keys by mean-pooling ->
//!     `k_layernorm` -> RoPE at each block's start position (`block_idx * compress_ratio`)
//!   - Scores complete causal blocks via `sum_h(relu(q_h . k_b)) / sqrt(indexer_head_dim)`
//!   - Selects top `indexer_budget / indexer_compress_ratio` (512) blocks + each query's
//!     own incomplete trailing block (up to `2048 + 4` visible tokens)
//!   - Bypassed automatically when `kv_len <= indexer_budget` (exact dense causal attention)
//!   - Uses true O(budget) sparse KV gather during single-token decode (`S == 1`) and
//!     chunked sparse gather for ultra-long prefill (`kv_len >= sparse_prefill_min_context`).

use mlx_rs::{
    array,
    builder::Builder,
    error::Exception,
    fast::{self, ScaledDotProductAttentionMask},
    macros::ModuleParameters,
    module::Module,
    nn,
    ops::{
        argpartition_axis, broadcast_to, concatenate_axis,
        indexing::{put_along_axis, take_along_axis, take_axis, IndexOp, NewAxis},
        maximum, minimum, which, zeros_dtype,
    },
    quantization::MaybeQuantized,
    Array, Dtype,
};
use mlx_rs_core::{cache::KeyValueCache, utils::create_causal_mask};

use crate::cache::{QsaCache, QsaIndexerCache, QsaIndexerSpeculativeSnapshot};
use crate::config::Qwen4TextConfig;
use crate::norm::Qwen4RmsNorm;

/// Rotary position embedding input for [`QsaAttention`] and [`QsaIndexer`].
#[derive(Debug, Clone, Copy)]
pub enum QsaRopeInput<'a> {
    /// Standard 1D scalar position offset (fast `nn::Rope` path; also used after multimodal
    /// prefill with `cache.kv.offset() + cache.mrope_position_delta`).
    Offset(i32),
    /// Precomputed 3D interleaved M-RoPE `(cos, sin)` (`[B, S, rotary_dim]`, float32)
    /// from [`qwen4_vision::compute_mrope_cos_sin`].
    MRope { cos: &'a Array, sin: &'a Array },
}

/// Threshold above which `B == 1` prefill switches from dense `[B, 1, S, kv_len]`
/// selection masking to chunked per-query-block KV gather (avoiding O(S * kv_len) mask RAM).
const DEFAULT_SPARSE_PREFILL_MIN_CONTEXT: i32 = 32_768;

/// Query chunk size for chunked sparse prefill gather.
const SPARSE_PREFILL_QUERY_BLOCK: i32 = 128;

/// Helper returning an `Int32` 1D range `[start, stop)` with step `step`.
fn arange_i32(start: i32, stop: i32, step: i32) -> Result<Array, Exception> {
    Array::arange::<_, i32>(start, stop, step)
}

/// Token positions and validity mask selected by [`QsaIndexer`].
#[derive(Debug, Clone)]
pub struct QsaSelection {
    /// Physical KV positions selected for each query: `[B, S, (k + 1) * compress_ratio]` (Int32).
    pub token_indices: Array,
    /// Validity mask for `token_indices`: `[B, S, (k + 1) * compress_ratio]` (Bool).
    pub valid_mask: Array,
}

/// MQA Lightning Indexer (`Qwen4MoeTextQSAIndexer`).
#[derive(Debug, Clone, ModuleParameters)]
pub struct QsaIndexer {
    pub n_heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub token_budget: i32,
    pub compress_ratio: i32,
    pub block_topk: i32,

    #[param]
    pub index_qk_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub q_layernorm: Qwen4RmsNorm,
    #[param]
    pub k_layernorm: Qwen4RmsNorm,
    #[param]
    pub rope: nn::Rope,
    #[param]
    pub block_rope: nn::Rope,
}

impl QsaIndexer {
    /// Create a freshly initialized `QsaIndexer` from text config.
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, Exception> {
        let n_heads = config.indexer_n_heads;
        let kv_heads = config.indexer_kv_heads;
        let head_dim = config.indexer_head_dim;
        let token_budget = config.indexer_budget;
        let compress_ratio = config.indexer_compress_ratio;
        let block_topk = token_budget / compress_ratio;
        let rotary_dim = config.rotary_dim();

        let index_qk_proj = nn::LinearBuilder::new(
            config.hidden_size,
            (n_heads + kv_heads) * head_dim,
        )
        .bias(false)
        .build()?;
        let q_layernorm = Qwen4RmsNorm::new(head_dim, None, config.rms_norm_eps)?;
        let k_layernorm = Qwen4RmsNorm::new(head_dim, None, config.rms_norm_eps)?;
        let rope = build_qsa_rope(rotary_dim, config.rope_parameters.rope_theta, 1.0)?;
        let block_rope = build_qsa_rope(
            rotary_dim,
            config.rope_parameters.rope_theta,
            compress_ratio as f32,
        )?;

        Ok(Self {
            n_heads,
            kv_heads,
            head_dim,
            token_budget,
            compress_ratio,
            block_topk,
            index_qk_proj: MaybeQuantized::Original(index_qk_proj),
            q_layernorm,
            k_layernorm,
            rope,
            block_rope,
        })
    }

    /// Update the compressed block-key cache and return sparse token selections if
    /// total sequence length exceeds `token_budget`, or `None` when all tokens fit.
    #[allow(non_snake_case)]
    pub fn forward(
        &mut self,
        x: &Array,
        cache: &mut QsaIndexerCache,
    ) -> Result<Option<QsaSelection>, Exception> {
        let offset = cache.total_len;
        self.forward_with_options(x, cache, QsaRopeInput::Offset(offset), 0, false)
    }

    /// Compress `raw_k` (`[B, S, head_dim]`) into `cache`'s block-key buffer and tail.
    #[allow(non_snake_case)]
    fn ingest_raw_keys(
        &mut self,
        raw_k: &Array,
        cache: &mut QsaIndexerCache,
        mrope_cos_sin: Option<(&Array, &Array)>,
        rope_pos_delta: i32,
    ) -> Result<(), Exception> {
        let shape = raw_k.shape();
        let B = shape[0];
        let S = shape[1];
        let r = self.compress_ratio;
        let prev_tail_len = cache.tail.as_ref().map(|t| t.shape()[1]).unwrap_or(0);

        let combined = match cache.tail.take() {
            Some(prev_tail) => concatenate_axis(&[&prev_tail, raw_k], 1)?,
            None => raw_k.clone(),
        };
        let combined_len = combined.shape()[1];
        let num_new_blocks = combined_len / r;
        let rem = combined_len % r;

        if num_new_blocks > 0 {
            let prev_blocks = cache.num_blocks();
            let complete = combined
                .index((.., ..num_new_blocks * r, ..))
                .reshape(&[B, num_new_blocks, r, self.head_dim])?;
            let pooled = complete
                .as_dtype(Dtype::Float32)?
                .mean_axes(&[2], false)?
                .as_dtype(raw_k.dtype())?;
            let normed = self.k_layernorm.forward(&pooled)?; // [B, num_new_blocks, D]
            let normed_4d = normed.reshape(&[B, 1, num_new_blocks, self.head_dim])?;

            let roped = if let (Some((cos, sin)), 0) = (mrope_cos_sin, prev_tail_len) {
                // Multimodal prefill: gather block-start (cos, sin) at indices 0, r, 2r, ...
                let starts = arange_i32(0, num_new_blocks * r, r)?;
                let b_cos = take_axis(cos, &starts, 1)?;
                let b_sin = take_axis(sin, &starts, 1)?;
                let (rot, _) =
                    qwen4_vision::apply_partial_mrope(&normed_4d, None, &b_cos, &b_sin)
                        .map_err(|e| Exception::custom(format!("QsaIndexer M-RoPE error: {e}")))?;
                rot.reshape(&[B, num_new_blocks, self.head_dim])?
            } else if rope_pos_delta == 0 {
                self.block_rope
                    .forward(nn::RopeInput::from((&normed_4d, prev_blocks)))?
                    .reshape(&[B, num_new_blocks, self.head_dim])?
            } else if num_new_blocks == 1 {
                let start_pos = prev_blocks * r + rope_pos_delta;
                self.rope
                    .forward(nn::RopeInput::from((&normed_4d, start_pos)))?
                    .reshape(&[B, num_new_blocks, self.head_dim])?
            } else {
                // General multi-block decode with non-zero M-RoPE delta: rotate each block at its exact start position.
                let mut parts = Vec::with_capacity(num_new_blocks as usize);
                for bi in 0..num_new_blocks {
                    let b_slice = normed_4d.index((.., .., bi..(bi + 1), ..));
                    let start_pos = (prev_blocks + bi) * r + rope_pos_delta;
                    parts.push(
                        self.rope
                            .forward(nn::RopeInput::from((&b_slice, start_pos)))?
                            .reshape(&[B, 1, self.head_dim])?,
                    );
                }
                concatenate_axis(&parts, 1)?
            };
            cache.append_blocks(&roped)?;
        }

        if rem > 0 {
            cache.tail = Some(combined.index((.., num_new_blocks * r.., ..)));
        }
        cache.total_len += S;
        Ok(())
    }

    /// Roll back [`QsaIndexerCache`] after accepting `accepted` draft tokens out of a
    /// speculative verify window (retaining `accepted + 1` tokens).
    pub fn rollback_cache(
        &mut self,
        cache: &mut QsaIndexerCache,
        accepted: usize,
        rope_pos_delta: i32,
    ) -> Result<(), Exception> {
        let snap = cache.speculative_snapshot.take().ok_or_else(|| {
            Exception::custom(
                "QsaIndexer::rollback_cache called without active speculative snapshot",
            )
        })?;
        let window = snap.raw_k_window.shape()[1] as usize;
        if accepted >= window {
            return Err(Exception::custom(format!(
                "QsaIndexer::rollback_cache accepted ({accepted}) >= verify window ({window})"
            )));
        }
        cache.restore_pre_verify(snap.prev_block_count, snap.prev_tail, snap.prev_total_len);
        let retained = (accepted + 1) as i32;
        let retained_k = snap.raw_k_window.index((.., ..retained, ..));
        self.ingest_raw_keys(&retained_k, cache, None, rope_pos_delta)
    }

    /// Update the compressed block-key cache with optional 3D M-RoPE and optional speculative
    /// rollback snapshot capture.
    #[allow(non_snake_case)]
    pub fn forward_with_options(
        &mut self,
        x: &Array,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<Option<QsaSelection>, Exception> {
        let qk = self.index_qk_proj.forward(x)?; // [B, S, (n_heads + 1) * head_dim]
        self.forward_with_precomputed_qk(&qk, cache, rope_input, rope_pos_delta, capture_snapshot)
    }

    /// Run MQA Lightning Indexer from precomputed `qk` (`[B, S, (n_heads + 1) * head_dim]`)
    /// sliced out of a super-fused QSA Q+K+V+index_qk projection.
    #[allow(non_snake_case)]
    pub fn forward_with_precomputed_qk(
        &mut self,
        qk: &Array,
        cache: &mut QsaIndexerCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<Option<QsaSelection>, Exception> {
        let shape = qk.shape();
        let B = shape[0];
        let S = shape[1];
        let r = self.compress_ratio;
        cache.speculative_snapshot = None;

        // 1. Split fused indexer Q and K
        let split = self.n_heads * self.head_dim;
        let q_raw = qk
            .index((.., .., ..split))
            .reshape(&[B, S, self.n_heads, self.head_dim])?;
        let raw_k = qk
            .index((.., .., split..))
            .reshape(&[B, S, self.head_dim])?;

        // 2. Capture pre-verify snapshot if requested, then ingest raw keys into block cache
        let offset = cache.total_len;
        if capture_snapshot {
            cache.speculative_snapshot = Some(QsaIndexerSpeculativeSnapshot {
                prev_block_count: cache.num_blocks(),
                prev_tail: cache.tail.clone(),
                prev_total_len: cache.total_len,
                raw_k_window: raw_k.clone(),
            });
        }
        let mrope_cs = match rope_input {
            QsaRopeInput::MRope { cos, sin } => Some((cos, sin)),
            QsaRopeInput::Offset(_) => None,
        };
        self.ingest_raw_keys(&raw_k, cache, mrope_cs, rope_pos_delta)?;
        let kv_len = cache.total_len;

        // 3. Fast path: all visible tokens fit within indexer_budget
        if kv_len <= self.token_budget {
            return Ok(None);
        }

        // 4. Score complete compressed blocks with Lightning Indexer queries
        let block_keys = cache.active_blocks().ok_or_else(|| {
            Exception::custom("QsaIndexer expected compressed blocks when kv_len > token_budget")
        })?;
        let n_blocks = block_keys.shape()[1];

        let q = self
            .q_layernorm
            .forward(&q_raw)?
            .transpose_axes(&[0, 2, 1, 3])?; // [B, n_heads, S, D]
        let q = match rope_input {
            QsaRopeInput::Offset(pos_offset) => self
                .rope
                .forward(nn::RopeInput::from((&q, pos_offset)))?
                .as_dtype(Dtype::Float32)?,
            QsaRopeInput::MRope { cos, sin } => {
                let (q_rot, _) = qwen4_vision::apply_partial_mrope(&q, None, cos, sin)
                    .map_err(|e| Exception::custom(format!("QsaIndexer M-RoPE error: {e}")))?;
                q_rot.as_dtype(Dtype::Float32)?
            }
        };

        // block_keys: [B, n_blocks, D] -> k_t: [B, 1, D, n_blocks]
        let k_t = block_keys
            .as_dtype(Dtype::Float32)?
            .index((.., NewAxis, .., ..))
            .transpose_axes(&[0, 1, 3, 2])?;

        // scores: sum_h(relu(q_h @ k_b^T)) / sqrt(head_dim) -> [B, S, n_blocks]
        let raw_scores = q.matmul(&k_t)?; // [B, n_heads, S, n_blocks]
        let zero = array!(0.0f32);
        let inv_sqrt_d = array!(1.0f32 / (self.head_dim as f32).sqrt());
        let scores = maximum(&raw_scores, &zero)?
            .sum_axis(1, false)?
            .multiply(&inv_sqrt_d)?;

        // 5. Causal block mask: query at pos p sees complete blocks b < (p + 1) / r
        let q_pos = arange_i32(offset, offset + S, 1)?; // [S]
        let n_complete_1d = q_pos.add(array!(1i32))?.floor_divide(array!(r))?; // [S]
        let n_complete = broadcast_to(&n_complete_1d.reshape(&[1, S])?, &[B, S])?; // [B, S]
        let cols = arange_i32(0, n_blocks, 1)?; // [n_blocks]

        let visible = cols
            .reshape(&[1, 1, n_blocks])?
            .lt(&n_complete.reshape(&[B, S, 1])?)?;
        let neg_inf = array!(f32::NEG_INFINITY);
        let masked_scores = which(&visible, &scores, &neg_inf)?;

        // 6. Select top-k blocks per query
        let k = self.block_topk.min(n_blocks);
        let (top_ids, best_scores) = if k < n_blocks {
            let neg_scores = masked_scores.negative()?;
            let part = argpartition_axis(&neg_scores, k - 1, -1)?;
            let ids = part.index((.., .., ..k)).as_dtype(Dtype::Int32)?;
            let top_s = take_along_axis(&masked_scores, &ids, -1)?;
            (ids, top_s)
        } else {
            let ids = broadcast_to(&cols.reshape(&[1, 1, n_blocks])?, &[B, S, n_blocks])?;
            (ids, masked_scores)
        };

        let picked_blocks = best_scores.gt(&neg_inf)?; // [B, S, k]

        // 7. Append each query's own incomplete trailing block `n_complete`
        let all_ids = concatenate_axis(&[&top_ids, &n_complete.reshape(&[B, S, 1])?], -1)?; // [B, S, k+1]
        let r_offs = arange_i32(0, r, 1)?.reshape(&[1, 1, 1, r])?;
        let tok = all_ids
            .reshape(&[B, S, k + 1, 1])?
            .multiply(array!(r))?
            .add(&r_offs)?
            .reshape(&[B, S, (k + 1) * r])?;

        let ones_bool = broadcast_to(&Array::from_bool(true), &[B, S, 1])?;
        let picked_all = concatenate_axis(&[&picked_blocks, &ones_bool], -1)?; // [B, S, k+1]
        let picked_tok = broadcast_to(&picked_all.reshape(&[B, S, k + 1, 1])?, &[B, S, k + 1, r])?
            .reshape(&[B, S, (k + 1) * r])?;

        let q_pos_3d = q_pos.reshape(&[1, S, 1])?;
        let valid_mask = picked_tok.logical_and(&tok.le(&q_pos_3d)?)?;
        let token_indices = minimum(&tok, &array!(kv_len - 1))?;

        Ok(Some(QsaSelection {
            token_indices,
            valid_mask,
        }))
    }
}

/// Build a Qwen4 partial NeoX RoPE module (`traditional = false`).
pub fn build_qsa_rope(rotary_dim: i32, rope_theta: f32, scale: f32) -> Result<nn::Rope, Exception> {
    Ok(nn::RopeBuilder::new(rotary_dim)
        .traditional(false)
        .base(rope_theta)
        .scale(scale)
        .build()
        .expect("RopeBuilder is infallible"))
}

/// Qwen Sparse Attention (QSA) layer (`Qwen4MoeTextAttention`).
#[derive(Debug, Clone, ModuleParameters)]
pub struct QsaAttention {
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    /// Minimum KV length before `B == 1` prefill uses chunked sparse KV gather
    /// instead of materializing a `[B, 1, S, kv_len]` boolean selection mask.
    pub sparse_prefill_min_context: i32,

    #[param]
    pub q_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub k_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub v_proj: MaybeQuantized<nn::Linear>,
    /// Optional load-time bit-exact super-fused `[q_proj | k_proj | v_proj | indexer.index_qk_proj]`.
    pub qkv_idx_proj: Option<MaybeQuantized<nn::Linear>>,
    #[param]
    pub o_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub q_norm: Qwen4RmsNorm,
    #[param]
    pub k_norm: Qwen4RmsNorm,
    #[param]
    pub rope: nn::Rope,
    #[param]
    pub indexer: QsaIndexer,
}

impl QsaAttention {
    /// Create a freshly initialized `QsaAttention` from text config.
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, Exception> {
        let n_heads = config.num_attention_heads;
        let n_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let hidden = config.hidden_size;
        let scale = (head_dim as f32).sqrt().recip();

        let q_proj = nn::LinearBuilder::new(hidden, n_heads * head_dim * 2)
            .bias(config.attention_bias)
            .build()?;
        let k_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let v_proj = nn::LinearBuilder::new(hidden, n_kv_heads * head_dim)
            .bias(config.attention_bias)
            .build()?;
        let o_proj = nn::LinearBuilder::new(n_heads * head_dim, hidden)
            .bias(config.attention_bias)
            .build()?;

        let q_norm = Qwen4RmsNorm::new(head_dim, None, config.rms_norm_eps)?;
        let k_norm = Qwen4RmsNorm::new(head_dim, None, config.rms_norm_eps)?;
        let rope = build_qsa_rope(config.rotary_dim(), config.rope_parameters.rope_theta, 1.0)?;
        let indexer = QsaIndexer::new(config)?;

        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            sparse_prefill_min_context: DEFAULT_SPARSE_PREFILL_MIN_CONTEXT,
            q_proj: MaybeQuantized::Original(q_proj),
            k_proj: MaybeQuantized::Original(k_proj),
            v_proj: MaybeQuantized::Original(v_proj),
            qkv_idx_proj: None,
            o_proj: MaybeQuantized::Original(o_proj),
            q_norm,
            k_norm,
            rope,
            indexer,
        })
    }

    /// Forward pass through QSA with KV cache + MQA Lightning Indexer cache.
    #[allow(non_snake_case)]
    pub fn forward(&mut self, x: &Array, cache: &mut QsaCache) -> Result<Array, Exception> {
        let offset = cache.kv.offset();
        self.forward_with_options(x, cache, QsaRopeInput::Offset(offset), 0, false)
    }

    /// Forward pass through QSA supporting 3D interleaved M-RoPE (multimodal prefill),
    /// post-multimodal position delta offsets, and optional speculative rollback snapshots.
    #[allow(non_snake_case)]
    pub fn forward_with_options(
        &mut self,
        x: &Array,
        cache: &mut QsaCache,
        rope_input: QsaRopeInput<'_>,
        rope_pos_delta: i32,
        capture_snapshot: bool,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let B = shape[0];
        let S = shape[1];
        let offset = cache.kv.offset();

        // 1. Q (+ output gate), K, V (+ optional fused indexer QK) projections
        let (q_and_gate, k_raw, v_raw, precomputed_idx_qk) =
            if let Some(ref mut fused) = self.qkv_idx_proj {
                let all = fused.forward(x)?;
                let q_w = self.n_heads * self.head_dim * 2;
                let kv_w = self.n_kv_heads * self.head_dim;
                let q_slice = all
                    .index((.., .., ..q_w))
                    .reshape(&[B, S, self.n_heads, self.head_dim * 2])?;
                let k_slice = all
                    .index((.., .., q_w..(q_w + kv_w)))
                    .reshape(&[B, S, self.n_kv_heads, self.head_dim])?;
                let v_slice = all
                    .index((.., .., (q_w + kv_w)..(q_w + kv_w * 2)))
                    .reshape(&[B, S, self.n_kv_heads, self.head_dim])?;
                let idx_slice = all.index((.., .., (q_w + kv_w * 2)..));
                (q_slice, k_slice, v_slice, Some(idx_slice))
            } else {
                let q_s = self
                    .q_proj
                    .forward(x)?
                    .reshape(&[B, S, self.n_heads, self.head_dim * 2])?;
                let k_s = self
                    .k_proj
                    .forward(x)?
                    .reshape(&[B, S, self.n_kv_heads, self.head_dim])?;
                let v_s = self
                    .v_proj
                    .forward(x)?
                    .reshape(&[B, S, self.n_kv_heads, self.head_dim])?;
                (q_s, k_s, v_s, None)
            };

        let q_raw = q_and_gate.index((.., .., .., ..self.head_dim));
        let gate = q_and_gate
            .index((.., .., .., self.head_dim..))
            .reshape(&[B, S, self.n_heads * self.head_dim])?;
        let v = v_raw.transpose_axes(&[0, 2, 1, 3])?; // [B, n_kv_heads, S, D]

        // 2. Per-head Q/K RMSNorm and transpose to [B, H, S, D]
        let q = self.q_norm.forward(&q_raw)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = self.k_norm.forward(&k_raw)?.transpose_axes(&[0, 2, 1, 3])?;

        // 3. Partial RoPE (1D offset or 3D interleaved M-RoPE)
        let (q, k) = match rope_input {
            QsaRopeInput::Offset(pos_offset) => {
                let q = self.rope.forward(nn::RopeInput::from((&q, pos_offset)))?;
                let k = self.rope.forward(nn::RopeInput::from((&k, pos_offset)))?;
                (q, k)
            }
            QsaRopeInput::MRope { cos, sin } => {
                let (q, k_opt) = qwen4_vision::apply_partial_mrope(&q, Some(&k), cos, sin)
                    .map_err(|e| Exception::custom(format!("QsaAttention M-RoPE error: {e}")))?;
                (q, k_opt.expect("k passed to apply_partial_mrope"))
            }
        };

        // 4. Update KV cache -> full cached keys & values [B, n_kv_heads, kv_len, D]
        let (keys, values) = cache.kv.update_and_fetch(k, v)?;
        let kv_len = keys.shape()[2];

        // 5. Run MQA Lightning Indexer
        let selection = match precomputed_idx_qk {
            Some(ref idx_qk) => self.indexer.forward_with_precomputed_qk(
                idx_qk,
                &mut cache.indexer,
                rope_input,
                rope_pos_delta,
                capture_snapshot,
            )?,
            None => self.indexer.forward_with_options(
                x,
                &mut cache.indexer,
                rope_input,
                rope_pos_delta,
                capture_snapshot,
            )?,
        };

        // 6. Execute sparse or dense causal attention
        let attn_out = match selection {
            None => {
                // Every visible token fits in indexer_budget: exact causal SDPA
                if S == 1 {
                    fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, None)?
                } else if offset == 0 {
                    fast::scaled_dot_product_attention(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        Some(ScaledDotProductAttentionMask::Causal),
                    )?
                } else {
                    let causal_mask = create_causal_mask(S, Some(offset), None, None)?;
                    fast::scaled_dot_product_attention(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        Some(ScaledDotProductAttentionMask::Array(&causal_mask)),
                    )?
                }
            }
            Some(sel) => {
                if S == 1 {
                    self.sparse_decode_sdpa(&q, &keys, &values, &sel)?
                } else if B == 1 && kv_len >= self.sparse_prefill_min_context {
                    self.sparse_prefill_gather_sdpa(&q, &keys, &values, &sel)?
                } else {
                    let mask = build_selection_mask(&sel, kv_len)?;
                    fast::scaled_dot_product_attention(
                        &q,
                        &keys,
                        &values,
                        self.scale,
                        Some(ScaledDotProductAttentionMask::Array(&mask)),
                    )?
                }
            }
        };

        // 7. Apply output gate and o_proj
        let out = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[B, S, self.n_heads * self.head_dim])?;
        let gated = out.multiply(&nn::sigmoid(&gate)?)?;
        self.o_proj.forward(&gated)
    }

    /// O(budget) sparse KV gather + SDPA for single-token decode (`S == 1`).
    #[allow(non_snake_case)]
    fn sparse_decode_sdpa(
        &self,
        q: &Array,      // [B, n_heads, 1, D]
        keys: &Array,   // [B, n_kv_heads, kv_len, D]
        values: &Array, // [B, n_kv_heads, kv_len, D]
        sel: &QsaSelection,
    ) -> Result<Array, Exception> {
        let B = q.shape()[0];
        let kv_len = keys.shape()[2];
        let M = sel.token_indices.shape()[2];

        // Flat row indexing into [B * n_kv_heads * kv_len, D]:
        // (b, g, t) -> (b * n_kv_heads + g) * kv_len + t
        let first = arange_i32(0, B * self.n_kv_heads * kv_len, kv_len)?
            .reshape(&[B, self.n_kv_heads, 1])?;
        let rows = first.add(&sel.token_indices)?; // [B, n_kv_heads, M]

        let keys_flat = keys.reshape(&[-1, self.head_dim])?;
        let values_flat = values.reshape(&[-1, self.head_dim])?;
        let k_sel = take_axis(&keys_flat, &rows, 0)?; // [B, n_kv_heads, M, D]
        let v_sel = take_axis(&values_flat, &rows, 0)?; // [B, n_kv_heads, M, D]

        let mask = sel.valid_mask.reshape(&[B, 1, 1, M])?;
        fast::scaled_dot_product_attention(
            q,
            &k_sel,
            &v_sel,
            self.scale,
            Some(ScaledDotProductAttentionMask::Array(&mask)),
        )
    }

    /// Chunked sparse KV gather + SDPA for long `B == 1` prefill (avoids materializing
    /// an `[S, kv_len]` dense mask).
    #[allow(non_snake_case)]
    fn sparse_prefill_gather_sdpa(
        &self,
        q: &Array,      // [1, n_heads, S, D]
        keys: &Array,   // [1, n_kv_heads, kv_len, D]
        values: &Array, // [1, n_kv_heads, kv_len, D]
        sel: &QsaSelection,
    ) -> Result<Array, Exception> {
        let S = q.shape()[2];
        let G = self.n_heads / self.n_kv_heads;
        let mut chunk_outs = Vec::new();

        let mut s0 = 0;
        while s0 < S {
            let s1 = (s0 + SPARSE_PREFILL_QUERY_BLOCK).min(S);
            let chunk_s = s1 - s0;
            let idx = sel.token_indices.index((0, s0..s1, ..)); // [chunk_s, M]
            let M = idx.shape()[1];
            let mask = sel
                .valid_mask
                .index((0, s0..s1, ..))
                .reshape(&[chunk_s, 1, 1, M])?;

            let mut kv_group_outs = Vec::with_capacity(self.n_kv_heads as usize);
            for g in 0..self.n_kv_heads {
                let kg_src = keys.index((0, g, .., ..)); // [kv_len, D]
                let vg_src = values.index((0, g, .., ..)); // [kv_len, D]
                let k_g = take_axis(&kg_src, &idx, 0)?.reshape(&[chunk_s, 1, M, self.head_dim])?;
                let v_g = take_axis(&vg_src, &idx, 0)?.reshape(&[chunk_s, 1, M, self.head_dim])?;
                // q_g: [G, chunk_s, D] -> [chunk_s, 1, G, D] (each query as a batch item, G heads as rows)
                let q_g = q
                    .index((0, g * G..(g + 1) * G, s0..s1, ..))
                    .transpose_axes(&[1, 0, 2])?
                    .reshape(&[chunk_s, 1, G, self.head_dim])?;
                let o_g = fast::scaled_dot_product_attention(
                    &q_g,
                    &k_g,
                    &v_g,
                    self.scale,
                    Some(ScaledDotProductAttentionMask::Array(&mask)),
                )?; // [chunk_s, 1, G, D]
                kv_group_outs.push(o_g);
            }
            // Concatenate along head axis (axis 2): [chunk_s, 1, n_heads, D] -> [chunk_s, n_heads, D]
            let chunk_out = concatenate_axis(&kv_group_outs, 2)?
                .reshape(&[chunk_s, self.n_heads, self.head_dim])?;
            chunk_outs.push(chunk_out);
            s0 = s1;
        }

        // [S, n_heads, D] -> [1, n_heads, S, D]
        concatenate_axis(&chunk_outs, 0)?
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[1, self.n_heads, S, self.head_dim])
    }
}

/// Convert sparse [`QsaSelection`] into a dense causal boolean mask `[B, 1, S, kv_len]`.
#[allow(non_snake_case)]
pub fn build_selection_mask(sel: &QsaSelection, kv_len: i32) -> Result<Array, Exception> {
    let shape = sel.token_indices.shape();
    let B = shape[0];
    let S = shape[1];

    // Map invalid slots to sentinel column `kv_len`, then drop that column.
    let sentinel = array!(kv_len);
    let tok_safe = which(&sel.valid_mask, &sel.token_indices, &sentinel)?;
    let keep = zeros_dtype(&[B, S, kv_len + 1], Dtype::Bool)?;
    let trues = broadcast_to(&Array::from_bool(true), tok_safe.shape())?;
    let keep = put_along_axis(&keep, &tok_safe, &trues, -1)?;
    keep.index((.., .., ..kv_len)).reshape(&[B, 1, S, kv_len])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_qsa_config(indexer_budget: i32) -> Qwen4TextConfig {
        let json = format!(
            r#"{{
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 32,
                "hc_count": 4,
                "hc_lowrank": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 8,
                "indexer_budget": {indexer_budget},
                "indexer_compress_ratio": 4,
                "partial_rotary_factor": 0.25,
                "rope_parameters": {{
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "rope_type": "default"
                }},
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "rms_norm_eps": 1e-6
            }}"#
        );
        serde_json::from_str(&json).unwrap()
    }

    #[test]
    fn block_rope_matches_token_position_rope() {
        let _lock = crate::test_mlx_lock();
        // Verify that `block_rope(scale=4.0, offset=b)` places block `i` at
        // exact token position `(b + i) * 4`, matching `rope(scale=1.0, offset=(b+i)*4)`.
        let mut rope_1 = build_qsa_rope(4, 10_000_000.0, 1.0).unwrap();
        let mut rope_4 = build_qsa_rope(4, 10_000_000.0, 4.0).unwrap();

        let x = mlx_rs::random::normal::<f32>(&[1, 1, 3, 8], None, None, None).unwrap();
        let y_block = rope_4.forward(nn::RopeInput::from((&x, 2))).unwrap();

        for i in 0..3 {
            let xi = x.index((.., .., i..i + 1, ..));
            let expected = rope_1
                .forward(nn::RopeInput::from((&xi, (2 + i) * 4)))
                .unwrap();
            let actual = y_block.index((.., .., i..i + 1, ..));
            let diff = actual
                .subtract(&expected)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            assert!(diff < 1e-5, "block_rope mismatch at block {i}: {diff}");
        }
    }

    #[test]
    fn qsa_below_budget_prefill_matches_step_by_step() {
        let _lock = crate::test_mlx_lock();
        mlx_rs::random::seed(42).unwrap();
        // Budget 16, sequence length 6 -> indexer returns None (exact causal)
        let cfg = tiny_qsa_config(16);
        let mut qsa = QsaAttention::new(&cfg).unwrap();
        let x = mlx_rs::random::normal::<f32>(&[1, 6, 16], None, None, None).unwrap();

        let mut cache_prefill = QsaCache::new();
        let y_prefill = qsa.forward(&x, &mut cache_prefill).unwrap();
        assert_eq!(y_prefill.shape(), &[1, 6, 16]);
        assert_eq!(cache_prefill.offset(), 6);
        assert_eq!(cache_prefill.indexer.num_blocks(), 1); // 6 / 4 = 1 complete block, 2 tail

        let mut cache_step = QsaCache::new();
        let mut outs = Vec::new();
        for t in 0..6 {
            outs.push(qsa.forward(&x.index((.., t..t + 1, ..)), &mut cache_step).unwrap());
        }
        let y_step = concatenate_axis(&outs, 1).unwrap();
        assert_eq!(cache_step.offset(), 6);
        assert_eq!(cache_step.indexer.num_blocks(), 1);

        // Metal GEMM (S>1) vs GEMV (S=1) differs by ~1e-3 on Apple Silicon TF32/NAX cores.
        let diff = y_prefill
            .subtract(&y_step)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(diff < 5e-3, "below-budget prefill vs step diff = {diff}");
    }

    #[test]
    fn qsa_above_budget_sparse_prefill_decode_and_gather_match() {
        let _lock = crate::test_mlx_lock();
        // Budget 8 (2 blocks of 4), total seq = 14 (> budget!)
        // Tests:
        // 1. Indexer activates when kv_len > 8
        // 2. Dense masked sparse prefill matches chunked gather sparse prefill
        // 3. Prefill-then-decode matches full prefill on the last token!
        let cfg = tiny_qsa_config(8);
        let mut qsa = QsaAttention::new(&cfg).unwrap();
        let x = mlx_rs::random::normal::<f32>(&[1, 14, 16], None, None, None).unwrap();

        // A. Full prefill with masked sparse SDPA
        let mut cache_masked = QsaCache::new();
        let y_masked = qsa.forward(&x, &mut cache_masked).unwrap();
        assert_eq!(y_masked.shape(), &[1, 14, 16]);
        assert_eq!(cache_masked.indexer.num_blocks(), 3); // 14 / 4 = 3 blocks, 2 tail

        // B. Full prefill with chunked gather sparse SDPA
        qsa.sparse_prefill_min_context = 0;
        let mut cache_gather = QsaCache::new();
        let y_gather = qsa.forward(&x, &mut cache_gather).unwrap();
        qsa.sparse_prefill_min_context = DEFAULT_SPARSE_PREFILL_MIN_CONTEXT;

        let gather_diff = y_masked
            .subtract(&y_gather)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            gather_diff < 1e-4,
            "masked vs chunked-gather sparse prefill diff = {gather_diff}"
        );

        // C. Prefill first 10 tokens, then decode tokens 10..14 one by one (exercises sparse_decode_sdpa)
        let mut cache_inc = QsaCache::new();
        let y_p = qsa.forward(&x.index((.., 0..10, ..)), &mut cache_inc).unwrap();
        let mut parts = vec![y_p];
        for t in 10..14 {
            parts.push(
                qsa.forward(&x.index((.., t..t + 1, ..)), &mut cache_inc)
                    .unwrap(),
            );
        }
        let y_inc = concatenate_axis(&parts, 1).unwrap();
        assert_eq!(cache_inc.offset(), 14);
        assert_eq!(cache_inc.indexer.num_blocks(), 3);

        let inc_diff = y_masked
            .subtract(&y_inc)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            inc_diff < 5e-3,
            "sparse prefill vs incremental decode diff = {inc_diff}"
        );
    }
}
