//! Gated DeltaNet linear attention for Qwen4 (`Qwen4MoeTextGatedDeltaNet`).
//!
//! Qwen4-35B-A3B uses 30 Gated DeltaNet layers (3 out of every 4 layers) with:
//! - 16 Q/K heads (`linear_num_key_heads`), 32 V heads (`linear_num_value_heads`)
//! - `head_dim = 128` for both Q/K and V (`key_dim = 2048`, `value_dim = 4096`)
//! - Causal depthwise conv1d over concatenated `[Q, K, V]` (`conv_dim = 8192`, `kernel = 4`)
//!   followed by SiLU activation
//! - L2-normalized Q and K (with `1 / sqrt(head_k_dim)` scaling on Q) in `Float32`
//! - Delta-rule recurrent state `[B, 32, 128, 128]` with decay `g = -exp(A_log) * softplus(a + dt_bias)`
//!   and learning rate `beta = sigmoid(b)`
//! - Gated RMSNorm output gate using **sigmoid** (`output_gate_type = "sigmoid"`)

use mlx_rs::{
    array,
    builder::Builder,
    error::Exception,
    macros::ModuleParameters,
    module::{Module, Param},
    nn,
    ops::{
        broadcast_to, concatenate_axis,
        indexing::IndexOp,
        rsqrt, stack_axis, zeros_dtype,
    },
    quantization::MaybeQuantized,
    transforms::async_eval,
    Array, Dtype,
};

use crate::cache::{DeltaNetCache, DeltaNetSpeculativeSnapshot};
use crate::config::Qwen4TextConfig;
use crate::norm::{OutputGateAct, RmsNormGated};

/// Periodic `async_eval` interval during prefill recurrence to cap MLX graph depth.
const EVAL_INTERVAL: i32 = 8;

/// L2-normalize along the last axis in `Float32`, matching FLA / HuggingFace `l2norm`.
fn l2_norm_f32(x: &Array, eps: f32) -> Result<Array, Exception> {
    let x_f32 = x.as_dtype(Dtype::Float32)?;
    let sum_sq = x_f32.square()?.sum_axis(-1, true)?;
    let inv = rsqrt(&sum_sq.add(array!(eps))?)?;
    x_f32.multiply(&inv)
}

/// Normalize a checkpoint `conv1d.weight` tensor into `[conv_dim, conv_kernel_size]`.
///
/// Handles all three layouts seamlessly:
/// - HuggingFace / PyTorch: `[conv_dim, 1, kernel_size]`
/// - MLX-community (`mlx-vlm` / `mlx-lm`): `[conv_dim, kernel_size, 1]`
/// - Already flattened: `[conv_dim, kernel_size]`
pub fn normalize_conv1d_weight(
    w: Array,
    conv_dim: i32,
    kernel_size: i32,
) -> Result<Array, Exception> {
    let shape = w.shape();
    match shape {
        [c, 1, k] if *c == conv_dim && *k == kernel_size => w.reshape(&[conv_dim, kernel_size]),
        [c, k, 1] if *c == conv_dim && *k == kernel_size => w.reshape(&[conv_dim, kernel_size]),
        [c, k] if *c == conv_dim && *k == kernel_size => Ok(w),
        _ => Err(Exception::custom(format!(
            "Unexpected DeltaNet conv1d.weight shape {shape:?}; expected [{conv_dim}, {kernel_size}, 1], [{conv_dim}, 1, {kernel_size}], or [{conv_dim}, {kernel_size}]"
        ))),
    }
}

/// Qwen4 Gated DeltaNet linear attention module.
#[derive(Debug, Clone, ModuleParameters)]
pub struct GatedDeltaNet {
    #[param]
    pub in_proj_qkv: MaybeQuantized<nn::Linear>,
    #[param]
    pub in_proj_z: MaybeQuantized<nn::Linear>,
    #[param]
    pub in_proj_a: MaybeQuantized<nn::Linear>,
    #[param]
    pub in_proj_b: MaybeQuantized<nn::Linear>,
    /// Depthwise causal conv1d weight normalized to `[conv_dim, conv_kernel_size]`.
    #[param]
    pub conv1d_weight: Param<Array>,
    #[param]
    pub a_log: Param<Array>,
    #[param]
    pub dt_bias: Param<Array>,
    #[param]
    pub norm: RmsNormGated,
    #[param]
    pub out_proj: MaybeQuantized<nn::Linear>,

    pub num_k_heads: i32,
    pub num_v_heads: i32,
    pub key_head_dim: i32,
    pub value_head_dim: i32,
    pub key_dim: i32,
    pub value_dim: i32,
    pub conv_dim: i32,
    pub conv_kernel_size: i32,
}

impl GatedDeltaNet {
    /// Create a freshly initialized `GatedDeltaNet` from config (for tests or scratch init).
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, Exception> {
        let num_k_heads = config.linear_num_key_heads;
        let num_v_heads = config.linear_num_value_heads;
        let key_head_dim = config.linear_key_head_dim;
        let value_head_dim = config.linear_value_head_dim;
        let key_dim = num_k_heads * key_head_dim;
        let value_dim = num_v_heads * value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_kernel_size = config.linear_conv_kernel_dim;
        let hidden = config.hidden_size;

        let in_proj_qkv = nn::LinearBuilder::new(hidden, conv_dim).bias(false).build()?;
        let in_proj_z = nn::LinearBuilder::new(hidden, value_dim).bias(false).build()?;
        let in_proj_a = nn::LinearBuilder::new(hidden, num_v_heads).bias(false).build()?;
        let in_proj_b = nn::LinearBuilder::new(hidden, num_v_heads).bias(false).build()?;
        let out_proj = nn::LinearBuilder::new(value_dim, hidden).bias(false).build()?;

        let conv1d_weight = Array::ones::<f32>(&[conv_dim, conv_kernel_size])?
            .multiply(array!(1.0 / conv_kernel_size as f32))?;
        let a_log = Array::zeros::<f32>(&[num_v_heads])?;
        let dt_bias = Array::ones::<f32>(&[num_v_heads])?;
        let act = OutputGateAct::from_name(config.effective_output_gate_type())?;
        let norm = RmsNormGated::new(value_head_dim, config.rms_norm_eps, act)?;

        Ok(Self {
            in_proj_qkv: MaybeQuantized::Original(in_proj_qkv),
            in_proj_z: MaybeQuantized::Original(in_proj_z),
            in_proj_a: MaybeQuantized::Original(in_proj_a),
            in_proj_b: MaybeQuantized::Original(in_proj_b),
            conv1d_weight: Param::new(conv1d_weight),
            a_log: Param::new(a_log),
            dt_bias: Param::new(dt_bias),
            norm,
            out_proj: MaybeQuantized::Original(out_proj),
            num_k_heads,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel_size,
        })
    }

    /// Run Gated DeltaNet forward pass for arbitrary sequence length `L >= 1`
    /// (automatically dispatching to single-token decode when `L == 1` and
    /// multi-token prefill/continuation when `L > 1`).
    #[allow(non_snake_case)]
    pub fn forward(&mut self, x: &Array, cache: &mut DeltaNetCache) -> Result<Array, Exception> {
        self.forward_with_snapshot(x, cache, false)
    }

    /// Run Gated DeltaNet forward pass, optionally capturing per-step recurrent + conv
    /// snapshots on `cache` for exact MTP speculative rollback.
    #[allow(non_snake_case)]
    pub fn forward_with_snapshot(
        &mut self,
        x: &Array,
        cache: &mut DeltaNetCache,
        capture_snapshot: bool,
    ) -> Result<Array, Exception> {
        cache.speculative_snapshot = None;
        let L = x.shape()[1];
        if L == 1 && !capture_snapshot {
            self.forward_step(x, cache)
        } else {
            self.forward_prefill_inner(x, cache, capture_snapshot)
        }
    }

    /// Single-token decode step (`x`: `[B, 1, hidden_size]`).
    #[allow(non_snake_case)]
    pub fn forward_step(
        &mut self,
        x: &Array,
        cache: &mut DeltaNetCache,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let B = shape[0];
        let input_dtype = x.dtype();

        // 1. Input projections
        let qkv = self.in_proj_qkv.forward(x)?; // [B, 1, conv_dim]
        let z = self.in_proj_z.forward(x)?; // [B, 1, value_dim]
        let a = self.in_proj_a.forward(x)?; // [B, 1, num_v_heads]
        let b = self.in_proj_b.forward(x)?; // [B, 1, num_v_heads]

        // 2. Causal depthwise Conv1d + SiLU
        let qkv_cf = qkv.transpose_axes(&[0, 2, 1])?; // [B, conv_dim, 1]
        let (qkv_conv, _) = self.causal_conv1d(&qkv_cf, cache, B, 1)?; // [B, 1, conv_dim]

        // 3. Split Q, K, V and reshape into heads
        let q = qkv_conv
            .index((.., .., ..self.key_dim))
            .reshape(&[B, 1, self.num_k_heads, self.key_head_dim])?;
        let k = qkv_conv
            .index((.., .., self.key_dim..self.key_dim * 2))
            .reshape(&[B, 1, self.num_k_heads, self.key_head_dim])?;
        let v = qkv_conv
            .index((.., .., self.key_dim * 2..))
            .reshape(&[B, 1, self.num_v_heads, self.value_head_dim])?;
        let z = z.reshape(&[B, 1, self.num_v_heads, self.value_head_dim])?;

        // 4. L2 normalize Q, K in Float32 and scale Q by head_k_dim^-0.5
        let scale = 1.0 / (self.key_head_dim as f32).sqrt();
        let q = l2_norm_f32(&q, 1e-6)?.multiply(array!(scale))?;
        let k = l2_norm_f32(&k, 1e-6)?;

        // 5. Repeat-interleave Q, K heads from num_k_heads (16) -> num_v_heads (32)
        let ratio = self.num_v_heads / self.num_k_heads;
        let q = repeat_interleave_heads(&q, ratio)?
            .reshape(&[B, self.num_v_heads, self.key_head_dim])?;
        let k = repeat_interleave_heads(&k, ratio)?
            .reshape(&[B, self.num_v_heads, self.key_head_dim])?;
        let v = v
            .as_dtype(Dtype::Float32)?
            .reshape(&[B, self.num_v_heads, self.value_head_dim])?;

        // 6. Decay gate g and update rate beta in Float32
        let a_2d = a.reshape(&[B, self.num_v_heads])?;
        let b_2d = b.reshape(&[B, self.num_v_heads])?;
        let beta = nn::sigmoid(b_2d.as_dtype(Dtype::Float32)?)?;
        let g = self.compute_decay(&a_2d)?;

        // 7. Delta-rule recurrent state update
        let out = self.recurrent_step(&q, &k, &v, &g, &beta, cache)?; // [B, H, V] (f32)
        let out = out
            .as_dtype(input_dtype)?
            .reshape(&[B, 1, self.num_v_heads, self.value_head_dim])?;

        // 8. Gated RMSNorm (sigmoid output gate) + out_proj
        let gated = self.norm.forward(&out, &z)?;
        let flat = gated.reshape(&[B, 1, self.value_dim])?;
        self.out_proj.forward(&flat)
    }

    /// Multi-token prefill / chunked continuation (`x`: `[B, L, hidden_size]`).
    #[allow(non_snake_case)]
    pub fn forward_prefill(
        &mut self,
        x: &Array,
        cache: &mut DeltaNetCache,
    ) -> Result<Array, Exception> {
        self.forward_prefill_inner(x, cache, false)
    }

    #[allow(non_snake_case)]
    fn forward_prefill_inner(
        &mut self,
        x: &Array,
        cache: &mut DeltaNetCache,
        capture_snapshot: bool,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let B = shape[0];
        let L = shape[1];
        let input_dtype = x.dtype();
        let prev_step = cache.step;

        // 1. Batched input projections
        let qkv = self.in_proj_qkv.forward(x)?; // [B, L, conv_dim]
        let z = self.in_proj_z.forward(x)?; // [B, L, value_dim]
        let a = self.in_proj_a.forward(x)?; // [B, L, num_v_heads]
        let b = self.in_proj_b.forward(x)?; // [B, L, num_v_heads]

        // 2. Causal depthwise Conv1d + SiLU (preserving any existing conv_state!)
        let qkv_cf = qkv.transpose_axes(&[0, 2, 1])?; // [B, conv_dim, L]
        let (qkv_conv, conv_combined) = self.causal_conv1d(&qkv_cf, cache, B, L)?; // [B, L, conv_dim]

        // 3. Split Q, K, V
        let q = qkv_conv
            .index((.., .., ..self.key_dim))
            .reshape(&[B, L, self.num_k_heads, self.key_head_dim])?;
        let k = qkv_conv
            .index((.., .., self.key_dim..self.key_dim * 2))
            .reshape(&[B, L, self.num_k_heads, self.key_head_dim])?;
        let v = qkv_conv
            .index((.., .., self.key_dim * 2..))
            .reshape(&[B, L, self.num_v_heads, self.value_head_dim])?;
        let z = z.reshape(&[B, L, self.num_v_heads, self.value_head_dim])?;

        // 4. L2 normalize Q, K in Float32 and scale Q
        let scale = 1.0 / (self.key_head_dim as f32).sqrt();
        let q = l2_norm_f32(&q, 1e-6)?.multiply(array!(scale))?;
        let k = l2_norm_f32(&k, 1e-6)?;

        // 5. Repeat-interleave Q, K heads from num_k_heads -> num_v_heads
        let ratio = self.num_v_heads / self.num_k_heads;
        let q = repeat_interleave_heads(&q, ratio)?;
        let k = repeat_interleave_heads(&k, ratio)?;

        // 6. Gates in Float32
        let beta = nn::sigmoid(b.as_dtype(Dtype::Float32)?)?; // [B, L, H]
        let g = self.compute_decay(&a)?; // [B, L, H]

        // 7. Sequential delta-rule scan in Float32 with [B, H, V, K] matmul layout
        let H = self.num_v_heads;
        let K_dim = self.key_head_dim;
        let V_dim = self.value_head_dim;

        let q = q.transpose_axes(&[0, 2, 1, 3])?; // [B, H, L, K]
        let k = k.transpose_axes(&[0, 2, 1, 3])?; // [B, H, L, K]
        let v = v.as_dtype(Dtype::Float32)?.transpose_axes(&[0, 2, 1, 3])?; // [B, H, L, V]
        let g = g.transpose_axes(&[0, 2, 1])?; // [B, H, L]
        let beta = beta.transpose_axes(&[0, 2, 1])?; // [B, H, L]

        let state = match cache.state.take() {
            Some(s) => s.as_dtype(Dtype::Float32)?,
            None => zeros_dtype(&[B, H, K_dim, V_dim], Dtype::Float32)?,
        };
        let mut state_t = state.transpose_axes(&[0, 1, 3, 2])?; // [B, H, V, K]

        let decay_all = g.exp()?.reshape(&[B, H, L, 1, 1])?;
        let k_col_all = k.reshape(&[B, H, L, K_dim, 1])?;
        let q_col_all = q.reshape(&[B, H, L, K_dim, 1])?;
        let v_col_all = v.reshape(&[B, H, L, V_dim, 1])?;
        let beta_all = beta.reshape(&[B, H, L, 1, 1])?;
        let k_row_all = k_col_all.transpose_axes(&[0, 1, 2, 4, 3])?; // [B, H, L, 1, K]

        let mut outputs = Vec::with_capacity(L as usize);
        let mut step_states = if capture_snapshot {
            Vec::with_capacity(L as usize)
        } else {
            Vec::new()
        };
        for t in 0..L {
            let decay_t = decay_all.index((.., .., t, .., ..));
            let k_t = k_col_all.index((.., .., t, .., ..));
            let v_t = v_col_all.index((.., .., t, .., ..));
            let beta_t = beta_all.index((.., .., t, .., ..));
            let q_t = q_col_all.index((.., .., t, .., ..));
            let k_row = k_row_all.index((.., .., t, .., ..));

            state_t = state_t.multiply(&decay_t)?;
            let kv_mem = state_t.matmul(&k_t)?;
            let delta = v_t.subtract(&kv_mem)?.multiply(&beta_t)?;
            state_t = state_t.add(delta.matmul(&k_row)?)?;
            outputs.push(state_t.matmul(&q_t)?);

            if capture_snapshot {
                step_states.push(state_t.transpose_axes(&[0, 1, 3, 2])?);
            }

            if L > EVAL_INTERVAL && (t + 1) % EVAL_INTERVAL == 0 {
                async_eval([&state_t])?;
            }
        }

        let final_state = if capture_snapshot {
            let last = step_states
                .last()
                .cloned()
                .expect("verify window L >= 1");
            cache.speculative_snapshot = Some(DeltaNetSpeculativeSnapshot {
                conv_combined,
                conv_state_len: self.conv_kernel_size - 1,
                step_states,
                prev_step,
            });
            last
        } else {
            state_t.transpose_axes(&[0, 1, 3, 2])?
        };
        cache.state = Some(final_state);
        cache.step += L;

        let out = stack_axis(&outputs, 2)?
            .reshape(&[B, H, L, V_dim])?
            .transpose_axes(&[0, 2, 1, 3])?
            .as_dtype(input_dtype)?;

        // 8. Gated RMSNorm (sigmoid output gate) + out_proj
        let gated = self.norm.forward(&out, &z)?;
        let flat = gated.reshape(&[B, L, self.value_dim])?;
        self.out_proj.forward(&flat)
    }

    /// Unified causal depthwise Conv1d + SiLU supporting arbitrary `L >= 1`
    /// and continuing seamlessly across prefill chunks and decode steps.
    #[allow(non_snake_case)]
    fn causal_conv1d(
        &self,
        qkv_cf: &Array, // [B, conv_dim, L]
        cache: &mut DeltaNetCache,
        B: i32,
        L: i32,
    ) -> Result<(Array, Array), Exception> {
        let K = self.conv_kernel_size;
        let state_len = K - 1;
        let input_dtype = qkv_cf.dtype();

        let prev_state = match cache.conv_state.take() {
            Some(s) => s,
            None => zeros_dtype(&[B, self.conv_dim, state_len], input_dtype)?,
        };

        // [B, conv_dim, state_len + L]
        let combined = concatenate_axis(&[&prev_state, qkv_cf], -1)?;
        // Always retain exact trailing state_len = K - 1 elements (valid for any L >= 1)
        cache.conv_state = Some(combined.index((.., .., L..)));

        let w = self.conv1d_weight.as_ref();
        let conv_dtype = w.dtype();
        let combined_c = if combined.dtype() == conv_dtype {
            combined.clone()
        } else {
            combined.as_dtype(conv_dtype)?
        };

        let out = if L == 1 {
            // combined_c: [B, conv_dim, K], w: [conv_dim, K]
            let s = combined_c.multiply(w)?.sum_axis(-1, false)?; // [B, conv_dim]
            nn::silu(s)?.reshape(&[B, 1, self.conv_dim])?
        } else {
            let mut acc = zeros_dtype(&[B, self.conv_dim, L], conv_dtype)?;
            for tap in 0..K {
                let window = combined_c.index((.., .., tap..tap + L));
                let wk = w.index((.., tap..tap + 1)); // [conv_dim, 1]
                acc = acc.add(window.multiply(&wk)?)?;
            }
            nn::silu(acc)?.transpose_axes(&[0, 2, 1])? // [B, L, conv_dim]
        };

        let out = if out.dtype() == input_dtype {
            out
        } else {
            out.as_dtype(input_dtype)?
        };
        Ok((out, combined))
    }

    /// Single-step delta-rule recurrence in Float32.
    #[allow(non_snake_case)]
    fn recurrent_step(
        &self,
        q: &Array,    // [B, H, K] (f32)
        k: &Array,    // [B, H, K] (f32)
        v: &Array,    // [B, H, V] (f32)
        g: &Array,    // [B, H] (f32)
        beta: &Array, // [B, H] (f32)
        cache: &mut DeltaNetCache,
    ) -> Result<Array, Exception> {
        let B = q.shape()[0];
        let H = self.num_v_heads;
        let K = self.key_head_dim;
        let V = self.value_head_dim;

        let mut state = match cache.state.take() {
            Some(s) => s.as_dtype(Dtype::Float32)?,
            None => zeros_dtype(&[B, H, K, V], Dtype::Float32)?,
        };

        let decay = g.exp()?.reshape(&[B, H, 1, 1])?;
        state = state.multiply(&decay)?;

        let k_col = k.reshape(&[B, H, K, 1])?;
        let kv_mem = state.multiply(&k_col)?.sum_axis(-2, false)?; // [B, H, V]

        let beta_exp = beta.reshape(&[B, H, 1])?;
        let delta = v.subtract(&kv_mem)?.multiply(&beta_exp)?; // [B, H, V]

        let delta_row = delta.reshape(&[B, H, 1, V])?;
        state = state.add(k_col.multiply(&delta_row)?)?;

        let q_col = q.reshape(&[B, H, K, 1])?;
        let out = state.multiply(&q_col)?.sum_axis(-2, false)?; // [B, H, V]

        cache.state = Some(state);
        cache.step += 1;
        Ok(out)
    }

    /// Compute log-space decay `g = -exp(A_log) * softplus(a + dt_bias)` in Float32.
    fn compute_decay(&self, a: &Array) -> Result<Array, Exception> {
        let a_f32 = a.as_dtype(Dtype::Float32)?;
        let dt_f32 = self.dt_bias.as_ref().as_dtype(Dtype::Float32)?;
        let sp = nn::softplus(a_f32.add(&dt_f32)?)?;
        let neg_a = self
            .a_log
            .as_ref()
            .as_dtype(Dtype::Float32)?
            .exp()?
            .negative()?;
        neg_a.multiply(&sp)
    }
}

/// Expand heads `[..., num_k_heads, head_dim]` -> `[..., num_k_heads * ratio, head_dim]`
/// via repeat-interleave.
fn repeat_interleave_heads(x: &Array, ratio: i32) -> Result<Array, Exception> {
    if ratio == 1 {
        return Ok(x.clone());
    }
    let shape = x.shape();
    let ndim = shape.len();
    let heads = shape[ndim - 2];

    let mut expanded = shape.to_vec();
    expanded.insert(ndim - 1, 1);
    let x = x.reshape(&expanded)?;

    let mut bcast = expanded;
    bcast[ndim - 1] = ratio;
    let x = broadcast_to(&x, &bcast)?;

    let mut final_shape = shape.to_vec();
    final_shape[ndim - 2] = heads * ratio;
    x.reshape(&final_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_deltanet_config() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "vocab_size": 32,
                "hc_count": 4,
                "hc_lowrank": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 4,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn prefill_matches_sequential_step_by_step() {
        let _lock = crate::test_mlx_lock();
        mlx_rs::random::seed(42).unwrap();
        let cfg = tiny_deltanet_config();
        let mut dn = GatedDeltaNet::new(&cfg).unwrap();
        let x = mlx_rs::random::normal::<f32>(&[1, 6, 16], None, None, None).unwrap();

        // Full prefill
        let mut cache_prefill = DeltaNetCache::new(false);
        let y_prefill = dn.forward(&x, &mut cache_prefill).unwrap();
        assert_eq!(y_prefill.shape(), &[1, 6, 16]);
        assert_eq!(cache_prefill.step, 6);

        // Sequential single-token steps
        let mut cache_step = DeltaNetCache::new(false);
        let mut step_outs = Vec::new();
        for t in 0..6 {
            let xt = x.index((.., t..t + 1, ..));
            step_outs.push(dn.forward(&xt, &mut cache_step).unwrap());
        }
        let y_step = concatenate_axis(&step_outs, 1).unwrap();
        assert_eq!(cache_step.step, 6);

        // Metal GEMM (L>1) vs GEMV (L=1) can differ by ~1e-3 on Apple Silicon TF32/NAX cores.
        let diff = y_prefill
            .subtract(&y_step)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(diff < 5e-3, "prefill vs step max diff = {diff}");

        let state_diff = cache_prefill
            .state
            .as_ref()
            .unwrap()
            .subtract(cache_step.state.as_ref().unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(state_diff < 5e-3, "final state max diff = {state_diff}");

        // Also test short chunked continuation (L=2 < kernel_size-1=3) followed by L=4
        let mut cache_chunk = DeltaNetCache::new(false);
        let y_c1 = dn.forward(&x.index((.., 0..2, ..)), &mut cache_chunk).unwrap();
        let y_c2 = dn.forward(&x.index((.., 2..6, ..)), &mut cache_chunk).unwrap();
        let y_chunked = concatenate_axis(&[&y_c1, &y_c2], 1).unwrap();
        let chunk_diff = y_prefill
            .subtract(&y_chunked)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(chunk_diff < 5e-3, "chunked prefill max diff = {chunk_diff}");
    }

    #[test]
    fn normalizes_both_hf_and_mlx_conv_weight_layouts() {
        let _lock = crate::test_mlx_lock();
        let w_hf = Array::from_iter((0..24).map(|v| v as f32), &[6, 1, 4]);
        let w_mlx = Array::from_iter((0..24).map(|v| v as f32), &[6, 4, 1]);
        let n_hf = normalize_conv1d_weight(w_hf, 6, 4).unwrap();
        let n_mlx = normalize_conv1d_weight(w_mlx, 6, 4).unwrap();
        assert_eq!(n_hf.shape(), &[6, 4]);
        assert_eq!(n_mlx.shape(), &[6, 4]);
        assert_eq!(n_hf.as_slice::<f32>(), n_mlx.as_slice::<f32>());
    }
}
