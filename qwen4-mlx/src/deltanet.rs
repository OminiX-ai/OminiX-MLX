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
    /// Optional load-time bit-exact super-fused `[in_proj_qkv | in_proj_z | in_proj_a | in_proj_b]`
    /// projection (`[conv_dim + value_dim + 2 * num_v_heads, hidden_size]`).
    pub in_proj_fused: Option<MaybeQuantized<nn::Linear>>,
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
            in_proj_fused: None,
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
    /// (automatically dispatching to Metal 4 fused decode, speculative verify, or Chunkwise WY prefill).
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
        let input_dtype = x.dtype();
        let can_metal = self.conv_kernel_size == 4
            && self.key_head_dim <= 128
            && self.value_head_dim <= 128
            && (self.norm.eps - 1e-6).abs() < 1e-9
            && matches!(input_dtype, Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32)
            && std::env::var("QWEN4_DISABLE_METAL_DELTANET").as_deref() != Ok("1");

        if can_metal {
            return self.forward_metal4(x, cache, capture_snapshot);
        }

        let L = x.shape()[1];
        if L == 1 && !capture_snapshot {
            self.forward_step(x, cache)
        } else {
            self.forward_prefill_inner(x, cache, capture_snapshot)
        }
    }

    /// Unified Metal 4 accelerated DeltaNet forward pass:
    /// - Single super-fused `in_proj_fused` Q8 matmul (when available)
    /// - Zero-copy `qwen4_conv1d_silu`
    /// - Chunkwise WY (`simdgroup_half8x8`) for `L >= QWEN4_WY_MIN_T` (default 64) when `!capture_snapshot`,
    ///   or register-resident `qwen4_deltanet_step` / `qwen4_deltanet_step_snaps` for decode & MTP verify
    /// - Zero-copy `qwen4_gated_rms_norm` reading `z` straight from the fused projection
    #[allow(non_snake_case)]
    fn forward_metal4(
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
        let kernels = crate::fastk::Qwen4Kernels::get();

        // 1. Input projections (1 super-fused matmul when loaded from checkpoint, or 4 separate in synthetic tests)
        let (qkv_src, proj_stride, z_src, z_stride, z_off, ab_src, ab_stride, a_off, b_off) =
            if let Some(ref mut fused) = self.in_proj_fused {
                let proj = fused.forward(x)?;
                let stride = self.conv_dim + self.value_dim + 2 * self.num_v_heads;
                let z_o = self.conv_dim;
                let a_o = self.conv_dim + self.value_dim;
                let b_o = a_o + self.num_v_heads;
                (
                    proj.clone(),
                    stride,
                    proj.clone(),
                    stride,
                    z_o,
                    proj,
                    stride,
                    a_o,
                    b_o,
                )
            } else {
                let qkv = self.in_proj_qkv.forward(x)?;
                let z = self.in_proj_z.forward(x)?;
                let a = self.in_proj_a.forward(x)?;
                let b = self.in_proj_b.forward(x)?;
                let ab = concatenate_axis(&[&a, &b], -1)?;
                (
                    qkv,
                    self.conv_dim,
                    z,
                    self.value_dim,
                    0,
                    ab,
                    2 * self.num_v_heads,
                    0,
                    self.num_v_heads,
                )
            };

        // 2. Fused causal depthwise Conv1d (K=4) + SiLU reading qkv directly from qkv_src
        let state_len = self.conv_kernel_size - 1;
        let prev_conv_state = match cache.conv_state.take() {
            Some(s) if s.dtype() == input_dtype => s,
            Some(s) => s.as_dtype(input_dtype)?,
            None => zeros_dtype(&[B, self.conv_dim, state_len], input_dtype)?,
        };

        let w_conv = self.conv1d_weight.as_ref();
        let tg_c = self.conv_dim.min(256).max(1);
        let grid_c = ((self.conv_dim + tg_c - 1) / tg_c) * tg_c;
        let conv_outs = kernels.conv1d_silu.apply(
            &[&qkv_src, &prev_conv_state, w_conv],
            &crate::fastk::Launch {
                outputs: &[
                    (&[B, L, self.conv_dim], input_dtype),
                    (&[B, self.conv_dim, state_len], input_dtype),
                ],
                grid: [grid_c, B * L, 1],
                threadgroup: [tg_c, 1, 1],
                ints: &[("CONV_DIM", self.conv_dim), ("PROJ_STRIDE", proj_stride)],
                dtypes: &[("T", input_dtype), ("W_T", w_conv.dtype())],
                bools: &[],
            },
        )?;
        let mut conv_it = conv_outs.into_iter();
        let qkv_conv = conv_it.next().unwrap();
        cache.conv_state = Some(conv_it.next().unwrap());

        // 3. Delta-rule recurrence: Chunkwise WY (simdgroup_half8x8) for long prefill,
        //    or single-launch register-resident Metal 4 step kernel for decode & MTP verify.
        let H_k = self.num_k_heads;
        let H_v = self.num_v_heads;
        let K_dim = self.key_head_dim;
        let V_dim = self.value_head_dim;

        let init_state = match cache.state.take() {
            Some(s) if s.dtype() == Dtype::Float32 => s,
            Some(s) => s.as_dtype(Dtype::Float32)?,
            None => zeros_dtype(&[B, H_v, K_dim, V_dim], Dtype::Float32)?,
        };
        let a_log_f32 = if self.a_log.as_ref().dtype() == Dtype::Float32 {
            self.a_log.as_ref().clone()
        } else {
            self.a_log.as_ref().as_dtype(Dtype::Float32)?
        };
        let dt_bias_f32 = if self.dt_bias.as_ref().dtype() == Dtype::Float32 {
            self.dt_bias.as_ref().clone()
        } else {
            self.dt_bias.as_ref().as_dtype(Dtype::Float32)?
        };

        let wy_min_t: i32 = std::env::var("QWEN4_WY_MIN_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);

        let out = if !capture_snapshot && L >= wy_min_t && K_dim == 128 && V_dim == 128 {
            let n_chunks = (L + 31) / 32;
            let prep_outs = kernels.deltanet_wy_prep.apply(
                &[&qkv_conv, &ab_src, &a_log_f32, &dt_bias_f32],
                &crate::fastk::Launch {
                    outputs: &[
                        (&[B, n_chunks, H_v, 32, 128], Dtype::Float16),
                        (&[B, n_chunks, H_v, 32, 128], Dtype::Float16),
                        (&[B, n_chunks, H_v, 128, 32], Dtype::Float16),
                        (&[B, n_chunks, H_v, 32, 128], Dtype::Float16),
                        (&[B, n_chunks, H_v, 32, 32], Dtype::Float16),
                        (&[B, n_chunks, H_v], Dtype::Float32),
                    ],
                    grid: [32 * n_chunks, 4 * B * H_v, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[
                        ("H_K", H_k),
                        ("H_V", H_v),
                        ("AB_STRIDE", ab_stride),
                        ("A_OFF", a_off),
                        ("B_OFF", b_off),
                    ],
                    dtypes: &[("T", input_dtype), ("P_T", Dtype::Float32)],
                    bools: &[],
                },
            )?;
            let meta = Array::from_slice(&[L], &[1]);
            let state_outs = kernels.deltanet_wy_state.apply(
                &[
                    &prep_outs[0],
                    &prep_outs[1],
                    &prep_outs[2],
                    &prep_outs[3],
                    &prep_outs[4],
                    &prep_outs[5],
                    &init_state,
                    &meta,
                ],
                &crate::fastk::Launch {
                    outputs: &[
                        (&[B, L, H_v, 128], input_dtype),
                        (&[B, H_v, 128, 128], Dtype::Float32),
                    ],
                    grid: [32 * B * H_v, 16 * 4, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[("T", input_dtype)],
                    bools: &[],
                },
            )?;
            let mut st_it = state_outs.into_iter();
            let wy_out = st_it.next().unwrap();
            cache.state = Some(st_it.next().unwrap());
            wy_out
        } else {
            let n_v_tiles = (V_dim + 15) / 16;
            if capture_snapshot {
                let outs = kernels.deltanet_step_snaps.apply(
                    &[&qkv_conv, &ab_src, &a_log_f32, &dt_bias_f32, &init_state],
                    &crate::fastk::Launch {
                        outputs: &[
                            (&[B, L, H_v, V_dim], input_dtype),
                            (&[L, B, H_v, K_dim, V_dim], Dtype::Float32),
                        ],
                        grid: [32 * B * H_v, 4 * n_v_tiles, 1],
                        threadgroup: [32, 4, 1],
                        ints: &[
                            ("H_K", H_k),
                            ("H_V", H_v),
                            ("K_DIM", K_dim),
                            ("V_DIM", V_dim),
                            ("AB_STRIDE", ab_stride),
                            ("A_OFF", a_off),
                            ("B_OFF", b_off),
                        ],
                        dtypes: &[("T", input_dtype), ("P_T", Dtype::Float32)],
                        bools: &[],
                    },
                )?;
                let mut it = outs.into_iter();
                let step_out = it.next().unwrap();
                let snap_tensor = it.next().unwrap();
                let mut step_states = Vec::with_capacity(L as usize);
                for t in 0..L {
                    step_states.push(snap_tensor.index((t, .., .., .., ..)));
                }
                let final_state = step_states.last().cloned().expect("L >= 1");
                cache.speculative_snapshot = Some(DeltaNetSpeculativeSnapshot {
                    conv_combined: prev_conv_state.clone(),
                    lazy_conv: Some((prev_conv_state, qkv_src.clone(), self.conv_dim)),
                    conv_state_len: state_len,
                    step_states,
                    prev_step,
                });
                cache.state = Some(final_state);
                step_out
            } else {
                let outs = kernels.deltanet_step.apply(
                    &[&qkv_conv, &ab_src, &a_log_f32, &dt_bias_f32, &init_state],
                    &crate::fastk::Launch {
                        outputs: &[
                            (&[B, L, H_v, V_dim], input_dtype),
                            (&[B, H_v, K_dim, V_dim], Dtype::Float32),
                        ],
                        grid: [32 * B * H_v, 4 * n_v_tiles, 1],
                        threadgroup: [32, 4, 1],
                        ints: &[
                            ("H_K", H_k),
                            ("H_V", H_v),
                            ("K_DIM", K_dim),
                            ("V_DIM", V_dim),
                            ("AB_STRIDE", ab_stride),
                            ("A_OFF", a_off),
                            ("B_OFF", b_off),
                        ],
                        dtypes: &[("T", input_dtype), ("P_T", Dtype::Float32)],
                        bools: &[],
                    },
                )?;
                let mut it = outs.into_iter();
                let step_out = it.next().unwrap();
                cache.state = Some(it.next().unwrap());
                step_out
            }
        };
        cache.step += L;

        // 4. Zero-copy fused Gated RMSNorm (reading z straight from z_src at z_off) + out_proj
        let flat = self
            .norm
            .forward_from_packed_flat(&out, &z_src, z_stride, z_off)?;
        self.out_proj.forward(&flat)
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
                lazy_conv: None,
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

    #[test]
    fn metal4_deltanet_step_snaps_and_wy_match_reference() {
        let _lock = crate::test_mlx_lock();
        mlx_rs::random::seed(123).unwrap();

        // Full Qwen4 head geometry: H_K=16, H_V=32, K=128, V=128 (hidden=256 for fast test init)
        let cfg: Qwen4TextConfig = serde_json::from_str(
            r#"{
                "hidden_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 32,
                "hc_count": 4,
                "hc_lowrank": 32,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap();

        let mut dn = GatedDeltaNet::new(&cfg).unwrap();

        // 1. Test L=137 (non-multiple of 32) Chunkwise WY vs Metal step vs pure-MLX reference!
        let x = mlx_rs::random::normal::<f32>(&[1, 137, 256], None, None, None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        mlx_rs::transforms::eval([&x]).unwrap();

        let mut c_ref = DeltaNetCache::new(false);
        let y_ref = dn.forward_prefill_inner(&x, &mut c_ref, false).unwrap();
        mlx_rs::transforms::eval([&y_ref, c_ref.state.as_ref().unwrap()]).unwrap();

        let mut c_wy = DeltaNetCache::new(false);
        let y_wy = dn.forward_metal4(&x, &mut c_wy, false).unwrap();
        mlx_rs::transforms::eval([&y_wy, c_wy.state.as_ref().unwrap()]).unwrap();

        let out_diff = y_ref
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&y_wy.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        let st_diff = c_ref
            .state
            .as_ref()
            .unwrap()
            .subtract(c_wy.state.as_ref().unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        eprintln!("[qwen4 deltanet WY L=137 parity] out_max_abs={out_diff:.6} state_max_abs={st_diff:.6}");
        assert!(out_diff < 2e-2, "WY out_diff too large: {out_diff}");
        assert!(st_diff < 2e-2, "WY state_diff too large: {st_diff}");

        // 2. Test L=4 MTP verify snapshot + rollback to accepted=1 vs sequential step-by-step
        let x_ver = mlx_rs::random::normal::<f32>(&[1, 4, 256], None, None, None)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        mlx_rs::transforms::eval([&x_ver]).unwrap();

        let mut c_snap = c_wy.clone();
        let y_snap = dn.forward_metal4(&x_ver, &mut c_snap, true).unwrap();
        mlx_rs::transforms::eval([&y_snap]).unwrap();
        c_snap.rollback(1).unwrap(); // retain 2 tokens (0, 1)
        assert_eq!(c_snap.step, 139);

        let mut c_seq = c_wy.clone();
        let _ = dn
            .forward_metal4(&x_ver.index((.., 0..1, ..)), &mut c_seq, false)
            .unwrap();
        let _ = dn
            .forward_metal4(&x_ver.index((.., 1..2, ..)), &mut c_seq, false)
            .unwrap();
        assert_eq!(c_seq.step, 139);

        let rb_st_diff = c_snap
            .state
            .as_ref()
            .unwrap()
            .subtract(c_seq.state.as_ref().unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        let rb_conv_diff = c_snap
            .conv_state
            .as_ref()
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&c_seq.conv_state.as_ref().unwrap().as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        eprintln!("[qwen4 deltanet rollback] state_diff={rb_st_diff:.6} conv_diff={rb_conv_diff:.6}");
        assert!(rb_st_diff < 2e-3, "rollback state diff: {rb_st_diff}");
        // BF16 GEMM (L=4) vs GEMV (L=1) can differ by 1 BF16 ULP (~0.0078 around 1.0)
        assert!(rb_conv_diff < 1.5e-2, "rollback conv diff: {rb_conv_diff}");
    }
}
