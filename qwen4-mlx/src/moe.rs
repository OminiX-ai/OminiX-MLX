//! 256-expert SwitchGLU Mixture-of-Experts with gated shared expert for Qwen4
//! (`Qwen4MoeTextSparseMoeBlock`).
//!
//! Each decoder layer in Qwen4-35B-A3B contains:
//! - Top-k softmax router (`gate`: `2048 -> 256`, top `8`, `norm_topk_prob = true`)
//! - 256 routed SwiGLU experts (`switch_mlp`: `moe_intermediate_size = 512`), supporting
//!   both quantized affine 4/6/8-bit weights (`gather_qmm`) and dense BF16/F32 weights
//!   (`gather_mm`) with token-by-expert sorting for coalesced Metal memory access
//! - 1 always-active shared SwiGLU expert (`shared_expert`: `shared_expert_intermediate_size = 512`)
//!   gated by `sigmoid(shared_expert_gate(x))`

use mlx_rs::{
    array,
    builder::Builder,
    error::Exception,
    macros::ModuleParameters,
    module::{Module, Param},
    nn,
    ops::{
        argpartition_axis, argsort, broadcast_to, expand_dims, gather_mm, gather_qmm,
        indexing::{take_along_axis, take_axis, IndexOp, NewAxis},
        softmax_axis,
    },
    quantization::MaybeQuantized,
    Array, Dtype,
};

use crate::config::Qwen4TextConfig;

/// Threshold of `B * L * top_k` above which tokens are sorted by expert ID for
/// coalesced memory access in `gather_mm` / `gather_qmm`.
const SORT_THRESHOLD: i32 = 64;

// ============================================================================
// Shared Expert MLP
// ============================================================================

/// Standard SwiGLU MLP used for the Qwen4 shared expert (`mlp.shared_expert`).
#[derive(Debug, Clone, ModuleParameters)]
pub struct SharedMlp {
    #[param]
    pub gate_proj: MaybeQuantized<nn::Linear>,
    #[param]
    pub up_proj: MaybeQuantized<nn::Linear>,
    /// Optional load-time bit-exact super-fused `[gate_proj | up_proj]` (`[2 * inter, hidden]`).
    pub gate_up_proj: Option<MaybeQuantized<nn::Linear>>,
    #[param]
    pub down_proj: MaybeQuantized<nn::Linear>,
}

impl SharedMlp {
    pub fn new(hidden_size: i32, intermediate_size: i32) -> Result<Self, Exception> {
        let gate_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
            .bias(false)
            .build()?;
        let up_proj = nn::LinearBuilder::new(hidden_size, intermediate_size)
            .bias(false)
            .build()?;
        let down_proj = nn::LinearBuilder::new(intermediate_size, hidden_size)
            .bias(false)
            .build()?;
        Ok(Self {
            gate_proj: MaybeQuantized::Original(gate_proj),
            up_proj: MaybeQuantized::Original(up_proj),
            gate_up_proj: None,
            down_proj: MaybeQuantized::Original(down_proj),
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        if let Some(ref mut gate_up) = self.gate_up_proj {
            let gu = gate_up.forward(x)?;
            let hidden = apply_swiglu_packed(&gu)?;
            return self.down_proj.forward(&hidden);
        }
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let hidden = nn::silu(gate)?.multiply(&up)?;
        self.down_proj.forward(&hidden)
    }
}

/// Apply Metal 4 fused SwiGLU `silu(gate) * up` directly on a packed `[..., 2 * I]` tensor -> `[..., I]`.
pub(crate) fn apply_swiglu_packed(gu: &Array) -> Result<Array, Exception> {
    let shape = gu.shape();
    let last = *shape.last().ok_or_else(|| Exception::custom("empty swiglu shape"))?;
    let inter = last / 2;
    let dtype = gu.dtype();
    let num_rows: i32 = shape[..shape.len() - 1].iter().product();
    let mut out_shape = shape.to_vec();
    *out_shape.last_mut().unwrap() = inter;

    if num_rows > 0
        && inter > 0
        && matches!(dtype, Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32)
    {
        let tg_x = inter.min(256).max(1);
        let grid_x = ((inter + tg_x - 1) / tg_x) * tg_x;
        let kernels = crate::fastk::Qwen4Kernels::get();
        let outs = kernels.swiglu_packed.apply(
            &[gu],
            &crate::fastk::Launch {
                outputs: &[(&out_shape, dtype)],
                grid: [grid_x, num_rows, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[("INTER", inter)],
                dtypes: &[("T", dtype)],
                bools: &[],
            },
        )?;
        return Ok(outs.into_iter().next().unwrap());
    }

    let flat = gu.reshape(&[num_rows, 2, inter])?;
    let gate = flat.index((.., 0, ..));
    let up = flat.index((.., 1, ..));
    nn::silu(gate)?.multiply(&up)?.reshape(&out_shape)
}

// ============================================================================
// SwitchLinear (Dense BF16/F32 or Quantized Affine 4/6/8-bit)
// ============================================================================

/// Per-expert stacked linear projection supporting both dense (`gather_mm`) and
/// affine-quantized (`gather_qmm`) expert weight tensors.
#[derive(Debug, Clone)]
pub enum SwitchLinear {
    /// Dense stacked weights pre-transposed to `[num_experts, in_dims, out_dims]`
    /// for `mlx_rs::ops::gather_mm`.
    Dense {
        weight_t: Param<Array>,
    },
    /// Affine quantized stacked weights:
    /// - `weight`: U32 `[num_experts, out_dims, packed_in_dims]`
    /// - `scales`: `[num_experts, out_dims, num_groups]`
    /// - `biases`: `[num_experts, out_dims, num_groups]`
    Quantized {
        weight: Param<Array>,
        scales: Param<Array>,
        biases: Param<Array>,
        group_size: i32,
        bits: i32,
    },
}

impl SwitchLinear {
    /// Create a randomly initialized dense `SwitchLinear`.
    pub fn new_dense(num_experts: i32, in_dims: i32, out_dims: i32) -> Result<Self, Exception> {
        let scale = (1.0 / in_dims as f32).sqrt();
        let w = mlx_rs::random::normal::<f32>(&[num_experts, out_dims, in_dims], None, None, None)?
            .multiply(array!(scale))?;
        Self::from_dense_weight(w)
    }

    /// Wrap a stacked `[num_experts, out_dims, in_dims]` dense expert weight tensor.
    pub fn from_dense_weight(weight: Array) -> Result<Self, Exception> {
        let weight_t = weight.swap_axes(-1, -2)?;
        Ok(Self::Dense {
            weight_t: Param::new(weight_t),
        })
    }

    /// Wrap quantized affine `[num_experts, out_dims, packed_in_dims]` tensors.
    pub fn from_quantized(
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    ) -> Self {
        Self::Quantized {
            weight: Param::new(weight),
            scales: Param::new(scales),
            biases: Param::new(biases),
            group_size,
            bits,
        }
    }

    /// Apply expert-indexed projection.
    ///
    /// - Unsorted: `x: [B, L, 1, 1, in_dims]` (or `[B, L, k, 1, in_dims]`), `indices: [B, L, k]`
    /// - Sorted: `x: [B*L*k, 1, in_dims]`, `indices: [B*L*k]`
    pub fn apply(
        &self,
        x: &Array,
        indices: &Array,
        sorted_indices: bool,
    ) -> Result<Array, Exception> {
        match self {
            SwitchLinear::Dense { weight_t } => {
                let w = if weight_t.as_ref().dtype() == x.dtype() {
                    weight_t.as_ref().clone()
                } else {
                    weight_t.as_ref().as_dtype(x.dtype())?
                };
                gather_mm(x, &w, None::<&Array>, Some(indices), sorted_indices)
            }
            SwitchLinear::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => gather_qmm(
                x,
                weight.as_ref(),
                scales.as_ref(),
                biases.as_ref(),
                None::<&Array>,
                Some(indices),
                true,
                *group_size,
                *bits,
                Some("affine"),
                sorted_indices,
            ),
        }
    }
}

// ============================================================================
// SwitchGLU
// ============================================================================

/// Sort tokens by selected expert ID for coalesced memory reads in `gather_mm`/`gather_qmm`.
fn gather_sort(x: &Array, indices: &Array) -> Result<(Array, Array, Array), Exception> {
    let k = *indices.shape().last().unwrap();
    let indices_flat = indices.flatten(None, None)?; // [N * k]
    let order = argsort(&indices_flat)?;
    let inv_order = argsort(&order)?;

    let d = *x.shape().last().unwrap();
    let x_flat = x.reshape(&[-1, 1, d])?; // [N, 1, D]
    let token_order = order.floor_divide(array!(k))?;
    let x_sorted = take_axis(&x_flat, &token_order, 0)?; // [N * k, 1, D]
    let indices_sorted = take_axis(&indices_flat, &order, 0)?; // [N * k]
    Ok((x_sorted, indices_sorted, inv_order))
}

/// Restore sorted expert outputs back to original `[B, L, k, 1, D]` layout.
fn scatter_unsort(
    x: &Array,
    inv_order: &Array,
    orig_prefix: &[i32],
) -> Result<Array, Exception> {
    let d = *x.shape().last().unwrap();
    let x_flat = x.reshape(&[-1, d])?;
    let x_unsorted = take_axis(&x_flat, inv_order, 0)?;
    let mut out_shape = orig_prefix.to_vec();
    out_shape.push(1);
    out_shape.push(d);
    x_unsorted.reshape(&out_shape)
}

/// Routed SwiGLU expert bank (`mlp.switch_mlp`).
#[derive(Debug, Clone)]
pub struct SwitchGlu {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    /// Optional load-time bit-exact super-fused `[gate_proj | up_proj]` along expert output axis.
    pub gate_up_proj: Option<SwitchLinear>,
    pub down_proj: SwitchLinear,
}

impl SwitchGlu {
    pub fn new_dense(
        num_experts: i32,
        hidden_size: i32,
        intermediate_size: i32,
    ) -> Result<Self, Exception> {
        Ok(Self {
            gate_proj: SwitchLinear::new_dense(num_experts, hidden_size, intermediate_size)?,
            up_proj: SwitchLinear::new_dense(num_experts, hidden_size, intermediate_size)?,
            gate_up_proj: None,
            down_proj: SwitchLinear::new_dense(num_experts, intermediate_size, hidden_size)?,
        })
    }

    /// Evaluate the `k` selected experts per token:
    /// `x: [B, L, D]`, `indices: [B, L, k]` -> `[B, L, k, D]`.
    #[allow(non_snake_case)]
    pub fn forward(&self, x: &Array, indices: &Array) -> Result<Array, Exception> {
        let idx_shape = indices.shape();
        let B = idx_shape[0];
        let L = idx_shape[1];
        let K = idx_shape[2];

        let x_exp = expand_dims(x, -2)?; // [B, L, 1, D]
        let x_exp = expand_dims(&x_exp, -2)?; // [B, L, 1, 1, D]

        if B * L * K >= SORT_THRESHOLD {
            self.forward_sorted(&x_exp, indices, B, L, K)
        } else {
            self.forward_unsorted(&x_exp, indices)
        }
    }

    #[allow(non_snake_case)]
    fn forward_sorted(
        &self,
        x_exp: &Array,
        indices: &Array,
        B: i32,
        L: i32,
        K: i32,
    ) -> Result<Array, Exception> {
        let (x_sorted, idx_sorted, inv_order) = gather_sort(x_exp, indices)?;
        let hidden = if let Some(ref gate_up) = self.gate_up_proj {
            let gu = gate_up.apply(&x_sorted, &idx_sorted, true)?;
            apply_swiglu_packed(&gu)?
        } else {
            let gate = self.gate_proj.apply(&x_sorted, &idx_sorted, true)?;
            let up = self.up_proj.apply(&x_sorted, &idx_sorted, true)?;
            nn::silu(gate)?.multiply(&up)?
        };
        let out_sorted = self.down_proj.apply(&hidden, &idx_sorted, true)?;
        let out_unsorted = scatter_unsort(&out_sorted, &inv_order, &[B, L, K])?;
        let d = *out_unsorted.shape().last().unwrap();
        out_unsorted.reshape(&[B, L, K, d])
    }

    fn forward_unsorted(&self, x_exp: &Array, indices: &Array) -> Result<Array, Exception> {
        let hidden = if let Some(ref gate_up) = self.gate_up_proj {
            let gu = gate_up.apply(x_exp, indices, false)?;
            apply_swiglu_packed(&gu)?
        } else {
            let gate = self.gate_proj.apply(x_exp, indices, false)?;
            let up = self.up_proj.apply(x_exp, indices, false)?;
            nn::silu(gate)?.multiply(&up)?
        };
        let out = self.down_proj.apply(&hidden, indices, false)?;
        let shape = out.shape();
        if shape.len() == 5 {
            out.reshape(&[shape[0], shape[1], shape[2], shape[4]])
        } else {
            Ok(out)
        }
    }
}

// ============================================================================
// SparseMoeBlock (Routed SwitchGLU + Gated Shared Expert)
// ============================================================================

/// Complete Qwen4 MoE block (`Qwen4MoeTextSparseMoeBlock`).
#[derive(Debug, Clone)]
pub struct SparseMoeBlock {
    pub num_experts: i32,
    pub top_k: i32,
    pub norm_topk_prob: bool,

    /// Router projection (`hidden_size -> num_experts`, unquantized BF16 in `oQ4e-mtp`).
    pub gate: MaybeQuantized<nn::Linear>,
    /// 256-expert SwitchGLU routed MLP.
    pub switch_mlp: SwitchGlu,
    /// Always-active shared SwiGLU expert.
    pub shared_expert: SharedMlp,
    /// Scalar sigmoid gate for the shared expert (`hidden_size -> 1`).
    pub shared_expert_gate: MaybeQuantized<nn::Linear>,
}

impl SparseMoeBlock {
    /// Create a freshly initialized dense `SparseMoeBlock` from text config.
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, Exception> {
        let gate = nn::LinearBuilder::new(config.hidden_size, config.num_experts)
            .bias(false)
            .build()?;
        let switch_mlp = SwitchGlu::new_dense(
            config.num_experts,
            config.hidden_size,
            config.moe_intermediate_size,
        )?;
        let shared_expert = SharedMlp::new(
            config.hidden_size,
            config.shared_expert_intermediate_size,
        )?;
        let shared_expert_gate = nn::LinearBuilder::new(config.hidden_size, 1)
            .bias(false)
            .build()?;

        Ok(Self {
            num_experts: config.num_experts,
            top_k: config.num_experts_per_tok,
            norm_topk_prob: config.norm_topk_prob,
            gate: MaybeQuantized::Original(gate),
            switch_mlp,
            shared_expert,
            shared_expert_gate: MaybeQuantized::Original(shared_expert_gate),
        })
    }

    /// Forward pass: top-k routed SwitchGLU experts + sigmoid-gated shared expert.
    #[allow(non_snake_case)]
    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let shape = x.shape();
        let B = shape[0];
        let L = shape[1];
        let input_dtype = x.dtype();

        // 1. Router logits (run native BF16/F16/F32 matmul when fused Metal router is active,
        //    avoiding 40x per-step full weight BF16->FP32 recast copies!)
        let use_metal_router = self.norm_topk_prob
            && self.num_experts <= 256
            && self.top_k > 0
            && self.top_k <= 8
            && B * L > 0
            && matches!(input_dtype, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16);

        let logits = match &mut self.gate {
            MaybeQuantized::Original(lin) if use_metal_router && lin.weight.as_ref().dtype() == input_dtype => {
                lin.forward(x)?
            }
            MaybeQuantized::Original(lin) => {
                let x_f32 = x.as_dtype(Dtype::Float32)?;
                let w_f32 = lin.weight.as_ref().as_dtype(Dtype::Float32)?;
                let out = x_f32.matmul(&w_f32.t())?;
                if let Some(b) = lin.bias.as_ref() {
                    out.add(&b.as_dtype(Dtype::Float32)?)?
                } else {
                    out
                }
            }
            MaybeQuantized::Quantized(ql) => ql.forward(x)?,
        };

        // 2. Top-k expert selection and softmax weighting (Metal 4 fused router for E <= 256, K <= 8)
        let (indices, weights) = if use_metal_router
            && matches!(
                logits.dtype(),
                Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16
            ) {
            let kernels = crate::fastk::Qwen4Kernels::get();
            let outs = kernels.moe_top8_router.apply(
                &[&logits],
                &crate::fastk::Launch {
                    outputs: &[
                        (&[B, L, self.top_k], Dtype::Int32),
                        (&[B, L, self.top_k], Dtype::Float32),
                    ],
                    grid: [32, B * L, 1],
                    threadgroup: [32, 1, 1],
                    ints: &[("E", self.num_experts), ("K", self.top_k)],
                    dtypes: &[("T", logits.dtype())],
                    bools: &[],
                },
            )?;
            let mut it = outs.into_iter();
            (it.next().unwrap(), it.next().unwrap())
        } else {
            let logits_f32 = logits.as_dtype(Dtype::Float32)?;
            let indices = if self.top_k < self.num_experts {
                let neg_logits = logits_f32.negative()?;
                argpartition_axis(&neg_logits, self.top_k - 1, -1)?.index((.., .., ..self.top_k))
            } else {
                let all = Array::arange::<_, i32>(0, self.num_experts, 1)?
                    .reshape(&[1, 1, self.num_experts])?;
                broadcast_to(&all, &[B, L, self.num_experts])?
            };

            let weights = if self.norm_topk_prob {
                let top_logits = take_along_axis(&logits_f32, &indices, -1)?;
                softmax_axis(&top_logits, -1, true)?
            } else {
                let probs = softmax_axis(&logits_f32, -1, true)?;
                take_along_axis(&probs, &indices, -1)?
            };
            (indices, weights)
        };

        // 3. Evaluate routed SwitchGLU experts + shared expert
        let expert_out = self.switch_mlp.forward(x, &indices)?; // [B, L, k, D]
        let shared_raw = self.shared_expert.forward(x)?;
        let shared_gate_raw = self.shared_expert_gate.forward(x)?;

        // 4. Fused weighted reduction of routed experts + sigmoid-gated shared expert addition
        let D = shape[2];
        if B * L > 0
            && expert_out.dtype() == input_dtype
            && shared_raw.dtype() == input_dtype
            && shared_gate_raw.dtype() == input_dtype
            && matches!(input_dtype, Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32)
        {
            let tg_x = D.min(256).max(1);
            let grid_x = ((D + tg_x - 1) / tg_x) * tg_x;
            let kernels = crate::fastk::Qwen4Kernels::get();
            let outs = kernels.moe_combine_shared.apply(
                &[&expert_out, &weights, &shared_raw, &shared_gate_raw],
                &crate::fastk::Launch {
                    outputs: &[(&[B, L, D], input_dtype)],
                    grid: [grid_x, B * L, 1],
                    threadgroup: [tg_x, 1, 1],
                    ints: &[("K", self.top_k), ("D", D)],
                    dtypes: &[("T", input_dtype)],
                    bools: &[],
                },
            )?;
            return Ok(outs.into_iter().next().unwrap());
        }

        let routed = expert_out
            .as_dtype(Dtype::Float32)?
            .multiply(&weights.index((.., .., .., NewAxis)))?
            .sum_axis(-2, false)?
            .as_dtype(input_dtype)?;
        let shared_gate = nn::sigmoid(shared_gate_raw)?;
        let shared = shared_raw.multiply(&shared_gate)?;

        routed.add(&shared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::quantize;

    fn tiny_moe_config() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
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
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "norm_topk_prob": true,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn dense_switch_glu_matches_manual_expert_loop_and_sorted_path() {
        let _lock = crate::test_mlx_lock();
        mlx_rs::random::seed(42).unwrap();
        let num_experts = 6;
        let d = 16;
        let inter = 12;
        let scale_d = array!(1.0f32 / (d as f32).sqrt());
        let scale_i = array!(1.0f32 / (inter as f32).sqrt());
        let g_w = mlx_rs::random::normal::<f32>(&[num_experts, inter, d], None, None, None)
            .unwrap()
            .multiply(&scale_d)
            .unwrap();
        let u_w = mlx_rs::random::normal::<f32>(&[num_experts, inter, d], None, None, None)
            .unwrap()
            .multiply(&scale_d)
            .unwrap();
        let d_w = mlx_rs::random::normal::<f32>(&[num_experts, d, inter], None, None, None)
            .unwrap()
            .multiply(&scale_i)
            .unwrap();

        let sw = SwitchGlu {
            gate_proj: SwitchLinear::from_dense_weight(g_w.clone()).unwrap(),
            up_proj: SwitchLinear::from_dense_weight(u_w.clone()).unwrap(),
            gate_up_proj: None,
            down_proj: SwitchLinear::from_dense_weight(d_w.clone()).unwrap(),
        };

        // 1) Small batch (unsorted path: 1*2*2 = 4 < 64) vs manual per-expert matmul
        let x = mlx_rs::random::normal::<f32>(&[1, 2, d], None, None, None).unwrap();
        let indices = Array::from_slice(&[1i32, 4, 0, 5], &[1, 2, 2]);
        let y = sw.forward(&x, &indices).unwrap();
        assert_eq!(y.shape(), &[1, 2, 2, d]);

        for (t, exp_pair) in [(0i32, [1i32, 4]), (1i32, [0i32, 5])] {
            let xt = x.index((0, t..t + 1, ..)); // [1, d]
            for (slot, e) in exp_pair.iter().enumerate() {
                let gw_e = g_w.index((*e, .., ..));
                let uw_e = u_w.index((*e, .., ..));
                let dw_e = d_w.index((*e, .., ..));
                let gate = xt.matmul(&gw_e.t()).unwrap();
                let up = xt.matmul(&uw_e.t()).unwrap();
                let act = nn::silu(gate).unwrap().multiply(&up).unwrap();
                let ref_out = act.matmul(&dw_e.t()).unwrap().reshape(&[d]).unwrap();
                let got = y.index((0, t, slot as i32, ..));
                let diff = got
                    .subtract(&ref_out)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max(None)
                    .unwrap()
                    .item::<f32>();
                assert!(diff < 1e-4, "manual expert diff at (t={t}, e={e}): {diff}");
            }
        }

        // 2) Verify gather_sort/scatter_unsort permutation logic is bit-exact (diff == 0)
        //    and sorted gather_mm matches unsorted gather_mm within TF32/NAX GEMM tolerance.
        let x_big = mlx_rs::random::normal::<f32>(&[1, 40, d], None, None, None).unwrap();
        let idx_vec: Vec<i32> = (0..80).map(|i| (i * 5 + 1) % num_experts).collect();
        let idx_big = Array::from_slice(&idx_vec, &[1, 40, 2]);
        let x_exp = expand_dims(&expand_dims(&x_big, -2).unwrap(), -2).unwrap();

        let (xs, is_, inv) = gather_sort(&x_exp, &idx_big).unwrap();
        let g_sorted_unsorted_kernel = sw.gate_proj.apply(&xs, &is_, false).unwrap();
        let g_restored = scatter_unsort(&g_sorted_unsorted_kernel, &inv, &[1, 40, 2])
            .unwrap()
            .reshape(&[1, 40, 2, inter])
            .unwrap();
        let g_direct = sw
            .gate_proj
            .apply(&x_exp, &idx_big, false)
            .unwrap()
            .reshape(&[1, 40, 2, inter])
            .unwrap();
        let perm_diff = g_restored
            .subtract(&g_direct)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(perm_diff < 1e-6, "gather_sort/scatter_unsort diff = {perm_diff}");

        let y_sorted = sw.forward_sorted(&x_exp, &idx_big, 1, 40, 2).unwrap();
        let y_unsorted = sw.forward_unsorted(&x_exp, &idx_big).unwrap();
        let diff = y_sorted
            .subtract(&y_unsorted)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(diff < 1e-2, "sorted vs unsorted diff = {diff}");
    }

    #[test]
    fn quantized_switch_glu_4bit_and_8bit_run_cleanly() {
        let _lock = crate::test_mlx_lock();
        // Test 4-bit and 8-bit quantized SwitchLinear with group_size=32
        let num_experts = 4;
        let d = 32;
        let inter = 32;
        for bits in [4, 8] {
            let g_f = mlx_rs::random::normal::<f32>(&[num_experts, inter, d], None, None, None)
                .unwrap()
                .multiply(array!(0.1f32))
                .unwrap();
            let u_f = mlx_rs::random::normal::<f32>(&[num_experts, inter, d], None, None, None)
                .unwrap()
                .multiply(array!(0.1f32))
                .unwrap();
            let d_f = mlx_rs::random::normal::<f32>(&[num_experts, d, inter], None, None, None)
                .unwrap()
                .multiply(array!(0.1f32))
                .unwrap();

            let (gq, gs, gb) = quantize(&g_f, 32, bits, Some("affine")).unwrap();
            let (uq, us, ub) = quantize(&u_f, 32, bits, Some("affine")).unwrap();
            let (dq, ds, db) = quantize(&d_f, 32, bits, Some("affine")).unwrap();

            let sw_q = SwitchGlu {
                gate_proj: SwitchLinear::from_quantized(gq, gs, gb, 32, bits),
                up_proj: SwitchLinear::from_quantized(uq, us, ub, 32, bits),
                gate_up_proj: None,
                down_proj: SwitchLinear::from_quantized(dq, ds, db, 32, bits),
            };
            let sw_f = SwitchGlu {
                gate_proj: SwitchLinear::from_dense_weight(g_f).unwrap(),
                up_proj: SwitchLinear::from_dense_weight(u_f).unwrap(),
                gate_up_proj: None,
                down_proj: SwitchLinear::from_dense_weight(d_f).unwrap(),
            };

            let x = mlx_rs::random::normal::<f32>(&[1, 3, d], None, None, None).unwrap();
            let idx = Array::from_slice(&[0i32, 2, 1, 3, 2, 0], &[1, 3, 2]);
            let y_q = sw_q.forward(&x, &idx).unwrap();
            let y_f = sw_f.forward(&x, &idx).unwrap();
            assert_eq!(y_q.shape(), &[1, 3, 2, d]);

            let max_diff = y_q
                .subtract(&y_f)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            let tol = if bits == 8 { 0.05 } else { 0.25 };
            assert!(max_diff < tol, "{bits}-bit SwitchGLU diff {max_diff} >= {tol}");
        }
    }

    #[test]
    fn sparse_moe_block_forward_shape_and_shared_gate() {
        let _lock = crate::test_mlx_lock();
        let cfg = tiny_moe_config();
        let mut moe = SparseMoeBlock::new(&cfg).unwrap();
        let x = mlx_rs::random::normal::<f32>(&[2, 4, 32], None, None, None).unwrap();
        let y = moe.forward(&x).unwrap();
        assert_eq!(y.shape(), &[2, 4, 32]);
    }
}
