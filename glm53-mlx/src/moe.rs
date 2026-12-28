//! Dense MLP (layers 0..2) and MoE (layers 3..78) with 1-launch fused FP32 noaux_tc sigmoid routing.

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::config::Glm53Config;
use crate::dist::{maybe_all_sum, Group};
use crate::fp8::{Fp8Kernels, Fp8Linear, Fp8SwitchLinear};

pub struct DenseMlp {
    pub gate_proj: Fp8Linear,
    pub up_proj: Fp8Linear,
    pub down_proj: Fp8Linear,
}

impl DenseMlp {
    pub fn forward(
        &self,
        x: &Array, // [B, L, D]
        fp8: &Fp8Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let g = fp8.linear(x, &self.gate_proj)?;
        let u = fp8.linear(x, &self.up_proj)?;
        let act = fp8.swiglu_pair(&g, &u)?;
        let y = fp8.linear(&act, &self.down_proj)?;
        maybe_all_sum(group, y)
    }
}

pub struct MoeGate {
    /// Native BF16 `[n_routed_experts, hidden_size]` (half the bandwidth of F32, cast in registers!).
    pub weight_bf16: Array,
    /// `[n_routed_experts]` F32 `e_score_correction_bias`.
    pub e_score_correction_bias: Array,
    /// `[1]` F32 cached `routed_scaling_factor` device scalar.
    pub scale_buf: Array,
    pub top_k: i32,
    pub n_group: i32,
    pub topk_group: i32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl MoeGate {
    /// Exact GLM-5.3 / DeepSeek-V3.2 `noaux_tc` sigmoid router in FP32.
    /// Uses single-launch fused `glm53_moe_route` Metal kernel for `n_group == 1, M <= 8, K % 256 == 0`.
    pub fn route(&self, x2d: &Array, fp8: &Fp8Kernels) -> Result<(Array, Array), Exception> {
        let m = x2d.shape()[0];
        let k_dim = x2d.shape()[1];
        if self.n_group == 1 && m <= 8 && (k_dim % 256) == 0 && x2d.dtype() == Dtype::Bfloat16 {
            let x_c = mlx_rs::ops::contiguous(x2d)?;
            return fp8.route_fused(
                &x_c,
                &self.weight_bf16,
                &self.e_score_correction_bias,
                &self.scale_buf,
                self.top_k,
                self.norm_topk_prob,
            );
        }

        let x32 = x2d.as_dtype(Dtype::Float32)?;
        let w32 = self.weight_bf16.as_dtype(Dtype::Float32)?;
        let gates = mlx_rs::ops::matmul(&x32, &w32.t())?; // [M, E]
        let orig_scores = mlx_rs::ops::sigmoid(&gates)?;
        let mut scores = orig_scores.add(&self.e_score_correction_bias)?;

        if self.n_group > 1 {
            let per_g = scores.shape()[1] / self.n_group;
            let grouped = scores.reshape(&[m, self.n_group, per_g])?;
            let neg_g = grouped.negative()?;
            let top2_idx = mlx_rs::ops::argpartition_axis(&neg_g, 1, -1)?.index((.., .., ..2));
            let top2_vals = grouped.take_along_axis(&top2_idx, -1)?;
            let group_scores = top2_vals.sum_axis(-1, true)?;
            let drop_k = self.n_group - self.topk_group;
            let drop_idx = mlx_rs::ops::argpartition_axis(&group_scores, drop_k - 1, -2)?
                .index((.., ..drop_k, ..));
            let zeros = Array::from_f32(0.0);
            let masked = put_along_axis(&grouped, &drop_idx, &zeros, -2)?;
            scores = masked.reshape(&[m, self.n_group * per_g])?;
        }

        let k = self.top_k;
        let e = scores.shape()[1];
        if m > 0 && e <= 512 && k <= 16 {
            return fp8.route_topk_from_scores(
                &orig_scores,
                &scores,
                &self.scale_buf,
                k,
                self.norm_topk_prob,
            );
        }
        let neg_scores = scores.negative()?;
        let inds = mlx_rs::ops::argpartition_axis(&neg_scores, k - 1, -1)?
            .index((.., ..k))
            .as_dtype(Dtype::Int32)?;
        let mut sel_scores = orig_scores.take_along_axis(&inds, -1)?;

        if k > 1 && self.norm_topk_prob {
            let denom = sel_scores.sum_axis(-1, true)?;
            sel_scores = sel_scores.divide(&denom)?;
        }
        sel_scores = sel_scores.multiply(Array::from_f32(self.routed_scaling_factor))?;
        Ok((inds, sel_scores))
    }
}

fn put_along_axis(a: &Array, indices: &Array, values: &Array, axis: i32) -> Result<Array, Exception> {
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

pub struct MoeMlp {
    pub gate: MoeGate,
    pub switch_gate: Fp8SwitchLinear,
    pub switch_up: Fp8SwitchLinear,
    pub switch_down: Fp8SwitchLinear,
    pub shared_gate: Fp8Linear,
    pub shared_up: Fp8Linear,
    pub shared_down: Fp8Linear,
}

impl MoeMlp {
    pub fn forward(
        &self,
        x: &Array, // [B, L, D]
        fp8: &Fp8Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let orig = x.shape().to_vec();
        let d = *orig.last().unwrap();
        let m: i32 = orig[..orig.len() - 1].iter().product();
        let x2d = if orig.len() == 2 {
            x.clone()
        } else {
            x.reshape(&[m, d])?
        };
        let x2d_bf = if x2d.dtype() == Dtype::Bfloat16 {
            x2d
        } else {
            x2d.as_dtype(Dtype::Bfloat16)?
        };

        let (inds, scores) = self.gate.route(&x2d_bf, fp8)?;
        let y2d = fp8.moe_forward(
            &x2d_bf,
            &inds,
            &scores,
            &self.switch_gate,
            &self.switch_up,
            &self.switch_down,
            &self.shared_gate,
            &self.shared_up,
            &self.shared_down,
        )?;
        let y2d = maybe_all_sum(group, y2d)?;
        if orig.len() == 2 {
            Ok(y2d)
        } else {
            y2d.reshape(&orig)
        }
    }
}

pub enum MlpLayer {
    Dense(DenseMlp),
    Moe(MoeMlp),
}

impl MlpLayer {
    pub fn forward(
        &self,
        x: &Array,
        fp8: &Fp8Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        match self {
            MlpLayer::Dense(d) => d.forward(x, fp8, group),
            MlpLayer::Moe(m) => m.forward(x, fp8, group),
        }
    }
}

pub fn make_moe_gate(
    cfg: &Glm53Config,
    weight: Array,
    bias: Array,
) -> Result<MoeGate, Exception> {
    let weight_bf16 = mlx_rs::ops::contiguous(&if weight.dtype() == Dtype::Bfloat16 {
        weight
    } else {
        weight.as_dtype(Dtype::Bfloat16)?
    })?;
    let e_score_correction_bias = mlx_rs::ops::contiguous(&bias.as_dtype(Dtype::Float32)?)?;
    let scale_buf = Array::from_slice(&[cfg.routed_scaling_factor], &[1]);
    scale_buf.eval()?;
    Ok(MoeGate {
        weight_bf16,
        e_score_correction_bias,
        scale_buf,
        top_k: cfg.num_experts_per_tok,
        n_group: cfg.n_group,
        topk_group: cfg.topk_group,
        norm_topk_prob: cfg.norm_topk_prob,
        routed_scaling_factor: cfg.routed_scaling_factor,
    })
}
