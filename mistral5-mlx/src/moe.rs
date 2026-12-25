//! Mistral 5 Clamped Squared-ReLU Dense FFN & Latent Shortcut MXFP4 MoE (`512` experts, `top_k=10`).

use std::sync::OnceLock;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

fn moe_sort_min_t() -> i32 {
    static MIN_T: OnceLock<i32> = OnceLock::new();
    *MIN_T.get_or_init(|| {
        std::env::var("MISTRAL5_MOE_SORT_MIN_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    })
}

use crate::dist::{maybe_all_sum, Group};
use crate::mxfp4::{fast_rms_norm, gather_qmm_mxfp4, LinearWeight, Mistral5Kernels};

pub struct DenseFfn {
    pub w1: LinearWeight, // [intermediate_local, D]
    pub w2: LinearWeight, // [D, intermediate_local]
    pub clamp_scale: f32,
}

impl DenseFfn {
    pub fn forward(
        &self,
        x: &Array,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<Array, Exception> {
        let h = self.w1.matmul(x)?;
        let act = kernels.apply_clamped_relu2(&h, self.clamp_scale)?;
        let out = self.w2.matmul(&act)?;
        maybe_all_sum(group, out)
    }
}

pub struct LatentMoe {
    /// Optional shortcut pre-norm & wide-residual read logit (present on main MoE blocks, None on MTP).
    pub shortcut_norm: Option<Array>,       // [D] BF16
    pub shortcut_read_logit: Option<Array>, // [3] BF16
    pub gate: Array,                        // [512, D] BF16 (used via exact BF16->FP32 Metal kernel for T<=32!)
    pub router_biases: Array,               // [512] F32
    pub down_proj: LinearWeight,            // [1536, D] (replicated)
    pub latent_norm: Array,                 // [1536] BF16 (replicated)
    pub up_proj: LinearWeight,              // [D, 1536] (replicated)
    pub shared_w1: LinearWeight,            // [1792, D] (row-sharded)
    pub shared_w2: LinearWeight,            // [D, 1792] (col-sharded)
    /// Stacked TP=4 native MXFP4 routed experts:
    ///   w1: [512, 1792, 192] U32, w1_scales: [512, 1792, 48] U8
    ///   w2: [512, 1536, 224] U32, w2_scales: [512, 1536, 56] U8
    pub experts_w1: Array,
    pub experts_w1_scales: Array,
    pub experts_w2: Array,
    pub experts_w2_scales: Array,
    pub num_experts: i32,
    pub top_k: i32,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub norm_eps: f32,
    pub bias_on_logits: bool,
}

impl LatentMoe {
    /// Forward Latent MoE returning `(routed_out [T, D], shared_out [T, D])` (both already TP-reduced).
    /// - `ffn_input`: post-mixer normed hidden state `[T, D]` -> feeds `shared_experts`
    /// - `shortcut_input`: pre-mixer shortcut normed state `[T, D]` (or `ffn_input` in MTP) -> feeds router & `down_proj`
    pub fn forward(
        &self,
        ffn_input: &Array,
        shortcut_input: &Array,
        kernels: &Mistral5Kernels,
        group: Option<&Group>,
    ) -> Result<(Array, Array), Exception> {
        let t = shortcut_input.shape()[0];
        let k = self.top_k;
        let latent_dim = self.down_proj.out_dim();

        // 1. Router in exact FP32 + fused single-kernel Top-10 selection (-324 kernels/step!)
        let router_logits = kernels.apply_lm_head_fp32(shortcut_input, &self.gate)?; // [T, 512] F32
        let (topk_ids, w3) = if self.num_experts == 512 && k == 10 {
            kernels.apply_moe_router_topk(
                &router_logits,
                &self.router_biases,
                self.routed_scale,
                self.bias_on_logits,
            )?
        } else {
            let scores = mlx_rs::ops::sigmoid(&router_logits)?;
            let keys = if self.bias_on_logits {
                router_logits.add(&self.router_biases)?
            } else {
                scores.add(&self.router_biases)?
            };
            let neg_keys = keys.negative()?;
            let part = mlx_rs::ops::argpartition_axis(&neg_keys, k - 1, -1)?;
            let ids = mlx_rs::ops::contiguous(&part.index((.., ..k)))?;
            let topk_scores = scores.take_along_axis(&ids, -1)?;
            let denom = topk_scores.sum_axis(-1, true)?;
            let w = topk_scores
                .divide(&denom)?
                .multiply(Array::from_f32(self.routed_scale))?
                .reshape(&[t, k, 1])?
                .as_dtype(Dtype::Bfloat16)?;
            (ids, w)
        };

        // 2. Down-project to latent dim [T, 1536]
        let routed_in = self.down_proj.matmul(shortcut_input)?; // [T, 1536] BF16

        // 3. Routed MXFP4 experts (native Metal gather_qmm)
        let routed_latent_partial = if t >= moe_sort_min_t() {
            // Sort (T * k) assignments by expert ID so gather_qmm coalesces duplicate expert reads across the batch!
            let total = t * k;
            let flat_ids = topk_ids.reshape(&[total])?;
            let order = mlx_rs::ops::argsort(&flat_ids)?; // [total] U32
            let inv_order = mlx_rs::ops::argsort(&order)?;
            let sorted_exp = flat_ids.take_axis(&order, 0)?; // [total] U32
            let sorted_tok = order.floor_divide(Array::from_int(k))?.as_dtype(Dtype::Uint32)?;

            let x3 = routed_in.reshape(&[t, 1, latent_dim])?;
            let h1 = gather_qmm_mxfp4(
                &x3,
                &self.experts_w1,
                &self.experts_w1_scales,
                Some(&sorted_tok),
                &sorted_exp,
                true,
            )?; // [total, 1, 1792]
            let act = kernels.apply_clamped_relu2(&h1, self.clamp_scale)?;
            let h2 = gather_qmm_mxfp4(
                &act,
                &self.experts_w2,
                &self.experts_w2_scales,
                None,
                &sorted_exp,
                true,
            )?; // [total, 1, 1536]
            let unsorted = h2
                .reshape(&[total, latent_dim])?
                .take_axis(&inv_order, 0)?
                .reshape(&[t, k, latent_dim])?;
            unsorted.multiply(&w3)?.sum_axis(1, false)?
        } else {
            // Low-latency decode / MTP verify (T = 1..31): direct gather_qmm without sort overhead
            let x4 = routed_in.reshape(&[t, 1, 1, latent_dim])?;
            let h1 = gather_qmm_mxfp4(
                &x4,
                &self.experts_w1,
                &self.experts_w1_scales,
                None,
                &topk_ids,
                false,
            )?; // [T, k, 1, 1792]
            let act = kernels.apply_clamped_relu2(&h1, self.clamp_scale)?;
            let h2 = gather_qmm_mxfp4(
                &act,
                &self.experts_w2,
                &self.experts_w2_scales,
                None,
                &topk_ids,
                false,
            )?; // [T, k, 1, 1536]
            let y = h2.reshape(&[t, k, latent_dim])?;
            y.multiply(&w3)?.sum_axis(1, false)?
        };

        // 4. Shared expert local projection BEFORE all-reduce so routed + shared fuse into ONE RDMA barrier!
        let sh_h = self.shared_w1.matmul(ffn_input)?;
        let sh_act = kernels.apply_clamped_relu2(&sh_h, self.clamp_scale)?;
        let sh_partial = self.shared_w2.matmul(&sh_act)?;

        // 5. Fused single TP all-reduce for BOTH routed_latent ([T, 1536]) and shared_out ([T, 5632])!
        // Cuts JACCL TB5 RDMA barriers by 37 per forward pass (128 -> 91)!
        let (routed_latent, shared_out) = if group.is_some() {
            let combined =
                mlx_rs::ops::concatenate_axis(&[&routed_latent_partial, &sh_partial], -1)?;
            let reduced = maybe_all_sum(group, combined)?;
            let rl = reduced.index((.., ..latent_dim));
            let so = reduced.index((.., latent_dim..));
            (rl, so)
        } else {
            (routed_latent_partial, sh_partial)
        };

        let routed_normed = fast_rms_norm(&routed_latent, &self.latent_norm, self.norm_eps)?;
        let routed_out = self.up_proj.matmul(&routed_normed)?; // [T, 5632] BF16

        Ok((routed_out, shared_out))
    }
}
