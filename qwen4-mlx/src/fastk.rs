//! Compiled Metal 4 fused kernel bundle for Qwen4-35B-A3B, backed by shared `ominix-ops`.

use std::sync::OnceLock;

use mlx_rs::error::Exception;
pub use ominix_ops::fastk::{Launch, MetalKernel};
use ominix_ops::metal_headers::{METAL_SIMD_HDR, METAL_SIMD_MAT_HDR};

/// Compiled Metal 4 fused kernel bundle for Qwen4-35B-A3B.
pub struct Qwen4Kernels {
    pub conv1d_silu: MetalKernel,
    pub deltanet_step: MetalKernel,
    pub deltanet_step_snaps: MetalKernel,
    pub deltanet_wy_prep: MetalKernel,
    pub deltanet_wy_state: MetalKernel,
    pub gated_rms_norm: MetalKernel,
    pub hc_grouped_rms_norm: MetalKernel,
    pub hc_silu_inject: MetalKernel,
    pub hc_sigmoid_mean: MetalKernel,
    pub hc_inject_residual: MetalKernel,
    pub moe_top8_router: MetalKernel,
    pub swiglu_packed: MetalKernel,
    pub moe_combine_shared: MetalKernel,
}

impl Qwen4Kernels {
    pub fn get() -> &'static Self {
        static INSTANCE: OnceLock<Qwen4Kernels> = OnceLock::new();
        INSTANCE.get_or_init(|| {
            Self::build().expect("failed to initialize Qwen4 Metal 4 kernels")
        })
    }

    fn build() -> Result<Self, Exception> {
        Ok(Self {
            conv1d_silu: MetalKernel::new(
                "qwen4_conv1d_silu",
                &["qkv_src", "conv_state", "weight"],
                &["out", "new_state"],
                include_str!("kernels/qwen4_conv1d_silu.metal"),
                METAL_SIMD_HDR,
            )?,
            deltanet_step: MetalKernel::new(
                "qwen4_deltanet_step",
                &["qkv_conv", "ab_src", "a_log", "dt_bias", "init_state"],
                &["out", "final_state"],
                include_str!("kernels/qwen4_deltanet_step.metal"),
                METAL_SIMD_HDR,
            )?,
            deltanet_step_snaps: MetalKernel::new(
                "qwen4_deltanet_step_snaps",
                &["qkv_conv", "ab_src", "a_log", "dt_bias", "init_state"],
                &["out", "snap_states"],
                include_str!("kernels/qwen4_deltanet_step_snaps.metal"),
                METAL_SIMD_HDR,
            )?,
            deltanet_wy_prep: MetalKernel::new(
                "qwen4_deltanet_wy_prep",
                &["qkv_conv", "ab_src", "a_log", "dt_bias"],
                &["W_out", "U_out", "K_end_out", "Q_dec_out", "M_out", "gtot_out"],
                include_str!("kernels/qwen4_deltanet_wy_prep.metal"),
                METAL_SIMD_MAT_HDR,
            )?,
            deltanet_wy_state: MetalKernel::new(
                "qwen4_deltanet_wy_state",
                &["W_all", "U_all", "K_end_all", "Q_dec_all", "M_all", "gtot_all", "init_state", "meta"],
                &["out", "out_state"],
                include_str!("kernels/qwen4_deltanet_wy_state.metal"),
                METAL_SIMD_MAT_HDR,
            )?,
            gated_rms_norm: MetalKernel::new(
                "qwen4_gated_rms_norm",
                &["x", "z_src", "weight"],
                &["y"],
                include_str!("kernels/qwen4_gated_rms_norm.metal"),
                METAL_SIMD_HDR,
            )?,
            hc_grouped_rms_norm: MetalKernel::new(
                "qwen4_hc_grouped_rms_norm",
                &["x", "weight"],
                &["y"],
                include_str!("kernels/qwen4_hc_grouped_rms_norm.metal"),
                METAL_SIMD_HDR,
            )?,
            hc_silu_inject: MetalKernel::new(
                "qwen4_hc_silu_inject",
                &["down_out"],
                &["mix_hidden", "inject_w"],
                include_str!("kernels/qwen4_hc_silu_inject.metal"),
                METAL_SIMD_HDR,
            )?,
            hc_sigmoid_mean: MetalKernel::new(
                "qwen4_hc_sigmoid_mean",
                &["up_out", "normed"],
                &["mixed"],
                include_str!("kernels/qwen4_hc_sigmoid_mean.metal"),
                METAL_SIMD_HDR,
            )?,
            hc_inject_residual: MetalKernel::new(
                "qwen4_hc_inject_residual",
                &["hyper_in", "block_out", "inject_w"],
                &["out"],
                include_str!("kernels/qwen4_hc_inject_residual.metal"),
                METAL_SIMD_HDR,
            )?,
            moe_top8_router: MetalKernel::new(
                "qwen4_moe_top8_router",
                &["logits"],
                &["indices", "weights"],
                include_str!("kernels/qwen4_moe_top8_router.metal"),
                METAL_SIMD_HDR,
            )?,
            swiglu_packed: MetalKernel::new(
                "qwen4_swiglu_packed",
                &["gate_up"],
                &["out"],
                include_str!("kernels/qwen4_swiglu_packed.metal"),
                METAL_SIMD_HDR,
            )?,
            moe_combine_shared: MetalKernel::new(
                "qwen4_moe_combine_shared",
                &["expert_out", "weights", "shared_raw", "shared_gate"],
                &["out"],
                include_str!("kernels/qwen4_moe_combine_shared.metal"),
                METAL_SIMD_HDR,
            )?,
        })
    }
}
