//! Native MLX MXFP4 `gather_qmm`, fast norms, and SDPA wrappers + Metal 4 kernel bundle.

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Dtype, Stream};

use crate::fastk::{Launch, MetalKernel};

/// Native MLX `mlx_gather_qmm(..., group_size=32, bits=4, mode="mxfp4")`.
/// - `x`: `[..., K]` BF16
/// - `w`: `[E, N, K/8]` U32 (packed OCP MXFP4)
/// - `scales`: `[E, N, K/32]` U8 (E8M0 exponents)
/// - `lhs_indices`: optional U32 indices into `x`
/// - `rhs_indices`: U32 expert indices into `w`/`scales`
pub fn gather_qmm_mxfp4(
    x: &Array,
    w: &Array,
    scales: &Array,
    lhs_indices: Option<&Array>,
    rhs_indices: &Array,
    sorted_indices: bool,
) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    let mode = CString::new("mxfp4").unwrap();
    let null_arr = unsafe { mlx_sys::mlx_array_new() };
    let gs = mlx_sys::mlx_optional_int {
        value: 32,
        has_value: true,
    };
    let bits = mlx_sys::mlx_optional_int {
        value: 4,
        has_value: true,
    };
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let lhs_ptr = lhs_indices.map_or(null_arr, |a| a.as_ptr());
        let status = mlx_sys::mlx_gather_qmm(
            &mut res,
            x.as_ptr(),
            w.as_ptr(),
            scales.as_ptr(),
            null_arr,
            lhs_ptr,
            rhs_indices.as_ptr(),
            true,
            gs,
            bits,
            mode.as_ptr(),
            sorted_indices,
            stream.as_ptr(),
        );
        mlx_sys::mlx_array_free(null_arr);
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_gather_qmm(mxfp4) failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Fast MLX `rms_norm(x, weight, eps)`.
pub fn fast_rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_fast_rms_norm(
            &mut res,
            x.as_ptr(),
            weight.as_ptr(),
            eps,
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_fast_rms_norm failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Fast MLX `layer_norm(x, weight, bias, eps)` (full mean-centered LayerNorm).
pub fn fast_layer_norm(
    x: &Array,
    weight: &Array,
    bias: &Array,
    eps: f32,
) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_fast_layer_norm(
            &mut res,
            x.as_ptr(),
            weight.as_ptr(),
            bias.as_ptr(),
            eps,
            stream.as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom("mlx_fast_layer_norm failed"));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Fast MLX scaled dot-product attention (FlashAttention on Metal).
/// `q`: `[B, H_q, L_q, D]`, `k`: `[B, H_kv, L_k, D]`, `v`: `[B, H_kv, L_k, D]`.
pub fn fast_sdpa(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    causal: bool,
) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    let mask_mode = CString::new(if causal { "causal" } else { "" }).unwrap();
    let null_arr = unsafe { mlx_sys::mlx_array_new() };
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_fast_scaled_dot_product_attention(
            &mut res,
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            scale,
            mask_mode.as_ptr(),
            null_arr,
            null_arr,
            stream.as_ptr(),
        );
        mlx_sys::mlx_array_free(null_arr);
        if status != 0 {
            mlx_sys::mlx_array_free(res);
            return Err(Exception::custom(
                "mlx_fast_scaled_dot_product_attention failed",
            ));
        }
        Ok(Array::from_ptr(res))
    }
}

/// Shared bundle of all custom Metal 4 kernels compiled once at model startup.
pub struct Mistral5Kernels {
    pub clamped_relu2: MetalKernel,
    pub gated_rms_norm: MetalKernel,
    pub wide_residual: MetalKernel,
    pub causal_conv1d_silu: MetalKernel,
    pub gdp_step: MetalKernel,
    pub gdp_step_packed: MetalKernel,
    pub dsa_indexer: MetalKernel,
    pub lm_head_fp32: MetalKernel,
    pub moe_router_topk: MetalKernel,
    // Pre-allocated tiny GPU constant buffers (avoids ~450 small allocations per forward step!)
    pub dummy_bf16: Array,
    pub clamp_scale_16: Array,
    pub wide_params_01_1e5: Array,
    pub wide_params_00_1e5: Array,
    pub eps_1e5: Array,
    pub gdp_params_default: Array,
    pub routed_scale_316: Array,
}

impl Mistral5Kernels {
    pub fn new() -> Result<Self, Exception> {
        let dummy_bf16 = Array::zeros::<f32>(&[1])?.as_dtype(Dtype::Bfloat16)?;
        let clamp_scale_16 = Array::from_slice(&[16.0f32], &[1]);
        let wide_params_01_1e5 = Array::from_slice(&[0.1f32, 1e-5, 1e-5], &[3]);
        let wide_params_00_1e5 = Array::from_slice(&[0.0f32, 1e-5, 1e-5], &[3]);
        let eps_1e5 = Array::from_slice(&[1e-5f32], &[1]);
        let gdp_params_default = Array::from_slice(&[-20.0f32, 128.0f32.powf(-0.5)], &[2]);
        let routed_scale_316 = Array::from_slice(&[3.16f32], &[1]);
        dummy_bf16.eval()?;
        clamp_scale_16.eval()?;
        wide_params_01_1e5.eval()?;
        wide_params_00_1e5.eval()?;
        eps_1e5.eval()?;
        gdp_params_default.eval()?;
        routed_scale_316.eval()?;

        Ok(Self {
            clamped_relu2: MetalKernel::new(
                "m5_clamped_relu2",
                &["x", "scale_buf"],
                &["out"],
                include_str!("kernels/clamped_relu2.metal"),
                "",
            )?,
            gated_rms_norm: MetalKernel::new(
                "m5_gated_rms_norm",
                &["x", "gate", "weight", "eps_buf"],
                &["out"],
                include_str!("kernels/gated_rms_norm.metal"),
                "",
            )?,
            wide_residual: MetalKernel::new(
                "m5_wide_residual",
                &[
                    "streams",
                    "update",
                    "extra_update",
                    "write_logit",
                    "retention_logit",
                    "read_logit",
                    "weight",
                    "read_logit2",
                    "weight2",
                    "params",
                ],
                &["new_streams", "out1", "out2"],
                include_str!("kernels/wide_residual.metal"),
                "",
            )?,
            causal_conv1d_silu: MetalKernel::new(
                "m5_causal_conv1d_silu",
                &["state", "x", "weight"],
                &["out", "new_state"],
                include_str!("kernels/causal_conv1d_silu.metal"),
                "",
            )?,
            gdp_step: MetalKernel::new(
                "m5_gdp_step",
                &[
                    "q",
                    "k",
                    "v",
                    "decay",
                    "beta_logits",
                    "a_log",
                    "dt_bias",
                    "init_state",
                    "params",
                ],
                &["out", "out_state"],
                include_str!("kernels/gdp_step.metal"),
                "",
            )?,
            gdp_step_packed: MetalKernel::new(
                "m5_gdp_step_packed",
                &[
                    "conv_qkv",
                    "qkv_gate_db",
                    "a_log",
                    "dt_bias",
                    "init_state",
                    "params",
                ],
                &["out", "out_state"],
                include_str!("kernels/gdp_step_packed.metal"),
                "",
            )?,
            dsa_indexer: MetalKernel::new(
                "m5_dsa_indexer",
                &["q", "keys", "w", "meta"],
                &["scores"],
                include_str!("kernels/dsa_indexer.metal"),
                "",
            )?,
            lm_head_fp32: MetalKernel::new(
                "m5_lm_head_fp32",
                &["x", "w"],
                &["logits"],
                include_str!("kernels/bf16_lm_head_fp32.metal"),
                "",
            )?,
            moe_router_topk: MetalKernel::new(
                "m5_moe_router_topk",
                &["logits", "biases", "params"],
                &["topk_ids", "topk_weights"],
                include_str!("kernels/moe_router_topk.metal"),
                "",
            )?,
            dummy_bf16,
            clamp_scale_16,
            wide_params_01_1e5,
            wide_params_00_1e5,
            eps_1e5,
            gdp_params_default,
            routed_scale_316,
        })
    }

    /// Fused `relu(clamp_scale * tanh(x / clamp_scale))^2` preserving input shape.
    pub fn apply_clamped_relu2(&self, x: &Array, clamp_scale: f32) -> Result<Array, Exception> {
        let orig_shape = x.shape().to_vec();
        let n: i32 = orig_shape.iter().product();
        if n == 0 {
            return Ok(x.clone());
        }
        let flat = mlx_rs::ops::contiguous(&x.reshape(&[n])?)?;
        let sc_owned;
        let sc = if (clamp_scale - 16.0).abs() < 1e-6 {
            &self.clamp_scale_16
        } else {
            sc_owned = Array::from_slice(&[clamp_scale], &[1]);
            &sc_owned
        };
        let grid_x = ((n + 255) / 256) * 256;
        let outs = self.clamped_relu2.apply(
            &[&flat, &sc],
            &Launch {
                outputs: &[(&[n], Dtype::Bfloat16)],
                grid: [grid_x, 1, 1],
                threadgroup: [256, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        outs[0].reshape(&orig_shape)
    }

    /// Exact FP32 matvec / small-batch GEMM `[T, D] BF16 x [V, D] BF16 -> [T, V] F32`.
    /// Single-pass over weight `w` for `1 <= T <= 8` (used for both `lm_head` and MoE FP32 router!).
    pub fn apply_lm_head_fp32(&self, x: &Array, w: &Array) -> Result<Array, Exception> {
        let xs = x.shape();
        let ws = w.shape();
        let t = xs[0];
        let v = ws[0];
        let d = ws[1];
        if d % 128 != 0 || t > 8 || t <= 0 {
            // Exact FP32 fallback for large-T prefill or non-128-aligned synthetic tests
            let xf = x.as_dtype(Dtype::Float32)?;
            let wf = w.as_dtype(Dtype::Float32)?;
            return mlx_rs::ops::matmul(&xf, &wf.t());
        }
        let xc = mlx_rs::ops::contiguous(x)?;
        let v_grid = ((v + 3) / 4) * 4;
        let outs = self.lm_head_fp32.apply(
            &[&xc, w],
            &Launch {
                outputs: &[(&[t, v], Dtype::Float32)],
                grid: [32, v_grid, 1],
                threadgroup: [32, 4, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(outs.into_iter().next().unwrap())
    }

    /// Fused Mistral 5 LatentMoE Router Top-10 selection (E=512, K=10) -> `(topk_ids [T, 10] U32, topk_weights [T, 10, 1] BF16)`.
    pub fn apply_moe_router_topk(
        &self,
        logits: &Array,
        biases: &Array,
        routed_scale: f32,
        bias_on_logits: bool,
    ) -> Result<(Array, Array), Exception> {
        let t = logits.shape()[0];
        let p_owned;
        let p = if (routed_scale - 3.16).abs() < 1e-5 {
            &self.routed_scale_316
        } else {
            p_owned = Array::from_slice(&[routed_scale], &[1]);
            &p_owned
        };
        let mut outs = self.moe_router_topk.apply(
            &[logits, biases, p],
            &Launch {
                outputs: &[
                    (&[t, 10], Dtype::Uint32),
                    (&[t, 10, 1], Dtype::Bfloat16),
                ],
                grid: [256, t, 1],
                threadgroup: [256, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("BIAS_ON_LOGITS", bias_on_logits)],
            },
        )?;
        let weights = outs.pop().unwrap();
        let ids = outs.pop().unwrap();
        Ok((ids, weights))
    }
}
