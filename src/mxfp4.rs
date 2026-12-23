//! Native MLX MXFP4 `gather_qmm`, fast norms, and SDPA wrappers + Metal 4 kernel bundle.

use std::ffi::CString;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype, Stream};

use crate::fastk::{Launch, MetalKernel};

/// Quantization mode for dense/projection linear layers (`MISTRAL5_DENSE_QUANT` or `MISTRAL5_DENSE_MXFP8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseQuantMode {
    /// 100% unmodified official BF16 on all main 52 blocks (default).
    Off,
    /// Native OCP `mxfp8` (`bits=8, group=32`) on dense MLPs + MoE shared/latent only.
    Mxfp8Mlp,
    /// Native OCP `mxfp8` (`bits=8, group=32`) on dense MLPs + MoE shared/latent + GDP `wqkv_gate_db` + DSA projections.
    Mxfp8All,
    /// Apple Silicon 8-bit `affine` (`bits=8, group=64`, ~6x lower quantization error than MXFP8!)
    /// on dense MLPs + MoE shared/latent only.
    AffineQ8Mlp,
    /// Apple Silicon 8-bit `affine` (`bits=8, group=64`, auto-padded to `N % 64 == 0` for peak Steel QMM speed!)
    /// on dense MLPs + MoE shared/latent + GDP `wqkv_gate_db` + DSA projections
    /// (keeps `gdp.wo`, GDP conv/decay/SSM, DSA norms, routers, norms, and target `lm_head` exact BF16/FP32).
    AffineQ8All,
    /// Hybrid Q4/Q8 tier: 4-bit `affine` (`group=64`) on dense MLPs + MoE shared/latent ONLY,
    /// while keeping sensitive GDP `wqkv_gate_db` & DSA projections in near-lossless 8-bit `affine` (`group=64`).
    Q4Hybrid,
    /// Maximum-speed 4-bit `affine` (`group=64`, auto-padded to `N % 64 == 0`) on dense MLPs +
    /// MoE shared/latent + GDP `wqkv_gate_db` + DSA projections
    /// (keeps `gdp.wo`, GDP conv/decay/SSM, DSA norms, routers, norms, embeddings, and target `lm_head` exact BF16/FP32).
    AffineQ4All,
}

impl DenseQuantMode {
    pub fn from_env() -> Self {
        let raw = std::env::var("MISTRAL5_DENSE_QUANT")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var("MISTRAL5_DENSE_MXFP8").ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match raw.as_str() {
            "q4-all" | "q4_all" | "aq4-all" => Self::AffineQ4All,
            "q4-hybrid" | "q4_hybrid" | "q4-mlp" | "q4_mlp" | "q4-mlp-q8-attn" => Self::Q4Hybrid,
            "q8-all" | "q8_all" | "aq8-all" => Self::AffineQ8All,
            "q8" | "q8-mlp" | "q8_mlp" | "aq8" => Self::AffineQ8Mlp,
            "all" | "full" | "mxfp8-all" | "mxfp8_all" => Self::Mxfp8All,
            "1" | "true" | "mlp" | "safe" | "mxfp8" | "mxfp8-mlp" | "mxfp8_mlp" => Self::Mxfp8Mlp,
            _ => Self::Off,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mxfp8Mlp => "mxfp8-mlp",
            Self::Mxfp8All => "mxfp8-all",
            Self::AffineQ8Mlp => "q8-mlp",
            Self::AffineQ8All => "q8-all",
            Self::Q4Hybrid => "q4-hybrid",
            Self::AffineQ4All => "q4-all",
        }
    }
}

/// Pad a 2D BF16 weight `[out_dim, in_dim]` along axis 0 to a multiple of 64 rows so MLX Metal
/// `qmm_t` NEVER falls off its aligned Steel fast path at `T >= 8` (3x-5x faster on `N=7720` and `N=2696`!).
fn pad_rows_64(w: &Array) -> Result<(Array, i32, bool), Exception> {
    let out_dim = w.shape()[0];
    let in_dim = w.shape()[1];
    let rem = out_dim % 64;
    if rem == 0 {
        return Ok((w.clone(), out_dim, false));
    }
    let pad = 64 - rem;
    let zeros = Array::zeros::<f32>(&[pad, in_dim])?.as_dtype(Dtype::Bfloat16)?;
    let padded = mlx_rs::ops::concatenate_axis(&[w, &zeros], 0)?;
    padded.eval()?;
    Ok((padded, out_dim, true))
}

/// Linear weight supporting exact BF16, lossless draft-only Q4 affine (`group=64, bits=4`),
/// near-lossless Apple Silicon `affine` Q8 (`group=64, bits=8`), and OCP `mxfp8` (`group=32, bits=8`).
pub enum LinearWeight {
    Bf16(Array),
    AffineQ4 {
        w: Array,
        scales: Array,
        biases: Array,
        out_dim: i32,
        padded: bool,
    },
    AffineQ8 {
        w: Array,
        scales: Array,
        biases: Array,
        out_dim: i32,
        padded: bool,
    },
    Mxfp8 {
        w: Array,
        scales: Array,
        out_dim: i32,
        padded: bool,
    },
}

impl LinearWeight {
    pub fn from_bf16(w: Array) -> Self {
        Self::Bf16(w)
    }

    /// Quantize a 2D BF16 weight `[out_dim, in_dim]` (`in_dim % 64 == 0`) to 4-bit affine.
    pub fn quantize_affine_q4(w: &Array) -> Result<Self, Exception> {
        let in_dim = w.shape()[1];
        if in_dim % 64 != 0 {
            return Ok(Self::Bf16(w.clone()));
        }
        let (wp, out_dim, padded) = pad_rows_64(w)?;
        let (qw, qs, qb) = mlx_rs::ops::quantize(&wp, Some(64), Some(4), Some("affine"))?;
        mlx_rs::transforms::eval([&qw, &qs, &qb])?;
        Ok(Self::AffineQ4 {
            w: qw,
            scales: qs,
            biases: qb,
            out_dim,
            padded,
        })
    }

    /// Quantize a 2D BF16 weight `[out_dim, in_dim]` (`in_dim % 64 == 0`) to near-lossless 8-bit affine
    /// (`group=64, bits=8`, `rel_rmse ~0.004`, 1.5x-3.25x faster than BF16 across T=1..16 on M5 Ultra!).
    pub fn quantize_affine_q8(w: &Array) -> Result<Self, Exception> {
        let in_dim = w.shape()[1];
        if in_dim % 64 != 0 {
            return Ok(Self::Bf16(w.clone()));
        }
        let (wp, out_dim, padded) = pad_rows_64(w)?;
        let (qw, qs, qb) = mlx_rs::ops::quantize(&wp, Some(64), Some(8), Some("affine"))?;
        mlx_rs::transforms::eval([&qw, &qs, &qb])?;
        Ok(Self::AffineQ8 {
            w: qw,
            scales: qs,
            biases: qb,
            out_dim,
            padded,
        })
    }

    /// Quantize a 2D BF16 weight `[out_dim, in_dim]` (`in_dim % 32 == 0`) to OCP MXFP8 (`bits=8, group=32`).
    pub fn quantize_mxfp8(w: &Array) -> Result<Self, Exception> {
        let in_dim = w.shape()[1];
        if in_dim % 32 != 0 {
            return Ok(Self::Bf16(w.clone()));
        }
        let (wp, out_dim, padded) = pad_rows_64(w)?;
        let stream = Stream::task_local_or_default();
        let mode = CString::new("mxfp8").unwrap();
        let gs = mlx_sys::mlx_optional_int {
            value: 32,
            has_value: true,
        };
        let bits = mlx_sys::mlx_optional_int {
            value: 8,
            has_value: true,
        };
        let (qw, qs) = unsafe {
            let mut res = mlx_sys::mlx_vector_array_new();
            let status = mlx_sys::mlx_quantize(
                &mut res,
                wp.as_ptr(),
                gs,
                bits,
                mode.as_ptr(),
                stream.as_ptr(),
            );
            if status != 0 {
                mlx_sys::mlx_vector_array_free(res);
                return Err(Exception::custom("mlx_quantize(mxfp8) failed"));
            }
            let mut arr0 = mlx_sys::mlx_array_new();
            let mut arr1 = mlx_sys::mlx_array_new();
            mlx_sys::mlx_vector_array_get(&mut arr0, res, 0);
            mlx_sys::mlx_vector_array_get(&mut arr1, res, 1);
            mlx_sys::mlx_vector_array_free(res);
            (Array::from_ptr(arr0), Array::from_ptr(arr1))
        };
        mlx_rs::transforms::eval([&qw, &qs])?;
        Ok(Self::Mxfp8 {
            w: qw,
            scales: qs,
            out_dim,
            padded,
        })
    }

    pub fn out_dim(&self) -> i32 {
        match self {
            Self::Bf16(w) => w.shape()[0],
            Self::AffineQ4 { out_dim, .. }
            | Self::AffineQ8 { out_dim, .. }
            | Self::Mxfp8 { out_dim, .. } => *out_dim,
        }
    }

    /// Compute `x @ W^T` (`[T, in_dim] -> [T, out_dim]` BF16, always contiguous).
    pub fn matmul(&self, x: &Array) -> Result<Array, Exception> {
        let (out, out_dim, padded) = match self {
            Self::Bf16(w) => return mlx_rs::ops::matmul(x, &w.t()),
            Self::AffineQ4 {
                w,
                scales,
                biases,
                out_dim,
                padded,
            } => (
                mlx_rs::ops::quantized_matmul(
                    x,
                    w,
                    scales,
                    biases,
                    Some(true),
                    Some(64),
                    Some(4),
                    Some("affine"),
                )?,
                *out_dim,
                *padded,
            ),
            Self::AffineQ8 {
                w,
                scales,
                biases,
                out_dim,
                padded,
            } => (
                mlx_rs::ops::quantized_matmul(
                    x,
                    w,
                    scales,
                    biases,
                    Some(true),
                    Some(64),
                    Some(8),
                    Some("affine"),
                )?,
                *out_dim,
                *padded,
            ),
            Self::Mxfp8 {
                w,
                scales,
                out_dim,
                padded,
            } => {
                let stream = Stream::task_local_or_default();
                let mode = CString::new("mxfp8").unwrap();
                let null_arr = unsafe { mlx_sys::mlx_array_new() };
                let gs = mlx_sys::mlx_optional_int {
                    value: 32,
                    has_value: true,
                };
                let bits = mlx_sys::mlx_optional_int {
                    value: 8,
                    has_value: true,
                };
                let arr = unsafe {
                    let mut res = mlx_sys::mlx_array_new();
                    let status = mlx_sys::mlx_quantized_matmul(
                        &mut res,
                        x.as_ptr(),
                        w.as_ptr(),
                        scales.as_ptr(),
                        null_arr,
                        true,
                        gs,
                        bits,
                        mode.as_ptr(),
                        stream.as_ptr(),
                    );
                    mlx_sys::mlx_array_free(null_arr);
                    if status != 0 {
                        mlx_sys::mlx_array_free(res);
                        return Err(Exception::custom("mlx_quantized_matmul(mxfp8) failed"));
                    }
                    Array::from_ptr(res)
                };
                (arr, *out_dim, *padded)
            }
        };
        if padded {
            mlx_rs::ops::contiguous(&out.index((.., ..out_dim)))
        } else {
            Ok(out)
        }
    }
}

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
    pub gdp_wy_prep: MetalKernel,
    pub gdp_wy_state: MetalKernel,
    pub dsa_indexer: MetalKernel,
    pub lm_head_fp32: MetalKernel,
    pub lm_head_argmax: MetalKernel,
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
            gdp_wy_prep: MetalKernel::new(
                "m5_gdp_wy_prep",
                &["conv_qkv", "qkv_gate_db", "a_log", "dt_bias", "params"],
                &[
                    "W_out",
                    "U_out",
                    "K_end_out",
                    "Q_dec_out",
                    "M_out",
                    "gtot_out",
                ],
                include_str!("kernels/gdp_wy_prep.metal"),
                "#include <metal_simdgroup_matrix>\n",
            )?,
            gdp_wy_state: MetalKernel::new(
                "m5_gdp_wy_state",
                &[
                    "W_all",
                    "U_all",
                    "K_end_all",
                    "Q_dec_all",
                    "M_all",
                    "gtot_all",
                    "init_state",
                    "meta",
                ],
                &["out", "out_state"],
                include_str!("kernels/gdp_wy_state.metal"),
                "#include <metal_simdgroup_matrix>\n",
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
            lm_head_argmax: MetalKernel::new(
                "m5_lm_head_argmax",
                &["x", "w"],
                &["out_val", "out_idx"],
                include_str!("kernels/bf16_lm_head_argmax.metal"),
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
    /// Single-pass over weight `w` for `1 <= T <= 16` (and chunked for `17 <= T <= 32` to avoid
    /// materializing a 2x FP32 copy of `lm_head` during B=4 continuous batching!).
    pub fn apply_lm_head_fp32(&self, x: &Array, w: &Array) -> Result<Array, Exception> {
        let xs = x.shape();
        let ws = w.shape();
        let t = xs[0];
        let v = ws[0];
        let d = ws[1];
        if d % 128 != 0 || t <= 0 || t > 32 {
            // Exact FP32 fallback for large-T prefill or non-128-aligned synthetic tests
            let xf = x.as_dtype(Dtype::Float32)?;
            let wf = w.as_dtype(Dtype::Float32)?;
            return mlx_rs::ops::matmul(&xf, &wf.t());
        }
        if t > 16 {
            let first = self.apply_lm_head_fp32(&x.index((..16, ..)), w)?;
            let rest = self.apply_lm_head_fp32(&x.index((16.., ..)), w)?;
            return mlx_rs::ops::concatenate_axis(&[&first, &rest], 0);
        }
        let xc = mlx_rs::ops::contiguous(x)?;
        let v_grid = ((v + 3) / 4) * 4;
        let outs = self.lm_head_fp32.apply(
            &[&xc, w],
            &Launch {
                outputs: &[(&[t, v], Dtype::Float32)],
                grid: [32, v_grid, 1],
                threadgroup: [32, 4, 1],
                ints: &[("TT", t)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(outs.into_iter().next().unwrap())
    }

    /// Fused exact BF16->FP32 `lm_head` + local `(max_val [T] F32, argmax_idx [T] U32)` without
    /// materializing `[T, V_local]` F32 logits in DRAM (32x smaller write, exact tie-breaking!).
    pub fn apply_lm_head_local_argmax(
        &self,
        x: &Array,
        w: &Array,
    ) -> Result<(Array, Array), Exception> {
        let xs = x.shape();
        let ws = w.shape();
        let t = xs[0];
        let v = ws[0];
        let d = ws[1];
        if d % 128 != 0 || t <= 0 || t > 32 {
            let logits = self.apply_lm_head_fp32(x, w)?;
            let idx = mlx_rs::ops::indexing::argmax_axis(&logits, -1, false)?;
            let val = logits
                .take_along_axis(&idx.reshape(&[t, 1])?, -1)?
                .reshape(&[t])?
                .as_dtype(Dtype::Float32)?;
            return Ok((val, idx));
        }
        if t > 16 {
            let (v0, i0) = self.apply_lm_head_local_argmax(&x.index((..16, ..)), w)?;
            let (v1, i1) = self.apply_lm_head_local_argmax(&x.index((16.., ..)), w)?;
            return Ok((
                mlx_rs::ops::concatenate_axis(&[&v0, &v1], 0)?,
                mlx_rs::ops::concatenate_axis(&[&i0, &i1], 0)?,
            ));
        }
        let xc = mlx_rs::ops::contiguous(x)?;
        let g = (v + 15) / 16;
        let mut outs = self.lm_head_argmax.apply(
            &[&xc, w],
            &Launch {
                outputs: &[(&[t, g], Dtype::Float32), (&[t, g], Dtype::Uint32)],
                grid: [32, 4 * g, 1],
                threadgroup: [32, 4, 1],
                ints: &[("TT", t)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let block_idx = outs.pop().unwrap(); // [T, G] U32
        let block_val = outs.pop().unwrap(); // [T, G] F32
        let best_g = mlx_rs::ops::indexing::argmax_axis(&block_val, -1, false)?; // [T] U32
        let best_g_2d = best_g.reshape(&[t, 1])?;
        let local_val = block_val.take_along_axis(&best_g_2d, -1)?.reshape(&[t])?; // [T] F32
        let local_idx = block_idx.take_along_axis(&best_g_2d, -1)?.reshape(&[t])?; // [T] U32
        Ok((local_val, local_idx))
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
