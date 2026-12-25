//! Custom Metal kernels for fused operations in Qwen3-TTS.
//!
//! Provides:
//! - fused_snake_beta: Fused SnakeBeta activation for the speech tokenizer decoder.
//!   Computes x + sin²(α·x) / (β + ε) in a single kernel instead of 8 separate ops.
//! - fused_residual_rmsnorm: Fused residual add + RmsNorm for transformer blocks.
//!   Computes h = x + residual, normed = rmsnorm(h, weight) in a single kernel.

use mlx_rs::{Array, error::Exception};
use std::ffi::CString;
use std::sync::OnceLock;

// SnakeBeta activation: x + sin²(alpha * x) * inv_beta
// alpha is PRE-EXPONENTIATED and inv_beta = 1 / (exp(beta) + 1e-9) is precomputed at load time.
// Eliminates expensive per-element GPU float division.
const SNAKE_BETA_KERNEL_SOURCE: &str = r#"
    uint elem = thread_position_in_grid.x;
    uint c = elem % (uint)dim;
    float x_val = float(x[elem]);
    float a = float(alpha[c]);
    float ib = float(inv_beta[c]);
    float s = metal::sin(x_val * a);
    out[elem] = T(x_val + s * s * ib);
"#;

static SNAKE_BETA_KERNEL: OnceLock<MetalKernel> = OnceLock::new();

struct MetalKernel {
    kernel: mlx_sys::mlx_fast_metal_kernel,
    input_names: mlx_sys::mlx_vector_string,
    output_names: mlx_sys::mlx_vector_string,
}

unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        unsafe {
            mlx_sys::mlx_fast_metal_kernel_free(self.kernel);
            mlx_sys::mlx_vector_string_free(self.input_names);
            mlx_sys::mlx_vector_string_free(self.output_names);
        }
    }
}

fn create_snake_beta_kernel() -> MetalKernel {
    unsafe {
        let x_name = CString::new("x").unwrap();
        let alpha_name = CString::new("alpha").unwrap();
        let beta_name = CString::new("inv_beta").unwrap();
        let out_name = CString::new("out").unwrap();

        let input_names = mlx_sys::mlx_vector_string_new();
        mlx_sys::mlx_vector_string_append_value(input_names, x_name.as_ptr());
        mlx_sys::mlx_vector_string_append_value(input_names, alpha_name.as_ptr());
        mlx_sys::mlx_vector_string_append_value(input_names, beta_name.as_ptr());

        let output_names = mlx_sys::mlx_vector_string_new();
        mlx_sys::mlx_vector_string_append_value(output_names, out_name.as_ptr());

        let source = CString::new(SNAKE_BETA_KERNEL_SOURCE).unwrap();
        let header = CString::new("").unwrap();
        let name = CString::new("fused_snake_beta_inv").unwrap();

        let kernel = mlx_sys::mlx_fast_metal_kernel_new(
            name.as_ptr(),
            input_names,
            output_names,
            source.as_ptr(),
            header.as_ptr(),
            true,  // ensure_row_contiguous
            false, // atomic_outputs
        );

        MetalKernel { kernel, input_names, output_names }
    }
}

/// Fused SnakeBeta activation using precomputed `inv_beta = 1 / (exp(beta) + 1e-9)`.
pub fn fused_snake_beta_inv(
    x: &Array,
    alpha_exp: &Array,
    inv_beta: &Array,
) -> Result<Array, Exception> {
    let kernel = SNAKE_BETA_KERNEL.get_or_init(create_snake_beta_kernel);

    let shape = x.shape();
    if shape.len() < 2 {
        return Err(Exception::custom("fused_snake_beta requires at least 2D input"));
    }

    let dim = shape[shape.len() - 1] as i32;
    let total_elements: usize = shape.iter().map(|&s| s as usize).product();
    let dtype: u32 = x.dtype().into();

    let alpha_flat = alpha_exp.flatten(None, None)?;
    let inv_beta_flat = inv_beta.flatten(None, None)?;

    unsafe {
        let stream = mlx_sys::mlx_default_gpu_stream_new();
        let config = mlx_sys::mlx_fast_metal_kernel_config_new();

        let type_name = CString::new("T").unwrap();
        mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(
            config, type_name.as_ptr(), dtype);

        let dim_name = CString::new("dim").unwrap();
        mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_int(
            config, dim_name.as_ptr(), dim);

        mlx_sys::mlx_fast_metal_kernel_config_set_grid(config, total_elements as i32, 1, 1);
        mlx_sys::mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1);

        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        mlx_sys::mlx_fast_metal_kernel_config_add_output_arg(
            config, shape_i32.as_ptr(), shape.len(), dtype);

        let inputs = mlx_sys::mlx_vector_array_new();
        mlx_sys::mlx_vector_array_append_value(inputs, x.as_ptr());
        mlx_sys::mlx_vector_array_append_value(inputs, alpha_flat.as_ptr());
        mlx_sys::mlx_vector_array_append_value(inputs, inv_beta_flat.as_ptr());

        let mut outputs = mlx_sys::mlx_vector_array_new();
        let ret = mlx_sys::mlx_fast_metal_kernel_apply(
            &mut outputs, kernel.kernel, inputs, config, stream);

        if ret != 0 {
            mlx_sys::mlx_fast_metal_kernel_config_free(config);
            mlx_sys::mlx_vector_array_free(inputs);
            mlx_sys::mlx_vector_array_free(outputs);
            mlx_sys::mlx_stream_free(stream);
            return Err(Exception::custom("fused_snake_beta Metal kernel execution failed"));
        }

        let mut result = mlx_sys::mlx_array_new();
        mlx_sys::mlx_vector_array_get(&mut result, outputs, 0);

        mlx_sys::mlx_fast_metal_kernel_config_free(config);
        mlx_sys::mlx_vector_array_free(inputs);
        mlx_sys::mlx_vector_array_free(outputs);
        mlx_sys::mlx_stream_free(stream);

        Ok(Array::from_ptr(result))
    }
}

/// Compatibility wrapper computing `inv_beta` on the fly if caller passes `beta_exp`.
pub fn fused_snake_beta(x: &Array, alpha_exp: &Array, beta_exp: &Array) -> Result<Array, Exception> {
    let inv_beta = beta_exp.add(mlx_rs::array!(1e-9f32))?.reciprocal()?;
    fused_snake_beta_inv(x, alpha_exp, &inv_beta)
}

/// Fused residual addition + RmsNorm using `simd_sum` Metal kernel (1 TG barrier).
pub fn fused_residual_rmsnorm(
    x: &Array,
    residual: &Array,
    weight: &Array,
) -> Result<(Array, Array), Exception> {
    mlx_rs_core::fused_residual_rmsnorm(x, residual, weight, 1e-6)
}
