//! Custom Metal 4 kernel runner (`mlx_fast_metal_kernel`) and compiled kernel bundle for Qwen4-35B-A3B.

use std::ffi::CString;
use std::sync::OnceLock;

use mlx_rs::{error::Exception, Array, Dtype, Stream};

/// Thin RAII wrapper around MLX's `mlx_fast_metal_kernel`.
pub struct MetalKernel {
    ptr: mlx_sys::mlx_fast_metal_kernel,
    name: String,
}

unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

/// Launch configuration for a [`MetalKernel`].
pub struct Launch<'a> {
    pub outputs: &'a [(&'a [i32], Dtype)],
    pub grid: [i32; 3],
    pub threadgroup: [i32; 3],
    pub ints: &'a [(&'a str, i32)],
    pub dtypes: &'a [(&'a str, Dtype)],
    pub bools: &'a [(&'a str, bool)],
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("no NUL in Metal kernel text")
}

impl MetalKernel {
    pub fn new(
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        source: &str,
        header: &str,
    ) -> Result<Self, Exception> {
        let (cname, csrc, chead) = (cstr(name), cstr(source), cstr(header));
        let ins: Vec<CString> = inputs.iter().map(|s| cstr(s)).collect();
        let outs: Vec<CString> = outputs.iter().map(|s| cstr(s)).collect();
        let in_ptrs: Vec<*const std::os::raw::c_char> = ins.iter().map(|s| s.as_ptr()).collect();
        let out_ptrs: Vec<*const std::os::raw::c_char> = outs.iter().map(|s| s.as_ptr()).collect();
        unsafe {
            let iv = mlx_sys::mlx_vector_string_new_data(in_ptrs.as_ptr() as *mut _, in_ptrs.len());
            let ov =
                mlx_sys::mlx_vector_string_new_data(out_ptrs.as_ptr() as *mut _, out_ptrs.len());
            let ptr = mlx_sys::mlx_fast_metal_kernel_new(
                cname.as_ptr(),
                iv,
                ov,
                csrc.as_ptr(),
                chead.as_ptr(),
                true,
                false,
            );
            mlx_sys::mlx_vector_string_free(iv);
            mlx_sys::mlx_vector_string_free(ov);
            if ptr.ctx.is_null() {
                return Err(Exception::custom(format!(
                    "metal kernel {name} creation failed"
                )));
            }
            Ok(Self {
                ptr,
                name: name.to_string(),
            })
        }
    }

    pub fn apply(&self, inputs: &[&Array], launch: &Launch) -> Result<Vec<Array>, Exception> {
        let stream = Stream::default();
        unsafe {
            let cfg = mlx_sys::mlx_fast_metal_kernel_config_new();
            let mut status = 0;
            for (shape, dtype) in launch.outputs {
                status |= mlx_sys::mlx_fast_metal_kernel_config_add_output_arg(
                    cfg,
                    shape.as_ptr(),
                    shape.len(),
                    (*dtype).into(),
                );
            }
            status |= mlx_sys::mlx_fast_metal_kernel_config_set_grid(
                cfg,
                launch.grid[0],
                launch.grid[1],
                launch.grid[2],
            );
            status |= mlx_sys::mlx_fast_metal_kernel_config_set_thread_group(
                cfg,
                launch.threadgroup[0],
                launch.threadgroup[1],
                launch.threadgroup[2],
            );
            for (name, v) in launch.ints {
                let n = cstr(name);
                status |= mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                    cfg,
                    n.as_ptr(),
                    *v,
                );
            }
            for (name, d) in launch.dtypes {
                let n = cstr(name);
                status |= mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                    cfg,
                    n.as_ptr(),
                    (*d).into(),
                );
            }
            for (name, b) in launch.bools {
                let n = cstr(name);
                status |= mlx_sys::mlx_fast_metal_kernel_config_add_template_arg_bool(
                    cfg,
                    n.as_ptr(),
                    *b,
                );
            }
            let raw: Vec<mlx_sys::mlx_array> = inputs.iter().map(|a| a.as_ptr()).collect();
            let iv = mlx_sys::mlx_vector_array_new_data(raw.as_ptr(), raw.len());
            let mut ov = mlx_sys::mlx_vector_array_new();
            if status == 0 {
                status = mlx_sys::mlx_fast_metal_kernel_apply(
                    &mut ov,
                    self.ptr,
                    iv,
                    cfg,
                    stream.as_ptr(),
                );
            }
            let mut outs = Vec::new();
            if status == 0 {
                for i in 0..launch.outputs.len() {
                    let mut a = mlx_sys::mlx_array_new();
                    if mlx_sys::mlx_vector_array_get(&mut a, ov, i) != 0 {
                        mlx_sys::mlx_array_free(a);
                        status = 1;
                        break;
                    }
                    outs.push(Array::from_ptr(a));
                }
            }
            mlx_sys::mlx_vector_array_free(iv);
            mlx_sys::mlx_vector_array_free(ov);
            mlx_sys::mlx_fast_metal_kernel_config_free(cfg);
            if status != 0 {
                return Err(Exception::custom(format!(
                    "metal kernel {} launch failed",
                    self.name
                )));
            }
            Ok(outs)
        }
    }
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_fast_metal_kernel_free(self.ptr) };
    }
}

const METAL_SIMD_HDR: &str = "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n";
const METAL_SIMD_MAT_HDR: &str =
    "#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";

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
