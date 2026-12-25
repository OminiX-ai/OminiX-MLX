//! Zero-overhead RAII wrapper around MLX's custom Metal kernel API (`mlx_fast_metal_kernel`).
//!
//! Replaces duplicated `fastk.rs` copies across `deepseek-v41-mlx`, `glm53-mlx`,
//! `minimax-h3-mlx`, `mistral5-mlx`, `qwen4-mlx`, and `qwen-image21-mlx`.

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Dtype, Stream};

/// Compiled custom Metal kernel handle backed by `mlx_fast_metal_kernel`.
pub struct MetalKernel {
    ptr: mlx_sys::mlx_fast_metal_kernel,
    name: String,
}

// Kernel handles are immutable after creation and safe to share on GPU scheduler threads.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

/// Launch parameters for [`MetalKernel::apply`].
pub struct Launch<'a> {
    pub outputs: &'a [(&'a [i32], Dtype)],
    pub grid: [i32; 3],
    pub threadgroup: [i32; 3],
    pub ints: &'a [(&'a str, i32)],
    pub dtypes: &'a [(&'a str, Dtype)],
    pub bools: &'a [(&'a str, bool)],
}

fn cstr(s: &str) -> CString {
    CString::new(s).expect("no NUL byte in Metal kernel string")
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

    /// Launch this kernel lazily on the current task-local (or default) MLX stream.
    pub fn apply(&self, inputs: &[&Array], launch: &Launch) -> Result<Vec<Array>, Exception> {
        let stream = Stream::task_local_or_default();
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
                    "metal kernel {} failed to launch",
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
