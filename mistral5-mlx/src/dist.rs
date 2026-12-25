//! Distributed JACCL (Thunderbolt 5 RDMA) / Ring (TCP) collective wrapper.

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Stream};

pub struct Group {
    raw: mlx_sys::mlx_distributed_group,
}

unsafe impl Send for Group {}

impl Group {
    pub fn init(backend: &str) -> Result<Self, Exception> {
        let name = CString::new(backend).expect("backend has no NUL");
        let raw = unsafe { mlx_sys::mlx_distributed_init_backend(true, name.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(Exception::custom(format!(
                "failed to join distributed group ({backend})"
            )));
        }
        Ok(Self { raw })
    }

    pub fn init_if_distributed() -> Result<Option<Self>, Exception> {
        if std::env::var("MLX_RANK").is_err() {
            return Ok(None);
        }
        let backend =
            std::env::var("MISTRAL5_DIST_BACKEND").unwrap_or_else(|_| "jaccl".to_string());
        Ok(Some(Self::init(&backend)?))
    }

    pub fn rank(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_rank(self.raw) }
    }

    pub fn size(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_size(self.raw) }
    }

    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        static FAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FAKE.get_or_init(|| {
            std::env::var("MISTRAL5_FAKE_SUM")
                .map(|v| v == "1")
                .unwrap_or(false)
        }) {
            return Ok(x.clone());
        }
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status =
                mlx_sys::mlx_distributed_all_sum(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("distributed all_sum failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_gather(
                &mut res,
                x.as_ptr(),
                self.raw,
                stream.as_ptr(),
            );
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("distributed all_gather failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_distributed_group_free(self.raw) };
    }
}

pub fn maybe_all_sum(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_sum(&x),
        _ => Ok(x),
    }
}

pub fn maybe_all_gather(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_gather(&x),
        _ => Ok(x),
    }
}
