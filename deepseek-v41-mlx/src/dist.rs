//! A group of MLX processes on several Macs, joined over Thunderbolt RDMA (MLX's JACCL backend).
//!
//! Every rank is started with `MLX_RANK`, `MLX_JACCL_COORDINATOR` (rank 0's `ip:port`) and
//! `MLX_IBV_DEVICES` (a JSON file with the RDMA device each rank uses towards each other rank).

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Stream};

pub struct Group {
    raw: mlx_sys::mlx_distributed_group,
}

// The handle is an owned pointer to an MLX group; MLX's group is safe to use from the thread that runs the graph.
unsafe impl Send for Group {}

impl Group {
    /// Join the group over the named backend ("jaccl" for Thunderbolt RDMA, "ring" for TCP).
    pub fn init(backend: &str) -> Result<Self, Exception> {
        let name = CString::new(backend).expect("backend has no NUL");
        let raw = unsafe { mlx_sys::mlx_distributed_init_backend(true, name.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(Exception::custom(format!("could not join the {backend} group")));
        }
        Ok(Self { raw })
    }

    pub fn rank(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_rank(self.raw) }
    }

    pub fn size(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_size(self.raw) }
    }

    /// Element-wise sum of `x` over all ranks; every rank gets the same result.
    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        // Collectives have no GPU implementation: they run on the CPU stream, between the GPU parts of the graph.
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_sum(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("all_sum failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }
}

thread_local! {
    /// `DSV41_SUM_CHECK=1`: one lazy count per sum of the values where `all_sum` differs from the ranks' parts added
    /// in JACCL's own fixed order (rank 0, then 1, 2, ...), gathered beside it. A sum is deterministic, so any count
    /// above zero means the sum read or wrote a buffer at the wrong time.
    static CHECKS: std::cell::RefCell<Vec<Array>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The counts `Group::sum` left since the last call (see `CHECKS`).
pub fn take_checks() -> Vec<Array> {
    CHECKS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

fn sum_check() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("DSV41_SUM_CHECK").is_ok())
}

impl Group {
    /// `all_sum`, and with `DSV41_SUM_CHECK=1` its check (see `CHECKS`).
    pub fn sum(&self, x: &Array) -> Result<Array, Exception> {
        // `DSV41_FAKE_SUM=1` (a timing lab, as mlx-serve's TP_FAKE_SUM): no exchange, this rank's part as the sum; the
        // values are wrong, the launches the same
        static FAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FAKE.get_or_init(|| std::env::var("DSV41_FAKE_SUM").is_ok()) {
            return Ok(x.clone());
        }
        let s = self.all_sum(x)?;
        if sum_check() {
            use mlx_rs::ops::indexing::IndexOp;
            let n = self.size();
            let mut shape = vec![n];
            shape.extend_from_slice(x.shape());
            let parts = self.all_gather(x)?.reshape(&shape)?;
            let mut acc = parts.index(0);
            for r in 1..n {
                acc = acc.add(parts.index(r))?.as_dtype(x.dtype())?;
            }
            let bad = s.ne(&acc)?.as_dtype(mlx_rs::Dtype::Int32)?.sum(None)?;
            CHECKS.with(|c| c.borrow_mut().push(bad));
        }
        Ok(s)
    }

    /// `x` [n, ...] of every rank stacked along the first axis in rank order: [size * n, ...] on every rank.
    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_gather(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("all_gather failed"));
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
