//! A group of MLX processes on several Macs, joined over Thunderbolt RDMA (MLX's JACCL backend),
//! backed by shared `ominix-ops::dist::Group` with DS4F's `DSV41_SUM_CHECK` / `DSV41_FAKE_SUM` hooks.

use mlx_rs::{error::Exception, Array};

pub struct Group(ominix_ops::dist::Group);

impl Group {
    /// Join the group over the named backend ("jaccl" for Thunderbolt RDMA, "ring" for TCP).
    pub fn init(backend: &str) -> Result<Self, Exception> {
        Ok(Self(ominix_ops::dist::Group::init(backend)?))
    }

    pub fn rank(&self) -> i32 {
        self.0.rank()
    }

    pub fn size(&self) -> i32 {
        self.0.size()
    }

    /// Element-wise sum of `x` over all ranks; every rank gets the same result.
    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        self.0.all_sum(x)
    }

    /// `all_sum`, and with `DSV41_SUM_CHECK=1` its check (see `CHECKS`).
    pub fn sum(&self, x: &Array) -> Result<Array, Exception> {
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
        self.0.all_gather(x)
    }
}

thread_local! {
    static CHECKS: std::cell::RefCell<Vec<Array>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The counts `Group::sum` left since the last call.
pub fn take_checks() -> Vec<Array> {
    CHECKS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

fn sum_check() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("DSV41_SUM_CHECK").is_ok())
}
