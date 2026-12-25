//! The `k` largest values of each row as indices, on mlx-serve's radix-select launch (`topk.metal`; MIT, see
//! `src/kernels/`): ascending index order, ties to the lower index, one threadgroup a row. It keeps the choice of
//! compressed rows on the GPU, where the host sort made every index-source layer wait for the scores.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

/// Threads a threadgroup (the picks are the same at any width).
const TG: i32 = 1024;

pub struct TopK {
    kernel: MetalKernel,
}

impl TopK {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self { kernel: MetalKernel::new("dsv41_topk", &["x"], &["out"], include_str!("kernels/topk.metal"), include_str!("kernels/topk_header.metal"))? })
    }

    /// `x` [rows, n] with n >= k: [rows, k] int32.
    pub fn rows(&self, x: &Array, k: i32) -> Result<Array, Exception> {
        let (rows, n) = (x.shape()[0], x.shape()[1]);
        if k < 1 || k > n {
            return Err(Exception::custom(format!("top-{k} of {n} values")));
        }
        let out = self.kernel.apply(
            &[&x.as_dtype(Dtype::Float32)?],
            &Launch { outputs: &[(&[rows, k], Dtype::Int32)], grid: [TG, rows, 1], threadgroup: [TG, 1, 1], ints: &[("TG", TG), ("K", k)], dtypes: &[], bools: &[] },
        )?;
        Ok(out[0].clone())
    }
}
