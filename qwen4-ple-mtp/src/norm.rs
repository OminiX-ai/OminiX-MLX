//! Qwen4 zero-centered RMSNorm (both ungrouped and grouped variants).
//!
//! Matches `Qwen4MoeTextRMSNorm` (HuggingFace `transformers`) and `Qwen4ExpRMSNorm` (oMLX):
//! weights are stored centered at zero and applied as `(1.0 + weight.float())` in fp32
//! before casting back to the input activation dtype.

use mlx_rs::{
    error::Exception,
    ops::rsqrt,
    Array, Dtype,
};

use crate::error::{Error, Result};

/// Zero-centered RMSNorm with optional per-group normalization.
///
/// - When `group_size` is `None`: normalizes over the entire last dimension `dim`.
/// - When `group_size` is `Some(g)`: reshapes `[..., dim]` to `[..., dim / g, g]`,
///   normalizes each group of width `g` independently, multiplies by `(1.0 + weight)`
///   per element, and flattens back to `[..., dim]`.
///   Used by `norm_key`, `norm_query`, `norm_conv`, and `hc_norm` (`g = hidden_size`,
///   `dim = hc_count * hidden_size`).
#[derive(Debug, Clone)]
pub struct Qwen4RmsNorm {
    pub weight: Array,
    pub group_size: Option<usize>,
    pub eps: f32,
}

impl Qwen4RmsNorm {
    /// Construct from an existing zero-centered weight tensor of shape `[dim]`.
    pub fn from_weight(weight: Array, group_size: Option<usize>, eps: f32) -> Result<Self> {
        if weight.ndim() != 1 {
            return Err(Error::Config(format!(
                "Qwen4RmsNorm weight must be 1D, got shape {:?}",
                weight.shape()
            )));
        }
        let dim = weight.shape()[0] as usize;
        if let Some(g) = group_size {
            if g == 0 || dim % g != 0 {
                return Err(Error::Config(format!(
                    "Qwen4RmsNorm dim ({dim}) must be divisible by group_size ({g})"
                )));
            }
        }
        Ok(Self {
            weight,
            group_size,
            eps,
        })
    }

    /// Initialize with all-zero weights (equivalent to identity scale `1.0`).
    pub fn zeros(dim: usize, group_size: Option<usize>, eps: f32) -> Result<Self> {
        let weight = Array::zeros::<f32>(&[dim as i32])?;
        Self::from_weight(weight, group_size, eps)
    }

    /// Forward pass in fp32, casting back to `x.dtype()`.
    pub fn forward(&self, x: &Array) -> std::result::Result<Array, Exception> {
        let orig_dtype = x.dtype();
        let orig_shape = x.shape().to_vec();
        let x_f32 = if orig_dtype == Dtype::Float32 {
            x.clone()
        } else {
            x.as_dtype(Dtype::Float32)?
        };
        let scale = self
            .weight
            .as_dtype(Dtype::Float32)?
            .add(Array::from_f32(1.0))?;
        let eps = Array::from_f32(self.eps);

        let out_f32 = match self.group_size {
            None => {
                let var = x_f32.square()?.mean_axes(&[-1], true)?;
                let inv_rms = rsqrt(&var.add(&eps)?)?;
                x_f32.multiply(&inv_rms)?.multiply(&scale)?
            }
            Some(g) => {
                let dim = *orig_shape.last().unwrap() as usize;
                let n_groups = (dim / g) as i32;
                let mut grouped_shape = orig_shape[..orig_shape.len() - 1].to_vec();
                grouped_shape.push(n_groups);
                grouped_shape.push(g as i32);

                let xg = x_f32.reshape(&grouped_shape)?;
                let var = xg.square()?.mean_axes(&[-1], true)?;
                let inv_rms = rsqrt(&var.add(&eps)?)?;
                let normed = xg.multiply(&inv_rms)?;
                let scale_g = scale.reshape(&[n_groups, g as i32])?;
                normed.multiply(&scale_g)?.reshape(&orig_shape)?
            }
        };

        if orig_dtype == Dtype::Float32 {
            Ok(out_f32)
        } else {
            out_f32.as_dtype(orig_dtype)
        }
    }
}
