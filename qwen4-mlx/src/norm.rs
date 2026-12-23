//! Qwen4 normalization layers:
//!
//! - [`Qwen4RmsNorm`]: RMSNorm with optional per-group normalization (`group_size`)
//!   and support for Qwen4's zero-centered `(1.0 + weight)` parameterization.
//! - [`RmsNormGated`]: Gated RMSNorm used at the output of Gated DeltaNet layers
//!   (stores 1-centered `weight`, applies sigmoid or SiLU output gate).

use mlx_rs::{
    array,
    error::Exception,
    fast,
    macros::ModuleParameters,
    module::Param,
    nn,
    ops::rsqrt,
    Array, Dtype,
};

/// Output gate activation type for Gated DeltaNet's [`RmsNormGated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGateAct {
    Sigmoid,
    Silu,
}

impl OutputGateAct {
    /// Parse an activation string (`"sigmoid"` or `"silu"`).
    pub fn from_name(name: &str) -> Result<Self, Exception> {
        match name {
            "sigmoid" => Ok(Self::Sigmoid),
            "silu" => Ok(Self::Silu),
            other => Err(Exception::custom(format!(
                "Unsupported Qwen4 output gate activation: {other}"
            ))),
        }
    }
}

/// Qwen4 RMSNorm, optionally applied independently per `group_size` slice.
///
/// Internally `weight` ALWAYS stores the **effective multiplicative scale**
/// (i.e. `1.0 + raw_weight` already folded in when loaded from HuggingFace or
/// `mlx-vlm` checkpoints).
///
/// - When `group_size` is `None`: uses `mlx_rs::fast::rms_norm` directly.
/// - When `group_size` is `Some(g)` (used by 4-branch `hc_norm` and PLE norms):
///   reshapes `[..., num_groups * g]` to `[..., num_groups, g]`, computes RMS
///   normalization in `Float32` across the last axis `g`, flattens back, multiplies
///   by `weight`, and casts back to the input dtype — matching HuggingFace
///   `Qwen4MoeTextRMSNorm` exactly.
#[derive(Debug, Clone, ModuleParameters)]
pub struct Qwen4RmsNorm {
    #[param]
    pub weight: Param<Array>,
    pub group_size: Option<i32>,
    pub eps: f32,
}

impl Qwen4RmsNorm {
    /// Create a freshly initialized RMSNorm with effective scale = 1.0 (equivalent
    /// to zero-initialized raw weight in `1.0 + w` form).
    pub fn new(dim: i32, group_size: Option<i32>, eps: f32) -> Result<Self, Exception> {
        if let Some(g) = group_size {
            if g <= 0 || dim % g != 0 {
                return Err(Exception::custom(format!(
                    "Qwen4RmsNorm dim ({dim}) must be divisible by positive group_size ({g})"
                )));
            }
        }
        let weight = Array::ones::<f32>(&[dim])?;
        Ok(Self {
            weight: Param::new(weight),
            group_size,
            eps,
        })
    }

    /// Construct from a checkpoint weight tensor.
    ///
    /// Set `fold_one = true` when the checkpoint stores zero-centered `w`
    /// (HuggingFace BF16 `Qwen/Qwen4-35B-A3B` and `mlx-vlm` checkpoints such as
    /// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`), and `fold_one = false` if the
    /// checkpoint already pre-folded `1.0 + w`.
    pub fn from_weight(
        raw_weight: Array,
        group_size: Option<i32>,
        eps: f32,
        fold_one: bool,
    ) -> Result<Self, Exception> {
        let dim = raw_weight.shape()[0];
        if let Some(g) = group_size {
            if g <= 0 || dim % g != 0 {
                return Err(Exception::custom(format!(
                    "Qwen4RmsNorm dim ({dim}) must be divisible by positive group_size ({g})"
                )));
            }
        }
        let weight = if fold_one {
            let orig_dtype = raw_weight.dtype();
            raw_weight
                .as_dtype(Dtype::Float32)?
                .add(array!(1.0f32))?
                .as_dtype(orig_dtype)?
        } else {
            raw_weight
        };
        Ok(Self {
            weight: Param::new(weight),
            group_size,
            eps,
        })
    }

    /// Apply RMS normalization (per-vector or per-group) and multiplicative scaling.
    pub fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let input_dtype = x.dtype();
        match self.group_size {
            None => {
                if self.weight.as_ref().dtype() == input_dtype {
                    fast::rms_norm(x, self.weight.as_ref(), self.eps)
                } else {
                    let w = self.weight.as_ref().as_dtype(input_dtype)?;
                    fast::rms_norm(x, &w, self.eps)
                }
            }
            Some(g) => {
                let orig_shape = x.shape();
                let last_dim = *orig_shape.last().ok_or_else(|| {
                    Exception::custom("Qwen4RmsNorm requires at least a 1D tensor")
                })?;
                if last_dim % g != 0 {
                    return Err(Exception::custom(format!(
                        "Input last dim ({last_dim}) is not divisible by group_size ({g})"
                    )));
                }
                let num_groups = last_dim / g;

                // Fast Metal 4 fused grouped RMSNorm path for 3D [B, L, HC * D] with standard eps=1e-6
                if orig_shape.len() == 3
                    && (self.eps - 1e-6).abs() < 1e-9
                    && matches!(
                        input_dtype,
                        Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
                    )
                {
                    let b = orig_shape[0];
                    let l = orig_shape[1];
                    let bl = b * l;
                    if bl > 0 {
                        let w = self.weight.as_ref();
                        let kernels = crate::fastk::Qwen4Kernels::get();
                        let outs = kernels.hc_grouped_rms_norm.apply(
                            &[x, w],
                            &crate::fastk::Launch {
                                outputs: &[(&[b, l, last_dim], input_dtype)],
                                grid: [256 * num_groups, bl, 1],
                                threadgroup: [256, 1, 1],
                                ints: &[("HC", num_groups), ("D", g)],
                                dtypes: &[("T", input_dtype), ("W_T", w.dtype())],
                                bools: &[],
                            },
                        )?;
                        return Ok(outs.into_iter().next().unwrap());
                    }
                }

                let mut grouped_shape = Vec::with_capacity(orig_shape.len() + 1);
                grouped_shape.extend_from_slice(&orig_shape[..orig_shape.len() - 1]);
                grouped_shape.push(num_groups);
                grouped_shape.push(g);

                let x_f32 = x.reshape(&grouped_shape)?.as_dtype(Dtype::Float32)?;
                let variance = x_f32.square()?.mean_axes(&[-1], true)?;
                let inv_rms = rsqrt(&variance.add(array!(self.eps))?)?;
                let normed = x_f32.multiply(&inv_rms)?.reshape(orig_shape)?;
                let w_f32 = self.weight.as_ref().as_dtype(Dtype::Float32)?;
                normed.multiply(&w_f32)?.as_dtype(input_dtype)
            }
        }
    }
}

/// Gated RMSNorm used by Gated DeltaNet (`linear_attn.norm`).
///
/// Unlike [`Qwen4RmsNorm`], `linear_attn.norm.weight` in Qwen4 checkpoints is
/// already 1-centered (NOT `1.0 + w`). Computes:
/// `rms_norm(x, weight, eps) * act(gate.float32)` cast back to `x.dtype()`.
#[derive(Debug, Clone, ModuleParameters)]
pub struct RmsNormGated {
    #[param]
    pub weight: Param<Array>,
    pub eps: f32,
    pub activation: OutputGateAct,
}

impl RmsNormGated {
    pub fn new(dim: i32, eps: f32, activation: OutputGateAct) -> Result<Self, Exception> {
        let weight = Array::ones::<f32>(&[dim])?;
        Ok(Self {
            weight: Param::new(weight),
            eps,
            activation,
        })
    }

    pub fn from_weight(weight: Array, eps: f32, activation: OutputGateAct) -> Self {
        Self {
            weight: Param::new(weight),
            eps,
            activation,
        }
    }

    pub fn forward(&self, x: &Array, gate: &Array) -> Result<Array, Exception> {
        let input_dtype = x.dtype();
        let x_shape = x.shape();
        if x_shape.len() == 4
            && gate.shape() == x_shape
            && (self.eps - 1e-6).abs() < 1e-9
            && matches!(
                input_dtype,
                Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
            )
            && gate.dtype() == input_dtype
        {
            let b = x_shape[0];
            let l = x_shape[1];
            let h_v = x_shape[2];
            let d = x_shape[3];
            let flat = self.forward_from_packed_flat(x, gate, h_v * d, 0)?;
            return flat.reshape(&[b, l, h_v, d]);
        }

        let normed = if self.weight.as_ref().dtype() == input_dtype {
            fast::rms_norm(x, self.weight.as_ref(), self.eps)?
        } else {
            let w = self.weight.as_ref().as_dtype(input_dtype)?;
            fast::rms_norm(x, &w, self.eps)?
        };
        let gate_f32 = gate.as_dtype(Dtype::Float32)?;
        let act_gate = match self.activation {
            OutputGateAct::Sigmoid => nn::sigmoid(gate_f32)?,
            OutputGateAct::Silu => nn::silu(gate_f32)?,
        };
        normed
            .as_dtype(Dtype::Float32)?
            .multiply(&act_gate)?
            .as_dtype(input_dtype)
    }

    /// Zero-copy Metal 4 fused gated RMSNorm reading `z` directly from a packed projection
    /// tensor `z_src` (`[B, L, z_stride]` at offset `z_off`) and returning flat `[B, L, H_V * D]`.
    pub fn forward_from_packed_flat(
        &self,
        x: &Array,
        z_src: &Array,
        z_stride: i32,
        z_off: i32,
    ) -> Result<Array, Exception> {
        let input_dtype = x.dtype();
        let x_shape = x.shape();
        let b = x_shape[0];
        let l = x_shape[1];
        let h_v = x_shape[2];
        let d = x_shape[3];
        let use_silu = match self.activation {
            OutputGateAct::Sigmoid => 0,
            OutputGateAct::Silu => 1,
        };
        let w = self.weight.as_ref();
        let kernels = crate::fastk::Qwen4Kernels::get();
        let outs = kernels.gated_rms_norm.apply(
            &[x, z_src, w],
            &crate::fastk::Launch {
                outputs: &[(&[b, l, h_v * d], input_dtype)],
                grid: [32 * h_v, b * l, 1],
                threadgroup: [32, 1, 1],
                ints: &[
                    ("H_V", h_v),
                    ("D", d),
                    ("Z_STRIDE", z_stride),
                    ("Z_OFF", z_off),
                    ("USE_SILU", use_silu),
                ],
                dtypes: &[("T", input_dtype), ("W_T", w.dtype())],
                bools: &[],
            },
        )?;
        Ok(outs.into_iter().next().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_zero_centered_folds_one() {
        let _lock = crate::test_mlx_lock();
        // raw weight = 0.0 -> effective scale = 1.0
        // x = [3.0, 4.0] -> rms = sqrt(12.5)
        let x = Array::from_slice(&[3.0f32, 4.0], &[1, 2]);
        let raw_w = Array::from_slice(&[0.0f32, 0.5], &[2]);
        let norm = Qwen4RmsNorm::from_weight(raw_w, None, 0.0, true).unwrap();
        let y = norm.forward(&x).unwrap();
        let vals: Vec<f32> = y.as_slice::<f32>().to_vec();
        let rms = 12.5f32.sqrt();
        assert!((vals[0] - 3.0 / rms).abs() < 1e-4, "{vals:?}");
        assert!((vals[1] - 1.5 * 4.0 / rms).abs() < 1e-4, "{vals:?}");
    }

    #[test]
    fn grouped_rms_norm_normalizes_each_stream_independently() {
        let _lock = crate::test_mlx_lock();
        // 2 streams of dim 2: stream 0 = [3, 4] (rms=sqrt(12.5)), stream 1 = [6, 8] (rms=sqrt(50))
        // Both streams normalize to identical [3/sqrt(12.5), 4/sqrt(12.5)].
        let x = Array::from_slice(&[3.0f32, 4.0, 6.0, 8.0], &[1, 1, 4]);
        let norm = Qwen4RmsNorm::new(4, Some(2), 0.0).unwrap();
        let y = norm.forward(&x).unwrap();
        let vals: Vec<f32> = y.as_slice::<f32>().to_vec();
        let rms0 = 12.5f32.sqrt();
        assert!((vals[0] - 3.0 / rms0).abs() < 1e-5);
        assert!((vals[1] - 4.0 / rms0).abs() < 1e-5);
        assert!((vals[2] - 3.0 / rms0).abs() < 1e-5);
        assert!((vals[3] - 4.0 / rms0).abs() < 1e-5);
    }

    #[test]
    fn rms_norm_gated_sigmoid_vs_silu() {
        let _lock = crate::test_mlx_lock();
        let x = Array::from_slice(&[3.0f32, 4.0], &[1, 2]);
        let g = Array::from_slice(&[0.0f32, 0.0], &[1, 2]);
        let w = Array::from_slice(&[1.0f32, 1.0], &[2]);

        let norm_sig = RmsNormGated::from_weight(w.clone(), 0.0, OutputGateAct::Sigmoid);
        let y_sig = norm_sig.forward(&x, &g).unwrap();
        let vs: Vec<f32> = y_sig.as_slice::<f32>().to_vec();
        let rms = 12.5f32.sqrt();
        // sigmoid(0) = 0.5
        assert!((vs[0] - 0.5 * 3.0 / rms).abs() < 1e-5, "{vs:?}");
        assert!((vs[1] - 0.5 * 4.0 / rms).abs() < 1e-5, "{vs:?}");

        let norm_silu = RmsNormGated::from_weight(w, 0.0, OutputGateAct::Silu);
        let y_silu = norm_silu.forward(&x, &g).unwrap();
        let vl: Vec<f32> = y_silu.as_slice::<f32>().to_vec();
        // silu(0) = 0.0
        assert!(vl[0].abs() < 1e-6);
        assert!(vl[1].abs() < 1e-6);
    }
}
