use anyhow::{Context, Result};
use mlx_rs::{fast, nn, ops, Array, Dtype};
use std::{collections::HashMap, path::Path};

const BN_EPS: f32 = 1e-5;

pub(crate) struct Weights(HashMap<String, Array>);

impl Weights {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("model.safetensors");
        Ok(Self(
            Array::load_safetensors(&path)
                .with_context(|| format!("loading {}", path.display()))?,
        ))
    }

    pub fn contains(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn take(&mut self, key: &str) -> Result<Array> {
        self.0
            .remove(key)
            .with_context(|| format!("missing PP-OCRv6 tensor {key}"))
    }

    pub fn take_f32(&mut self, key: &str) -> Result<Array> {
        Ok(self.take(key)?.as_dtype(Dtype::Float32)?)
    }

    pub fn remaining(&self) -> usize {
        self.0.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Activation {
    None,
    Relu,
    Gelu,
    Silu,
}

impl Activation {
    pub fn from_name(name: Option<&str>) -> Result<Self> {
        match name {
            None | Some("none") | Some("identity") => Ok(Self::None),
            Some("relu") => Ok(Self::Relu),
            Some("gelu") => Ok(Self::Gelu),
            Some("silu") | Some("swish") => Ok(Self::Silu),
            Some(other) => anyhow::bail!("unsupported activation: {other}"),
        }
    }

    pub fn apply(self, x: &Array) -> Result<Array> {
        Ok(match self {
            Self::None => x.clone(),
            Self::Relu => nn::relu(x)?,
            Self::Gelu => nn::gelu(x)?,
            Self::Silu => nn::silu(x)?,
        })
    }
}

/// Exact PyTorch `nn.Hardsigmoid`: `clip(x / 6 + 0.5, 0, 1)`.
pub(crate) fn hardsigmoid(x: &Array) -> Result<Array> {
    let scaled = x
        .multiply(Array::from_f32(1.0 / 6.0))?
        .add(Array::from_f32(0.5))?;
    Ok(ops::clip(&scaled, (0.0f32, 1.0f32))?)
}

/// NHWC Conv2d with optional fused BatchNorm and activation.
pub(crate) struct Conv2d {
    /// Weight in MLX NHWC layout: `[C_out, kH, kW, C_in / groups]`.
    weight: Array,
    /// Optional bias `[1, 1, 1, C_out]`.
    bias: Option<Array>,
    stride: (i32, i32),
    padding: (i32, i32),
    groups: i32,
    act: Activation,
    lab: Option<(Array, Array)>,
}

impl Conv2d {
    /// Load plain `nn.Conv2d` (`{prefix}.weight`, optional `{prefix}.bias`).
    pub fn load_plain(
        w: &mut Weights,
        prefix: &str,
        stride: (i32, i32),
        padding: (i32, i32),
        groups: i32,
        has_bias: bool,
        act: Activation,
    ) -> Result<Self> {
        let weight_oihw = w.take_f32(&format!("{prefix}.weight"))?;
        let weight = weight_oihw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        let bias = if has_bias {
            let b = w.take_f32(&format!("{prefix}.bias"))?;
            let c = b.shape()[0];
            Some(b.reshape(&[1, 1, 1, c])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
            act,
            lab: None,
        })
    }

    /// Load `Conv2d + BatchNorm2d` and algebraically fold BN into `(weight, bias)`.
    pub fn load_bn_fused(
        w: &mut Weights,
        prefix: &str,
        conv_sub: &str,
        bn_sub: &str,
        stride: (i32, i32),
        padding: (i32, i32),
        groups: i32,
        act: Activation,
    ) -> Result<Self> {
        let conv_prefix = format!("{prefix}.{conv_sub}");
        let bn_prefix = format!("{prefix}.{bn_sub}");
        let weight_oihw = w.take_f32(&format!("{conv_prefix}.weight"))?;
        let conv_bias = if w.contains(&format!("{conv_prefix}.bias")) {
            Some(w.take_f32(&format!("{conv_prefix}.bias"))?)
        } else {
            None
        };

        let gamma = w.take_f32(&format!("{bn_prefix}.weight"))?;
        let beta = w.take_f32(&format!("{bn_prefix}.bias"))?;
        let mean = w.take_f32(&format!("{bn_prefix}.running_mean"))?;
        let var = w.take_f32(&format!("{bn_prefix}.running_var"))?;
        let _ = w.take(&format!("{bn_prefix}.num_batches_tracked"));

        let c_out = gamma.shape()[0];
        let inv_std = ops::rsqrt(&var.add(Array::from_f32(BN_EPS))?)?;
        let scale = gamma.multiply(&inv_std)?;

        let fused_w_oihw = weight_oihw.multiply(&scale.reshape(&[c_out, 1, 1, 1])?)?;
        let weight = fused_w_oihw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        let b_base = match conv_bias {
            Some(cb) => cb.subtract(&mean)?,
            None => mean.negative()?,
        };
        let fused_b = b_base.multiply(&scale)?.add(&beta)?;
        let bias = Some(fused_b.reshape(&[1, 1, 1, c_out])?);

        let lab = if w.contains(&format!("{prefix}.lab.scale")) {
            let ls = w.take_f32(&format!("{prefix}.lab.scale"))?;
            let lb = w.take_f32(&format!("{prefix}.lab.bias"))?;
            Some((ls, lb))
        } else {
            None
        };

        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            groups,
            act,
            lab,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let mut y = ops::conv2d(x, &self.weight, self.stride, self.padding, (1, 1), self.groups)?;
        if let Some(ref b) = self.bias {
            y = y.add(b)?;
        }
        y = self.act.apply(&y)?;
        if let Some((ref s, ref b)) = self.lab {
            y = y.multiply(s)?.add(b)?;
        }
        Ok(y)
    }
}

/// NHWC ConvTranspose2d with optional fused BatchNorm and activation.
pub(crate) struct ConvTranspose2d {
    /// Weight in MLX layout: `[C_out, kH, kW, C_in]`.
    weight: Array,
    /// Optional bias `[1, 1, 1, C_out]`.
    bias: Option<Array>,
    stride: (i32, i32),
    act: Activation,
}

impl ConvTranspose2d {
    /// Load plain PyTorch `nn.ConvTranspose2d` (weight shape `[C_in, C_out, kH, kW]`).
    pub fn load_plain(
        w: &mut Weights,
        prefix: &str,
        stride: (i32, i32),
        has_bias: bool,
        act: Activation,
    ) -> Result<Self> {
        let weight_iohw = w.take_f32(&format!("{prefix}.weight"))?;
        let weight = weight_iohw.transpose_axes(&[1, 2, 3, 0])?.contiguous()?;
        let bias = if has_bias {
            let b = w.take_f32(&format!("{prefix}.bias"))?;
            let c = b.shape()[0];
            Some(b.reshape(&[1, 1, 1, c])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            act,
        })
    }

    /// Load `ConvTranspose2d + BatchNorm2d` and fold BN algebraically.
    pub fn load_bn_fused(
        w: &mut Weights,
        prefix: &str,
        conv_sub: &str,
        bn_sub: &str,
        stride: (i32, i32),
        act: Activation,
    ) -> Result<Self> {
        let conv_prefix = format!("{prefix}.{conv_sub}");
        let bn_prefix = format!("{prefix}.{bn_sub}");
        let weight_iohw = w.take_f32(&format!("{conv_prefix}.weight"))?;
        let conv_bias = if w.contains(&format!("{conv_prefix}.bias")) {
            Some(w.take_f32(&format!("{conv_prefix}.bias"))?)
        } else {
            None
        };

        let gamma = w.take_f32(&format!("{bn_prefix}.weight"))?;
        let beta = w.take_f32(&format!("{bn_prefix}.bias"))?;
        let mean = w.take_f32(&format!("{bn_prefix}.running_mean"))?;
        let var = w.take_f32(&format!("{bn_prefix}.running_var"))?;
        let _ = w.take(&format!("{bn_prefix}.num_batches_tracked"));

        let c_out = gamma.shape()[0];
        let inv_std = ops::rsqrt(&var.add(Array::from_f32(BN_EPS))?)?;
        let scale = gamma.multiply(&inv_std)?;

        // ConvTranspose2d PyTorch layout is [C_in, C_out, kH, kW].
        let fused_w_iohw = weight_iohw.multiply(&scale.reshape(&[1, c_out, 1, 1])?)?;
        let weight = fused_w_iohw.transpose_axes(&[1, 2, 3, 0])?.contiguous()?;
        let b_base = match conv_bias {
            Some(cb) => cb.subtract(&mean)?,
            None => mean.negative()?,
        };
        let fused_b = b_base.multiply(&scale)?.add(&beta)?;
        let bias = Some(fused_b.reshape(&[1, 1, 1, c_out])?);

        Ok(Self {
            weight,
            bias,
            stride,
            act,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let mut y = ops::conv_transpose2d(
            x,
            &self.weight,
            self.stride,
            (0, 0),
            (1, 1),
            (0, 0),
            1,
        )?;
        if let Some(ref b) = self.bias {
            y = y.add(b)?;
        }
        self.act.apply(&y)
    }
}

pub(crate) struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    pub fn load(w: &mut Weights, prefix: &str, has_bias: bool) -> Result<Self> {
        let weight_t = w.take_f32(&format!("{prefix}.weight"))?.t().contiguous()?;
        let bias = if has_bias && w.contains(&format!("{prefix}.bias")) {
            Some(w.take_f32(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self { weight_t, bias })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(match &self.bias {
            Some(b) => ops::addmm(b, x, &self.weight_t, None, None)?,
            None => ops::matmul(x, &self.weight_t)?,
        })
    }
}

pub(crate) struct LayerNorm {
    weight: Array,
    bias: Array,
    eps: f32,
}

impl LayerNorm {
    pub fn load(w: &mut Weights, prefix: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: w.take_f32(&format!("{prefix}.weight"))?,
            bias: w.take_f32(&format!("{prefix}.bias"))?,
            eps,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::layer_norm(x, Some(&self.weight), Some(&self.bias), self.eps)?)
    }
}
