//! PPLCNetV4 unified MetaFormer-style lightweight backbone shared by PP-OCRv6 det and rec.

use anyhow::{ensure, Result};
use mlx_rs::{
    nn,
    ops::{self, indexing::IndexOp},
    Array,
};
use serde::Deserialize;

use crate::weights::{hardsigmoid, Activation, Conv2d, Weights};

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum StrideSpec {
    Single(i32),
    Pair([i32; 2]),
}

impl StrideSpec {
    pub fn as_pair(&self) -> (i32, i32) {
        match *self {
            Self::Single(s) => (s, s),
            Self::Pair([sh, sw]) => (sh, sw),
        }
    }

    pub fn is_unit(&self) -> bool {
        self.as_pair() == (1, 1)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BlockSpec {
    pub kernel_size: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub stride: StrideSpec,
    pub use_se: bool,
}

impl<'de> Deserialize<'de> for BlockSpec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw(i32, i32, i32, StrideSpec, bool);
        let Raw(kernel_size, in_channels, out_channels, stride, use_se) =
            Raw::deserialize(deserializer)?;
        Ok(Self {
            kernel_size,
            in_channels,
            out_channels,
            stride,
            use_se,
        })
    }
}

fn default_stem_strides() -> Vec<StrideSpec> {
    vec![
        StrideSpec::Single(2),
        StrideSpec::Single(1),
        StrideSpec::Single(1),
        StrideSpec::Single(2),
        StrideSpec::Single(1),
    ]
}

fn default_stem_type() -> String {
    "large".to_string()
}

fn default_hidden_act() -> String {
    "relu".to_string()
}

fn default_reduction() -> i32 {
    4
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct BackboneConfig {
    pub model_type: String,
    #[allow(dead_code)]
    pub stem_channels: Vec<i32>,
    #[serde(default = "default_stem_type")]
    pub stem_type: String,
    #[serde(default = "default_stem_strides")]
    pub stem_strides: Vec<StrideSpec>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_reduction")]
    #[allow(dead_code)]
    pub reduction: i32,
    pub block_configs: Vec<Vec<BlockSpec>>,
}

impl BackboneConfig {
    pub fn stage_out_channels(&self) -> Vec<i32> {
        self.block_configs
            .iter()
            .map(|stage| stage.last().expect("non-empty stage").out_channels)
            .collect()
    }
}

enum Stem {
    Large {
        stem1: Conv2d,
        stem2a: Conv2d,
        stem2b: Conv2d,
        stem3: Conv2d,
        stem4: Conv2d,
    },
    Small {
        conv1: Conv2d,
        conv2: Conv2d,
    },
}

impl Stem {
    fn load(w: &mut Weights, prefix: &str, cfg: &BackboneConfig) -> Result<Self> {
        if cfg.stem_type == "large" {
            let act = Activation::from_name(Some(&cfg.hidden_act))?;
            ensure!(cfg.stem_strides.len() >= 5, "large stem requires 5 strides");
            let s = &cfg.stem_strides;
            Ok(Self::Large {
                stem1: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.stem1"),
                    "convolution",
                    "normalization",
                    s[0].as_pair(),
                    (1, 1),
                    1,
                    act,
                )?,
                stem2a: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.stem2a"),
                    "convolution",
                    "normalization",
                    s[1].as_pair(),
                    (0, 0),
                    1,
                    act,
                )?,
                stem2b: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.stem2b"),
                    "convolution",
                    "normalization",
                    s[2].as_pair(),
                    (0, 0),
                    1,
                    act,
                )?,
                stem3: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.stem3"),
                    "convolution",
                    "normalization",
                    s[3].as_pair(),
                    (1, 1),
                    1,
                    act,
                )?,
                stem4: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.stem4"),
                    "convolution",
                    "normalization",
                    s[4].as_pair(),
                    (0, 0),
                    1,
                    act,
                )?,
            })
        } else {
            Ok(Self::Small {
                conv1: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.conv1"),
                    "convolution",
                    "normalization",
                    (2, 2),
                    (1, 1),
                    1,
                    Activation::Gelu,
                )?,
                conv2: Conv2d::load_bn_fused(
                    w,
                    &format!("{prefix}.conv2"),
                    "convolution",
                    "normalization",
                    (2, 2),
                    (1, 1),
                    1,
                    Activation::None,
                )?,
            })
        }
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Large {
                stem1,
                stem2a,
                stem2b,
                stem3,
                stem4,
            } => {
                // embedding = stem1(x)
                let emb = stem1.forward(x)?;
                // F.pad(embedding, (0, 1, 0, 1)) -> pad bottom=1, right=1 in NHWC
                let emb_pad = pad_bottom_right_1(&emb)?;
                let s2a = stem2a.forward(&emb_pad)?;
                let s2a_pad = pad_bottom_right_1(&s2a)?;
                let s2b = stem2b.forward(&s2a_pad)?;
                // MaxPool2d(kernel_size=2, stride=1, ceil_mode=True) on emb_pad [N, H+1, W+1, C]
                let pooled = max_pool2x2_stride1(&emb_pad)?;
                let cat = ops::concatenate_axis(&[&pooled, &s2b], 3)?;
                let h = stem3.forward(&cat)?;
                stem4.forward(&h)
            }
            Self::Small { conv1, conv2 } => {
                let h = conv1.forward(x)?;
                conv2.forward(&h)
            }
        }
    }
}

/// Zero-pad NHWC tensor by `(0, 1)` on H and `(0, 1)` on W (exact match to PyTorch `F.pad(x, (0, 1, 0, 1))`).
fn pad_bottom_right_1(x: &Array) -> Result<Array> {
    Ok(ops::pad(
        x,
        &[(0, 0), (0, 1), (0, 1), (0, 0)][..],
        Array::from_f32(0.0),
        None,
    )?)
}

/// Exact 2x2 stride-1 max pooling on NHWC `[N, H, W, C]` -> `[N, H-1, W-1, C]`.
fn max_pool2x2_stride1(x: &Array) -> Result<Array> {
    let sh = x.shape();
    let (h, w) = (sh[1], sh[2]);
    let tl = x.index((.., ..h - 1, ..w - 1, ..));
    let tr = x.index((.., ..h - 1, 1..w, ..));
    let bl = x.index((.., 1..h, ..w - 1, ..));
    let br = x.index((.., 1..h, 1..w, ..));
    let top = ops::maximum(&tl, &tr)?;
    let bot = ops::maximum(&bl, &br)?;
    Ok(ops::maximum(&top, &bot)?)
}

struct SqueezeExcitation {
    conv0: Conv2d,
    conv2: Conv2d,
}

impl SqueezeExcitation {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv0: Conv2d::load_plain(
                w,
                &format!("{prefix}.convolutions.0"),
                (1, 1),
                (0, 0),
                1,
                true,
                Activation::Relu,
            )?,
            conv2: Conv2d::load_plain(
                w,
                &format!("{prefix}.convolutions.2"),
                (1, 1),
                (0, 0),
                1,
                true,
                Activation::None,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let pooled = x.mean_axes(&[1, 2], true)?;
        let h = self.conv0.forward(&pooled)?;
        let h = self.conv2.forward(&h)?;
        let gate = hardsigmoid(&h)?;
        Ok(x.multiply(&gate)?)
    }
}

struct DepthwiseSeparableLayer {
    has_residual: bool,
    token_conv: Conv2d,
    se: Option<SqueezeExcitation>,
    channel_conv1: Conv2d,
    channel_conv2: Conv2d,
}

impl DepthwiseSeparableLayer {
    fn load(w: &mut Weights, prefix: &str, spec: &BlockSpec) -> Result<Self> {
        let has_residual = spec.in_channels == spec.out_channels && spec.stride.is_unit();
        let use_rep_dw = has_residual;
        let pad = spec.kernel_size / 2;
        let stride = spec.stride.as_pair();

        let token_conv = if use_rep_dw {
            Conv2d::load_plain(
                w,
                &format!("{prefix}.token_conv"),
                stride,
                (pad, pad),
                spec.in_channels,
                true,
                Activation::None,
            )?
        } else {
            let conv_pad = (spec.kernel_size - 1) / 2;
            Conv2d::load_bn_fused(
                w,
                &format!("{prefix}.token_conv"),
                "convolution",
                "normalization",
                stride,
                (conv_pad, conv_pad),
                spec.in_channels,
                Activation::None,
            )?
        };

        let se = if spec.use_se {
            Some(SqueezeExcitation::load(
                w,
                &format!("{prefix}.token_squeeze_excitation"),
            )?)
        } else {
            None
        };

        let channel_conv1 = Conv2d::load_bn_fused(
            w,
            &format!("{prefix}.channel_conv1"),
            "convolution",
            "normalization",
            (1, 1),
            (0, 0),
            1,
            Activation::None,
        )?;
        let channel_conv2 = Conv2d::load_bn_fused(
            w,
            &format!("{prefix}.channel_conv2"),
            "convolution",
            "normalization",
            (1, 1),
            (0, 0),
            1,
            Activation::None,
        )?;

        Ok(Self {
            has_residual,
            token_conv,
            se,
            channel_conv1,
            channel_conv2,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.token_conv.forward(x)?;
        if let Some(ref se) = self.se {
            h = se.forward(&h)?;
        }
        let residual = h.clone();
        let h = self.channel_conv1.forward(&h)?;
        let h = nn::gelu(&h)?;
        let h = self.channel_conv2.forward(&h)?;
        if self.has_residual {
            Ok(residual.add(&h)?)
        } else {
            Ok(h)
        }
    }
}

pub(crate) struct PPLCNetV4Backbone {
    stem: Stem,
    stages: Vec<Vec<DepthwiseSeparableLayer>>,
}

impl PPLCNetV4Backbone {
    pub fn load(w: &mut Weights, prefix: &str, cfg: &BackboneConfig) -> Result<Self> {
        ensure!(
            cfg.model_type == "pp_lcnet_v4",
            "expected backbone model_type pp_lcnet_v4, got {}",
            cfg.model_type
        );
        let stem = Stem::load(w, &format!("{prefix}.encoder.convolution"), cfg)?;
        let mut stages = Vec::with_capacity(cfg.block_configs.len());
        for (stage_idx, stage_specs) in cfg.block_configs.iter().enumerate() {
            let mut layers = Vec::with_capacity(stage_specs.len());
            for (blk_idx, spec) in stage_specs.iter().enumerate() {
                let p = format!("{prefix}.encoder.blocks.{stage_idx}.blocks.{blk_idx}");
                layers.push(DepthwiseSeparableLayer::load(w, &p, spec)?);
            }
            stages.push(layers);
        }
        Ok(Self { stem, stages })
    }

    /// Run stem and all 4 stages; returns the 4 stage output feature maps in NHWC.
    pub fn forward_stages(&self, pixels_nhwc: &Array) -> Result<Vec<Array>> {
        let mut h = self.stem.forward(pixels_nhwc)?;
        let mut outs = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            for layer in stage {
                h = layer.forward(&h)?;
            }
            outs.push(h.clone());
        }
        Ok(outs)
    }
}
