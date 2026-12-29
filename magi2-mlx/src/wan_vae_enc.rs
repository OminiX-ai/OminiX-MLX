//! Pure Rust OminiX-MLX implementation of the `Wan2.2_VAE` 3D video/image encoder
//! (`Wan2.2_VAE.pth` -> `wan22_vae_enc.safetensors`, 86 FP32 tensors, channels-last `[B, T, H, W, C]`).
//!
//! Matches `/Users/Shared/src/MAGI-2-ref/inference/model/vae2_2.py::Wan2_2_VAE.encode` verbatim:
//! - Spatial `patchify(x, patch_size=2)` with `(c, r, q)` channel order (`[B, T, H, W, 3]` -> `[B, T, H/2, W/2, 12]`)
//! - 4-frame causal chunking (chunk 0 = 1 frame, chunks 1.. = 4 frames) with `CACHE_T = 2` conv cache
//! - `Encoder3d(dim=160, z_dim=96, dim_mult=[1,2,4,4], num_res_blocks=2, temporal_downsample=[False, True, True])`
//! - `DownResidualBlock` with `AvgDown3D` shortcut + `ResidualBlock` + `Resample` (`downsample2d`/`downsample3d`)
//! - `AttentionBlock` (single-head 2D spatial attention per frame, `dim=640`, exact FP32 matmul softmax)
//! - `conv1(96 -> 96, 1x1x1)` -> `mu = out[..., ..48]` -> `(mu - mean) / std` -> `[48, T_lat, H_lat, W_lat]`.
//!
//! Also provides exact MAGI-2 I2V (`resizecrop` + Lanczos3) and R2V (`IMAGE_BUCKETS` + area resize)
//! image preprocessing helpers matching `pipeline.py` and `references.py`.

use std::collections::HashMap;
use std::path::Path;

use image::imageops::FilterType;
use mlx_rs::{
    error::Exception,
    nn::silu,
    ops::{concatenate_axis, conv2d, conv3d, indexing::IndexOp, maximum, softmax_axis, sqrt, zeros},
    Array, Dtype,
};

const WAN22_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];

const WAN22_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Reference image buckets (`(width, height)` multiples of 16) matching `references.py::IMAGE_BUCKETS`.
const IMAGE_BUCKETS: [(u32, u32); 13] = [
    (416, 960),
    (448, 864),
    (480, 832),
    (512, 768),
    (544, 704),
    (576, 672),
    (624, 624),
    (672, 576),
    (704, 544),
    (768, 512),
    (832, 480),
    (864, 448),
    (960, 416),
];

const CACHE_T: i32 = 2;

/// `F.normalize(x, dim=-1, eps=1e-12) * sqrt(dim) * gamma` matching `vae2_2.py::RMSNorm`.
struct WanRmsNorm {
    gamma: Array, // [C] f32
    scale: f32,
}

impl WanRmsNorm {
    fn load(w: &HashMap<String, Array>, key: &str) -> Result<Self, Exception> {
        let raw = w
            .get(key)
            .ok_or_else(|| Exception::custom(format!("missing {key}")))?
            .as_dtype(Dtype::Float32)?;
        let dim = raw.shape()[0];
        let gamma = raw.reshape(&[dim])?.contiguous()?;
        Ok(Self {
            gamma,
            scale: (dim as f32).sqrt(),
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let dt = x.dtype();
        let xf = x.as_dtype(Dtype::Float32)?;
        let l2 = maximum(
            &sqrt(&xf.square()?.sum_axis(-1, true)?)?,
            &Array::from_f32(1e-12),
        )?;
        let y = xf
            .divide(&l2)?
            .multiply(Array::from_f32(self.scale))?
            .multiply(&self.gamma)?;
        y.as_dtype(dt)
    }
}

struct CausalConv3d {
    weight: Array, // [C_out, KT, KH, KW, C_in]
    bias: Array,   // [C_out]
    left_pad_t: i32,
    pad_h: i32,
    pad_w: i32,
    stride_t: i32,
}

impl CausalConv3d {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        pad_t: i32,
        pad_h: i32,
        pad_w: i32,
        stride_t: i32,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let wk = format!("{prefix}.weight");
        let bk = format!("{prefix}.bias");
        let w_pt = w.get(&wk).ok_or_else(|| Exception::custom(format!("missing {wk}")))?;
        let b_pt = w.get(&bk).ok_or_else(|| Exception::custom(format!("missing {bk}")))?;
        // PyTorch [C_out, C_in, KT, KH, KW] -> MLX [C_out, KT, KH, KW, C_in]
        let weight = w_pt
            .transpose_axes(&[0, 2, 3, 4, 1])?
            .as_dtype(dtype)?
            .contiguous()?;
        let bias = b_pt.as_dtype(dtype)?.contiguous()?;
        Ok(Self {
            weight,
            bias,
            left_pad_t: 2 * pad_t,
            pad_h,
            pad_w,
            stride_t,
        })
    }

    fn forward(&self, x: &Array, cache_x: Option<&Array>) -> Result<Array, Exception> {
        // x: [B, T, H, W, C_in]
        let mut h = x.clone();
        let mut pad_left = self.left_pad_t;
        if pad_left > 0 {
            if let Some(cx) = cache_x {
                h = concatenate_axis(&[cx, &h], 1)?;
                pad_left -= cx.shape()[1];
            }
        }
        if pad_left > 0 {
            let sh = h.shape();
            let z = zeros::<f32>(&[sh[0], pad_left, sh[2], sh[3], sh[4]])?.as_dtype(h.dtype())?;
            h = concatenate_axis(&[&z, &h], 1)?;
        }
        let y = conv3d(
            &h,
            &self.weight,
            (self.stride_t, 1, 1),
            (0, self.pad_h, self.pad_w),
            (1, 1, 1),
            1,
        )?;
        y.add(&self.bias)
    }

    /// Forward with `CACHE_T = 2` causal frame cache update matching `vae2_2.py`.
    fn forward_cached(
        &self,
        x: &Array,
        feat_cache: &mut [Option<Array>],
        feat_idx: &mut usize,
    ) -> Result<Array, Exception> {
        let idx = *feat_idx;
        let t = x.shape()[1];
        let take = t.min(CACHE_T);
        let mut next_cache = x.index((.., (t - take).., .., .., ..));
        if next_cache.shape()[1] < CACHE_T {
            if let Some(ref prev) = feat_cache[idx] {
                let pt = prev.shape()[1];
                let prev_last = prev.index((.., (pt - 1).., .., .., ..));
                next_cache = concatenate_axis(&[&prev_last, &next_cache], 1)?;
            }
        }
        let out = self.forward(x, feat_cache[idx].as_ref())?;
        feat_cache[idx] = Some(next_cache);
        *feat_idx += 1;
        Ok(out)
    }
}

struct DownResample {
    /// Spatial Conv2d(dim, dim, k=3, stride=2, pad=0) after ZeroPad2d((0,1,0,1))
    conv2d_w: Array, // [C_out, 3, 3, C_in]
    conv2d_b: Array, // [C_out]
    time_conv: Option<CausalConv3d>,
}

impl DownResample {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        temporal_downsample: bool,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let wk = format!("{prefix}.resample.1.weight");
        let bk = format!("{prefix}.resample.1.bias");
        let conv2d_w = w
            .get(&wk)
            .ok_or_else(|| Exception::custom(format!("missing {wk}")))?
            .transpose_axes(&[0, 2, 3, 1])?
            .as_dtype(dtype)?
            .contiguous()?;
        let conv2d_b = w
            .get(&bk)
            .ok_or_else(|| Exception::custom(format!("missing {bk}")))?
            .as_dtype(dtype)?
            .contiguous()?;
        let time_conv = if temporal_downsample {
            Some(CausalConv3d::load(
                w,
                &format!("{prefix}.time_conv"),
                0,
                0,
                0,
                2,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv2d_w,
            conv2d_b,
            time_conv,
        })
    }

    fn forward(
        &self,
        x: &Array,
        feat_cache: &mut [Option<Array>],
        feat_idx: &mut usize,
    ) -> Result<Array, Exception> {
        // x: [B, T, H, W, C] -> ZeroPad2d((0, 1, 0, 1)) -> Conv2d(stride=2, pad=0)
        let sh = x.shape();
        let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let mut x2 = x.reshape(&[b * t, h, w, c])?;
        let pad_h = zeros::<f32>(&[b * t, 1, w, c])?.as_dtype(x2.dtype())?;
        x2 = concatenate_axis(&[&x2, &pad_h], 1)?;
        let pad_w = zeros::<f32>(&[b * t, h + 1, 1, c])?.as_dtype(x2.dtype())?;
        x2 = concatenate_axis(&[&x2, &pad_w], 2)?;
        let y2 = conv2d(&x2, &self.conv2d_w, (2, 2), (0, 0), (1, 1), 1)?.add(&self.conv2d_b)?;
        let ysh = y2.shape();
        let mut y = y2.reshape(&[b, t, ysh[1], ysh[2], ysh[3]])?;

        if let Some(ref tc) = self.time_conv {
            let idx = *feat_idx;
            if feat_cache[idx].is_none() {
                feat_cache[idx] = Some(y.clone());
                *feat_idx += 1;
            } else {
                let yt = y.shape()[1];
                let cache_x = y.index((.., (yt - 1).., .., .., ..));
                let prev = feat_cache[idx].as_ref().unwrap();
                let pt = prev.shape()[1];
                let prev_last = prev.index((.., (pt - 1).., .., .., ..));
                let cat = concatenate_axis(&[&prev_last, &y], 1)?;
                y = tc.forward(&cat, None)?;
                feat_cache[idx] = Some(cache_x);
                *feat_idx += 1;
            }
        }
        Ok(y)
    }
}

struct EncResidualBlock {
    norm1: WanRmsNorm,
    conv1: CausalConv3d,
    norm2: WanRmsNorm,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl EncResidualBlock {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        in_dim: i32,
        out_dim: i32,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let shortcut = if in_dim != out_dim {
            Some(CausalConv3d::load(w, &format!("{prefix}.shortcut"), 0, 0, 0, 1, dtype)?)
        } else {
            None
        };
        Ok(Self {
            norm1: WanRmsNorm::load(w, &format!("{prefix}.residual.0.gamma"))?,
            conv1: CausalConv3d::load(w, &format!("{prefix}.residual.2"), 1, 1, 1, 1, dtype)?,
            norm2: WanRmsNorm::load(w, &format!("{prefix}.residual.3.gamma"))?,
            conv2: CausalConv3d::load(w, &format!("{prefix}.residual.6"), 1, 1, 1, 1, dtype)?,
            shortcut,
        })
    }

    fn forward(
        &self,
        x: &Array,
        feat_cache: &mut [Option<Array>],
        feat_idx: &mut usize,
    ) -> Result<Array, Exception> {
        let skip = match &self.shortcut {
            Some(sc) => sc.forward(x, None)?,
            None => x.clone(),
        };
        let h = silu(&self.norm1.forward(x)?)?;
        let h = self.conv1.forward_cached(&h, feat_cache, feat_idx)?;
        let h = silu(&self.norm2.forward(&h)?)?;
        let h = self.conv2.forward_cached(&h, feat_cache, feat_idx)?;
        h.add(&skip)
    }
}

struct AvgDown3D {
    out_channels: i32,
    factor_t: i32,
    factor_s: i32,
    group_size: i32,
}

impl AvgDown3D {
    fn new(in_channels: i32, out_channels: i32, factor_t: i32, factor_s: i32) -> Self {
        let factor = factor_t * factor_s * factor_s;
        assert_eq!((in_channels * factor) % out_channels, 0);
        let group_size = (in_channels * factor) / out_channels;
        Self {
            out_channels,
            factor_t,
            factor_s,
            group_size,
        }
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        // x: [B, T, H, W, C]
        let mut h = x.clone();
        let t = h.shape()[1];
        let pad_t = (self.factor_t - (t % self.factor_t)) % self.factor_t;
        if pad_t > 0 {
            let sh = h.shape();
            let z = zeros::<f32>(&[sh[0], pad_t, sh[2], sh[3], sh[4]])?.as_dtype(h.dtype())?;
            h = concatenate_axis(&[&z, &h], 1)?;
        }
        let sh = h.shape();
        let (b, tp, hp, wp, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let (ft, fs) = (self.factor_t, self.factor_s);
        // Matches PyTorch: [B, C, T/ft, ft, H/fs, fs, W/fs, fs] -> permute(0,1,3,5,7,2,4,6) -> [B, out_C, G, T', H', W']
        let v = h
            .reshape(&[b, tp / ft, ft, hp / fs, fs, wp / fs, fs, c])?
            .transpose_axes(&[0, 1, 3, 5, 7, 2, 4, 6])?
            .reshape(&[b, tp / ft, hp / fs, wp / fs, self.out_channels, self.group_size])?;
        v.mean_axis(-1, false)
    }
}

struct DownResidualBlock {
    avg_shortcut: AvgDown3D,
    res_blocks: Vec<EncResidualBlock>,
    resample: Option<DownResample>,
}

impl DownResidualBlock {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        in_dim: i32,
        out_dim: i32,
        mult: usize,
        temporal_downsample: bool,
        down_flag: bool,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let avg_shortcut = AvgDown3D::new(
            in_dim,
            out_dim,
            if temporal_downsample { 2 } else { 1 },
            if down_flag { 2 } else { 1 },
        );
        let mut res_blocks = Vec::with_capacity(mult);
        let mut cur_in = in_dim;
        for m in 0..mult {
            res_blocks.push(EncResidualBlock::load(
                w,
                &format!("{prefix}.downsamples.{m}"),
                cur_in,
                out_dim,
                dtype,
            )?);
            cur_in = out_dim;
        }
        let resample = if down_flag {
            Some(DownResample::load(
                w,
                &format!("{prefix}.downsamples.{mult}"),
                temporal_downsample,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            avg_shortcut,
            res_blocks,
            resample,
        })
    }

    fn forward(
        &self,
        x: &Array,
        feat_cache: &mut [Option<Array>],
        feat_idx: &mut usize,
    ) -> Result<Array, Exception> {
        let mut h = x.clone();
        for rb in &self.res_blocks {
            h = rb.forward(&h, feat_cache, feat_idx)?;
        }
        if let Some(ref rs) = self.resample {
            h = rs.forward(&h, feat_cache, feat_idx)?;
        }
        let sc = self.avg_shortcut.forward(x)?;
        h.add(&sc)
    }
}

struct EncAttentionBlock {
    dim: i32,
    norm: WanRmsNorm,
    qkv_wt: Array, // [C, 3C]
    qkv_b: Array,  // [3C]
    proj_wt: Array, // [C, C]
    proj_b: Array,  // [C]
}

impl EncAttentionBlock {
    fn load(w: &HashMap<String, Array>, prefix: &str, dim: i32, dtype: Dtype) -> Result<Self, Exception> {
        let qkv_w = w
            .get(&format!("{prefix}.to_qkv.weight"))
            .ok_or_else(|| Exception::custom(format!("missing {prefix}.to_qkv.weight")))?
            .reshape(&[3 * dim, dim])?
            .t()
            .as_dtype(dtype)?
            .contiguous()?;
        let qkv_b = w
            .get(&format!("{prefix}.to_qkv.bias"))
            .ok_or_else(|| Exception::custom(format!("missing {prefix}.to_qkv.bias")))?
            .as_dtype(dtype)?
            .contiguous()?;
        let proj_w = w
            .get(&format!("{prefix}.proj.weight"))
            .ok_or_else(|| Exception::custom(format!("missing {prefix}.proj.weight")))?
            .reshape(&[dim, dim])?
            .t()
            .as_dtype(dtype)?
            .contiguous()?;
        let proj_b = w
            .get(&format!("{prefix}.proj.bias"))
            .ok_or_else(|| Exception::custom(format!("missing {prefix}.proj.bias")))?
            .as_dtype(dtype)?
            .contiguous()?;
        Ok(Self {
            dim,
            norm: WanRmsNorm::load(w, &format!("{prefix}.norm.gamma"))?,
            qkv_wt: qkv_w,
            qkv_b,
            proj_wt: proj_w,
            proj_b,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let dt = x.dtype();
        let sh = x.shape();
        let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let bt = b * t;
        let hw = h * w;
        let xn = self.norm.forward(&x.reshape(&[bt, hw, c])?)?;
        let qkv = xn.matmul(&self.qkv_wt)?.add(&self.qkv_b)?; // [BT, HW, 3C]
        let q = qkv.index((.., .., ..self.dim)).as_dtype(Dtype::Float32)?;
        let k = qkv.index((.., .., self.dim..(2 * self.dim))).as_dtype(Dtype::Float32)?;
        let v = qkv.index((.., .., (2 * self.dim)..)).as_dtype(Dtype::Float32)?;
        let scale = (self.dim as f32).sqrt().recip();
        let scores = q
            .matmul(&k.transpose_axes(&[0, 2, 1])?)?
            .multiply(Array::from_f32(scale))?;
        let probs = softmax_axis(&scores, -1, true)?;
        let attn = probs.matmul(&v)?.as_dtype(dt)?;
        let out = attn.matmul(&self.proj_wt)?.add(&self.proj_b)?.reshape(&[b, t, h, w, c])?;
        x.add(&out)
    }
}

/// Pure Rust MLX `Wan2.2_VAE` 3D Encoder (`[T, H, W, 3]` -> `[48, T_lat, H/16, W/16]` normalized latents).
pub struct Wan22VaeEncoder {
    conv1_in: CausalConv3d,
    downsamples: Vec<DownResidualBlock>,
    mid_res1: EncResidualBlock,
    mid_attn: EncAttentionBlock,
    mid_res2: EncResidualBlock,
    head_norm: WanRmsNorm,
    head_conv: CausalConv3d,
    quant_conv1: CausalConv3d,
    mean: Array,    // [1, 1, 1, 1, 48] f32
    inv_std: Array, // [1, 1, 1, 1, 48] f32
    num_cache_slots: usize,
}

impl Wan22VaeEncoder {
    pub fn load<P: AsRef<Path>>(weights_safetensors: P, dtype: Dtype) -> Result<Self, Exception> {
        let w = Array::load_safetensors(weights_safetensors.as_ref())
            .map_err(|e| Exception::custom(format!("load wan22_vae_enc: {e:?}")))?;

        let conv1_in = CausalConv3d::load(&w, "encoder.conv1", 1, 1, 1, 1, dtype)?;
        let dims = [160i32, 160, 320, 640, 640];
        let temporal_ds = [false, true, true, false];
        let mut downsamples = Vec::with_capacity(4);
        for i in 0..4 {
            downsamples.push(DownResidualBlock::load(
                &w,
                &format!("encoder.downsamples.{i}"),
                dims[i],
                dims[i + 1],
                2,
                temporal_ds[i],
                i != 3,
                dtype,
            )?);
        }
        let mid_res1 = EncResidualBlock::load(&w, "encoder.middle.0", 640, 640, dtype)?;
        let mid_attn = EncAttentionBlock::load(&w, "encoder.middle.1", 640, dtype)?;
        let mid_res2 = EncResidualBlock::load(&w, "encoder.middle.2", 640, 640, dtype)?;
        let head_norm = WanRmsNorm::load(&w, "encoder.head.0.gamma")?;
        let head_conv = CausalConv3d::load(&w, "encoder.head.2", 1, 1, 1, 1, dtype)?;
        let quant_conv1 = CausalConv3d::load(&w, "conv1", 0, 0, 0, 1, dtype)?;

        let mean = Array::from_slice(&WAN22_MEAN, &[1, 1, 1, 1, 48]);
        let inv_std_vec: Vec<f32> = WAN22_STD.iter().map(|&s| 1.0 / s).collect();
        let inv_std = Array::from_slice(&inv_std_vec, &[1, 1, 1, 1, 48]);

        // Cache slots: 1 (conv1) + 4*(2*2 res) + 2 (time_conv in ds 1 & 2) + 4 (mid 2 res) + 1 (head) = 24
        Ok(Self {
            conv1_in,
            downsamples,
            mid_res1,
            mid_attn,
            mid_res2,
            head_norm,
            head_conv,
            quant_conv1,
            mean,
            inv_std,
            num_cache_slots: 24,
        })
    }

    fn patchify2(x: &Array) -> Result<Array, Exception> {
        // [B, T, H, W, 3] -> [B, T, H/2, W/2, 12] with exact (c, r, q) channel order matching vae2_2.py!
        let sh = x.shape();
        let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        x.reshape(&[b, t, h / 2, 2, w / 2, 2, c])?
            .transpose_axes(&[0, 1, 2, 4, 6, 5, 3])?
            .reshape(&[b, t, h / 2, w / 2, c * 4])
    }

    fn forward_chunk(
        &self,
        x_chunk: &Array,
        feat_cache: &mut [Option<Array>],
    ) -> Result<Array, Exception> {
        let mut idx = 0usize;
        let mut h = self.conv1_in.forward_cached(x_chunk, feat_cache, &mut idx)?;
        for ds in &self.downsamples {
            h = ds.forward(&h, feat_cache, &mut idx)?;
        }
        h = self.mid_res1.forward(&h, feat_cache, &mut idx)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_res2.forward(&h, feat_cache, &mut idx)?;
        h = silu(&self.head_norm.forward(&h)?)?;
        self.head_conv.forward_cached(&h, feat_cache, &mut idx)
    }

    /// Encode `[T, H, W, 3]` FP32 video/image tensor in `[-1, 1]` -> `[48, T_lat, H/16, W/16]` FP32 normalized latent.
    /// `T` must be `1` or `1 + 4*k`; `H` and `W` must be multiples of 16.
    pub fn encode_f32(&self, frames_thwc: &Array) -> Result<Array, Exception> {
        let sh = frames_thwc.shape();
        let (t, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
        assert_eq!(c, 3, "expected 3 RGB channels, got {c}");
        assert_eq!(h % 16, 0, "height {h} must be multiple of 16");
        assert_eq!(w % 16, 0, "width {w} must be multiple of 16");

        let dt = self.conv1_in.weight.dtype();
        let x5 = frames_thwc.reshape(&[1, t, h, w, 3])?.as_dtype(dt)?;
        let xp = Self::patchify2(&x5)?;

        let mut feat_cache: Vec<Option<Array>> = vec![None; self.num_cache_slots];
        let iters = 1 + ((t - 1) / 4);
        let mut chunks: Vec<Array> = Vec::with_capacity(iters as usize);
        for i in 0..iters {
            let chunk = if i == 0 {
                xp.index((.., 0..1, .., .., ..))
            } else {
                let s = 1 + 4 * (i - 1);
                let e = (1 + 4 * i).min(t);
                xp.index((.., s..e, .., .., ..))
            };
            let out_c = self.forward_chunk(&chunk, &mut feat_cache)?;
            out_c.eval()?;
            chunks.push(out_c);
        }

        let enc_out = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            let refs: Vec<&Array> = chunks.iter().collect();
            concatenate_axis(&refs, 1)?
        };

        let q = self.quant_conv1.forward(&enc_out, None)?.as_dtype(Dtype::Float32)?;
        let mu = q.index((.., .., .., .., ..48));
        let norm = mu.subtract(&self.mean)?.multiply(&self.inv_std)?; // [1, T_lat, H_lat, W_lat, 48]
        let out = norm.index(0).transpose_axes(&[3, 0, 1, 2])?.contiguous()?; // [48, T_lat, H_lat, W_lat]
        out.eval()?;
        Ok(out)
    }

    /// Encode `[T, H, W, 3]` RGB uint8 bytes -> `[48, T_lat, H/16, W/16]` FP32 normalized latent.
    pub fn encode_rgb_u8(&self, rgb: &[u8], t: usize, h: usize, w: usize) -> Result<Array, Exception> {
        let f32_vals: Vec<f32> = rgb.iter().map(|&b| (b as f32) * (2.0 / 255.0) - 1.0).collect();
        let arr = Array::from_slice(&f32_vals, &[t as i32, h as i32, w as i32, 3]);
        self.encode_f32(&arr)
    }

    /// Convenience for I2V: load image from disk, center-crop + Lanczos3 resize to `(width, height)`,
    /// and encode to `[48, 1, height/16, width/16]` normalized latent.
    pub fn encode_first_frame<P: AsRef<Path>>(
        &self,
        image_path: P,
        width: usize,
        height: usize,
    ) -> Result<Array, Exception> {
        let (rgb, w, h) = load_first_frame_rgb_u8(image_path, width, height)?;
        self.encode_rgb_u8(&rgb, 1, h, w)
    }

    /// Convenience for R2V: load reference image, bucket/area-resize matching `references.py::prepare_reference_image`,
    /// and encode to `[48, 1, h/16, w/16]` normalized latent.
    pub fn encode_reference_image<P: AsRef<Path>>(&self, image_path: P) -> Result<Array, Exception> {
        let (rgb, w, h) = load_reference_image_rgb_u8(image_path)?;
        self.encode_rgb_u8(&rgb, 1, h, w)
    }
}

/// Center-crop to `tw:th` aspect ratio then Lanczos3 resize to `(tw, th)` (matches `pipeline.py::resizecrop`).
pub fn load_first_frame_rgb_u8<P: AsRef<Path>>(
    path: P,
    tw: usize,
    th: usize,
) -> Result<(Vec<u8>, usize, usize), Exception> {
    let img = image::open(path.as_ref())
        .map_err(|e| Exception::custom(format!("open image {}: {e}", path.as_ref().display())))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let cropped = if w as usize == tw && h as usize == th {
        img
    } else {
        let (new_w, new_h) = if (h as f64) / (w as f64) > (th as f64) / (tw as f64) {
            (w, ((w as f64) * (th as f64) / (tw as f64)) as u32)
        } else {
            (((h as f64) * (tw as f64) / (th as f64)) as u32, h)
        };
        let left = (w.saturating_sub(new_w)) / 2;
        let top = (h.saturating_sub(new_h)) / 2;
        let sub = image::imageops::crop_imm(&img, left, top, new_w.max(1), new_h.max(1)).to_image();
        image::imageops::resize(&sub, tw as u32, th as u32, FilterType::Lanczos3)
    };
    Ok((cropped.into_raw(), tw, th))
}

/// Nearest `IMAGE_BUCKETS` bucket + contain fit + 16px-cell black pad matching `references.py::prepare_reference_image`.
pub fn load_reference_image_rgb_u8<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<u8>, usize, usize), Exception> {
    let img = image::open(path.as_ref())
        .map_err(|e| Exception::custom(format!("open ref image {}: {e}", path.as_ref().display())))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let log_ratio = ((w as f64) / (h.max(1) as f64)).ln();
    let &(bw, bh) = IMAGE_BUCKETS
        .iter()
        .min_by(|&&(aw, ah), &&(cw, ch)| {
            let da = (((aw as f64) / (ah as f64)).ln() - log_ratio).abs();
            let dc = (((cw as f64) / (ch as f64)).ln() - log_ratio).abs();
            da.partial_cmp(&dc).unwrap()
        })
        .unwrap();
    let (fit_w, fit_h) = if (w as f64) / (h as f64) > (bw as f64) / (bh as f64) {
        (bw, ((h as f64) / (w as f64) * (bw as f64)).round() as u32)
    } else if (w as f64) / (h as f64) < (bw as f64) / (bh as f64) {
        (((w as f64) / (h as f64) * (bh as f64)).round() as u32, bh)
    } else {
        (bw, bh)
    };
    let cell_pad = |p: u32| -> u32 { ((p + 8) / 16) * 16 };
    let pad_w = bw.saturating_sub(fit_w);
    let pad_h = bh.saturating_sub(fit_h);
    let mut left = cell_pad(pad_w / 2);
    let right = cell_pad(pad_w - pad_w / 2);
    let mut top = cell_pad(pad_h / 2);
    let bottom = cell_pad(pad_h - pad_h / 2);
    let (mut sw, mut sh) = (
        bw.saturating_sub(left + right),
        bh.saturating_sub(top + bottom),
    );
    if sw == 0 || sh == 0 {
        left = pad_w / 2;
        top = pad_h / 2;
        sw = fit_w.max(1);
        sh = fit_h.max(1);
    }
    let resized = image::imageops::resize(&img, sw, sh, FilterType::Lanczos3);
    let mut canvas = image::RgbImage::from_pixel(bw, bh, image::Rgb([0, 0, 0]));
    image::imageops::overlay(&mut canvas, &resized, left as i64, top as i64);
    Ok((canvas.into_raw(), bw as usize, bh as usize))
}

/// Decode a reference video at 12.5 fps (up to 30s, `1 + 4*k` frames, bucketed to `IMAGE_BUCKETS`) via `ffmpeg`.
pub fn load_reference_video_rgb_u8<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<u8>, usize, usize, usize), Exception> {
    use std::process::Command;
    let p_str = path.as_ref().to_string_lossy().to_string();
    let ffmpeg = if Path::new("/opt/homebrew/bin/ffmpeg").exists() {
        "/opt/homebrew/bin/ffmpeg"
    } else {
        "ffmpeg"
    };
    let ffprobe = if Path::new("/opt/homebrew/bin/ffprobe").exists() {
        "/opt/homebrew/bin/ffprobe"
    } else {
        "ffprobe"
    };
    let probe = Command::new(ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0",
            &p_str,
        ])
        .output()
        .map_err(|e| Exception::custom(format!("ffprobe {p_str}: {e}")))?;
    if !probe.status.success() {
        return Err(Exception::custom(format!("ffprobe failed on {p_str}")));
    }
    let dims_s = String::from_utf8_lossy(&probe.stdout);
    let parts: Vec<u32> = dims_s.trim().split(',').filter_map(|s| s.parse().ok()).collect();
    if parts.len() < 2 {
        return Err(Exception::custom(format!("cannot parse video size from {dims_s}")));
    }
    let ratio = (parts[0] as f64) / (parts[1].max(1) as f64);
    let &(bw, bh) = IMAGE_BUCKETS
        .iter()
        .min_by(|&&(aw, ah), &&(cw, ch)| {
            let da = ((aw as f64) / (ah as f64) - ratio).abs();
            let dc = ((cw as f64) / (ch as f64) - ratio).abs();
            da.partial_cmp(&dc).unwrap()
        })
        .unwrap();

    let out = Command::new(ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-t", "30", "-i", &p_str,
            "-map", "0:V:0", "-an", "-sn",
            "-vf", &format!("fps=12.5,scale={bw}:{bh}:flags=lanczos"),
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        .output()
        .map_err(|e| Exception::custom(format!("ffmpeg decode ref video {p_str}: {e}")))?;
    if !out.status.success() {
        return Err(Exception::custom(format!("ffmpeg failed decoding {p_str}")));
    }
    let fbytes = (bw as usize) * (bh as usize) * 3;
    let raw_frames = out.stdout.len() / fbytes;
    if raw_frames == 0 {
        return Err(Exception::custom(format!("no frames decoded from {p_str}")));
    }
    // Snap to 1 + 4*k frames for Wan2.2 4-frame causal encoder!
    let snapped = 1 + ((raw_frames - 1) / 4) * 4;
    let mut bytes = out.stdout;
    bytes.truncate(snapped * fbytes);
    Ok((bytes, snapped, bh as usize, bw as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turbo_vaed::TurboVAED;

    #[test]
    fn test_wan22_encoder_turbo_roundtrip() -> Result<(), Exception> {
        let enc_path = Path::new("/Users/Shared/models/MAGI-2-NVFP4/vae/wan22_vae_enc.safetensors");
        let dec_dir = Path::new("/Users/Shared/models/MAGI-2-NVFP4/turbo_vae");
        if !enc_path.exists() || !dec_dir.exists() {
            eprintln!("skipping Wan22 encoder roundtrip (weights not present)");
            return Ok(());
        }
        let enc = Wan22VaeEncoder::load(enc_path, Dtype::Float32)?;
        let dec = TurboVAED::load(dec_dir, Dtype::Bfloat16)?;

        // Synthetic smooth 5-frame gradient + circle test video (256x256, exercises BOTH chunk 0 [T=1] and chunk 1 [T=4]!)
        let (t, h, w) = (5usize, 256usize, 256usize);
        let mut rgb = vec![0u8; t * h * w * 3];
        for fi in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f32) - (128.0 + (fi as f32) * 12.0);
                    let dy = (y as f32) - 128.0;
                    let inside = (dx * dx + dy * dy) < (48.0 * 48.0);
                    let off = ((fi * h + y) * w + x) * 3;
                    if inside {
                        rgb[off] = 220;
                        rgb[off + 1] = 160;
                        rgb[off + 2] = 60;
                    } else {
                        rgb[off] = (30 + (x * 180 / w)) as u8;
                        rgb[off + 1] = (40 + (y * 160 / h)) as u8;
                        rgb[off + 2] = (140 - (y * 80 / h)) as u8;
                    }
                }
            }
        }

        let t0 = std::time::Instant::now();
        let z = enc.encode_rgb_u8(&rgb, t, h, w)?;
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(z.shape(), &[48, 2, 16, 16]);
        let z_slice = z.as_slice::<f32>();
        assert!(z_slice.iter().all(|v| v.is_finite()), "non-finite latent");

        let (rec, [rt, rh, rw]) = dec.decode_rgb_u8(&z, 0)?;
        assert_eq!((rt, rh, rw), (t, h, w));
        let mse: f64 = rgb
            .iter()
            .zip(rec.iter())
            .map(|(&a, &b)| ((a as f64) - (b as f64)).powi(2))
            .sum::<f64>()
            / (rgb.len() as f64);
        let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-6)).log10();
        eprintln!("[Wan22VaeEncoder -> TurboVAED 5x256x256] enc={enc_ms:.1}ms, PSNR={psnr:.2} dB");
        assert!(psnr > 26.0, "Wan22 encoder->TurboVAED roundtrip PSNR too low: {psnr:.2} dB");
        Ok(())
    }
}
