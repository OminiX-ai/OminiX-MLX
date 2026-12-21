//! PP-OCRv6 text recognizer: PPLCNetV4 + AvgPool(3,2) + EncoderWithLightSVTR + CTCHead + perspective crop.

use anyhow::{ensure, Context, Result};
use image::{imageops, DynamicImage, GenericImageView, Rgb, RgbImage};
use mlx_rs::{
    fast,
    ops::{self, indexing::IndexOp},
    Array,
};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

use crate::{
    backbone::{BackboneConfig, PPLCNetV4Backbone},
    weights::{Activation, Conv2d, LayerNorm, Linear, Weights},
};

fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_hidden_size() -> i32 {
    192
}
fn default_depth() -> usize {
    2
}
fn default_num_heads() -> i32 {
    8
}
fn default_layer_norm_eps() -> f32 {
    1e-6
}
fn default_qkv_bias() -> bool {
    true
}
fn default_conv_kernel_size() -> [i32; 2] {
    [1, 7]
}

#[derive(Debug, Clone, Deserialize)]
struct RecConfig {
    model_type: String,
    backbone_config: BackboneConfig,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    #[serde(default = "default_hidden_size")]
    hidden_size: i32,
    #[serde(default = "default_depth")]
    depth: usize,
    #[serde(default = "default_num_heads")]
    num_attention_heads: i32,
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f32,
    #[serde(default = "default_qkv_bias")]
    qkv_bias: bool,
    #[serde(default = "default_conv_kernel_size")]
    conv_kernel_size: [i32; 2],
    head_out_channels: i32,
}

#[derive(Debug, Clone, Deserialize)]
struct SizeSpec {
    height: u32,
    width: u32,
}

fn default_rec_size() -> SizeSpec {
    SizeSpec {
        height: 48,
        width: 320,
    }
}
fn default_max_image_width() -> u32 {
    3200
}

#[derive(Debug, Clone, Deserialize)]
struct RecPreprocessConfig {
    #[serde(default = "default_rec_size")]
    size: SizeSpec,
    #[serde(default = "default_rec_size")]
    pad_size: SizeSpec,
    #[serde(default = "default_max_image_width")]
    max_image_width: u32,
    character_list: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecResult {
    pub text: String,
    pub score: f32,
}

struct SvtrAttention {
    qkv: Linear,
    projection: Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl SvtrAttention {
    fn load(w: &mut Weights, prefix: &str, cfg: &RecConfig) -> Result<Self> {
        let embed_dim = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        ensure!(
            embed_dim % num_heads == 0,
            "hidden_size {embed_dim} not divisible by num_heads {num_heads}"
        );
        let head_dim = embed_dim / num_heads;
        Ok(Self {
            qkv: Linear::load(w, &format!("{prefix}.qkv"), cfg.qkv_bias)?,
            projection: Linear::load(w, &format!("{prefix}.projection"), true)?,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, t, _) = (sh[0], sh[1], sh[2]);
        let qkv = self
            .qkv
            .forward(x)?
            .reshape(&[b, t, 3, self.num_heads, self.head_dim])?
            .transpose_axes(&[2, 0, 3, 1, 4])?; // [3, B, H, T, D]
        let q = qkv.index(0);
        let k = qkv.index(1);
        let v = qkv.index(2);
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, self.scale, None)?;
        let out = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, t, self.num_heads * self.head_dim])?;
        self.projection.forward(&out)
    }
}

struct SvtrMlp {
    fc1: Linear,
    fc2: Linear,
    act: Activation,
}

impl SvtrMlp {
    fn load(w: &mut Weights, prefix: &str, act: Activation) -> Result<Self> {
        Ok(Self {
            fc1: Linear::load(w, &format!("{prefix}.fc1"), true)?,
            fc2: Linear::load(w, &format!("{prefix}.fc2"), true)?,
            act,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.act.apply(&self.fc1.forward(x)?)?;
        self.fc2.forward(&h)
    }
}

struct SvtrBlock {
    layer_norm1: LayerNorm,
    self_attn: SvtrAttention,
    layer_norm2: LayerNorm,
    mlp: SvtrMlp,
}

impl SvtrBlock {
    fn load(w: &mut Weights, prefix: &str, cfg: &RecConfig, act: Activation) -> Result<Self> {
        Ok(Self {
            layer_norm1: LayerNorm::load(w, &format!("{prefix}.layer_norm1"), cfg.layer_norm_eps)?,
            self_attn: SvtrAttention::load(w, &format!("{prefix}.self_attn"), cfg)?,
            layer_norm2: LayerNorm::load(w, &format!("{prefix}.layer_norm2"), cfg.layer_norm_eps)?,
            mlp: SvtrMlp::load(w, &format!("{prefix}.mlp"), act)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.self_attn.forward(&self.layer_norm1.forward(x)?)?;
        let x = x.add(&h)?;
        let m = self.mlp.forward(&self.layer_norm2.forward(&x)?)?;
        Ok(x.add(&m)?)
    }
}

struct EncoderWithLightSvtr {
    skip_conv: Conv2d,
    conv_reduce: Conv2d,
    local_conv: Conv2d,
    blocks: Vec<SvtrBlock>,
    norm: LayerNorm,
}

impl EncoderWithLightSvtr {
    fn load(w: &mut Weights, prefix: &str, cfg: &RecConfig) -> Result<Self> {
        let act = Activation::from_name(Some(&cfg.hidden_act))?;
        let k_pad = (cfg.conv_kernel_size[0] / 2, cfg.conv_kernel_size[1] / 2);
        let skip_conv = Conv2d::load_bn_fused(
            w,
            &format!("{prefix}.conv_block.0"),
            "convolution",
            "normalization",
            (1, 1),
            (0, 0),
            1,
            act,
        )?;
        let conv_reduce = Conv2d::load_bn_fused(
            w,
            &format!("{prefix}.conv_block.1"),
            "convolution",
            "normalization",
            (1, 1),
            (0, 0),
            1,
            act,
        )?;
        let local_conv = Conv2d::load_bn_fused(
            w,
            &format!("{prefix}.conv_block.2"),
            "convolution",
            "normalization",
            (1, 1),
            k_pad,
            cfg.hidden_size,
            act,
        )?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(SvtrBlock::load(
                w,
                &format!("{prefix}.svtr_block.{i}"),
                cfg,
                act,
            )?);
        }
        let norm = LayerNorm::load(w, &format!("{prefix}.norm"), cfg.layer_norm_eps)?;
        Ok(Self {
            skip_conv,
            conv_reduce,
            local_conv,
            blocks,
            norm,
        })
    }

    /// Input: NHWC `[B, 1, T, C_in]` -> Output: `[B, T, hidden_size]`.
    fn forward(&self, x: &Array) -> Result<Array> {
        let residual = self.skip_conv.forward(x)?; // [B, 1, T, hidden]
        let h = self.conv_reduce.forward(x)?;
        let h = h.add(&self.local_conv.forward(&h)?)?;

        let sh = h.shape();
        let (b, hh, ww, c) = (sh[0], sh[1], sh[2], sh[3]);
        ensure!(hh == 1, "expected pooled height 1 before SVTR, got {hh}");

        let mut seq = h.reshape(&[b, ww, c])?;
        for blk in &self.blocks {
            seq = blk.forward(&seq)?;
        }
        seq = self.norm.forward(&seq)?;
        let res_seq = residual.reshape(&[b, ww, c])?;
        Ok(seq.add(&res_seq)?)
    }
}

/// Exact `F.avg_pool2d(x, (3, 2))` on NHWC `[B, H, W, C]` (drops trailing unmatched pixels like PyTorch `ceil_mode=False`).
fn avg_pool2d_3x2_nhwc(x: &Array) -> Result<Array> {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let ho = h / 3;
    let wo = w / 2;
    ensure!(ho >= 1 && wo >= 1, "input too small for avg_pool2d(3, 2): {sh:?}");
    let cropped = x.index((.., ..ho * 3, ..wo * 2, ..));
    let reshaped = cropped.reshape(&[b, ho, 3, wo, 2, c])?;
    Ok(reshaped.mean_axes(&[2, 4], false)?)
}

pub struct PpOcrV6Recognizer {
    backbone: PPLCNetV4Backbone,
    encoder: EncoderWithLightSvtr,
    head: Linear,
    character_list: Vec<String>,
    target_height: u32,
    min_pad_width: u32,
    max_image_width: u32,
}

impl PpOcrV6Recognizer {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg: RecConfig = serde_json::from_slice(
            &fs::read(dir.join("config.json"))
                .with_context(|| format!("reading {}/config.json", dir.display()))?,
        )?;
        ensure!(
            cfg.model_type.starts_with("pp_ocrv6_") && cfg.model_type.ends_with("_rec"),
            "expected PP-OCRv6 rec model_type, got {}",
            cfg.model_type
        );
        let pre: RecPreprocessConfig = serde_json::from_slice(
            &fs::read(dir.join("preprocessor_config.json"))
                .with_context(|| format!("reading {}/preprocessor_config.json", dir.display()))?,
        )?;
        ensure!(
            pre.character_list.len() == cfg.head_out_channels as usize,
            "character_list length {} != head_out_channels {}",
            pre.character_list.len(),
            cfg.head_out_channels
        );

        let mut w = Weights::load(dir)?;
        let backbone = PPLCNetV4Backbone::load(&mut w, "model.backbone", &cfg.backbone_config)?;
        let encoder = EncoderWithLightSvtr::load(&mut w, "head.encoder", &cfg)?;
        let head = Linear::load(&mut w, "head.head", true)?;
        ensure!(
            w.remaining() == 0,
            "unconsumed recognizer tensors remaining: {}",
            w.remaining()
        );

        Ok(Self {
            backbone,
            encoder,
            head,
            character_list: pre.character_list,
            target_height: pre.size.height,
            min_pad_width: pre.pad_size.width,
            max_image_width: pre.max_image_width,
        })
    }

    /// Forward raw normalized NHWC batch `[B, 48, W, 3]` -> softmax probabilities `[B, T, V]`.
    pub fn forward_nhwc(&self, pixels_nhwc: &Array) -> Result<Array> {
        let stages = self.backbone.forward_stages(pixels_nhwc)?;
        let pooled = avg_pool2d_3x2_nhwc(stages.last().expect("non-empty stages"))?;
        let feat = self.encoder.forward(&pooled)?;
        let logits = self.head.forward(&feat)?;
        let probs = ops::softmax_axis(&logits, -1, true)?;
        probs.eval()?;
        Ok(probs)
    }

    /// Forward NCHW batch `[B, 3, 48, W]` -> `[B, T, V]` (for ONNX parity checks).
    pub fn forward_nchw(&self, pixels_nchw: &Array) -> Result<Array> {
        let nhwc = pixels_nchw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        self.forward_nhwc(&nhwc)
    }

    /// Recognize a batch of cropped line images using aspect-ratio-sorted dynamic batching.
    pub fn recognize_batch(
        &self,
        crops: &[DynamicImage],
        batch_size: usize,
    ) -> Result<Vec<RecResult>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = batch_size.max(1);
        let th = self.target_height;

        // Sort indices by aspect ratio so crops in each batch share nearly identical widths
        let mut order: Vec<(usize, f32)> = crops
            .iter()
            .enumerate()
            .map(|(i, im)| {
                let (w, h) = im.dimensions();
                (i, (w as f32) / (h.max(1) as f32))
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut results: Vec<Option<RecResult>> = vec![None; crops.len()];

        for chunk in order.chunks(batch_size) {
            let max_rw = chunk
                .iter()
                .map(|&(idx, _)| {
                    let (w, h) = crops[idx].dimensions();
                    let ratio = (w as f32) / (h.max(1) as f32);
                    ((th as f32 * ratio).ceil() as u32).clamp(1, self.max_image_width)
                })
                .max()
                .unwrap_or(self.min_pad_width);
            // Bucket width to multiples of 64 (min 320) so Metal reuses compiled kernels across batches
            let batch_w = max_rw.max(self.min_pad_width);
            let batch_w = (((batch_w + 63) / 64) * 64).min(self.max_image_width);

            let b = chunk.len();
            let stride_img = (th as usize) * (batch_w as usize) * 3;
            let mut batch_buf = vec![0.0f32; b * stride_img];

            for (bi, &(orig_idx, _)) in chunk.iter().enumerate() {
                let im = &crops[orig_idx];
                let (w, h) = im.dimensions();
                let ratio = (w as f32) / (h.max(1) as f32);
                let rw = ((th as f32 * ratio).ceil() as u32).clamp(1, batch_w);
                let resized = im
                    .resize_exact(rw, th, imageops::FilterType::Triangle)
                    .to_rgb8();
                let raw = resized.as_raw();

                let dst_base = bi * stride_img;
                for y in 0..(th as usize) {
                    let src_row = y * (rw as usize) * 3;
                    let dst_row = dst_base + y * (batch_w as usize) * 3;
                    for x in 0..(rw as usize) {
                        let s = src_row + x * 3;
                        let d = dst_row + x * 3;
                        // BGR order + IMAGENET_STANDARD mean=0.5, std=0.5 -> px / 127.5 - 1.0
                        batch_buf[d] = (raw[s + 2] as f32) / 127.5 - 1.0;
                        batch_buf[d + 1] = (raw[s + 1] as f32) / 127.5 - 1.0;
                        batch_buf[d + 2] = (raw[s] as f32) / 127.5 - 1.0;
                    }
                }
            }

            let input = Array::from_slice(&batch_buf, &[b as i32, th as i32, batch_w as i32, 3]);
            let probs = self.forward_nhwc(&input)?; // [B, T, V]
            let ids = ops::indexing::argmax_axis(&probs, -1, false)?; // [B, T] u32
            let max_p = ops::max_axis(&probs, -1, false)?; // [B, T] f32
            mlx_rs::transforms::eval([&ids, &max_p])?;

            let t_steps = ids.shape()[1] as usize;
            let ids_slice = ids.as_slice::<u32>();
            let probs_slice = max_p.as_slice::<f32>();

            for (bi, &(orig_idx, _)) in chunk.iter().enumerate() {
                let off = bi * t_steps;
                let res = self.ctc_decode(&ids_slice[off..off + t_steps], &probs_slice[off..off + t_steps]);
                results[orig_idx] = Some(res);
            }
        }

        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    fn ctc_decode(&self, ids: &[u32], probs: &[f32]) -> RecResult {
        let mut text = String::new();
        let mut score_sum = 0.0f64;
        let mut count = 0usize;
        let mut prev: Option<u32> = None;

        for (&id, &p) in ids.iter().zip(probs.iter()) {
            let is_dup = prev == Some(id);
            prev = Some(id);
            if id == 0 || is_dup {
                continue;
            }
            if let Some(ch) = self.character_list.get(id as usize) {
                text.push_str(ch);
                score_sum += p as f64;
                count += 1;
            }
        }
        let score = if count > 0 {
            (score_sum / count as f64) as f32
        } else {
            0.0
        };
        RecResult { text, score }
    }
}

/// Perspective-warp a detected quadrilateral `[TL, TR, BR, BL]` into a rectified horizontal crop.
/// Vertical text strips (`h / w >= 1.5`) are rotated 90° counterclockwise matching PaddleOCR `get_rotate_crop_image`.
pub fn crop_quad(image: &DynamicImage, quad: &[[f32; 2]; 4]) -> DynamicImage {
    let rgb = image.to_rgb8();
    let (img_w, img_h) = rgb.dimensions();

    let dist = |a: [f32; 2], b: [f32; 2]| -> f32 {
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    };
    let crop_w = dist(quad[0], quad[1])
        .max(dist(quad[3], quad[2]))
        .round()
        .max(1.0) as u32;
    let crop_h = dist(quad[0], quad[3])
        .max(dist(quad[1], quad[2]))
        .round()
        .max(1.0) as u32;

    let dst_pts = [
        [0.0f64, 0.0],
        [(crop_w.saturating_sub(1)) as f64, 0.0],
        [(crop_w.saturating_sub(1)) as f64, (crop_h.saturating_sub(1)) as f64],
        [0.0, (crop_h.saturating_sub(1)) as f64],
    ];
    let src_pts = [
        [quad[0][0] as f64, quad[0][1] as f64],
        [quad[1][0] as f64, quad[1][1] as f64],
        [quad[2][0] as f64, quad[2][1] as f64],
        [quad[3][0] as f64, quad[3][1] as f64],
    ];

    let h_mat = compute_homography(&dst_pts, &src_pts);
    let mut out = RgbImage::new(crop_w, crop_h);
    let max_x = (img_w.saturating_sub(1)) as f64;
    let max_y = (img_h.saturating_sub(1)) as f64;

    for y in 0..crop_h {
        let fy = y as f64;
        for x in 0..crop_w {
            let fx = x as f64;
            let denom = h_mat[6] * fx + h_mat[7] * fy + 1.0;
            let sx = ((h_mat[0] * fx + h_mat[1] * fy + h_mat[2]) / denom).clamp(0.0, max_x);
            let sy = ((h_mat[3] * fx + h_mat[4] * fy + h_mat[5]) / denom).clamp(0.0, max_y);

            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(img_w - 1);
            let y1 = (y0 + 1).min(img_h - 1);
            let wx = (sx - x0 as f64) as f32;
            let wy = (sy - y0 as f64) as f32;

            let p00 = rgb.get_pixel(x0, y0).0;
            let p10 = rgb.get_pixel(x1, y0).0;
            let p01 = rgb.get_pixel(x0, y1).0;
            let p11 = rgb.get_pixel(x1, y1).0;

            let mut px = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] as f32 * (1.0 - wx) + p10[c] as f32 * wx;
                let bot = p01[c] as f32 * (1.0 - wx) + p11[c] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                px[c] = val.round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x, y, Rgb(px));
        }
    }

    // Auto-orient vertical text strips (`h / w >= 1.5`): rotate 90° CW so bottom-to-top
    // margin text (e.g. arXiv stamps) reads left-to-right; caller may also test 180° flip if low confidence.
    if (crop_h as f32) / (crop_w.max(1) as f32) >= 1.5 {
        DynamicImage::ImageRgb8(imageops::rotate90(&out))
    } else {
        DynamicImage::ImageRgb8(out)
    }
}

/// Returns true if a quadrilateral is tall/vertical (`height / width >= 1.5`).
pub fn is_vertical_quad(quad: &[[f32; 2]; 4]) -> bool {
    let dist = |a: [f32; 2], b: [f32; 2]| -> f32 {
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    };
    let w = dist(quad[0], quad[1]).max(dist(quad[3], quad[2])).max(1.0);
    let h = dist(quad[0], quad[3]).max(dist(quad[1], quad[2])).max(1.0);
    (h / w) >= 1.5
}

/// Solve 3x3 planar homography mapping `from[i]` -> `to[i]` with `h[8] = 1`.
fn compute_homography(from: &[[f64; 2]; 4], to: &[[f64; 2]; 4]) -> [f64; 8] {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (from[i][0], from[i][1]);
        let (u, v) = (to[i][0], to[i][1]);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    // Gaussian elimination with partial pivoting
    for col in 0..8 {
        let mut pivot = col;
        for row in (col + 1)..8 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        let div = a[col][col];
        if div.abs() < 1e-12 {
            continue;
        }
        for k in col..9 {
            a[col][k] /= div;
        }
        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            for k in col..9 {
                a[row][k] -= factor * a[col][k];
            }
        }
    }

    let mut h = [0.0f64; 8];
    for i in 0..8 {
        h[i] = a[i][8];
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homography_recovers_identity() {
        let pts = [[0.0, 0.0], [100.0, 0.0], [100.0, 40.0], [0.0, 40.0]];
        let h = compute_homography(&pts, &pts);
        assert!((h[0] - 1.0).abs() < 1e-9);
        assert!((h[4] - 1.0).abs() < 1e-9);
        assert!(h[1].abs() < 1e-9 && h[2].abs() < 1e-9);
        assert!(h[6].abs() < 1e-9 && h[7].abs() < 1e-9);
    }

    #[test]
    fn vertical_quad_detection() {
        let horiz = [[0.0, 0.0], [200.0, 0.0], [200.0, 24.0], [0.0, 24.0]];
        let vert = [[0.0, 0.0], [24.0, 0.0], [24.0, 200.0], [0.0, 200.0]];
        assert!(!is_vertical_quad(&horiz));
        assert!(is_vertical_quad(&vert));
    }
}

