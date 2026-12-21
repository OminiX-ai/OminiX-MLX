//! PP-OCRv6 text detector: PPLCNetV4 + RepLKFPN (LKPAN + IntraclassBlocks) + DBHead + pure-Rust DBPostProcess.

use anyhow::{ensure, Context, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView};
use mlx_rs::{nn, ops, Array};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, fs, path::Path};

use crate::{
    backbone::{BackboneConfig, PPLCNetV4Backbone},
    weights::{Activation, Conv2d, ConvTranspose2d, Weights},
};

fn default_interpolate_mode() -> String {
    "nearest".to_string()
}

fn default_neck_out_channels() -> i32 {
    256
}

fn default_intraclass_block_number() -> usize {
    4
}

fn default_scale_factor_list() -> Vec<i32> {
    vec![1, 2, 4, 8]
}

fn default_kernel_list() -> Vec<i32> {
    vec![3, 2, 2]
}

fn default_hidden_act() -> String {
    "relu".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct DetConfig {
    model_type: String,
    backbone_config: BackboneConfig,
    #[serde(default = "default_interpolate_mode")]
    #[allow(dead_code)]
    interpolate_mode: String,
    #[serde(default = "default_neck_out_channels")]
    #[allow(dead_code)]
    neck_out_channels: i32,
    #[serde(default = "default_intraclass_block_number")]
    intraclass_block_number: usize,
    #[serde(default = "default_scale_factor_list")]
    scale_factor_list: Vec<i32>,
    #[serde(default = "default_kernel_list")]
    kernel_list: Vec<i32>,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
}

#[derive(Debug, Clone, Deserialize)]
struct DetPreprocessConfig {
    #[serde(default = "default_limit_side_len")]
    limit_side_len: u32,
    #[serde(default = "default_limit_type")]
    limit_type: String,
    #[serde(default = "default_max_side_limit")]
    max_side_limit: u32,
}

fn default_limit_side_len() -> u32 {
    736
}
fn default_limit_type() -> String {
    "min".to_string()
}
fn default_max_side_limit() -> u32 {
    4000
}

impl Default for DetPreprocessConfig {
    fn default() -> Self {
        Self {
            limit_side_len: 736,
            limit_type: "min".to_string(),
            max_side_limit: 4000,
        }
    }
}

/// Detection threshold and post-processing options (defaults match official `PP-OCRv6_medium_det` `inference.yml`).
#[derive(Debug, Clone)]
pub struct DetOptions {
    pub thresh: f32,
    pub box_thresh: f32,
    pub unclip_ratio: f32,
    pub min_size: f32,
    pub max_candidates: usize,
    pub limit_side_len: u32,
    pub limit_type: String,
    pub max_side_limit: u32,
}

impl Default for DetOptions {
    fn default() -> Self {
        Self {
            thresh: 0.2,
            box_thresh: 0.45,
            unclip_ratio: 1.4,
            min_size: 3.0,
            max_candidates: 3000,
            limit_side_len: 736,
            limit_type: "min".to_string(),
            max_side_limit: 4000,
        }
    }
}

/// A detected text box with 4 clockwise corners `[TL, TR, BR, BL]` in original image pixel coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedBox {
    pub quad: [[f32; 2]; 4],
    pub score: f32,
}

struct IntraclassBlock {
    conv_reduce: Conv2d,
    sym_long: Conv2d,
    vert_long: Conv2d,
    horiz_long: Conv2d,
    sym_mid: Conv2d,
    vert_mid: Conv2d,
    horiz_mid: Conv2d,
    sym_short: Conv2d,
    vert_short: Conv2d,
    horiz_short: Conv2d,
    conv_final: Conv2d,
}

impl IntraclassBlock {
    fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let plain = |w: &mut Weights, name: &str, pad: (i32, i32)| {
            Conv2d::load_plain(
                w,
                &format!("{prefix}.{name}"),
                (1, 1),
                pad,
                1,
                true,
                Activation::None,
            )
        };
        Ok(Self {
            conv_reduce: plain(w, "conv_reduce_channel", (0, 0))?,
            sym_long: plain(w, "symmetric_conv_long_longratio", (3, 3))?,
            vert_long: plain(w, "vertical_long_to_small_conv_longratio", (3, 0))?,
            horiz_long: plain(w, "horizontal_small_to_long_conv_longratio", (0, 3))?,
            sym_mid: plain(w, "symmetric_conv_long_midratio", (2, 2))?,
            vert_mid: plain(w, "vertical_long_to_small_conv_midratio", (2, 0))?,
            horiz_mid: plain(w, "horizontal_small_to_long_conv_midratio", (0, 2))?,
            sym_short: plain(w, "symmetric_conv_long_shortratio", (1, 1))?,
            vert_short: plain(w, "vertical_long_to_small_conv_shortratio", (1, 0))?,
            horiz_short: plain(w, "horizontal_small_to_long_conv_shortratio", (0, 1))?,
            conv_final: Conv2d::load_bn_fused(
                w,
                &format!("{prefix}.conv_final"),
                "convolution",
                "norm",
                (1, 1),
                (0, 0),
                1,
                Activation::Relu,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv_reduce.forward(x)?;
        let h = self
            .sym_long
            .forward(&h)?
            .add(&self.vert_long.forward(&h)?)?
            .add(&self.horiz_long.forward(&h)?)?;
        let h = self
            .sym_mid
            .forward(&h)?
            .add(&self.vert_mid.forward(&h)?)?
            .add(&self.horiz_mid.forward(&h)?)?;
        let h = self
            .sym_short
            .forward(&h)?
            .add(&self.vert_short.forward(&h)?)?
            .add(&self.horiz_short.forward(&h)?)?;
        let h = self.conv_final.forward(&h)?;
        Ok(x.add(&h)?)
    }
}

/// Exact integer nearest-neighbor 2D upsampling on NHWC `[N, H, W, C]`.
fn nearest_upsample_2d(x: &Array, scale: i32) -> Result<Array> {
    if scale <= 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let (n, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let expanded = x.reshape(&[n, h, 1, w, 1, c])?;
    let tiled = ops::broadcast_to(&expanded, &[n, h, scale, w, scale, c])?;
    Ok(tiled.reshape(&[n, h * scale, w * scale, c])?)
}

struct DetNeck {
    in_adjust: Vec<Conv2d>,
    in_proj: Vec<Conv2d>,
    pan_head: Vec<Conv2d>,
    pan_lateral: Vec<Conv2d>,
    intraclass: Vec<IntraclassBlock>,
    scale_factor_list: Vec<i32>,
}

impl DetNeck {
    fn load(w: &mut Weights, prefix: &str, cfg: &DetConfig) -> Result<Self> {
        let num_stages = cfg.backbone_config.stage_out_channels().len();
        ensure!(num_stages == 4, "PP-OCRv6 det neck expects 4 backbone stages");
        let mut in_adjust = Vec::with_capacity(num_stages);
        let mut in_proj = Vec::with_capacity(num_stages);
        let mut pan_head = Vec::with_capacity(num_stages - 1);
        let mut pan_lateral = Vec::with_capacity(num_stages);

        for i in 0..num_stages {
            in_adjust.push(Conv2d::load_plain(
                w,
                &format!("{prefix}.input_channel_adjustment_convolution.{i}"),
                (1, 1),
                (0, 0),
                1,
                false,
                Activation::None,
            )?);
            in_proj.push(Conv2d::load_plain(
                w,
                &format!("{prefix}.input_feature_projection_convolution.{i}"),
                (1, 1),
                (4, 4),
                1,
                true,
                Activation::None,
            )?);
            if i > 0 {
                let hi = i - 1;
                pan_head.push(Conv2d::load_plain(
                    w,
                    &format!("{prefix}.path_aggregation_head_convolution.{hi}"),
                    (2, 2),
                    (1, 1),
                    1,
                    false,
                    Activation::None,
                )?);
            }
            pan_lateral.push(Conv2d::load_plain(
                w,
                &format!("{prefix}.path_aggregation_lateral_convolution.{i}"),
                (1, 1),
                (4, 4),
                1,
                true,
                Activation::None,
            )?);
        }

        let mut intraclass = Vec::with_capacity(cfg.intraclass_block_number);
        for i in 0..cfg.intraclass_block_number {
            intraclass.push(IntraclassBlock::load(
                w,
                &format!("{prefix}.intraclass_blocks.{i}"),
            )?);
        }

        Ok(Self {
            in_adjust,
            in_proj,
            pan_head,
            pan_lateral,
            intraclass,
            scale_factor_list: cfg.scale_factor_list.clone(),
        })
    }

    fn forward(&self, stages: &[Array]) -> Result<Array> {
        let n = stages.len();
        let mut adjusted = Vec::with_capacity(n);
        for (conv, feat) in self.in_adjust.iter().zip(stages.iter()) {
            adjusted.push(conv.forward(feat)?);
        }

        // Top-down FPN fusion
        let mut top_down: Vec<Option<Array>> = vec![None; n];
        top_down[n - 1] = Some(adjusted[n - 1].clone());
        for i in (0..n - 1).rev() {
            let up = nearest_upsample_2d(top_down[i + 1].as_ref().unwrap(), 2)?;
            top_down[i] = Some(adjusted[i].add(&up)?);
        }

        // 9x9 feature projection
        let mut projected = Vec::with_capacity(n);
        for i in 0..n {
            let src = if i < n - 1 {
                top_down[i].as_ref().unwrap()
            } else {
                &adjusted[n - 1]
            };
            projected.push(self.in_proj[i].forward(src)?);
        }

        // Bottom-up PAN fusion
        let mut bottom_up: Vec<Array> = Vec::with_capacity(n);
        bottom_up.push(projected[0].clone());
        for i in 1..n {
            let down = self.pan_head[i - 1].forward(&bottom_up[i - 1])?;
            bottom_up.push(projected[i].add(&down)?);
        }

        // Lateral 9x9 + Intraclass blocks + nearest upsampling
        let mut upsampled = Vec::with_capacity(n);
        for i in 0..n {
            let src = if i == 0 { &projected[0] } else { &bottom_up[i] };
            let lat = self.pan_lateral[i].forward(src)?;
            let ic = self.intraclass[i].forward(&lat)?;
            let up = nearest_upsample_2d(&ic, self.scale_factor_list[i])?;
            upsampled.push(up);
        }

        // Concatenate in reversed stage order [stage3_up, stage2_up, stage1_up, stage0] along channels (axis 3)
        let rev_refs: Vec<&Array> = upsampled.iter().rev().collect();
        Ok(ops::concatenate_axis(&rev_refs, 3)?)
    }
}

struct DetHead {
    conv_down: Conv2d,
    conv_up: ConvTranspose2d,
    conv_final: ConvTranspose2d,
}

impl DetHead {
    fn load(w: &mut Weights, prefix: &str, cfg: &DetConfig) -> Result<Self> {
        let act = Activation::from_name(Some(&cfg.hidden_act))?;
        let pad0 = cfg.kernel_list[0] / 2;
        Ok(Self {
            conv_down: Conv2d::load_bn_fused(
                w,
                &format!("{prefix}.conv_down"),
                "convolution",
                "norm",
                (1, 1),
                (pad0, pad0),
                1,
                act,
            )?,
            conv_up: ConvTranspose2d::load_bn_fused(
                w,
                &format!("{prefix}.conv_up"),
                "convolution",
                "norm",
                (2, 2),
                act,
            )?,
            conv_final: ConvTranspose2d::load_plain(
                w,
                &format!("{prefix}.conv_final"),
                (2, 2),
                true,
                Activation::None,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv_down.forward(x)?;
        let h = self.conv_up.forward(&h)?;
        let h = self.conv_final.forward(&h)?;
        Ok(nn::sigmoid(&h)?)
    }
}

pub struct PpOcrV6Detector {
    backbone: PPLCNetV4Backbone,
    neck: DetNeck,
    head: DetHead,
    default_opts: DetOptions,
}

impl PpOcrV6Detector {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg: DetConfig = serde_json::from_slice(
            &fs::read(dir.join("config.json"))
                .with_context(|| format!("reading {}/config.json", dir.display()))?,
        )?;
        ensure!(
            cfg.model_type.starts_with("pp_ocrv6_") && cfg.model_type.ends_with("_det"),
            "expected PP-OCRv6 det model_type, got {}",
            cfg.model_type
        );
        let pre_cfg: DetPreprocessConfig = dir
            .join("preprocessor_config.json")
            .exists()
            .then(|| fs::read(dir.join("preprocessor_config.json")).ok())
            .flatten()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();

        let mut w = Weights::load(dir)?;
        let backbone = PPLCNetV4Backbone::load(&mut w, "model.backbone", &cfg.backbone_config)?;
        let neck = DetNeck::load(&mut w, "model.neck", &cfg)?;
        let head = DetHead::load(&mut w, "head", &cfg)?;
        ensure!(
            w.remaining() == 0,
            "unconsumed detector tensors remaining: {}",
            w.remaining()
        );

        let mut default_opts = DetOptions::default();
        default_opts.limit_side_len = pre_cfg.limit_side_len;
        default_opts.limit_type = pre_cfg.limit_type;
        default_opts.max_side_limit = pre_cfg.max_side_limit;

        Ok(Self {
            backbone,
            neck,
            head,
            default_opts,
        })
    }

    pub fn default_options(&self) -> DetOptions {
        self.default_opts.clone()
    }

    /// Forward raw normalized NHWC tensor `[N, H, W, 3]` -> probability map `[N, H, W, 1]` in `[0, 1]`.
    pub fn forward_nhwc(&self, pixels_nhwc: &Array) -> Result<Array> {
        let stages = self.backbone.forward_stages(pixels_nhwc)?;
        let neck_out = self.neck.forward(&stages)?;
        let prob = self.head.forward(&neck_out)?;
        prob.eval()?;
        Ok(prob)
    }

    /// Forward NCHW tensor `[N, 3, H, W]` -> NCHW probability map `[N, 1, H, W]` (for ONNX parity checks).
    pub fn forward_nchw(&self, pixels_nchw: &Array) -> Result<Array> {
        let nhwc = pixels_nchw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        let out_nhwc = self.forward_nhwc(&nhwc)?;
        let out_nchw = out_nhwc.transpose_axes(&[0, 3, 1, 2])?.contiguous()?;
        out_nchw.eval()?;
        Ok(out_nchw)
    }

    /// End-to-end text detection on an image: resize -> BGR normalize -> MLX GPU forward -> DBPostProcess.
    pub fn detect(&self, image: &DynamicImage, opts: Option<&DetOptions>) -> Result<Vec<DetectedBox>> {
        let opts = opts.unwrap_or(&self.default_opts);
        let (orig_w, orig_h) = image.dimensions();
        let (resize_w, resize_h) = compute_det_resize(
            orig_w,
            orig_h,
            opts.limit_side_len,
            &opts.limit_type,
            opts.max_side_limit,
        );

        let rgb = image
            .resize_exact(resize_w, resize_h, FilterType::Triangle)
            .to_rgb8();
        let raw = rgb.as_raw();
        let n_px = (resize_w as usize) * (resize_h as usize);
        let mut buf = Vec::with_capacity(n_px * 3);

        // Exact match to PaddleOCR Det BGR normalize:
        // ch0 = (B/255 - 0.485)/0.229, ch1 = (G/255 - 0.456)/0.224, ch2 = (R/255 - 0.406)/0.225
        const INV255: f32 = 1.0 / 255.0;
        for px in raw.chunks_exact(3) {
            let r = px[0] as f32 * INV255;
            let g = px[1] as f32 * INV255;
            let b = px[2] as f32 * INV255;
            buf.push((b - 0.485) / 0.229);
            buf.push((g - 0.456) / 0.224);
            buf.push((r - 0.406) / 0.225);
        }

        let input = Array::from_slice(&buf, &[1, resize_h as i32, resize_w as i32, 3]);
        let prob = self.forward_nhwc(&input)?;
        let prob_flat = prob.reshape(&[(resize_h * resize_w) as i32])?.contiguous()?;
        prob_flat.eval()?;
        let prob_slice = prob_flat.as_slice::<f32>();

        let mut boxes = db_postprocess(
            prob_slice,
            resize_w as usize,
            resize_h as usize,
            orig_w,
            orig_h,
            opts,
        );
        sort_boxes_reading_order(&mut boxes);
        Ok(boxes)
    }
}

fn compute_det_resize(
    width: u32,
    height: u32,
    limit_side_len: u32,
    limit_type: &str,
    max_side_limit: u32,
) -> (u32, u32) {
    let h = height as f64;
    let w = width as f64;
    let lim = limit_side_len as f64;
    let ratio = match limit_type {
        "max" => {
            if h.max(w) > lim {
                lim / h.max(w)
            } else {
                1.0
            }
        }
        "min" => {
            if h.min(w) < lim {
                lim / h.min(w)
            } else {
                1.0
            }
        }
        "resize_long" => lim / h.max(w),
        _ => 1.0,
    };

    let mut rh = (h * ratio) as u32;
    let mut rw = (w * ratio) as u32;

    if max_side_limit > 0 && rh.max(rw) > max_side_limit {
        let r2 = (max_side_limit as f64) / (rh.max(rw) as f64);
        rh = ((rh as f64) * r2) as u32;
        rw = ((rw as f64) * r2) as u32;
    }

    let rh = (((rh as f64) / 32.0).round() as u32 * 32).max(32);
    let rw = (((rw as f64) / 32.0).round() as u32 * 32).max(32);
    (rw, rh)
}

/// Pure-Rust DBNet post-processing: connected components -> convex hull -> rotating calipers min-area rect ->
/// polygon mean score -> vector-normal unclip -> re-fit min-area rect -> scale to original image.
fn db_postprocess(
    prob: &[f32],
    w: usize,
    h: usize,
    dest_w: u32,
    dest_h: u32,
    opts: &DetOptions,
) -> Vec<DetectedBox> {
    let mut visited = vec![false; w * h];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut results = Vec::new();
    let w_scale = (dest_w as f32) / (w as f32);
    let h_scale = (dest_h as f32) / (h as f32);

    let mut comp_count = 0usize;
    for y0 in 0..h {
        let row_off = y0 * w;
        for x0 in 0..w {
            let idx0 = row_off + x0;
            if visited[idx0] || prob[idx0] <= opts.thresh {
                continue;
            }
            comp_count += 1;
            if comp_count > opts.max_candidates {
                return results;
            }

            // 8-connected BFS to gather boundary pixels (convex hull of boundary == convex hull of region)
            visited[idx0] = true;
            queue.clear();
            queue.push_back((x0, y0));
            let mut boundary: Vec<[f32; 2]> = Vec::new();
            let mut pix_count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                pix_count += 1;
                let mut is_border = cx == 0 || cy == 0 || cx + 1 == w || cy + 1 == h;
                let y_lo = cy.saturating_sub(1);
                let y_hi = (cy + 1).min(h - 1);
                let x_lo = cx.saturating_sub(1);
                let x_hi = (cx + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let nrow = ny * w;
                    for nx in x_lo..=x_hi {
                        if nx == cx && ny == cy {
                            continue;
                        }
                        let nidx = nrow + nx;
                        if prob[nidx] > opts.thresh {
                            if !visited[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nx, ny));
                            }
                        } else if nx == cx || ny == cy {
                            is_border = true;
                        }
                    }
                }
                if is_border {
                    boundary.push([cx as f32, cy as f32]);
                }
            }

            if pix_count < 4 || boundary.len() < 3 {
                continue;
            }

            let Some((quad, short_side)) = min_area_rect(&boundary) else {
                continue;
            };
            if short_side < opts.min_size {
                continue;
            }
            let score = box_score_fast(prob, w, h, &quad);
            if score < opts.box_thresh {
                continue;
            }
            let Some(expanded) = unclip_quad(&quad, opts.unclip_ratio) else {
                continue;
            };
            let Some((mut final_quad, final_short)) = min_area_rect(&expanded) else {
                continue;
            };
            if final_short < opts.min_size + 2.0 {
                continue;
            }

            for pt in &mut final_quad {
                pt[0] = (pt[0] * w_scale).round().clamp(0.0, dest_w as f32);
                pt[1] = (pt[1] * h_scale).round().clamp(0.0, dest_h as f32);
            }
            results.push(DetectedBox {
                quad: final_quad,
                score,
            });
        }
    }

    results
}

fn cross(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Andrew's monotone-chain 2D convex hull.
fn convex_hull(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[1].total_cmp(&b[1]))
    });
    p.dedup();
    if p.len() <= 2 {
        return p;
    }
    let mut lower = Vec::with_capacity(p.len());
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper = Vec::with_capacity(p.len());
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Exact minimum-area bounding rectangle of a point set, returning ordered `[TL, TR, BR, BL]` and `min(w, h)`.
fn min_area_rect(pts: &[[f32; 2]]) -> Option<([[f32; 2]; 4], f32)> {
    let hull = convex_hull(pts);
    let m = hull.len();
    if m < 3 {
        return None;
    }

    let mut best_area = f32::INFINITY;
    let mut best_corners = [[0.0f32; 2]; 4];
    let mut best_short = 0.0f32;

    for i in 0..m {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % m];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &q in &hull {
            let u = q[0] * ux + q[1] * uy;
            let v = q[0] * vx + q[1] * vy;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let side_u = max_u - min_u;
        let side_v = max_v - min_v;
        let area = side_u * side_v;
        if area < best_area {
            best_area = area;
            best_short = side_u.min(side_v);
            best_corners = [
                [min_u * ux + min_v * vx, min_u * uy + min_v * vy],
                [max_u * ux + min_v * vx, max_u * uy + min_v * vy],
                [max_u * ux + max_v * vx, max_u * uy + max_v * vy],
                [min_u * ux + max_v * vx, min_u * uy + max_v * vy],
            ];
        }
    }

    if !best_area.is_finite() {
        return None;
    }

    // Order corners exactly like PaddleOCR `_get_mini_boxes`: [TL, TR, BR, BL]
    let mut pts4 = best_corners;
    pts4.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let (idx1, idx4) = if pts4[1][1] > pts4[0][1] {
        (0, 1)
    } else {
        (1, 0)
    };
    let (idx2, idx3) = if pts4[3][1] > pts4[2][1] {
        (2, 3)
    } else {
        (3, 2)
    };
    Some(([pts4[idx1], pts4[idx2], pts4[idx3], pts4[idx4]], best_short))
}

/// Mean probability inside a convex quadrilateral over its tight bounding box.
fn box_score_fast(prob: &[f32], w: usize, h: usize, quad: &[[f32; 2]; 4]) -> f32 {
    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymin = f32::INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    for p in quad {
        xmin = xmin.min(p[0]);
        xmax = xmax.max(p[0]);
        ymin = ymin.min(p[1]);
        ymax = ymax.max(p[1]);
    }
    let x0 = (xmin.floor() as isize).clamp(0, (w - 1) as isize) as usize;
    let x1 = (xmax.ceil() as isize).clamp(0, (w - 1) as isize) as usize;
    let y0 = (ymin.floor() as isize).clamp(0, (h - 1) as isize) as usize;
    let y1 = (ymax.ceil() as isize).clamp(0, (h - 1) as isize) as usize;

    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..=y1 {
        let fy = y as f32;
        let row = y * w;
        for x in x0..=x1 {
            let fx = x as f32;
            if point_in_convex_quad(fx, fy, quad) {
                sum += prob[row + x] as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

fn point_in_convex_quad(px: f32, py: f32, q: &[[f32; 2]; 4]) -> bool {
    let mut has_pos = false;
    let mut has_neg = false;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let c = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
        if c > 1e-4 {
            has_pos = true;
        } else if c < -1e-4 {
            has_neg = true;
        }
        if has_pos && has_neg {
            return false;
        }
    }
    true
}

/// Exact outward polygon offset matching `PPOCRV5ServerDetImageProcessor._unclip`.
fn unclip_quad(quad: &[[f32; 2]; 4], unclip_ratio: f32) -> Option<[[f32; 2]; 4]> {
    let mut perim = 0.0f32;
    let mut signed_area2 = 0.0f32;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        perim += (dx * dx + dy * dy).sqrt();
        signed_area2 += a[0] * b[1] - a[1] * b[0];
    }
    if perim < 1e-6 {
        return None;
    }
    let area = 0.5 * signed_area2.abs();
    let dist = area * unclip_ratio / perim;
    let pos_winding = signed_area2 > 0.0;

    let mut dirs = [[0.0f32; 2]; 4];
    let mut norms = [[0.0f32; 2]; 4];
    let mut shifted = [[0.0f32; 2]; 4];
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-6);
        let dir = [dx / len, dy / len];
        let n = if pos_winding {
            [dir[1], -dir[0]]
        } else {
            [-dir[1], dir[0]]
        };
        dirs[i] = dir;
        norms[i] = n;
        shifted[i] = [a[0] + dist * n[0], a[1] + dist * n[1]];
    }

    let mut out = [[0.0f32; 2]; 4];
    for i in 0..4 {
        let prev = (i + 3) % 4;
        let cp = dirs[prev][0] * dirs[i][1] - dirs[prev][1] * dirs[i][0];
        if cp.abs() < 1e-6 {
            out[i] = [
                quad[i][0] + 0.5 * dist * (norms[prev][0] + norms[i][0]),
                quad[i][1] + 0.5 * dist * (norms[prev][1] + norms[i][1]),
            ];
        } else {
            let vx = shifted[i][0] - shifted[prev][0];
            let vy = shifted[i][1] - shifted[prev][1];
            let t = (vx * dirs[i][1] - vy * dirs[i][0]) / cp;
            out[i] = [
                shifted[prev][0] + dirs[prev][0] * t,
                shifted[prev][1] + dirs[prev][1] * t,
            ];
        }
    }
    Some(out)
}

/// Standard PaddleOCR top-to-bottom, left-to-right reading-order sort with 10px line tolerance.
fn sort_boxes_reading_order(boxes: &mut [DetectedBox]) {
    boxes.sort_by(|a, b| {
        a.quad[0][1]
            .total_cmp(&b.quad[0][1])
            .then_with(|| a.quad[0][0].total_cmp(&b.quad[0][0]))
    });
    let n = boxes.len();
    for i in 0..n.saturating_sub(1) {
        let mut j = i;
        while (boxes[j + 1].quad[0][1] - boxes[j].quad[0][1]).abs() < 10.0
            && boxes[j + 1].quad[0][0] < boxes[j].quad[0][0]
        {
            boxes.swap(j, j + 1);
            if j == 0 {
                break;
            }
            j -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_resize_aligns_to_32() {
        assert_eq!(compute_det_resize(1224, 1584, 736, "min", 4000), (1216, 1600));
        assert_eq!(compute_det_resize(400, 300, 736, "min", 4000), (992, 736));
        assert_eq!(compute_det_resize(5000, 2500, 736, "min", 4000), (4000, 2016));
    }

    #[test]
    fn min_area_rect_and_unclip_expand_outward() {
        let pts = [[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]];
        let (rect, short) = min_area_rect(&pts).unwrap();
        assert!((short - 20.0).abs() < 1e-3);
        let exp = unclip_quad(&rect, 1.4).unwrap();
        let (_, exp_short) = min_area_rect(&exp).unwrap();
        assert!(exp_short > short + 10.0, "expected outward expansion, got {exp_short}");
    }
}

