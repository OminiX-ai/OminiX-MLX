//! Image and video preprocessing matching `Qwen2VLImageProcessorFast` (`preprocessor_config.json`).
//!
//! Performs aspect-ratio-preserving `smart_resize` aligned to `factor = patch_size * merge_size`
//! (32 px), normalization with `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]`, temporal
//! duplication (`temporal_patch_size = 2`), and spatial-merge-block patchification into
//! `[grid_t * grid_h * grid_w, C * temporal_patch_size * patch_size * patch_size]`.

use image::imageops::FilterType;
use mlx_rs::Array;

use crate::config::PreprocessorConfig;
use crate::error::{Error, Result};

/// Maximum aspect ratio accepted by Qwen2-VL / Qwen4 image preprocessing.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Compute `(resized_height, resized_width)` divisible by `factor` (`patch_size * merge_size`)
/// with total pixels clamped to `[min_pixels, max_pixels]` while preserving aspect ratio.
///
/// Exact Rust port of HuggingFace `qwen2_vl.image_processing_qwen2_vl.smart_resize`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u32,
    max_pixels: u32,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(Error::InvalidInput(format!(
            "height ({height}), width ({width}), and factor ({factor}) must be > 0"
        )));
    }
    if min_pixels > max_pixels {
        return Err(Error::InvalidInput(format!(
            "min_pixels ({min_pixels}) must be <= max_pixels ({max_pixels})"
        )));
    }

    let h = height as f64;
    let w = width as f64;
    let f = factor as f64;

    if h.max(w) / h.min(w) > MAX_ASPECT_RATIO {
        return Err(Error::InvalidInput(format!(
            "image aspect ratio ({:.2}) exceeds maximum allowed ({MAX_ASPECT_RATIO})",
            h.max(w) / h.min(w)
        )));
    }

    let mut h_bar = ((h / f).round() as u64).max(1) * (factor as u64);
    let mut w_bar = ((w / f).round() as u64).max(1) * (factor as u64);

    if h_bar * w_bar > max_pixels as u64 {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = (((h / beta / f).floor() as u64).max(1)) * (factor as u64);
        w_bar = (((w / beta / f).floor() as u64).max(1)) * (factor as u64);
    } else if h_bar * w_bar < min_pixels as u64 {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as u64).max(1) * (factor as u64);
        w_bar = ((w * beta / f).ceil() as u64).max(1) * (factor as u64);
    }

    Ok((h_bar as u32, w_bar as u32))
}

/// Result of preprocessing a single image or video clip for [`crate::Qwen4VisionTower`].
#[derive(Debug)]
pub struct PreprocessedVision {
    /// Patchified tensor `[N_patches, C * temporal_patch_size * patch_size * patch_size]` (`f32`)
    /// laid out in spatial-merge-block order `(t, bh, bw, mh, mw)` with flat patch layout
    /// `(C, T_p, P_h, P_w)`.
    pub pixel_values: Array,
    /// `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [i32; 3],
    /// Number of visual tokens emitted after spatial merging (`grid_t * grid_h * grid_w / merge^2`).
    pub num_vision_tokens: usize,
}

/// Preprocess raw encoded image bytes (PNG/JPEG/WebP/etc.) into patchified `pixel_values` and `grid_thw`.
pub fn preprocess_image_bytes(
    image_bytes: &[u8],
    cfg: &PreprocessorConfig,
) -> Result<PreprocessedVision> {
    let img = image::load_from_memory(image_bytes)?;
    let (orig_w, orig_h) = (img.width(), img.height());
    let (new_h, new_w) = smart_resize(
        orig_h,
        orig_w,
        cfg.factor(),
        cfg.size.shortest_edge,
        cfg.size.longest_edge,
    )?;
    let resized = if new_h != orig_h || new_w != orig_w {
        img.resize_exact(new_w, new_h, FilterType::CatmullRom)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    preprocess_video_rgb_frames(&[rgb.as_raw()], new_w, new_h, cfg)
}

/// Preprocess an already-resized (or raw) RGB8 image buffer `[height, width, 3]`.
///
/// If `resize` is `true`, applies [`smart_resize`] first; otherwise requires `height` and `width`
/// to already be positive multiples of `cfg.factor()`.
pub fn preprocess_image_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    cfg: &PreprocessorConfig,
    resize: bool,
) -> Result<PreprocessedVision> {
    let expected_len = (width as usize) * (height as usize) * 3;
    if rgb.len() != expected_len {
        return Err(Error::InvalidInput(format!(
            "RGB buffer length ({}) != width*height*3 ({expected_len})",
            rgb.len()
        )));
    }
    if resize {
        let (new_h, new_w) = smart_resize(
            height,
            width,
            cfg.factor(),
            cfg.size.shortest_edge,
            cfg.size.longest_edge,
        )?;
        if new_h != height || new_w != width {
            let img = image::RgbImage::from_raw(width, height, rgb.to_vec()).ok_or_else(|| {
                Error::InvalidInput("failed to construct RgbImage from raw buffer".into())
            })?;
            let resized =
                image::DynamicImage::ImageRgb8(img).resize_exact(new_w, new_h, FilterType::CatmullRom);
            let resized_rgb = resized.to_rgb8();
            return preprocess_video_rgb_frames(&[resized_rgb.as_raw()], new_w, new_h, cfg);
        }
    }
    preprocess_video_rgb_frames(&[rgb], width, height, cfg)
}

/// Preprocess one or more RGB8 frames (each `height * width * 3` bytes, already sized to multiples
/// of `patch_size * merge_size`) into spatial-merge-block patchified `pixel_values` and `grid_thw`.
///
/// If `frames.len()` is not a multiple of `cfg.temporal_patch_size`, the last frame is repeated
/// (matching `Qwen2VLImageProcessorFast` and `Qwen3VLVideoProcessor`: single images are duplicated
/// `temporal_patch_size = 2` times).
pub fn preprocess_video_rgb_frames(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    cfg: &PreprocessorConfig,
) -> Result<PreprocessedVision> {
    if frames.is_empty() {
        return Err(Error::InvalidInput("frames slice must be non-empty".into()));
    }
    let patch = cfg.patch_size as usize;
    let merge = cfg.merge_size as usize;
    let t_patch = cfg.temporal_patch_size as usize;
    let factor = patch * merge;
    let h = height as usize;
    let w = width as usize;

    if h == 0 || w == 0 || h % factor != 0 || w % factor != 0 {
        return Err(Error::InvalidInput(format!(
            "frame dimensions ({h}x{w}) must be positive multiples of patch_size*merge_size ({factor})"
        )));
    }
    let expected_frame_len = h * w * 3;
    for (i, frame) in frames.iter().enumerate() {
        if frame.len() != expected_frame_len {
            return Err(Error::InvalidInput(format!(
                "frame {i} byte length ({}) != height*width*3 ({expected_frame_len})",
                frame.len()
            )));
        }
    }

    // Pad temporal axis to multiple of temporal_patch_size by repeating the last frame.
    let mut padded_frames: Vec<&[u8]> = frames.to_vec();
    while padded_frames.len() % t_patch != 0 {
        padded_frames.push(*frames.last().unwrap());
    }

    let grid_t = padded_frames.len() / t_patch;
    let grid_h = h / patch;
    let grid_w = w / patch;
    let bh_cnt = grid_h / merge;
    let bw_cnt = grid_w / merge;
    let n_patches = grid_t * grid_h * grid_w;
    let patch_dim = 3 * t_patch * patch * patch;

    let mut out = Vec::with_capacity(n_patches * patch_dim);
    let mean = cfg.image_mean;
    let inv_std = [1.0 / cfg.image_std[0], 1.0 / cfg.image_std[1], 1.0 / cfg.image_std[2]];

    // Outer order: (gt, bh, bw, mh, mw) — exact spatial-merge-block order.
    // Inner order: (c, tp, py, px) — matches Conv3d weight [out, C, T_p, P_h, P_w].
    for gt in 0..grid_t {
        for bh in 0..bh_cnt {
            for bw in 0..bw_cnt {
                for mh in 0..merge {
                    let y0 = (bh * merge + mh) * patch;
                    for mw in 0..merge {
                        let x0 = (bw * merge + mw) * patch;
                        for c in 0..3 {
                            let m = mean[c];
                            let s = inv_std[c];
                            for tp in 0..t_patch {
                                let frame = padded_frames[gt * t_patch + tp];
                                for py in 0..patch {
                                    let row_base = (y0 + py) * w * 3;
                                    for px in 0..patch {
                                        let byte = frame[row_base + (x0 + px) * 3 + c];
                                        let norm = (byte as f32 / 255.0 - m) * s;
                                        out.push(norm);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let pixel_values = Array::from_slice(&out, &[n_patches as i32, patch_dim as i32]);
    let grid_thw = [grid_t as i32, grid_h as i32, grid_w as i32];
    let num_vision_tokens = n_patches / (merge * merge);

    Ok(PreprocessedVision {
        pixel_values,
        grid_thw,
        num_vision_tokens,
    })
}
