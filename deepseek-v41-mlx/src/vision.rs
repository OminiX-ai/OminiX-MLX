//! DeepSeek-V4.1 native multimodal vision encoder (`deepseek_v41_vision`).
//!
//! Architecture (266 BF16 tensors across `model-00003-of-00082.safetensors` & `model-00012-of-00082.safetensors`,
//! ~970 MB total, loaded selectively via direct safetensors `pread` without touching the 380 GB LLM backbone):
//!
//! 1. Image preprocessing:
//!    - Decode PNG/JPEG/WebP/GIF/BMP/TIFF/HEIC from `data:image/...;base64,...`, `file://...`, or raw bytes.
//!    - Smart resize matching `deepseek-ai/DeepSeek-V4.1-Flash` (`min_pixels=295936`, `patch_size=14`,
//!      `downsample_ratio=3`, `max_image_tokens=1024`), centered gray `(127, 127, 127)` letterbox pad (`ImageOps.pad`),
//!      normalization `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`, and CHW `[3, 14, 14]` patch flattening (`588` dims).
//! 2. 32-layer Vision Transformer (`ViT`):
//!    - `vision.patch_embed.proj` (`[1024, 588]` + bias)
//!    - 2D axial RoPE (`theta=10000`, `rope_dim = head_dim / 2 = 32`: 16 height + 16 width frequencies)
//!    - `blocks.0..31`: `RMSNorm(1e-6)` -> fused `wqkv` (`[3072, 1024]` + bias) -> full bidirectional SDPA (16 heads x 64)
//!      -> `wo` (`[1024, 1024]` + bias) -> residual -> `RMSNorm(1e-6)` -> SwiGLU FFN (`w1 [5632, 1024]` split `[gate, up]`,
//!      `silu(gate) * up`, `w2 [1024, 2816]`) -> residual
//!    - Final `vision.norm` (`RMSNorm(1e-6)`)
//! 3. 3x3 spatial downsample + Aligner + layout sentinels:
//!    - Right-pad `(n_vit_h, n_vit_w)` to multiples of `downsample_ratio=3`, then channel-major 3x3 unfold
//!      `[n_llm_h, n_llm_w, 1024, 3, 3] -> [n_llm_h * n_llm_w, 9216]` (exact match with PyTorch `F.unfold`).
//!    - `aligner.w1` (`[5120, 9216]` + bias) -> exact `GELU` -> `aligner.w2` (`[5120, 5120]` + bias).
//!    - Sentinel token layout matching DeepSeek-V4.1:
//!      `[image_start] + ([patch x n_llm_w] + [image_newline]) x n_llm_h + [image_end]`
//!      producing `[n_llm_h * (n_llm_w + 1) + 2, 5120]` BF16 embeddings aligned 1:1 with `image_token_id = 129264`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, pad},
    Array, Dtype,
};
use rayon::prelude::*;
use serde_json::Value;

use crate::hc::rms_norm;
use crate::kv_disk::sha256_bytes;

/// Fused Metal GPU path for the 32-layer DeepSeek-V4.1 Vision Transformer + 3x3 downsample:
/// 0 off (stock MLX ops), 1 on (default), 2 not decided yet (`DSV41_VISION_FUSED=0` disables;
/// server `/x/set vision_fused` switch).
pub static VISION_FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn vision_fused() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match VISION_FUSED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_VISION_FUSED").map(|v| v != "0").unwrap_or(true);
            VISION_FUSED.store(on as u8, Relaxed);
            on
        }
    }
}

/// Force serial CPU image resize/patchify (`DSV41_VISION_CPU_SERIAL=1`, matching Ascend's switch):
/// 0 parallel rayon (default), 1 serial, 2 not decided yet.
pub static VISION_CPU_SERIAL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn vision_cpu_serial() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match VISION_CPU_SERIAL.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let serial = std::env::var("DSV41_VISION_CPU_SERIAL").map(|v| v == "1").unwrap_or(false);
            VISION_CPU_SERIAL.store(serial as u8, Relaxed);
            serial
        }
    }
}

/// Special image placeholder token ID in DeepSeek-V4.1's tokenizer (`<｜deepseek_image｜>`).
pub const IMAGE_TOKEN_ID: i32 = 129264;

/// Special image placeholder token literal in DeepSeek-V4.1's tokenizer.
pub const IMAGE_TOKEN_STR: &str = "<｜deepseek_image｜>";

fn err(what: impl Into<String>) -> Exception {
    Exception::custom(what.into())
}

// ---------------------------------------------------------------------------------------------------------------
// VisionConfig

/// Hyperparameters for `deepseek_v41_vision` (loaded from `config.json` or defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<f64>,
    pub llm_hidden_size: usize,
    pub image_token_id: i32,
    pub norm_eps: f32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10_000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
            llm_hidden_size: 5120,
            image_token_id: IMAGE_TOKEN_ID,
            norm_eps: 1e-6,
        }
    }
}

impl VisionConfig {
    /// Parses `vision_config`, `image_token_id`, and `text_config.hidden_size` from a model directory's `config.json`.
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self, Exception> {
        let path = dir.as_ref().join("config.json");
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| err(format!("vision: cannot read {}: {e}", path.display())))?;
        let root: Value =
            serde_json::from_str(&raw).map_err(|e| err(format!("vision: bad config.json: {e}")))?;
        Self::from_config_json(&root)
    }

    pub fn from_config_json(root: &Value) -> Result<Self, Exception> {
        let vc = root
            .get("vision_config")
            .ok_or_else(|| err("vision: config.json has no vision_config"))?;
        let d = Self::default();
        let u = |k: &str, def: usize| vc.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(def);
        let llm_hidden_size = root
            .pointer("/text_config/hidden_size")
            .or_else(|| root.get("hidden_size"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(d.llm_hidden_size);
        let image_token_id = root
            .get("image_token_id")
            .and_then(Value::as_i64)
            .map(|v| v as i32)
            .unwrap_or(d.image_token_id);
        Ok(Self {
            num_hidden_layers: u("num_hidden_layers", d.num_hidden_layers),
            hidden_size: u("hidden_size", d.hidden_size),
            num_attention_heads: u("num_attention_heads", d.num_attention_heads),
            intermediate_size: u("intermediate_size", d.intermediate_size),
            patch_size: u("patch_size", d.patch_size),
            rope_theta: vc.get("rope_theta").and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d.rope_theta),
            downsample_ratio: u("downsample_ratio", d.downsample_ratio),
            max_image_tokens: u("max_image_tokens", d.max_image_tokens),
            min_pixels: u("min_pixels", d.min_pixels),
            max_wh_ratio: vc.get("max_wh_ratio").and_then(Value::as_f64),
            llm_hidden_size,
            image_token_id,
            norm_eps: vc.get("rms_norm_eps").and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d.norm_eps),
        })
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// 2D axial RoPE frequency vector width (`head_dim / 2`: half for height, half for width).
    #[inline]
    pub fn rope_dim(&self) -> usize {
        self.head_dim() / 2
    }

    #[inline]
    pub fn patch_in_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn aligner_in_dim(&self) -> usize {
        self.hidden_size * self.downsample_ratio * self.downsample_ratio
    }

    /// Expected total checkpoint tensor count (`2 + 8 * num_hidden_layers + 1 + 4 + 3 = 266` for 32 layers).
    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        2 + 8 * self.num_hidden_layers + 1 + 4 + 3
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Base64 helpers (RFC 4648 standard + URL-safe tolerant, zero extra crate deps)

pub fn encode_base64(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push(LUT[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' => vals.push(b - b'A'),
            b'a'..=b'z' => vals.push(b - b'a' + 26),
            b'0'..=b'9' => vals.push(b - b'0' + 52),
            b'+' | b'-' => vals.push(62),
            b'/' | b'_' => vals.push(63),
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            other => return Err(format!("invalid base64 byte 0x{other:02x}")),
        }
    }
    if vals.len() % 4 == 1 {
        return Err("truncated base64 payload".into());
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6)
            | (vals[i + 3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
        out.push((n & 0xFF) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push(((n >> 16) & 0xFF) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12) | ((vals[i + 2] as u32) << 6);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
    }
    Ok(out)
}

/// Resolves an OpenAI `image_url` string (`data:image/...;base64,...`, `file:///...`, or raw base64) to encoded bytes.
pub fn load_image_bytes(source: &str) -> Result<Vec<u8>, String> {
    let s = source.trim();
    if s.is_empty() {
        return Err("empty image_url".into());
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("malformed data: URL (missing comma separator)".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(format!("unsupported data: URL encoding {meta:?}; expected ;base64"));
        }
        return decode_base64(payload);
    }
    if let Some(path) = s.strip_prefix("file://") {
        return std::fs::read(path).map_err(|e| format!("cannot read image file {path:?}: {e}"));
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(
            "remote http(s) image_url fetching is disabled; pass a data:image/<fmt>;base64,... URL"
                .into(),
        );
    }
    // Fallback: accept bare base64 payload directly.
    decode_base64(s)
}

// ---------------------------------------------------------------------------------------------------------------
// RGB image decoding (macOS ImageIO / CoreGraphics) + PIL-exact bicubic resize & letterbox pad

/// Decoded top-down RGB8 image buffer (`pixels.len() == width * height * 3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

#[cfg(target_os = "macos")]
mod imageio {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
        fn CFRelease(cf: *const c_void);
    }

    #[link(name = "ImageIO", kind = "framework")]
    extern "C" {
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
        fn CGImageSourceCreateImageAtIndex(
            isrc: *const c_void,
            index: usize,
            options: *const c_void,
        ) -> *const c_void;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGImageGetWidth(image: *const c_void) -> usize;
        fn CGImageGetHeight(image: *const c_void) -> usize;
        fn CGImageRelease(image: *const c_void);
        fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
        fn CGColorSpaceRelease(space: *const c_void);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextSetRGBFillColor(c: *const c_void, r: f64, g: f64, b: f64, a: f64);
        fn CGContextFillRect(c: *const c_void, rect: CGRect);
        fn CGContextDrawImage(c: *const c_void, rect: CGRect, image: *const c_void);
        fn CGContextRelease(c: *const c_void);
    }

    struct CfGuard(*const c_void);
    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    struct CgImageGuard(*const c_void);
    impl Drop for CgImageGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGImageRelease(self.0) };
            }
        }
    }

    struct CgColorSpaceGuard(*const c_void);
    impl Drop for CgColorSpaceGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGColorSpaceRelease(self.0) };
            }
        }
    }

    struct CgContextGuard(*const c_void);
    impl Drop for CgContextGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGContextRelease(self.0) };
            }
        }
    }

    /// Decodes PNG, JPEG, WebP, GIF, BMP, TIFF, or HEIC bytes into a top-down RGB8 `RgbImage`.
    pub fn decode_rgb(bytes: &[u8]) -> Result<RgbImage, String> {
        if bytes.is_empty() {
            return Err("empty image buffer".into());
        }
        unsafe {
            let cf_data = CfGuard(CFDataCreate(
                std::ptr::null(),
                bytes.as_ptr(),
                bytes.len() as isize,
            ));
            if cf_data.0.is_null() {
                return Err("CFDataCreate failed".into());
            }
            let src = CfGuard(CGImageSourceCreateWithData(cf_data.0, std::ptr::null()));
            if src.0.is_null() {
                return Err("CGImageSourceCreateWithData failed: unrecognized image data".into());
            }
            let cg_img = CgImageGuard(CGImageSourceCreateImageAtIndex(src.0, 0, std::ptr::null()));
            if cg_img.0.is_null() {
                return Err("CGImageSourceCreateImageAtIndex failed: corrupt or unsupported image".into());
            }
            let w = CGImageGetWidth(cg_img.0);
            let h = CGImageGetHeight(cg_img.0);
            if w == 0 || h == 0 || w > 32_768 || h > 32_768 {
                return Err(format!("invalid decoded image dimensions {w}x{h}"));
            }
            let cs = CgColorSpaceGuard(CGColorSpaceCreateDeviceRGB());
            if cs.0.is_null() {
                return Err("CGColorSpaceCreateDeviceRGB failed".into());
            }
            let bytes_per_row = w.checked_mul(4).ok_or("image row overflow")?;
            let total_rgba = bytes_per_row.checked_mul(h).ok_or("image buffer overflow")?;
            let mut rgba = vec![0u8; total_rgba];
            // kCGImageAlphaNoneSkipLast (5) | kCGBitmapByteOrder32Big (4 << 12) => [R, G, B, X] in memory.
            const BITMAP_INFO: u32 = 5 | (4 << 12);
            let ctx = CgContextGuard(CGBitmapContextCreate(
                rgba.as_mut_ptr() as *mut c_void,
                w,
                h,
                8,
                bytes_per_row,
                cs.0,
                BITMAP_INFO,
            ));
            if ctx.0.is_null() {
                return Err("CGBitmapContextCreate failed".into());
            }
            let rect = CGRect {
                origin: CGPoint { x: 0.0, y: 0.0 },
                size: CGSize { width: w as f64, height: h as f64 },
            };
            // White background for transparent PNGs/WebPs; opaque pixels overwrite completely.
            CGContextSetRGBFillColor(ctx.0, 1.0, 1.0, 1.0, 1.0);
            CGContextFillRect(ctx.0, rect);
            CGContextDrawImage(ctx.0, rect, cg_img.0);
            let mut pixels = Vec::with_capacity(w * h * 3);
            for px in rgba.chunks_exact(4) {
                pixels.push(px[0]);
                pixels.push(px[1]);
                pixels.push(px[2]);
            }
            Ok(RgbImage { width: w, height: h, pixels })
        }
    }
}

/// Decodes encoded image bytes (PNG, JPEG, WebP, GIF, BMP, TIFF, HEIC) into RGB8 pixels.
pub fn decode_image_rgb(bytes: &[u8]) -> Result<RgbImage, String> {
    #[cfg(target_os = "macos")]
    {
        imageio::decode_rgb(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = bytes;
        Err("image decoding requires macOS ImageIO".into())
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Smart resize & grid planning (exact DeepSeek-V4.1 `inference/image_processor.py` equations)

/// Total LLM tokens occupied by an image with aligned grid `(n_llm_h, n_llm_w)`:
/// `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEWLINE]) * n_llm_h + [IMAGE_END]`.
#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// Downsampled LLM token grid `(n_llm_h, n_llm_w)` produced by the 3x3 aligner from `(best_height, best_width)`.
#[inline]
pub fn llm_grid(best_height: usize, best_width: usize, patch_size: usize, downsample_ratio: usize) -> (usize, usize) {
    let n_vit_h = best_height / patch_size;
    let n_vit_w = best_width / patch_size;
    (
        (n_vit_h + downsample_ratio - 1) / downsample_ratio,
        (n_vit_w + downsample_ratio - 1) / downsample_ratio,
    )
}

/// Largest aspect-preserving `(best_height, best_width)` (multiples of `patch_size`) whose aligned token grid
/// fits within `max_n_token`. Matches `deepseek-ai/DeepSeek-V4.1-Flash` `solve_resize_ratio`.
pub fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token.saturating_sub(2)) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        let rows = ((max_n_token.saturating_sub(2)) / 2).max(1);
        return (rows * cell, cell);
    }
    if max_h_float < 1.0 {
        let cols = max_n_token.saturating_sub(3).max(1);
        return (cell, cols * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let best_width = (((width as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    let best_height = (((height as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    (best_height, best_width)
}

/// Planned resize and token grid geometry for an input image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGridPlan {
    pub best_height: usize,
    pub best_width: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub num_tokens: usize,
}

/// Computes the exact DeepSeek-V4.1 target resolution and token grid (`plan_image_grid` + `safe_resize`).
pub fn plan_image_grid(width: usize, height: usize, cfg: &VisionConfig) -> Result<ImageGridPlan, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid image size {width}x{height}"));
    }
    let (mut w, mut h) = (width, height);
    if cfg.min_pixels > 0 && (w as u128) * (h as u128) < (cfg.min_pixels as u128) {
        let ratio = (cfg.min_pixels as f64 / ((w as f64) * (h as f64))).sqrt();
        w = ((w as f64) * ratio).floor().max(1.0) as usize;
        h = ((h as f64) * ratio).floor().max(1.0) as usize;
    }
    let p = cfg.patch_size;
    let ds = cfg.downsample_ratio;
    let mut best_width = ((w + p - 1) / p).max(1) * p;
    let mut best_height = ((h + p - 1) / p).max(1) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width, p, ds);
    if num_image_tokens(n_llm_h, n_llm_w) > cfg.max_image_tokens {
        let (sh, sw) = solve_resize_ratio(h, w, p, ds, cfg.max_image_tokens);
        best_height = sh.max(p);
        best_width = sw.max(p);
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, p, ds);
    }
    let num_tokens = num_image_tokens(n_llm_h, n_llm_w);
    if num_tokens > cfg.max_image_tokens {
        return Err(format!(
            "planned image tokens {num_tokens} exceed max_image_tokens {}",
            cfg.max_image_tokens
        ));
    }
    Ok(ImageGridPlan {
        best_height,
        best_width,
        n_vit_h: best_height / p,
        n_vit_w: best_width / p,
        n_llm_h,
        n_llm_w,
        num_tokens,
    })
}

/// Keys / Catmull-Rom cubic kernel (`a = -0.5`), matching Pillow `Image.Resampling.BICUBIC`.
#[inline]
fn bicubic_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Separable anti-aliased Catmull-Rom bicubic resize matching Pillow's `ImagingResample`.
pub fn resize_bicubic(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    // Horizontal pass: src (src_w, src_h) -> tmp (dst_w, src_h) in f32
    let mut tmp = vec![0.0f32; dst_w * src.height * 3];
    let x_scale = (src.width as f64) / (dst_w as f64);
    let x_support = 2.0 * x_scale.max(1.0);
    let x_inv_filter = 1.0 / x_scale.max(1.0);
    let mut x_taps: Vec<(usize, Vec<(usize, f64)>)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f64 + 0.5) * x_scale;
        let left = ((center - x_support).floor() as isize).max(0) as usize;
        let right = ((center + x_support).ceil() as isize).min(src.width as isize) as usize;
        let mut ws = Vec::with_capacity(right.saturating_sub(left));
        let mut sum = 0.0;
        for sx in left..right {
            let w = bicubic_weight((sx as f64 + 0.5 - center) * x_inv_filter);
            if w != 0.0 {
                ws.push((sx, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        } else {
            let sx = ((center.floor() as isize).clamp(0, src.width as isize - 1)) as usize;
            ws.push((sx, 1.0));
        }
        x_taps.push((dx, ws));
    }
    let horiz_row = |y: usize, dst_slice: &mut [f32]| {
        let src_row = y * src.width * 3;
        for (dx, ws) in &x_taps {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for &(sx, w) in ws {
                let p = src_row + sx * 3;
                r += (src.pixels[p] as f64) * w;
                g += (src.pixels[p + 1] as f64) * w;
                b += (src.pixels[p + 2] as f64) * w;
            }
            let o = dx * 3;
            dst_slice[o] = r as f32;
            dst_slice[o + 1] = g as f32;
            dst_slice[o + 2] = b as f32;
        }
    };
    let use_par = !vision_cpu_serial() && (src.width * src.height).max(dst_w * dst_h) >= 500_000;
    if !use_par {
        for (y, row_buf) in tmp.chunks_exact_mut(dst_w * 3).enumerate() {
            horiz_row(y, row_buf);
        }
    } else {
        tmp.par_chunks_exact_mut(dst_w * 3)
            .enumerate()
            .for_each(|(y, row_buf)| horiz_row(y, row_buf));
    }

    // Vertical pass: tmp (dst_w, src_h) -> out (dst_w, dst_h) in u8
    let mut pixels = vec![0u8; dst_w * dst_h * 3];
    let y_scale = (src.height as f64) / (dst_h as f64);
    let y_support = 2.0 * y_scale.max(1.0);
    let y_inv_filter = 1.0 / y_scale.max(1.0);
    let mut y_taps: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dst_h);
    for dy in 0..dst_h {
        let center = (dy as f64 + 0.5) * y_scale;
        let top = ((center - y_support).floor() as isize).max(0) as usize;
        let bottom = ((center + y_support).ceil() as isize).min(src.height as isize) as usize;
        let mut ws = Vec::with_capacity(bottom.saturating_sub(top));
        let mut sum = 0.0;
        for sy in top..bottom {
            let w = bicubic_weight((sy as f64 + 0.5 - center) * y_inv_filter);
            if w != 0.0 {
                ws.push((sy, w));
                sum += w;
            }
        }
        if sum != 0.0 {
            for (_, w) in &mut ws {
                *w /= sum;
            }
        } else {
            let sy = ((center.floor() as isize).clamp(0, src.height as isize - 1)) as usize;
            ws.push((sy, 1.0));
        }
        y_taps.push(ws);
    }
    let vert_row = |dy: usize, dst_slice: &mut [u8]| {
        let ws = &y_taps[dy];
        for dx in 0..dst_w {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for &(sy, w) in ws {
                let p = (sy * dst_w + dx) * 3;
                r += (tmp[p] as f64) * w;
                g += (tmp[p + 1] as f64) * w;
                b += (tmp[p + 2] as f64) * w;
            }
            let o = dx * 3;
            dst_slice[o] = r.round().clamp(0.0, 255.0) as u8;
            dst_slice[o + 1] = g.round().clamp(0.0, 255.0) as u8;
            dst_slice[o + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    };
    if !use_par {
        for (dy, row_buf) in pixels.chunks_exact_mut(dst_w * 3).enumerate() {
            vert_row(dy, row_buf);
        }
    } else {
        pixels
            .par_chunks_exact_mut(dst_w * 3)
            .enumerate()
            .for_each(|(dy, row_buf)| vert_row(dy, row_buf));
    }
    RgbImage { width: dst_w, height: dst_h, pixels }
}

/// Centered aspect-preserving resize + neutral gray `(127, 127, 127)` pad, matching `PIL.ImageOps.pad`.
pub fn pad_image_centered(src: &RgbImage, dst_w: usize, dst_h: usize, fill: [u8; 3]) -> RgbImage {
    let scale = (dst_w as f64 / src.width as f64).min(dst_h as f64 / src.height as f64);
    let new_w = ((src.width as f64 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src.height as f64 * scale).round() as usize).clamp(1, dst_h);
    let resized = resize_bicubic(src, new_w, new_h);
    if new_w == dst_w && new_h == dst_h {
        return resized;
    }
    let mut pixels = vec![0u8; dst_w * dst_h * 3];
    for px in pixels.chunks_exact_mut(3) {
        px.copy_from_slice(&fill);
    }
    let x0 = (dst_w - new_w) / 2;
    let y0 = (dst_h - new_h) / 2;
    for y in 0..new_h {
        let s_off = y * new_w * 3;
        let d_off = ((y0 + y) * dst_w + x0) * 3;
        pixels[d_off..d_off + new_w * 3].copy_from_slice(&resized.pixels[s_off..s_off + new_w * 3]);
    }
    RgbImage { width: dst_w, height: dst_h, pixels }
}

/// Preprocessed image patches ready for `VisionEncoder::encode`.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Flattened patches `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]` in CHW patch order,
    /// normalized with `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]` (range `[-1.0, 1.0]`).
    pub patches: Vec<f32>,
    pub plan: ImageGridPlan,
    /// SHA-256 content digest of the original image bytes (used to safely key multimodal KV caches).
    pub sha256: [u8; 32],
}

/// Resizes, pads, normalizes, and patchifies an `RgbImage` according to `VisionConfig`.
pub fn preprocess_rgb(
    img: &RgbImage,
    sha256: [u8; 32],
    cfg: &VisionConfig,
) -> Result<PreprocessedImage, String> {
    let plan = plan_image_grid(img.width, img.height, cfg)?;
    let canvas = if cfg
        .max_wh_ratio
        .is_some_and(|r| (img.width as f64) >= r * (img.height as f64))
    {
        resize_bicubic(img, plan.best_width, plan.best_height)
    } else {
        pad_image_centered(img, plan.best_width, plan.best_height, [127, 127, 127])
    };
    let p = cfg.patch_size;
    let pp = p * p;
    let patch_dim = 3 * pp;
    let n_patches = plan.n_vit_h * plan.n_vit_w;
    let mut patches = vec![0.0f32; n_patches * patch_dim];
    // (px / 255.0 - 0.5) / 0.5 == px * (2.0 / 255.0) - 1.0
    const SCALE: f32 = 2.0 / 255.0;
    let patch_row = |gy: usize, row_out: &mut [f32]| {
        for gx in 0..plan.n_vit_w {
            let patch_base = gx * patch_dim;
            for py in 0..p {
                let sy = gy * p + py;
                let row_off = sy * canvas.width;
                for px in 0..p {
                    let sx = gx * p + px;
                    let rgb_off = (row_off + sx) * 3;
                    let spatial = py * p + px;
                    // Verified against real checkpoint `vision.patch_embed.proj.weight` autocorrelation:
                    // CHW [3, 14, 14] layout (`c * 196 + py * 14 + px`).
                    row_out[patch_base + spatial] = (canvas.pixels[rgb_off] as f32) * SCALE - 1.0;
                    row_out[patch_base + pp + spatial] = (canvas.pixels[rgb_off + 1] as f32) * SCALE - 1.0;
                    row_out[patch_base + 2 * pp + spatial] = (canvas.pixels[rgb_off + 2] as f32) * SCALE - 1.0;
                }
            }
        }
    };
    let row_elems = plan.n_vit_w * patch_dim;
    if vision_cpu_serial() || n_patches < 2500 {
        for (gy, row_out) in patches.chunks_exact_mut(row_elems).enumerate() {
            patch_row(gy, row_out);
        }
    } else {
        patches
            .par_chunks_exact_mut(row_elems)
            .enumerate()
            .for_each(|(gy, row_out)| patch_row(gy, row_out));
    }
    Ok(PreprocessedImage { patches, plan, sha256 })
}

/// Decodes raw PNG/JPEG/etc. image bytes and preprocesses them for DeepSeek-V4.1 vision.
pub fn preprocess_image_bytes(bytes: &[u8], cfg: &VisionConfig) -> Result<PreprocessedImage, String> {
    let sha = sha256_bytes(bytes);
    let rgb = decode_image_rgb(bytes)?;
    preprocess_rgb(&rgb, sha, cfg)
}

/// Parses a `data:image/...;base64,...` / `file://...` URL and preprocesses the image.
pub fn preprocess_image_source(source: &str, cfg: &VisionConfig) -> Result<PreprocessedImage, String> {
    let bytes = load_image_bytes(source)?;
    preprocess_image_bytes(&bytes, cfg)
}

// ---------------------------------------------------------------------------------------------------------------
// Portable precomputed vision embeddings (for TP broadcast in Op::Admit / Op::ReadPart / Op::WarmPrefix)

/// Content-addressed span of `IMAGE_TOKEN_ID` placeholders inside a tokenized prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionSpan {
    /// Start token index in the expanded prompt.
    pub start: usize,
    /// Number of consecutive `IMAGE_TOKEN_ID` tokens (`== num_image_tokens(n_llm_h, n_llm_w)`).
    pub len: usize,
    /// SHA-256 of the source image bytes.
    pub sha256: [u8; 32],
}

/// Precomputed BF16 vision embeddings `[rows, dim]` stored as packed little-endian BF16 bytes (`rows * dim * 2`).
///
/// Transported across TP ranks inside `Op::Admit` / `Op::ReadPart` / `Op::WarmPrefix` (base64-encoded in JSON
/// only when `Some`, omitted entirely on text-only prompts for zero text-path overhead).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionEmbeds {
    pub rows: usize,
    pub dim: usize,
    pub bf16_bytes: Vec<u8>,
}

impl VisionEmbeds {
    pub fn from_array(arr: &Array) -> Result<Self, Exception> {
        if arr.ndim() != 2 {
            return Err(err(format!("VisionEmbeds::from_array expected 2D array, got {:?}", arr.shape())));
        }
        let bf16 = if arr.dtype() == Dtype::Bfloat16 && arr.is_contiguous() {
            arr.clone()
        } else {
            arr.as_dtype(Dtype::Bfloat16)?.contiguous()?
        };
        bf16.eval()?;
        let rows = bf16.shape()[0] as usize;
        let dim = bf16.shape()[1] as usize;
        let nbytes = rows * dim * 2;
        let mut bf16_bytes = vec![0u8; nbytes];
        if nbytes > 0 {
            let ptr = unsafe { mlx_sys::mlx_array_data_bfloat16(bf16.as_ptr()) as *const u8 };
            if ptr.is_null() {
                return Err(err("VisionEmbeds::from_array: null BF16 data pointer"));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, bf16_bytes.as_mut_ptr(), nbytes);
            }
        }
        Ok(Self { rows, dim, bf16_bytes })
    }

    pub fn to_array(&self) -> Result<Array, Exception> {
        let expected = self.rows.checked_mul(self.dim).and_then(|n| n.checked_mul(2)).ok_or_else(|| err("VisionEmbeds size overflow"))?;
        if self.bf16_bytes.len() != expected {
            return Err(err(format!(
                "VisionEmbeds byte length {} != expected {expected} ({}x{} BF16)",
                self.bf16_bytes.len(),
                self.rows,
                self.dim
            )));
        }
        let shape = [self.rows as i32, self.dim as i32];
        let arr = unsafe {
            Array::from_raw_data(
                self.bf16_bytes.as_ptr() as *const c_void,
                &shape,
                Dtype::Bfloat16,
            )
        };
        Ok(arr)
    }

    pub fn concat(parts: &[Self]) -> Result<Self, String> {
        let Some(first) = parts.first() else {
            return Err("cannot concat empty vision embeds".into());
        };
        let dim = first.dim;
        let mut rows = 0usize;
        let mut total_bytes = 0usize;
        for p in parts {
            if p.dim != dim {
                return Err(format!("vision embedding dim mismatch: {} vs {dim}", p.dim));
            }
            rows += p.rows;
            total_bytes += p.bf16_bytes.len();
        }
        let mut bf16_bytes = Vec::with_capacity(total_bytes);
        for p in parts {
            bf16_bytes.extend_from_slice(&p.bf16_bytes);
        }
        Ok(Self { rows, dim, bf16_bytes })
    }

    /// Slices rows `[start..start + len]` into a standalone `VisionEmbeds` (for chunked prefill / cache hits).
    pub fn slice_rows(&self, start: usize, len: usize) -> Result<Self, Exception> {
        if start + len > self.rows {
            return Err(err(format!(
                "VisionEmbeds::slice_rows({start}..{}) out of bounds for {} rows",
                start + len,
                self.rows
            )));
        }
        let row_bytes = self.dim * 2;
        let lo = start * row_bytes;
        let hi = (start + len) * row_bytes;
        Ok(Self {
            rows: len,
            dim: self.dim,
            bf16_bytes: self.bf16_bytes[lo..hi].to_vec(),
        })
    }

    pub fn to_base64(&self) -> String {
        encode_base64(&self.bf16_bytes)
    }

    pub fn from_base64(rows: usize, dim: usize, b64: &str) -> Result<Self, String> {
        let bf16_bytes = decode_base64(b64)?;
        let expected = rows.checked_mul(dim).and_then(|n| n.checked_mul(2)).ok_or("vision embeds overflow")?;
        if bf16_bytes.len() != expected {
            return Err(format!(
                "vision_bf16 decoded {} bytes, expected {expected} ({rows}x{dim} BF16)",
                bf16_bytes.len()
            ));
        }
        Ok(Self { rows, dim, bf16_bytes })
    }
}

/// Complete multimodal attachment for a prompt: concatenated BF16 embeddings + image spans for KV hashing.
#[derive(Clone, Debug)]
pub struct VisionInputs {
    pub embeds: VisionEmbeds,
    pub spans: Vec<VisionSpan>,
}

// ---------------------------------------------------------------------------------------------------------------
// Selective safetensors reader (reads ONLY the 266 vision tensors via pread, never touches LLM shards/tensors)

struct ShardReader {
    file: File,
    data_start: u64,
    tensors: HashMap<String, (String, Vec<usize>, u64, u64)>,
}

impl ShardReader {
    fn open(path: &Path) -> Result<Self, Exception> {
        let file = File::open(path)
            .map_err(|e| err(format!("vision: cannot open shard {}: {e}", path.display())))?;
        let mut hlen_buf = [0u8; 8];
        file.read_exact_at(&mut hlen_buf, 0)
            .map_err(|e| err(format!("vision: short safetensors header in {}: {e}", path.display())))?;
        let hlen = u64::from_le_bytes(hlen_buf);
        let mut hbuf = vec![0u8; hlen as usize];
        file.read_exact_at(&mut hbuf, 8)
            .map_err(|e| err(format!("vision: truncated safetensors header in {}: {e}", path.display())))?;
        let header: Value = serde_json::from_slice(&hbuf)
            .map_err(|e| err(format!("vision: invalid safetensors header JSON: {e}")))?;
        let obj = header
            .as_object()
            .ok_or_else(|| err("vision: safetensors header is not a JSON object"))?;
        let mut tensors = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let lo = v["data_offsets"][0].as_u64().unwrap_or(0);
            let hi = v["data_offsets"][1].as_u64().unwrap_or(0);
            tensors.insert(name.clone(), (dtype, shape, lo, hi));
        }
        Ok(Self { file, data_start: 8 + hlen, tensors })
    }

    fn read_tensor_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<Array, Exception> {
        let (dtype_s, shape, lo, hi) = self
            .tensors
            .get(name)
            .ok_or_else(|| err(format!("vision: tensor {name:?} missing in shard")))?;
        if shape.as_slice() != expected_shape {
            return Err(err(format!(
                "vision: tensor {name:?} shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        let nbytes = (hi - lo) as usize;
        let mut raw = vec![0u8; nbytes];
        self.file
            .read_exact_at(&mut raw, self.data_start + *lo)
            .map_err(|e| err(format!("vision: pread {name:?} failed: {e}")))?;
        let mlx_dtype = match dtype_s.as_str() {
            "BF16" => Dtype::Bfloat16,
            "F16" => Dtype::Float16,
            "F32" => Dtype::Float32,
            other => return Err(err(format!("vision: unsupported dtype {other:?} for {name:?}"))),
        };
        let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let arr = unsafe { Array::from_raw_data(raw.as_ptr() as *const c_void, &shape_i32, mlx_dtype) };
        let bf16 = if mlx_dtype == Dtype::Bfloat16 {
            arr
        } else {
            arr.as_dtype(Dtype::Bfloat16)?
        };
        Ok(bf16)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2D Axial RoPE + ViT Blocks + Aligner + VisionEncoder

/// Precomputes 2D axial RoPE `(cos, sin)` tensors `[n_h * n_w, 1, rope_dim]` in float32.
///
/// Matches `deepseek-ai/DeepSeek-V4.1-Flash` `inference/vision.py::get_vision_cos_sin`:
/// - `inv_freq = 1.0 / (theta ** (arange(0, rope_dim, 2) / rope_dim))` (`rope_dim / 2` frequencies)
/// - First `rope_dim / 2` channels encode row index `hpos`, next `rope_dim / 2` channels encode col index `wpos`.
pub fn vision_rope_cos_sin(n_h: usize, n_w: usize, rope_dim: usize, theta: f32) -> (Array, Array) {
    let half = rope_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / (rope_dim as f32)))
        .collect();
    let n = n_h * n_w;
    let mut cos_v = Vec::with_capacity(n * rope_dim);
    let mut sin_v = Vec::with_capacity(n * rope_dim);
    for hy in 0..n_h {
        let hf = hy as f32;
        for wx in 0..n_w {
            let wf = wx as f32;
            for &inv in &inv_freq {
                let f = hf * inv;
                cos_v.push(f.cos());
                sin_v.push(f.sin());
            }
            for &inv in &inv_freq {
                let f = wf * inv;
                cos_v.push(f.cos());
                sin_v.push(f.sin());
            }
        }
    }
    let shape = [n as i32, 1, rope_dim as i32];
    (Array::from_slice(&cos_v, &shape), Array::from_slice(&sin_v, &shape))
}

/// Applies 2D axial rotary embedding to `x` `[N, num_heads, head_dim]` using `cos`/`sin` `[N, 1, head_dim / 2]`.
fn apply_rotary(x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
    let dtype = x.dtype();
    let half = x.shape()[2] / 2;
    let xf = x.as_dtype(Dtype::Float32)?;
    let x1 = xf.index((.., .., ..half));
    let x2 = xf.index((.., .., half..));
    let o1 = x1.multiply(cos)?.subtract(&x2.multiply(sin)?)?;
    let o2 = x2.multiply(cos)?.add(&x1.multiply(sin)?)?;
    concatenate_axis(&[&o1, &o2], -1)?.as_dtype(dtype)
}

struct VisionBlock {
    norm1: Array,
    wqkv_t: Array,
    wqkv_bias: Array,
    wo_t: Array,
    wo_bias: Array,
    norm2: Array,
    ffn_w1_t: Array,
    ffn_w2_t: Array,
}

struct VisionMetalKernels {
    qkv_rope_bnsd: crate::fastk::MetalKernel,
    res_rmsnorm: crate::fastk::MetalKernel,
    swiglu_split: crate::fastk::MetalKernel,
    downsample_3x3: crate::fastk::MetalKernel,
}

impl VisionMetalKernels {
    fn new() -> Result<Self, Exception> {
        Ok(Self {
            qkv_rope_bnsd: crate::fastk::MetalKernel::new(
                "dsv41_vision_qkv_rope_bnsd",
                &["qkv", "bias", "cos", "sin"],
                &["q_out", "k_out", "v_out"],
                include_str!("kernels/vision_qkv_rope_bnsd.metal"),
                "",
            )?,
            res_rmsnorm: crate::fastk::MetalKernel::new(
                "dsv41_vision_res_rmsnorm",
                &["proj", "bias", "res", "norm_w"],
                &["x_out", "normed_out"],
                include_str!("kernels/vision_res_rmsnorm.metal"),
                "",
            )?,
            swiglu_split: crate::fastk::MetalKernel::new(
                "dsv41_vision_swiglu_split",
                &["gate_up"],
                &["out"],
                include_str!("kernels/vision_swiglu_split.metal"),
                "",
            )?,
            downsample_3x3: crate::fastk::MetalKernel::new(
                "dsv41_vision_downsample_3x3",
                &["x", "meta"],
                &["out"],
                include_str!("kernels/vision_downsample_3x3.metal"),
                "",
            )?,
        })
    }

    fn qkv_rope_bnsd(
        &self,
        qkv: &Array,
        bias: &Array,
        cos: &Array,
        sin: &Array,
        n_heads: i32,
        head_dim: i32,
    ) -> Result<(Array, Array, Array), Exception> {
        let n = qkv.shape()[0];
        let half = head_dim / 2;
        let mut outs = self.qkv_rope_bnsd.apply(
            &[qkv, bias, cos, sin],
            &crate::fastk::Launch {
                outputs: &[
                    (&[1, n_heads, n, head_dim], Dtype::Bfloat16),
                    (&[1, n_heads, n, head_dim], Dtype::Bfloat16),
                    (&[1, n_heads, n, head_dim], Dtype::Bfloat16),
                ],
                grid: [half, 3 * n_heads, n],
                threadgroup: [half, 1, 1],
                ints: &[("NUM_HEADS", n_heads), ("HEAD_DIM", head_dim)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let v = outs.pop().unwrap();
        let k = outs.pop().unwrap();
        let q = outs.pop().unwrap();
        Ok((q, k, v))
    }

    fn res_rmsnorm(
        &self,
        proj: &Array,
        bias: Option<&Array>,
        res: &Array,
        norm_w: &Array,
        eps: f32,
    ) -> Result<(Array, Array), Exception> {
        let sh = proj.shape();
        let (n, d) = (sh[0], sh[1]);
        let (do_bias, bias_arr) = match bias {
            Some(b) => (true, b),
            None => (false, norm_w),
        };
        let mut outs = self.res_rmsnorm.apply(
            &[proj, bias_arr, res, norm_w],
            &crate::fastk::Launch {
                outputs: &[(&[n, d], Dtype::Bfloat16), (&[n, d], Dtype::Bfloat16)],
                grid: [n * 256, 1, 1],
                threadgroup: [256, 1, 1],
                ints: &[("D", d), ("EPS_BITS", eps.to_bits() as i32)],
                dtypes: &[],
                bools: &[("DO_BIAS", do_bias)],
            },
        )?;
        let normed = outs.pop().unwrap();
        let x_out = outs.pop().unwrap();
        Ok((x_out, normed))
    }

    fn swiglu_split(&self, gate_up: &Array, inter: i32) -> Result<Array, Exception> {
        let n = gate_up.shape()[0];
        let n_vec = (inter + 3) / 4;
        let tg = 256i32;
        let gx = ((n_vec + tg - 1) / tg) * tg;
        Ok(self
            .swiglu_split
            .apply(
                &[gate_up],
                &crate::fastk::Launch {
                    outputs: &[(&[n, inter], Dtype::Bfloat16)],
                    grid: [gx, n, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[("INTER", inter)],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .pop()
            .unwrap())
    }

    fn downsample_3x3(
        &self,
        x: &Array,
        n_h: i32,
        n_w: i32,
        n_llm_h: i32,
        n_llm_w: i32,
        r: i32,
    ) -> Result<Array, Exception> {
        let c = x.shape()[1];
        let cells = n_llm_h * n_llm_w;
        let meta = Array::from_slice(&[n_h, n_w, n_llm_h, n_llm_w, r], &[5]);
        let tg = 256i32;
        let gx = ((c + tg - 1) / tg) * tg;
        Ok(self
            .downsample_3x3
            .apply(
                &[x, &meta],
                &crate::fastk::Launch {
                    outputs: &[(&[cells, c * r * r], Dtype::Bfloat16)],
                    grid: [gx, cells, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[("C", c)],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .pop()
            .unwrap())
    }
}

thread_local! {
    static VISION_KERNELS: std::cell::RefCell<Option<VisionMetalKernels>> = const { std::cell::RefCell::new(None) };
}

fn with_vision_kernels<R>(
    f: impl FnOnce(&VisionMetalKernels) -> Result<R, Exception>,
) -> Result<R, Exception> {
    VISION_KERNELS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(VisionMetalKernels::new()?);
        }
        f(guard.as_ref().expect("vision metal kernels"))
    })
}

/// Complete DeepSeek-V4.1 multimodal vision tower (32-layer ViT + 3x3 downsample + GELU Aligner + sentinels).
pub struct VisionEncoder {
    pub config: VisionConfig,
    patch_proj_t: Array,
    patch_proj_bias: Array,
    blocks: Vec<VisionBlock>,
    norm: Array,
    aligner_w1_t: Array,
    aligner_w1_bias: Array,
    aligner_w2_t: Array,
    aligner_w2_bias: Array,
    image_start: Array,
    image_newline: Array,
    image_end: Array,
    loaded_tensors: usize,
}

impl VisionEncoder {
    /// Returns true if `model_dir` contains `vision_config` in `config.json` and `vision.patch_embed.proj.weight`
    /// in `model.safetensors.index.json`.
    pub fn has_vision_weights(model_dir: impl AsRef<Path>) -> bool {
        let dir = model_dir.as_ref();
        let Ok(cfg_str) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(cfg) = serde_json::from_str::<Value>(&cfg_str) else {
            return false;
        };
        if cfg.get("vision_config").is_none() {
            return false;
        }
        let Ok(idx_str) = std::fs::read_to_string(dir.join("model.safetensors.index.json")) else {
            return false;
        };
        idx_str.contains("vision.patch_embed.proj.weight")
    }

    /// Loads ONLY the 266 vision tensors directly from their safetensors shards (~970 MB BF16 total).
    /// Never opens or evaluates any of the 80 LLM weight shards.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let config = VisionConfig::from_model_dir(dir)?;
        let idx_path = dir.join("model.safetensors.index.json");
        let idx_raw = std::fs::read_to_string(&idx_path)
            .map_err(|e| err(format!("vision: cannot read {}: {e}", idx_path.display())))?;
        let idx_val: Value = serde_json::from_str(&idx_raw)
            .map_err(|e| err(format!("vision: bad weight index: {e}")))?;
        let weight_map = idx_val["weight_map"]
            .as_object()
            .ok_or_else(|| err("vision: weight index missing weight_map"))?;

        let mut shards: HashMap<String, ShardReader> = HashMap::new();
        let mut loaded_tensors = 0usize;

        let mut load_t = |name: &str, shape: &[usize]| -> Result<Array, Exception> {
            let shard_name = weight_map
                .get(name)
                .and_then(Value::as_str)
                .ok_or_else(|| err(format!("vision: tensor {name:?} not found in weight_map")))?;
            if !shards.contains_key(shard_name) {
                shards.insert(shard_name.to_string(), ShardReader::open(&dir.join(shard_name))?);
            }
            let arr = shards[shard_name].read_tensor_bf16(name, shape)?;
            loaded_tensors += 1;
            Ok(arr)
        };

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let patch_in = config.patch_in_dim();
        let align_in = config.aligner_in_dim();
        let llm_h = config.llm_hidden_size;

        let patch_proj_t = load_t("vision.patch_embed.proj.weight", &[h, patch_in])?.t().contiguous()?;
        let patch_proj_bias = load_t("vision.patch_embed.proj.bias", &[h])?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("vision.blocks.{i}");
            let norm1 = load_t(&format!("{p}.norm1.weight"), &[h])?;
            let wqkv_t = load_t(&format!("{p}.attn.wqkv.weight"), &[3 * h, h])?.t().contiguous()?;
            let wqkv_bias = load_t(&format!("{p}.attn.wqkv.bias"), &[3 * h])?;
            let wo_t = load_t(&format!("{p}.attn.wo.weight"), &[h, h])?.t().contiguous()?;
            let wo_bias = load_t(&format!("{p}.attn.wo.bias"), &[h])?;
            let norm2 = load_t(&format!("{p}.norm2.weight"), &[h])?;
            let ffn_w1_t = load_t(&format!("{p}.ffn.w1.weight"), &[2 * inter, h])?.t().contiguous()?;
            let ffn_w2_t = load_t(&format!("{p}.ffn.w2.weight"), &[h, inter])?.t().contiguous()?;
            blocks.push(VisionBlock {
                norm1,
                wqkv_t,
                wqkv_bias,
                wo_t,
                wo_bias,
                norm2,
                ffn_w1_t,
                ffn_w2_t,
            });
        }

        let norm = load_t("vision.norm.weight", &[h])?;
        let aligner_w1_t = load_t("aligner.w1.weight", &[llm_h, align_in])?.t().contiguous()?;
        let aligner_w1_bias = load_t("aligner.w1.bias", &[llm_h])?;
        let aligner_w2_t = load_t("aligner.w2.weight", &[llm_h, llm_h])?.t().contiguous()?;
        let aligner_w2_bias = load_t("aligner.w2.bias", &[llm_h])?;
        let image_start = load_t("image_start", &[llm_h])?.reshape(&[1, llm_h as i32])?;
        let image_newline = load_t("image_newline", &[llm_h])?;
        let image_end = load_t("image_end", &[llm_h])?.reshape(&[1, llm_h as i32])?;

        // Materialize all transposed BF16 weights on device once and drop file descriptors.
        let mut to_eval: Vec<&Array> = vec![
            &patch_proj_t,
            &patch_proj_bias,
            &norm,
            &aligner_w1_t,
            &aligner_w1_bias,
            &aligner_w2_t,
            &aligner_w2_bias,
            &image_start,
            &image_newline,
            &image_end,
        ];
        for b in &blocks {
            to_eval.extend([
                &b.norm1,
                &b.wqkv_t,
                &b.wqkv_bias,
                &b.wo_t,
                &b.wo_bias,
                &b.norm2,
                &b.ffn_w1_t,
                &b.ffn_w2_t,
            ]);
        }
        mlx_rs::transforms::eval(to_eval)?;
        drop(shards);

        Ok(Self {
            config,
            patch_proj_t,
            patch_proj_bias,
            blocks,
            norm,
            aligner_w1_t,
            aligner_w1_bias,
            aligner_w2_t,
            aligner_w2_bias,
            image_start,
            image_newline,
            image_end,
            loaded_tensors,
        })
    }

    /// Number of tensors loaded from the checkpoint (266 for full DeepSeek-V4.1 vision).
    pub fn loaded_tensors(&self) -> usize {
        self.loaded_tensors
    }

    /// Runs the full vision forward pass on a preprocessed image:
    /// PatchEmbed -> 32-layer ViT (2D RoPE + full bidirectional SDPA + SwiGLU) -> `vision.norm`
    /// -> 3x3 channel-major downsample -> GELU Aligner -> `image_start`/`image_newline`/`image_end`.
    ///
    /// Returns an evaluated BF16 MLX `Array` of shape `[img.plan.num_tokens, llm_hidden_size]`.
    pub fn encode(&self, img: &PreprocessedImage) -> Result<Array, Exception> {
        let head_dim = self.config.head_dim();
        if vision_fused()
            && !self.blocks.is_empty()
            && head_dim % 2 == 0
            && head_dim / 2 <= 1024
            && img.plan.n_vit_h > 0
            && img.plan.n_vit_w > 0
        {
            self.encode_fused(img)
        } else {
            self.encode_reference(img)
        }
    }

    /// Fused Metal path for the 32-layer ViT + 3x3 downsample (replaces ~1,440 stock MLX launches with ~320).
    pub fn encode_fused(&self, img: &PreprocessedImage) -> Result<Array, Exception> {
        let cfg = &self.config;
        let n_h = img.plan.n_vit_h;
        let n_w = img.plan.n_vit_w;
        let n = (n_h * n_w) as i32;
        let h = cfg.hidden_size as i32;
        let n_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim() as i32;
        let inter = cfg.intermediate_size as i32;
        let patch_in = cfg.patch_in_dim() as i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        if img.patches.len() != (n as usize) * (patch_in as usize) {
            return Err(err(format!(
                "vision::encode: patch buffer len {} != {} * {}",
                img.patches.len(),
                n,
                patch_in
            )));
        }

        // 1. Patch embedding: [N, 588] -> [N, 1024] BF16
        let patches = Array::from_slice(&img.patches, &[n, patch_in]).as_dtype(Dtype::Bfloat16)?;
        let mut x = patches.matmul(&self.patch_proj_t)?.add(&self.patch_proj_bias)?;

        // 2. 2D axial RoPE tables: [N, 1, 32] f32
        let (cos, sin) = vision_rope_cos_sin(n_h, n_w, cfg.rope_dim(), cfg.rope_theta);

        // 3. 32 ViT blocks + fused final `vision.norm`
        let n_blocks = self.blocks.len();
        let down = with_vision_kernels(|vk| {
            let mut h1 = rms_norm(&x, &self.blocks[0].norm1, cfg.norm_eps)?;
            for (bi, blk) in self.blocks.iter().enumerate() {
                let qkv = h1.matmul(&blk.wqkv_t)?;
                let (q, k, v) = vk.qkv_rope_bnsd(&qkv, &blk.wqkv_bias, &cos, &sin, n_heads, head_dim)?;
                let attn_out = mlx_rs::fast::scaled_dot_product_attention(q, k, v, scale, None)?;
                let attn_flat = attn_out
                    .squeeze_axes(&[0])?
                    .transpose_axes(&[1, 0, 2])?
                    .reshape(&[n, h])?;
                let attn_proj = attn_flat.matmul(&blk.wo_t)?;
                let (x_mid, h2) =
                    vk.res_rmsnorm(&attn_proj, Some(&blk.wo_bias), &x, &blk.norm2, cfg.norm_eps)?;

                let gu = h2.matmul(&blk.ffn_w1_t)?;
                let act = vk.swiglu_split(&gu, inter)?;
                let ffn_out = act.matmul(&blk.ffn_w2_t)?;

                let next_norm = if bi + 1 < n_blocks {
                    &self.blocks[bi + 1].norm1
                } else {
                    &self.norm
                };
                let (x_next, h_next) = vk.res_rmsnorm(&ffn_out, None, &x_mid, next_norm, cfg.norm_eps)?;
                x = x_next;
                h1 = h_next;
            }
            // `h1` now holds final `rms_norm(x, self.norm)`! Run single-launch 3x3 downsample.
            vk.downsample_3x3(
                &h1,
                n_h as i32,
                n_w as i32,
                img.plan.n_llm_h as i32,
                img.plan.n_llm_w as i32,
                cfg.downsample_ratio as i32,
            )
        })?;

        self.finish_aligner_and_sentinels(&down, img.plan.n_llm_h as i32, img.plan.n_llm_w as i32)
    }

    /// Reference stock-op ViT + 3x3 downsample path (`DSV41_VISION_FUSED=0`).
    pub fn encode_reference(&self, img: &PreprocessedImage) -> Result<Array, Exception> {
        let cfg = &self.config;
        let n_h = img.plan.n_vit_h;
        let n_w = img.plan.n_vit_w;
        let n = (n_h * n_w) as i32;
        let h = cfg.hidden_size as i32;
        let n_heads = cfg.num_attention_heads as i32;
        let head_dim = cfg.head_dim() as i32;
        let inter = cfg.intermediate_size as i32;
        let patch_in = cfg.patch_in_dim() as i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        if img.patches.len() != (n as usize) * (patch_in as usize) {
            return Err(err(format!(
                "vision::encode: patch buffer len {} != {} * {}",
                img.patches.len(),
                n,
                patch_in
            )));
        }

        // 1. Patch embedding: [N, 588] -> [N, 1024] BF16
        let patches = Array::from_slice(&img.patches, &[n, patch_in]).as_dtype(Dtype::Bfloat16)?;
        let mut x = patches.matmul(&self.patch_proj_t)?.add(&self.patch_proj_bias)?;

        // 2. 2D axial RoPE tables: [N, 1, 32] f32
        let (cos, sin) = vision_rope_cos_sin(n_h, n_w, cfg.rope_dim(), cfg.rope_theta);

        // 3. 32 ViT blocks
        for blk in &self.blocks {
            // Self-attention sublayer
            let h1 = rms_norm(&x, &blk.norm1, cfg.norm_eps)?;
            let qkv = h1.matmul(&blk.wqkv_t)?.add(&blk.wqkv_bias)?;
            let q = qkv.index((.., ..h)).reshape(&[n, n_heads, head_dim])?;
            let k = qkv.index((.., h..2 * h)).reshape(&[n, n_heads, head_dim])?;
            let v = qkv.index((.., 2 * h..3 * h)).reshape(&[n, n_heads, head_dim])?;

            let q = apply_rotary(&q, &cos, &sin)?;
            let k = apply_rotary(&k, &cos, &sin)?;

            // SDPA expects [B=1, H=16, N, D=64] (full bidirectional attention, mask=None).
            let q_sdpa = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let k_sdpa = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let v_sdpa = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let attn_out = mlx_rs::fast::scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, scale, None,
            )?;
            let attn_out = attn_out
                .squeeze_axes(&[0])?
                .transpose_axes(&[1, 0, 2])?
                .reshape(&[n, h])?;
            let attn_proj = attn_out.matmul(&blk.wo_t)?.add(&blk.wo_bias)?;
            x = x.add(&attn_proj)?;

            // SwiGLU FFN sublayer: w1 outputs [gate (0..2816), up (2816..5632)]
            let h2 = rms_norm(&x, &blk.norm2, cfg.norm_eps)?;
            let gu = h2.matmul(&blk.ffn_w1_t)?;
            let gate = gu.index((.., ..inter));
            let up = gu.index((.., inter..));
            let ffn_out = mlx_rs::nn::silu(&gate)?.multiply(&up)?.matmul(&blk.ffn_w2_t)?;
            x = x.add(&ffn_out)?;
        }

        // 4. Final vision norm: [N, 1024]
        x = rms_norm(&x, &self.norm, cfg.norm_eps)?;

        // 5. 3x3 spatial downsample (channel-major `F.unfold` layout verified against checkpoint weights)
        let r = cfg.downsample_ratio;
        let pad_h = (r - (n_h % r)) % r;
        let pad_w = (r - (n_w % r)) % r;
        let mut grid = x.reshape(&[n_h as i32, n_w as i32, h])?;
        if pad_h > 0 || pad_w > 0 {
            let widths = [(0i32, pad_h as i32), (0, pad_w as i32), (0, 0)];
            grid = pad(&grid, &widths[..], None, None)?;
        }
        let n_llm_h = img.plan.n_llm_h as i32;
        let n_llm_w = img.plan.n_llm_w as i32;
        let r_i32 = r as i32;
        let down = grid
            .reshape(&[n_llm_h, r_i32, n_llm_w, r_i32, h])?
            .transpose_axes(&[0, 2, 4, 1, 3])?
            .reshape(&[n_llm_h * n_llm_w, cfg.aligner_in_dim() as i32])?;

        self.finish_aligner_and_sentinels(&down, n_llm_h, n_llm_w)
    }

    fn finish_aligner_and_sentinels(
        &self,
        down: &Array,
        n_llm_h: i32,
        n_llm_w: i32,
    ) -> Result<Array, Exception> {
        let llm_h = self.config.llm_hidden_size as i32;
        let aligned = down.matmul(&self.aligner_w1_t)?.add(&self.aligner_w1_bias)?;
        let aligned = mlx_rs::nn::gelu(&aligned)?;
        let aligned = aligned.matmul(&self.aligner_w2_t)?.add(&self.aligner_w2_bias)?;

        let rows_3d = aligned.reshape(&[n_llm_h, n_llm_w, llm_h])?;
        let nl = mlx_rs::ops::broadcast_to(
            self.image_newline.reshape(&[1, 1, llm_h])?,
            &[n_llm_h, 1, llm_h],
        )?;
        let with_nl = concatenate_axis(&[&rows_3d, &nl], 1)?
            .reshape(&[n_llm_h * (n_llm_w + 1), llm_h])?;
        let out = concatenate_axis(&[&self.image_start, &with_nl, &self.image_end], 0)?
            .as_dtype(Dtype::Bfloat16)?
            .contiguous()?;
        out.eval()?;
        Ok(out)
    }

    /// End-to-end helper: decode + preprocess + encode raw image bytes -> `(PreprocessedImage, VisionEmbeds)`.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<(PreprocessedImage, VisionEmbeds), Exception> {
        let prep = preprocess_image_bytes(bytes, &self.config).map_err(err)?;
        let arr = self.encode(&prep)?;
        let embeds = VisionEmbeds::from_array(&arr)?;
        Ok((prep, embeds))
    }

    /// End-to-end helper: parse data URL / file URL + decode + preprocess + encode.
    pub fn encode_source(&self, source: &str) -> Result<(PreprocessedImage, VisionEmbeds), Exception> {
        let prep = preprocess_image_source(source, &self.config).map_err(err)?;
        let arr = self.encode(&prep)?;
        let embeds = VisionEmbeds::from_array(&arr)?;
        Ok((prep, embeds))
    }
}

/// Pure-Rust minimal uncompressed PNG encoder (valid IHDR + IDAT zlib stored blocks + IEND),
/// useful for deterministic unit tests exercising the full ImageIO PNG decode -> ViT pipeline.
pub fn encode_test_png(img: &RgbImage) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }
    fn push_chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(ty);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, deflate, standard filter, non-interlaced
    push_chunk(&mut out, b"IHDR", &ihdr);

    // Raw scanlines (filter byte 0 + RGB row)
    let mut raw = Vec::with_capacity(img.height * (1 + img.width * 3));
    for y in 0..img.height {
        raw.push(0);
        let off = y * img.width * 3;
        raw.extend_from_slice(&img.pixels[off..off + img.width * 3]);
    }
    // Valid zlib wrapper with stored (uncompressed) deflate blocks (max 65535 bytes each).
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]); // CMF/FLG (deflate, 32K window, no dict)
    let mut pos = 0;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65_535);
        let is_last = pos + len >= raw.len();
        zlib.push(u8::from(is_last));
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    push_chunk(&mut out, b"IDAT", &zlib);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT_MODEL_DIR: &str = "/Users/Shared/models/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp";

    #[test]
    fn base64_round_trip_and_data_url() {
        for len in [0usize, 1, 2, 3, 4, 15, 64, 257] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let enc = encode_base64(&data);
            assert_eq!(decode_base64(&enc).unwrap(), data);
            let url = format!("data:image/png;base64,{enc}");
            assert_eq!(load_image_bytes(&url).unwrap(), data);
        }
        assert!(load_image_bytes("https://example.com/a.png").is_err());
    }

    #[test]
    fn smart_resize_respects_min_pixels_patch_size_and_max_tokens() {
        let cfg = VisionConfig::default();

        // Small synthetic image (64x64) upscales to >= min_pixels=295936 (~544x544 -> 546x546)
        let small = plan_image_grid(64, 64, &cfg).unwrap();
        assert_eq!((small.best_height, small.best_width), (546, 546));
        assert_eq!((small.n_vit_h, small.n_vit_w), (39, 39));
        assert_eq!((small.n_llm_h, small.n_llm_w), (13, 13));
        assert_eq!(small.num_tokens, 13 * 14 + 2);
        assert!(small.num_tokens <= cfg.max_image_tokens);

        // Full HD screenshot (1920x1080) downscales to fit <= 1024 tokens
        let fhd = plan_image_grid(1920, 1080, &cfg).unwrap();
        assert_eq!(fhd.best_height % cfg.patch_size, 0);
        assert_eq!(fhd.best_width % cfg.patch_size, 0);
        assert!(fhd.num_tokens <= cfg.max_image_tokens, "got {}", fhd.num_tokens);
        assert!(fhd.num_tokens > 800, "should use most of the 1024-token budget, got {}", fhd.num_tokens);

        // 4K screenshot (3840x2160)
        let uhd = plan_image_grid(3840, 2160, &cfg).unwrap();
        assert!(uhd.num_tokens <= cfg.max_image_tokens);

        // Extreme tall and extreme wide aspect ratios
        let tall = plan_image_grid(10, 10_000, &cfg).unwrap();
        assert!(tall.num_tokens <= cfg.max_image_tokens);
        let wide = plan_image_grid(20_000, 10, &cfg).unwrap();
        assert!(wide.num_tokens <= cfg.max_image_tokens);
    }

    #[test]
    fn png_decode_preserves_top_down_orientation_and_rgb_channels() {
        // 4x4 synthetic PNG: top-left=(255, 0, 0) red, top-right=(0, 255, 0) green,
        // bottom-left=(0, 0, 255) blue, bottom-right=(255, 255, 0) yellow.
        let mut pixels = vec![128u8; 4 * 4 * 3];
        pixels[0..3].copy_from_slice(&[255, 0, 0]); // (x=0, y=0)
        pixels[(3) * 3..(3) * 3 + 3].copy_from_slice(&[0, 255, 0]); // (x=3, y=0)
        pixels[(3 * 4) * 3..(3 * 4) * 3 + 3].copy_from_slice(&[0, 0, 255]); // (x=0, y=3)
        pixels[(3 * 4 + 3) * 3..(3 * 4 + 3) * 3 + 3].copy_from_slice(&[255, 255, 0]); // (x=3, y=3)
        let src = RgbImage { width: 4, height: 4, pixels };
        let png = encode_test_png(&src);
        let decoded = decode_image_rgb(&png).expect("decode synthetic PNG");
        assert_eq!(decoded.width, 4);
        assert_eq!(decoded.height, 4);
        assert_eq!(&decoded.pixels[0..3], &[255, 0, 0], "top-left must be red (not flipped)");
        assert_eq!(&decoded.pixels[3 * 3..3 * 3 + 3], &[0, 255, 0], "top-right must be green");
        assert_eq!(&decoded.pixels[(3 * 4) * 3..(3 * 4) * 3 + 3], &[0, 0, 255], "bottom-left must be blue");
        assert_eq!(
            &decoded.pixels[(3 * 4 + 3) * 3..(3 * 4 + 3) * 3 + 3],
            &[255, 255, 0],
            "bottom-right must be yellow"
        );
    }

    #[test]
    fn vision_embeds_array_slice_and_base64_round_trip() {
        let vals: Vec<f32> = (0..12 * 8).map(|i| (i as f32 - 48.0) * 0.25).collect();
        let arr = Array::from_slice(&vals, &[12, 8]).as_dtype(Dtype::Bfloat16).unwrap();
        let emb = VisionEmbeds::from_array(&arr).unwrap();
        assert_eq!((emb.rows, emb.dim, emb.bf16_bytes.len()), (12, 8, 12 * 8 * 2));

        let b64 = emb.to_base64();
        let decoded = VisionEmbeds::from_base64(emb.rows, emb.dim, &b64).unwrap();
        assert_eq!(decoded, emb);

        let sl = emb.slice_rows(3, 4).unwrap();
        let back = sl.to_array().unwrap().as_dtype(Dtype::Float32).unwrap();
        back.eval().unwrap();
        let orig_f32 = arr.as_dtype(Dtype::Float32).unwrap();
        orig_f32.eval().unwrap();
        assert_eq!(back.as_slice::<f32>(), &orig_f32.as_slice::<f32>()[3 * 8..7 * 8]);
    }

    #[test]
    fn rope_2d_and_channel_major_3x3_downsample_order() {
        // Verify 2D RoPE shape & (0, 0) identity rotation
        let (cos, sin) = vision_rope_cos_sin(3, 4, 32, 10_000.0);
        mlx_rs::transforms::eval([&cos, &sin]).unwrap();
        assert_eq!(cos.shape(), &[12, 1, 32]);
        assert_eq!(sin.shape(), &[12, 1, 32]);
        let c = cos.as_slice::<f32>();
        let s = sin.as_slice::<f32>();
        // Patch (h=0, w=0): all angles are 0 => cos=1, sin=0
        for k in 0..32 {
            assert!((c[k] - 1.0).abs() < 1e-6);
            assert!(s[k].abs() < 1e-6);
        }
        // Patch (h=0, w=1): first 16 (h) are 0, next 16 (w) are non-zero
        for k in 0..16 {
            assert!((c[32 + k] - 1.0).abs() < 1e-6);
            assert!(s[32 + k].abs() < 1e-6);
        }
        assert!((s[32 + 16] - 1.0f32.sin()).abs() < 1e-5);
        // Patch (h=1, w=0): first 16 (h) are non-zero, next 16 (w) are 0
        assert!((s[4 * 32] - 1.0f32.sin()).abs() < 1e-5);
        for k in 16..32 {
            assert!((c[4 * 32 + k] - 1.0).abs() < 1e-6);
            assert!(s[4 * 32 + k].abs() < 1e-6);
        }

        // Verify 3x3 channel-major downsample matches PyTorch `F.unfold` ([C, r_h, r_w] per cell)
        // Input [n_h=4, n_w=4, C=2] with unique value (c * 100 + y * 10 + x), padded to [6, 6, 2] -> [4, 18]
        let (n_h, n_w, ch, r) = (4usize, 4usize, 2usize, 3usize);
        let mut inp = vec![0.0f32; n_h * n_w * ch];
        for y in 0..n_h {
            for x in 0..n_w {
                for cc in 0..ch {
                    inp[(y * n_w + x) * ch + cc] = (cc * 100 + y * 10 + x) as f32;
                }
            }
        }
        let grid = Array::from_slice(&inp, &[n_h as i32, n_w as i32, ch as i32]);
        let pad_h = (r - (n_h % r)) % r;
        let pad_w = (r - (n_w % r)) % r;
        let widths = [(0i32, pad_h as i32), (0, pad_w as i32), (0, 0)];
        let padded = pad(&grid, &widths[..], None, None).unwrap();
        let down = padded
            .reshape(&[2, 3, 2, 3, 2])
            .unwrap()
            .transpose_axes(&[0, 2, 4, 1, 3])
            .unwrap()
            .reshape(&[4, 18])
            .unwrap();
        down.eval().unwrap();
        let out = down.as_slice::<f32>();
        // Cell (0, 0): c=0 gets [0,1,2, 10,11,12, 20,21,22]; c=1 gets [100,101,102, 110,111,112, 120,121,122]
        assert_eq!(
            &out[0..18],
            &[0., 1., 2., 10., 11., 12., 20., 21., 22., 100., 101., 102., 110., 111., 112., 120., 121., 122.]
        );
        // Cell (0, 1): x=3 only (x=4,5 are zero-padded)
        assert_eq!(
            &out[18..36],
            &[3., 0., 0., 13., 0., 0., 23., 0., 0., 103., 0., 0., 113., 0., 0., 123., 0., 0.]
        );
        // Cell (1, 1): only (y=3, x=3) valid, rest zero-padded
        assert_eq!(
            &out[54..72],
            &[33., 0., 0., 0., 0., 0., 0., 0., 0., 133., 0., 0., 0., 0., 0., 0., 0., 0.]
        );
    }

    #[test]
    fn real_checkpoint_loads_all_266_tensors_and_encodes_synthetic_png() {
        let model_dir = std::env::var("DSV41_TEST_MODEL_DIR")
            .unwrap_or_else(|_| DEFAULT_MODEL_DIR.to_string());
        if !VisionEncoder::has_vision_weights(&model_dir) {
            eprintln!("skipping real checkpoint vision test: {model_dir} not accessible");
            return;
        }
        let t0 = std::time::Instant::now();
        let enc = VisionEncoder::load(&model_dir).expect("load 266 vision tensors");
        assert_eq!(enc.loaded_tensors(), 266, "must load all 266 vision tensors");
        assert_eq!(enc.config.num_hidden_layers, 32);
        assert_eq!(enc.config.hidden_size, 1024);
        assert_eq!(enc.config.llm_hidden_size, 5120);
        assert_eq!(enc.config.image_token_id, IMAGE_TOKEN_ID);
        eprintln!(
            "vision: loaded {}/266 tensors in {:.2} s",
            enc.loaded_tensors(),
            t0.elapsed().as_secs_f64()
        );

        // Synthetic 64x64 gradient PNG -> data URL -> preprocess -> full 32-layer ViT + 3x3 aligner forward pass
        let (w, h) = (64usize, 64usize);
        let mut pixels = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                pixels[o] = ((x * 255) / (w - 1)) as u8;
                pixels[o + 1] = ((y * 255) / (h - 1)) as u8;
                pixels[o + 2] = (((x + y) * 127) / (w + h - 2)) as u8;
            }
        }
        let png = encode_test_png(&RgbImage { width: w, height: h, pixels });
        let data_url = format!("data:image/png;base64,{}", encode_base64(&png));
        let t1 = std::time::Instant::now();
        let (prep, embeds) = enc.encode_source(&data_url).expect("encode synthetic PNG");
        let arr = embeds.to_array().unwrap().as_dtype(Dtype::Float32).unwrap();
        arr.eval().unwrap();
        assert_eq!(arr.shape(), &[prep.plan.num_tokens as i32, 5120]);
        assert_eq!(prep.plan.num_tokens, 184); // 546x546 -> 39x39 ViT -> 13x13 LLM -> 13*(13+1)+2 = 184
        let sl = arr.as_slice::<f32>();
        assert!(sl.iter().all(|v| v.is_finite()), "vision embeddings must all be finite");
        let max_abs = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let rms = (sl.iter().map(|v| v * v).sum::<f32>() / (sl.len() as f32)).sqrt();
        assert!(max_abs > 1e-3 && rms > 1e-4, "vision embeddings should be non-trivial (rms={rms}, max={max_abs})");
        eprintln!(
            "vision: encoded 64x64 synthetic PNG -> [{}, 5120] in {:.0} ms (rms={rms:.4}, max_abs={max_abs:.4})",
            prep.plan.num_tokens,
            t1.elapsed().as_secs_f64() * 1e3
        );

        // Second distinct synthetic PNG (checkerboard) must produce genuinely distinct embeddings
        let mut pixels2 = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let v = if ((x / 8) + (y / 8)) % 2 == 0 { 240u8 } else { 15u8 };
                pixels2[o] = v;
                pixels2[o + 1] = 255 - v;
                pixels2[o + 2] = 128;
            }
        }
        let png2 = encode_test_png(&RgbImage { width: w, height: h, pixels: pixels2 });
        let (prep2, embeds2) = enc.encode_bytes(&png2).expect("encode second synthetic PNG");
        assert_eq!(prep2.plan.num_tokens, prep.plan.num_tokens);
        assert_ne!(prep2.sha256, prep.sha256);
        let arr2 = embeds2.to_array().unwrap().as_dtype(Dtype::Float32).unwrap();
        arr2.eval().unwrap();
        let diff = arr.subtract(&arr2).unwrap().abs().unwrap().max(None).unwrap();
        diff.eval().unwrap();
        assert!(diff.item::<f32>() > 1e-2, "distinct images must produce distinct embeddings");
    }

    #[test]
    fn vision_fused_kernels_parity_and_real_checkpoint_abba() {
        use std::sync::atomic::Ordering::Relaxed;

        // 1. CPU parallel vs serial preprocessing: 0-bit-diff parity + timing on 1920x1080 & 3840x2160
        let cfg = VisionConfig::default();
        let make_pattern = |w: usize, h: usize| -> RgbImage {
            let mut pixels = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let o = (y * w + x) * 3;
                    pixels[o] = ((x * 251 + y * 13) & 0xFF) as u8;
                    pixels[o + 1] = ((y * 197 + x * 7) & 0xFF) as u8;
                    pixels[o + 2] = (((x ^ y) * 37) & 0xFF) as u8;
                }
            }
            RgbImage { width: w, height: h, pixels }
        };
        for &(w, h) in &[(64usize, 64usize), (672, 544), (1024, 1024), (1920, 1080)] {
            let img = make_pattern(w, h);
            let sha = [0u8; 32];
            VISION_CPU_SERIAL.store(1, Relaxed);
            let t0 = std::time::Instant::now();
            let p_ser = preprocess_rgb(&img, sha, &cfg).unwrap();
            let ser_ms = t0.elapsed().as_secs_f64() * 1e3;

            VISION_CPU_SERIAL.store(0, Relaxed);
            let t1 = std::time::Instant::now();
            let p_par = preprocess_rgb(&img, sha, &cfg).unwrap();
            let par_ms = t1.elapsed().as_secs_f64() * 1e3;

            assert_eq!(p_ser.plan, p_par.plan);
            assert_eq!(p_ser.patches.len(), p_par.patches.len());
            let diffs = p_ser
                .patches
                .iter()
                .zip(p_par.patches.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(diffs, 0, "CPU parallel preprocess must be 0-bit-diff at {w}x{h}");
            eprintln!(
                "[ABBA vision_cpu] {w}x{h} -> {}x{} ({} patches): serial={ser_ms:.2}ms parallel={par_ms:.2}ms speedup={:.2}x (0-bit-diff)",
                p_par.plan.best_width,
                p_par.plan.best_height,
                p_par.plan.n_vit_h * p_par.plan.n_vit_w,
                ser_ms / par_ms.max(0.01),
            );
        }

        // 2. Unit-level 0-bit-diff check of `vision_qkv_rope_bnsd` and `vision_downsample_3x3` (including odd grid!)
        with_vision_kernels(|vk| {
            let (n_h, n_w, h_dim, n_heads, head_dim) = (7usize, 5usize, 1024i32, 16i32, 64i32);
            let n = (n_h * n_w) as i32;
            let qkv_vals: Vec<f32> = (0..(n * 3 * h_dim) as usize).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
            let bias_vals: Vec<f32> = (0..(3 * h_dim) as usize).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let qkv = Array::from_slice(&qkv_vals, &[n, 3 * h_dim]).as_dtype(Dtype::Bfloat16)?;
            let bias = Array::from_slice(&bias_vals, &[3 * h_dim]).as_dtype(Dtype::Bfloat16)?;
            let (cos, sin) = vision_rope_cos_sin(n_h, n_w, 32, 10_000.0);

            let (fq, fk, fv) = vk.qkv_rope_bnsd(&qkv, &bias, &cos, &sin, n_heads, head_dim)?;
            let qkv_b = qkv.add(&bias)?;
            let rq = apply_rotary(&qkv_b.index((.., ..h_dim)).reshape(&[n, n_heads, head_dim])?, &cos, &sin)?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let rk = apply_rotary(&qkv_b.index((.., h_dim..2 * h_dim)).reshape(&[n, n_heads, head_dim])?, &cos, &sin)?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let rv = qkv_b.index((.., 2 * h_dim..3 * h_dim)).reshape(&[n, n_heads, head_dim])?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            for (name, a, b) in [("Q", &fq, &rq), ("K", &fk, &rk), ("V", &fv, &rv)] {
                let d = a.ne(b)?.as_dtype(Dtype::Int32)?.sum(None)?;
                d.eval()?;
                assert_eq!(d.item::<i32>(), 0, "vision_qkv_rope_bnsd {name} value mismatch");
            }

            // Check res_rmsnorm & swiglu_split individually on exact values
            let proj_v: Vec<f32> = (0..(n * h_dim) as usize).map(|i| ((i % 23) as f32 - 11.0) * 0.2).collect();
            let res_v: Vec<f32> = (0..(n * h_dim) as usize).map(|i| ((i % 19) as f32 - 9.0) * 0.3).collect();
            let b_v: Vec<f32> = (0..h_dim as usize).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let nw_v: Vec<f32> = (0..h_dim as usize).map(|i| 0.5 + (i % 11) as f32 * 0.1).collect();
            let proj_a = Array::from_slice(&proj_v, &[n, h_dim]).as_dtype(Dtype::Bfloat16)?;
            let res_a = Array::from_slice(&res_v, &[n, h_dim]).as_dtype(Dtype::Bfloat16)?;
            let b_a = Array::from_slice(&b_v, &[h_dim]).as_dtype(Dtype::Bfloat16)?;
            let nw_a = Array::from_slice(&nw_v, &[h_dim]).as_dtype(Dtype::Bfloat16)?;
            let (fx, fnrm) = vk.res_rmsnorm(&proj_a, Some(&b_a), &res_a, &nw_a, 1e-6)?;
            let rx = res_a.add(&proj_a.add(&b_a)?)?;
            let rnrm = rms_norm(&rx, &nw_a, 1e-6)?;
            let dx = fx.ne(&rx)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let dn_cnt = fnrm.ne(&rnrm)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let dn_max = fnrm.as_dtype(Dtype::Float32)?.subtract(&rnrm.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
            let gu_v: Vec<f32> = (0..(n * 2 * 2816) as usize).map(|i| ((i % 37) as f32 - 18.0) * 0.2).collect();
            let gu_a = Array::from_slice(&gu_v, &[n, 2 * 2816]).as_dtype(Dtype::Bfloat16)?;
            let fsw = vk.swiglu_split(&gu_a, 2816)?;
            let rsw = mlx_rs::nn::silu(&gu_a.index((.., ..2816)))?.multiply(&gu_a.index((.., 2816..)))?;
            let dsw_cnt = fsw.ne(&rsw)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let dsw_max = fsw.as_dtype(Dtype::Float32)?.subtract(&rsw.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
            mlx_rs::transforms::eval([&dx, &dn_cnt, &dn_max, &dsw_cnt, &dsw_max])?;
            assert_eq!(dx.item::<i32>(), 0, "res_rmsnorm x_out mismatch");
            assert_eq!(dn_cnt.item::<i32>(), 0, "res_rmsnorm normed_out mismatch");
            assert_eq!(dsw_cnt.item::<i32>(), 0, "swiglu_split mismatch");

            // Downsample 3x3 on uneven 7x5 -> 3x2 cells
            let x_vals: Vec<f32> = (0..(n * h_dim) as usize).map(|i| ((i % 41) as f32 - 20.0) * 0.25).collect();
            let x_bf = Array::from_slice(&x_vals, &[n, h_dim]).as_dtype(Dtype::Bfloat16)?;
            let fd = vk.downsample_3x3(&x_bf, n_h as i32, n_w as i32, 3, 2, 3)?;
            let pad_h = (3 - (n_h % 3)) % 3;
            let pad_w = (3 - (n_w % 3)) % 3;
            let rd = pad(&x_bf.reshape(&[n_h as i32, n_w as i32, h_dim])?, &[(0, pad_h as i32), (0, pad_w as i32), (0, 0)][..], None, None)?
                .reshape(&[3, 3, 2, 3, h_dim])?
                .transpose_axes(&[0, 2, 4, 1, 3])?
                .reshape(&[6, h_dim * 9])?;
            let dd = fd.ne(&rd)?.as_dtype(Dtype::Int32)?.sum(None)?;
            dd.eval()?;
            assert_eq!(dd.item::<i32>(), 0, "vision_downsample_3x3 mismatch on uneven 7x5 grid");
            Ok(())
        }).unwrap();

        // 3. Full 32-layer real-checkpoint VisionEncoder parity + paired ABBA on M5 Ultra
        let model_dir = std::env::var("DSV41_TEST_MODEL_DIR")
            .unwrap_or_else(|_| DEFAULT_MODEL_DIR.to_string());
        if !VisionEncoder::has_vision_weights(&model_dir) {
            eprintln!("skipping real vision ABBA: {model_dir} not found");
            return;
        }
        let enc = VisionEncoder::load(&model_dir).expect("load 266 vision tensors");

        for &(w, h) in &[(64usize, 64usize), (672, 544), (1024, 1024), (1920, 1080)] {
            let prep = preprocess_rgb(&make_pattern(w, h), [0u8; 32], &enc.config).unwrap();
            // Warmup both paths + numerical parity check
            let ref_out = enc.encode_reference(&prep).unwrap();
            let fus_out = enc.encode_fused(&prep).unwrap();
            let ref_f = ref_out.as_dtype(Dtype::Float32).unwrap();
            let fus_f = fus_out.as_dtype(Dtype::Float32).unwrap();
            let max_d = ref_f.subtract(&fus_f).unwrap().abs().unwrap().max(None).unwrap();
            let mean_d = ref_f.subtract(&fus_f).unwrap().abs().unwrap().mean(None).unwrap();
            let ref_rms = ref_f.square().unwrap().mean(None).unwrap().sqrt().unwrap();
            let dot = ref_f.multiply(&fus_f).unwrap().sum(None).unwrap();
            let n1 = ref_f.square().unwrap().sum(None).unwrap().sqrt().unwrap();
            let n2 = fus_f.square().unwrap().sum(None).unwrap().sqrt().unwrap();
            let cos_sim = dot.divide(&n1.multiply(&n2).unwrap()).unwrap();
            mlx_rs::transforms::eval([&max_d, &mean_d, &ref_rms, &cos_sim]).unwrap();
            assert!(
                cos_sim.item::<f32>() > 0.999,
                "vision cosine similarity too low at {w}x{h}: {}",
                cos_sim.item::<f32>()
            );

            // Paired ABBA timing
            let time_ref = || -> f64 {
                let t = std::time::Instant::now();
                let _ = enc.encode_reference(&prep).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            };
            let time_fus = || -> f64 {
                let t = std::time::Instant::now();
                let _ = enc.encode_fused(&prep).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            };
            let a1 = time_ref();
            let b1 = time_fus();
            let b2 = time_fus();
            let a2 = time_ref();
            let r_ms = 0.5 * (a1 + a2);
            let f_ms = 0.5 * (b1 + b2);
            eprintln!(
                "[ABBA vision_gpu] {w}x{h} ({} patches -> {} tok): ref={r_ms:.1}ms fused={f_ms:.1}ms speedup={:.2}x (A={a1:.1}/{a2:.1} B={b1:.1}/{b2:.1}) | cos={:.6} mean_diff={:.2e} max_diff={:.2e} rms={:.3}",
                prep.plan.n_vit_h * prep.plan.n_vit_w,
                prep.plan.num_tokens,
                r_ms / f_ms,
                cos_sim.item::<f32>(),
                mean_d.item::<f32>(),
                max_d.item::<f32>(),
                ref_rms.item::<f32>(),
            );
        }
    }
}
