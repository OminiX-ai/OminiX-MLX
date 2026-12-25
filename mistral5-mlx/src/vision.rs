//! Pixtral 30-layer Vision Encoder + Spatial 2x2 PatchMerger + VisionLanguageAdapter for Mistral 5 Flash.

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::config::VisionEncoderConfig;
use crate::mxfp4::{fast_rms_norm, fast_sdpa};

pub struct VisionLayer {
    pub attn_norm: Array, // [2048]
    pub wq: Array,        // [2048, 2048]
    pub wk: Array,        // [2048, 2048]
    pub wv: Array,        // [2048, 2048]
    pub wo: Array,        // [2048, 2048]
    pub ffn_norm: Array,  // [2048]
    pub w1: Array,        // [6144, 2048]
    pub w2: Array,        // [2048, 6144]
    pub w3: Array,        // [6144, 2048]
}

pub struct Mistral5Vision {
    pub cfg: VisionEncoderConfig,
    /// `[2048, 3 * 14 * 14]` BF16 reshaped from `[2048, 3, 14, 14]` for single-GEMM patch projection.
    pub patch_proj: Array,
    pub ln_pre: Array,                // [2048]
    pub layers: Vec<VisionLayer>,     // 30 layers
    pub pre_mm_projector_norm: Array, // [2048]
    pub patch_merger: Array,          // [2048, 8192]
    pub adapter_w_in: Array,          // [5632, 2048]
    pub adapter_w_out: Array,         // [5632, 5632]
    pub norm_eps: f32,
}

impl Mistral5Vision {
    pub fn load(rank_dir: &Path, cfg: VisionEncoderConfig, norm_eps: f32) -> Result<Self, Exception> {
        let path = rank_dir.join("vision.safetensors");
        let mut map: HashMap<String, Array> = Array::load_safetensors(&path)
            .map_err(|e| Exception::custom(format!("failed to load {}: {e}", path.display())))?;
        let mut take = |k: &str| -> Result<Array, Exception> {
            map.remove(k)
                .ok_or_else(|| Exception::custom(format!("missing vision key: {k}")))
        };

        let patch_conv = take("vision_encoder.patch_conv.weight")?; // [2048, 3, 14, 14]
        let patch_proj = patch_conv.reshape(&[
            cfg.hidden_size,
            cfg.num_channels * cfg.patch_size * cfg.patch_size,
        ])?;
        let ln_pre = take("vision_encoder.ln_pre.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{i}");
            layers.push(VisionLayer {
                attn_norm: take(&format!("{p}.attention_norm.weight"))?,
                wq: take(&format!("{p}.attention.wq.weight"))?,
                wk: take(&format!("{p}.attention.wk.weight"))?,
                wv: take(&format!("{p}.attention.wv.weight"))?,
                wo: take(&format!("{p}.attention.wo.weight"))?,
                ffn_norm: take(&format!("{p}.ffn_norm.weight"))?,
                w1: take(&format!("{p}.feed_forward.w1.weight"))?,
                w2: take(&format!("{p}.feed_forward.w2.weight"))?,
                w3: take(&format!("{p}.feed_forward.w3.weight"))?,
            });
        }

        let pre_mm_projector_norm = take("pre_mm_projector_norm.weight")?;
        let patch_merger = take("patch_merger.merging_layer.weight")?;
        let adapter_w_in = take("vision_language_adapter.w_in.weight")?;
        let adapter_w_out = take("vision_language_adapter.w_out.weight")?;

        Ok(Self {
            cfg,
            patch_proj,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
            norm_eps,
        })
    }

    /// Compute resized image target dimensions `(h_px, w_px)` divisible by `patch_size * spatial_merge_size` (28)
    /// and within `max_image_size` (1540), plus merged grid `(mh, mw)`.
    pub fn target_size(&self, orig_w: u32, orig_h: u32, low_detail: bool) -> (u32, u32, usize, usize) {
        let max_side = if low_detail {
            512u32.min(self.cfg.max_image_size as u32)
        } else {
            self.cfg.max_image_size as u32
        };
        let unit = (self.cfg.patch_size * self.cfg.spatial_merge_size) as u32; // 28
        let mut h = orig_h.max(unit);
        let mut w = orig_w.max(unit);
        let longest = h.max(w);
        if longest > max_side {
            let ratio = max_side as f64 / longest as f64;
            h = ((h as f64 * ratio).round() as u32).max(unit);
            w = ((w as f64 * ratio).round() as u32).max(unit);
        }
        // Round to nearest multiple of `unit`, clamped to [unit, max_side]
        let rh = (((h + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
        let rw = (((w + unit / 2) / unit) * unit).clamp(unit, (max_side / unit) * unit);
        let mh = (rh / unit) as usize;
        let mw = (rw / unit) as usize;
        (rh, rw, mh, mw)
    }

    /// Decode PNG/JPEG/WebP image bytes on CPU into normalized patches `[H_p * W_p, 3 * 14 * 14]` F32 + `(H_p, W_p, mh, mw)`.
    pub fn preprocess_image_bytes(
        &self,
        bytes: &[u8],
        low_detail: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize), String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("failed to decode image: {e}"))?
            .to_rgb8();
        let (rh, rw, mh, mw) = self.target_size(img.width(), img.height(), low_detail);
        let resized = image::imageops::resize(
            &img,
            rw,
            rh,
            image::imageops::FilterType::CatmullRom,
        );
        let ps = self.cfg.patch_size as usize;
        let hp = (rh as usize) / ps;
        let wp = (rw as usize) / ps;
        const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
        const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

        let mut patches = vec![0.0f32; hp * wp * 3 * ps * ps];
        let mut idx = 0usize;
        for py in 0..hp {
            for px in 0..wp {
                // CHW layout matching `patch_conv.weight [2048, 3, 14, 14]`
                for c in 0..3usize {
                    let m = MEAN[c];
                    let inv_s = 1.0 / STD[c];
                    for dy in 0..ps {
                        let y = (py * ps + dy) as u32;
                        for dx in 0..ps {
                            let x = (px * ps + dx) as u32;
                            let v = resized.get_pixel(x, y).0[c] as f32 / 255.0;
                            patches[idx] = (v - m) * inv_s;
                            idx += 1;
                        }
                    }
                }
            }
        }
        Ok((patches, hp, wp, mh, mw))
    }

    fn build_2d_rope(&self, hp: usize, wp: usize) -> Result<(Array, Array), Exception> {
        let head_dim = (self.cfg.hidden_size / self.cfg.num_attention_heads) as usize; // 128
        let half = head_dim / 2; // 64 (32 for h, 32 for w)
        let quarter = half / 2; // 32
        let theta = self.cfg.rope_theta as f64;
        let mut inv_h = Vec::with_capacity(quarter);
        let mut inv_w = Vec::with_capacity(quarter);
        for i in 0..quarter {
            // Standard Pixtral 2D RoPE: even freqs -> height, odd freqs -> width
            let fh = 1.0 / theta.powf((4 * i) as f64 / head_dim as f64);
            let fw = 1.0 / theta.powf((4 * i + 2) as f64 / head_dim as f64);
            inv_h.push(fh as f32);
            inv_w.push(fw as f32);
        }
        let n = hp * wp;
        let mut cos_v = vec![0.0f32; n * half];
        let mut sin_v = vec![0.0f32; n * half];
        for r in 0..hp {
            for c in 0..wp {
                let row = r * wp + c;
                let base = row * half;
                for i in 0..quarter {
                    let ah = (r as f32) * inv_h[i];
                    let aw = (c as f32) * inv_w[i];
                    // Official Pixtral precompute_freqs_cis_2d: cat([freqs_h, freqs_w], dim=-1)
                    cos_v[base + i] = ah.cos();
                    sin_v[base + i] = ah.sin();
                    cos_v[base + quarter + i] = aw.cos();
                    sin_v[base + quarter + i] = aw.sin();
                }
            }
        }
        let cos = Array::from_slice(&cos_v, &[1, 1, n as i32, half as i32]).as_dtype(Dtype::Bfloat16)?;
        let sin = Array::from_slice(&sin_v, &[1, 1, n as i32, half as i32]).as_dtype(Dtype::Bfloat16)?;
        Ok((cos, sin))
    }

    fn apply_rope_interleaved(x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
        // x: [1, H, N, D], cos/sin: [1, 1, N, D/2]
        let s = x.shape();
        let half = s[3] / 2;
        let x2 = x.reshape(&[s[0], s[1], s[2], half, 2])?;
        let x_even = x2.index((.., .., .., .., 0));
        let x_odd = x2.index((.., .., .., .., 1));
        let out_even = x_even.multiply(cos)?.subtract(&x_odd.multiply(sin)?)?;
        let out_odd = x_odd.multiply(cos)?.add(&x_even.multiply(sin)?)?;
        let stacked = mlx_rs::ops::stack_axis(&[&out_even, &out_odd], -1)?;
        stacked.reshape(s)
    }

    /// Encode preprocessed patches on GPU -> `[mh * mw, 5632]` BF16 language embeddings.
    pub fn encode_patches(
        &self,
        patches: &[f32],
        hp: usize,
        wp: usize,
    ) -> Result<Array, Exception> {
        let n = (hp * wp) as i32;
        let p_dim = self.cfg.num_channels * self.cfg.patch_size * self.cfg.patch_size;
        let x_in = Array::from_slice(patches, &[n, p_dim]).as_dtype(Dtype::Bfloat16)?;
        let mut h = mlx_rs::ops::matmul(&x_in, &self.patch_proj.t())?; // [N, 2048]
        h = fast_rms_norm(&h, &self.ln_pre, 1e-5)?;

        let n_heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.hidden_size / n_heads;
        let scale = (head_dim as f32).powf(-0.5);
        let (cos, sin) = self.build_2d_rope(hp, wp)?;

        for layer in &self.layers {
            let xn = fast_rms_norm(&h, &layer.attn_norm, 1e-5)?;
            let q = mlx_rs::ops::matmul(&xn, &layer.wq.t())?
                .reshape(&[1, n, n_heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = mlx_rs::ops::matmul(&xn, &layer.wk.t())?
                .reshape(&[1, n, n_heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = mlx_rs::ops::matmul(&xn, &layer.wv.t())?
                .reshape(&[1, n, n_heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;

            let q = Self::apply_rope_interleaved(&q, &cos, &sin)?;
            let k = Self::apply_rope_interleaved(&k, &cos, &sin)?;
            let a = fast_sdpa(&q, &k, &v, scale, false)?;
            let a = a
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[n, self.cfg.hidden_size])?;
            let attn_out = mlx_rs::ops::matmul(&a, &layer.wo.t())?;
            h = h.add(&attn_out)?;

            let fn_in = fast_rms_norm(&h, &layer.ffn_norm, 1e-5)?;
            let g = mlx_rs::ops::matmul(&fn_in, &layer.w1.t())?;
            let u = mlx_rs::ops::matmul(&fn_in, &layer.w3.t())?;
            let silu_g = g.multiply(&mlx_rs::ops::sigmoid(&g)?)?;
            let ffn_out = mlx_rs::ops::matmul(&silu_g.multiply(&u)?, &layer.w2.t())?;
            h = h.add(&ffn_out)?;
        }

        // Pre-projector RMSNorm -> 2x2 Spatial PatchMerger -> VisionLanguageAdapter (GELU tanh)
        if self.cfg.add_pre_mm_projector_layer_norm {
            h = fast_rms_norm(&h, &self.pre_mm_projector_norm, self.norm_eps)?;
        }
        let sm = self.cfg.spatial_merge_size as usize;
        let mh = hp / sm;
        let mw = wp / sm;
        let d = self.cfg.hidden_size;
        let merged = h
            .reshape(&[mh as i32, sm as i32, mw as i32, sm as i32, d])?
            // Official Pixtral PatchMerger (F.unfold channel-major): [mh, mw, D, sm_y, sm_x] -> [mh*mw, D*sm*sm]
            .transpose_axes(&[0, 2, 4, 1, 3])?
            .reshape(&[(mh * mw) as i32, d * (sm * sm) as i32])?;
        let merged = mlx_rs::ops::matmul(&merged, &self.patch_merger.t())?; // [mh*mw, 2048]
        let a_in = mlx_rs::ops::matmul(&merged, &self.adapter_w_in.t())?; // [mh*mw, 5632]
        // Exact PyTorch nn.GELU(): 0.5 * x * (1 + erf(x / sqrt(2)))
        let xf = a_in.as_dtype(Dtype::Float32)?;
        let inv_sqrt2 = Array::from_f32(std::f32::consts::FRAC_1_SQRT_2);
        let gelu = xf
            .multiply(Array::from_f32(0.5))?
            .multiply(&Array::from_f32(1.0).add(&mlx_rs::ops::erf(&xf.multiply(&inv_sqrt2)?)?)?)?
            .as_dtype(Dtype::Bfloat16)?;
        mlx_rs::ops::matmul(&gelu, &self.adapter_w_out.t())
    }
}
