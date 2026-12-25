//! Native 24-layer BF16 GLM-5.4 Vision Tower (`GlmLoopVisionModel`), image preprocessor,
//! and exact 3-axis multimodal MRoPE position generator (`get_rope_index`).

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{error::Exception, ops::indexing::IndexOp, Array, Dtype};

use crate::attn::{fast_layer_norm_f32, fast_rms_norm, fast_sdpa};
use crate::config::{Glm54VisionConfig, ImageProcessorConfig};

pub struct VisionLinear {
    pub weight_t: Array,     // [in_dim, out_dim] BF16
    pub bias: Option<Array>, // [out_dim] BF16
}

impl VisionLinear {
    pub fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = mlx_rs::ops::matmul(x, &self.weight_t)?;
        match &self.bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }
}

pub struct VisionBlock {
    pub norm1: Array,
    pub norm2: Array,
    pub qkv: VisionLinear,
    pub proj: VisionLinear,
    pub q_norm: Array,
    pub k_norm: Array,
    pub gate_proj: VisionLinear,
    pub up_proj: VisionLinear,
    pub down_proj: VisionLinear,
}

pub struct VisionPatchMerger {
    pub proj: VisionLinear,
    pub post_norm_w: Array, // F32
    pub post_norm_b: Array, // F32
    pub gate_proj: VisionLinear,
    pub up_proj: VisionLinear,
    pub down_proj: VisionLinear,
}

pub struct Glm54VisionModel {
    pub cfg: Glm54VisionConfig,
    /// Flattened Conv3d `[in_c * tp * ps * ps, hidden_size]` BF16 + bias `[hidden_size]` BF16.
    pub patch_embed: VisionLinear,
    pub blocks: Vec<VisionBlock>,
    pub post_layernorm: Array,
    /// Flattened Conv2d `[hidden_size * merge * merge, out_hidden_size]` BF16 + bias `[out_hidden_size]` BF16.
    pub downsample: VisionLinear,
    pub merger: VisionPatchMerger,
    /// Precomputed axial 2D RoPE inverse frequencies `[head_dim / 4]` F32.
    pub inv_freq: Vec<f32>,
}

fn take_t(map: &mut HashMap<String, Array>, key: &str) -> Result<Array, Exception> {
    map.remove(key)
        .ok_or_else(|| Exception::custom(format!("missing vision tensor: {key}")))
}

fn take_bf16(map: &mut HashMap<String, Array>, key: &str) -> Result<Array, Exception> {
    let a = take_t(map, key)?;
    if a.dtype() == Dtype::Bfloat16 {
        Ok(a)
    } else {
        a.as_dtype(Dtype::Bfloat16)
    }
}

fn take_vlin(
    map: &mut HashMap<String, Array>,
    prefix: &str,
    has_bias: bool,
) -> Result<VisionLinear, Exception> {
    let w = take_bf16(map, &format!("{prefix}.weight"))?;
    let weight_t = mlx_rs::ops::contiguous(&w.t())?;
    let bias = if has_bias {
        Some(take_bf16(map, &format!("{prefix}.bias"))?)
    } else {
        None
    };
    Ok(VisionLinear { weight_t, bias })
}

impl Glm54VisionModel {
    pub fn load_from_safetensors(
        cfg: &Glm54VisionConfig,
        path: &Path,
        strip_prefix: &str,
    ) -> Result<Self, Exception> {
        let raw_map =
            Array::load_safetensors(path).map_err(|e| Exception::custom(e.to_string()))?;
        let mut map = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            let short = k.strip_prefix(strip_prefix).unwrap_or(&k).to_string();
            map.insert(short, v);
        }
        Self::from_tensor_map(cfg, &mut map)
    }

    pub fn from_tensor_map(
        cfg: &Glm54VisionConfig,
        map: &mut HashMap<String, Array>,
    ) -> Result<Self, Exception> {
        // patch_embed.proj: [out=1024, in_c=3, tp=2, ps=14, ps=14] -> flatten to [1176, 1024]
        let pe_w = take_bf16(map, "patch_embed.proj.weight")?;
        let pe_in = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let pe_wt = mlx_rs::ops::contiguous(&pe_w.reshape(&[cfg.hidden_size, pe_in])?.t())?;
        let pe_b = take_bf16(map, "patch_embed.proj.bias")?;
        let patch_embed = VisionLinear {
            weight_t: pe_wt,
            bias: Some(pe_b),
        };

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("blocks.{i}");
            let norm1 = take_bf16(map, &format!("{p}.norm1.weight"))?;
            let norm2 = take_bf16(map, &format!("{p}.norm2.weight"))?;
            let qkv = take_vlin(map, &format!("{p}.attn.qkv"), cfg.attention_bias)?;
            let proj = take_vlin(map, &format!("{p}.attn.proj"), cfg.attention_bias)?;
            let q_norm = take_bf16(map, &format!("{p}.attn.q_norm.weight"))?;
            let k_norm = take_bf16(map, &format!("{p}.attn.k_norm.weight"))?;
            let gate_proj = take_vlin(map, &format!("{p}.mlp.gate_proj"), cfg.attention_bias)?;
            let up_proj = take_vlin(map, &format!("{p}.mlp.up_proj"), cfg.attention_bias)?;
            let down_proj = take_vlin(map, &format!("{p}.mlp.down_proj"), cfg.attention_bias)?;
            blocks.push(VisionBlock {
                norm1,
                norm2,
                qkv,
                proj,
                q_norm,
                k_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let post_layernorm = take_bf16(map, "post_layernorm.weight")?;

        // downsample: Conv2d [out_hidden=6144, hidden=1024, m=2, m=2] -> flatten [4096, 6144]
        let ds_w = take_bf16(map, "downsample.weight")?;
        let ds_in = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let ds_wt = mlx_rs::ops::contiguous(&ds_w.reshape(&[cfg.out_hidden_size, ds_in])?.t())?;
        let ds_b = take_bf16(map, "downsample.bias")?;
        let downsample = VisionLinear {
            weight_t: ds_wt,
            bias: Some(ds_b),
        };

        let merger = VisionPatchMerger {
            proj: take_vlin(map, "merger.proj", false)?,
            post_norm_w: take_t(map, "merger.post_projection_norm.weight")?
                .as_dtype(Dtype::Float32)?,
            post_norm_b: take_t(map, "merger.post_projection_norm.bias")?
                .as_dtype(Dtype::Float32)?,
            gate_proj: take_vlin(map, "merger.gate_proj", false)?,
            up_proj: take_vlin(map, "merger.up_proj", false)?,
            down_proj: take_vlin(map, "merger.down_proj", false)?,
        };

        // Axial 2D RoPE inv_freq: spatial_dim = head_dim / 2, len = spatial_dim / 2 = head_dim / 4
        let spatial_dim = (cfg.head_dim() / 2) as usize;
        let theta = cfg.rope_theta() as f64;
        let inv_freq: Vec<f32> = (0..(spatial_dim / 2))
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / spatial_dim as f64)) as f32)
            .collect();

        let model = Self {
            cfg: cfg.clone(),
            patch_embed,
            blocks,
            post_layernorm,
            downsample,
            merger,
            inv_freq,
        };
        model.eval_weights()?;
        Ok(model)
    }

    pub fn eval_weights(&self) -> Result<(), Exception> {
        let mut refs: Vec<&Array> = vec![
            &self.patch_embed.weight_t,
            &self.post_layernorm,
            &self.downsample.weight_t,
            &self.merger.proj.weight_t,
            &self.merger.post_norm_w,
            &self.merger.post_norm_b,
            &self.merger.gate_proj.weight_t,
            &self.merger.up_proj.weight_t,
            &self.merger.down_proj.weight_t,
        ];
        if let Some(ref b) = self.patch_embed.bias {
            refs.push(b);
        }
        if let Some(ref b) = self.downsample.bias {
            refs.push(b);
        }
        for blk in &self.blocks {
            refs.push(&blk.norm1);
            refs.push(&blk.norm2);
            refs.push(&blk.qkv.weight_t);
            refs.push(&blk.proj.weight_t);
            refs.push(&blk.q_norm);
            refs.push(&blk.k_norm);
            refs.push(&blk.gate_proj.weight_t);
            refs.push(&blk.up_proj.weight_t);
            refs.push(&blk.down_proj.weight_t);
            if let Some(ref b) = blk.qkv.bias {
                refs.push(b);
            }
            if let Some(ref b) = blk.proj.bias {
                refs.push(b);
            }
            if let Some(ref b) = blk.gate_proj.bias {
                refs.push(b);
            }
            if let Some(ref b) = blk.up_proj.bias {
                refs.push(b);
            }
            if let Some(ref b) = blk.down_proj.bias {
                refs.push(b);
            }
        }
        mlx_rs::transforms::eval(refs)
    }

    /// Encode packed image patches `pixel_values [N_patches, in_c * tp * ps * ps]` (BF16/F32)
    /// for one or more images described by `grid_thw` (`&[[t, h, w]]`).
    /// Returns merged visual token embeddings `[N_merged, out_hidden_size]` (BF16).
    pub fn forward(&self, pixel_values: &Array, grid_thw: &[[i32; 3]]) -> Result<Array, Exception> {
        let pv = if pixel_values.dtype() == Dtype::Bfloat16 {
            pixel_values.clone()
        } else {
            pixel_values.as_dtype(Dtype::Bfloat16)?
        };
        let mut h = self.patch_embed.forward(&pv)?; // [N_patches, hidden_size]
        let n_patches = h.shape()[0];
        let num_heads = self.cfg.num_heads;
        let head_dim = self.cfg.head_dim();
        let scale = (head_dim as f32).powf(-0.5);
        let m = self.cfg.spatial_merge_size;

        // Compute block-major 2D axial RoPE cos/sin [N_patches, 1, head_dim] F32
        let (cos, sin) = self.build_axial_rope(grid_thw)?;
        // Per-frame chunk lengths (t frames of h*w patches each)
        let mut chunk_lens: Vec<i32> = Vec::new();
        for &[t, gh, gw] in grid_thw {
            for _ in 0..t {
                chunk_lens.push(gh * gw);
            }
        }

        for blk in &self.blocks {
            let xn = fast_rms_norm(&h, &blk.norm1, self.cfg.rms_norm_eps)?;
            let qkv = blk
                .qkv
                .forward(&xn)?
                .reshape(&[n_patches, 3, num_heads, head_dim])?;
            let q_raw = qkv.index((.., 0, .., ..));
            let k_raw = qkv.index((.., 1, .., ..));
            let v_raw = qkv.index((.., 2, .., ..));

            let q_n = fast_rms_norm(&q_raw, &blk.q_norm, self.cfg.rms_norm_eps)?;
            let k_n = fast_rms_norm(&k_raw, &blk.k_norm, self.cfg.rms_norm_eps)?;

            let q_rot = apply_vision_rope(&q_n, &cos, &sin)?;
            let k_rot = apply_vision_rope(&k_n, &cos, &sin)?;

            // Variable-length non-causal attention per image/frame chunk
            let attn_out = if chunk_lens.len() == 1 {
                let q4 = q_rot.transpose_axes(&[1, 0, 2])?.reshape(&[1, num_heads, n_patches, head_dim])?;
                let k4 = k_rot.transpose_axes(&[1, 0, 2])?.reshape(&[1, num_heads, n_patches, head_dim])?;
                let v4 = v_raw.transpose_axes(&[1, 0, 2])?.reshape(&[1, num_heads, n_patches, head_dim])?;
                fast_sdpa(&q4, &k4, &v4, scale, None, false)?
                    .transpose_axes(&[0, 2, 1, 3])?
                    .reshape(&[n_patches, num_heads * head_dim])?
            } else {
                let mut outs = Vec::with_capacity(chunk_lens.len());
                let mut cur = 0i32;
                for &clen in &chunk_lens {
                    let q4 = q_rot
                        .index((cur..cur + clen, .., ..))
                        .transpose_axes(&[1, 0, 2])?
                        .reshape(&[1, num_heads, clen, head_dim])?;
                    let k4 = k_rot
                        .index((cur..cur + clen, .., ..))
                        .transpose_axes(&[1, 0, 2])?
                        .reshape(&[1, num_heads, clen, head_dim])?;
                    let v4 = v_raw
                        .index((cur..cur + clen, .., ..))
                        .transpose_axes(&[1, 0, 2])?
                        .reshape(&[1, num_heads, clen, head_dim])?;
                    let o = fast_sdpa(&q4, &k4, &v4, scale, None, false)?
                        .transpose_axes(&[0, 2, 1, 3])?
                        .reshape(&[clen, num_heads * head_dim])?;
                    outs.push(o);
                    cur += clen;
                }
                let refs: Vec<&Array> = outs.iter().collect();
                mlx_rs::ops::concatenate_axis(&refs, 0)?
            };

            let attn_proj = blk.proj.forward(&attn_out)?;
            h = h.add(&attn_proj)?;

            // Vision SwiGLU MLP
            let mn = fast_rms_norm(&h, &blk.norm2, self.cfg.rms_norm_eps)?;
            let mut gate = blk.gate_proj.forward(&mn)?;
            let mut up = blk.up_proj.forward(&mn)?;
            if let Some(lim) = self.cfg.swiglu_limit {
                if lim > 0.0 {
                    let hi = Array::from_f32(lim).as_dtype(gate.dtype())?;
                    let lo = Array::from_f32(-lim).as_dtype(up.dtype())?;
                    gate = mlx_rs::ops::minimum(&gate, &hi)?;
                    up = mlx_rs::ops::clip(&up, (&lo, &hi))?;
                }
            }
            let g32 = gate.as_dtype(Dtype::Float32)?;
            let act = g32
                .multiply(mlx_rs::ops::sigmoid(&g32)?)?
                .multiply(&up.as_dtype(Dtype::Float32)?)?
                .as_dtype(Dtype::Bfloat16)?;
            let mlp_out = blk.down_proj.forward(&act)?;
            h = h.add(&mlp_out)?;
        }

        // post_layernorm -> spatial 2x2 downsample (Conv2d stride=2 kernel=2 equivalent)
        h = fast_rms_norm(&h, &self.post_layernorm, self.cfg.rms_norm_eps)?;
        let n_merged = n_patches / (m * m);
        // [N_merged, m, m, C] -> [N_merged, C, m, m] -> [N_merged, C * m * m]
        let ds_in = h
            .reshape(&[n_merged, m, m, self.cfg.hidden_size])?
            .transpose_axes(&[0, 3, 1, 2])?
            .reshape(&[n_merged, self.cfg.hidden_size * m * m])?;
        let ds_out = self.downsample.forward(&ds_in)?; // [N_merged, out_hidden_size]

        // PatchMerger: proj -> LayerNorm(eps) -> exact GELU -> SwiGLU
        let mp = self.merger.proj.forward(&ds_out)?;
        let mn = fast_layer_norm_f32(
            &mp,
            &self.merger.post_norm_w,
            &self.merger.post_norm_b,
            self.cfg.rms_norm_eps,
        )?;
        let mg = gelu_exact_bf16(&mn)?;
        let mut gate = self.merger.gate_proj.forward(&mg)?;
        let mut up = self.merger.up_proj.forward(&mg)?;
        if let Some(lim) = self.cfg.swiglu_limit {
            if lim > 0.0 {
                let hi = Array::from_f32(lim).as_dtype(gate.dtype())?;
                let lo = Array::from_f32(-lim).as_dtype(up.dtype())?;
                gate = mlx_rs::ops::minimum(&gate, &hi)?;
                up = mlx_rs::ops::clip(&up, (&lo, &hi))?;
            }
        }
        let g32 = gate.as_dtype(Dtype::Float32)?;
        let act = g32
            .multiply(mlx_rs::ops::sigmoid(&g32)?)?
            .multiply(&up.as_dtype(Dtype::Float32)?)?
            .as_dtype(Dtype::Bfloat16)?;
        self.merger.down_proj.forward(&act)
    }

    fn build_axial_rope(&self, grid_thw: &[[i32; 3]]) -> Result<(Array, Array), Exception> {
        let m = self.cfg.spatial_merge_size as usize;
        let n_inv = self.inv_freq.len();
        let half_d = n_inv * 2;
        let head_dim = half_d * 2;

        let mut coords: Vec<(f32, f32)> = Vec::new();
        for &[t, h, w] in grid_thw {
            let (hu, wu) = (h as usize, w as usize);
            let mut frame_coords = Vec::with_capacity(hu * wu);
            // Exact HF `get_vision_position_ids`: block-major over m x m spatial merge blocks
            for bh in 0..(hu / m) {
                for bw in 0..(wu / m) {
                    for mh in 0..m {
                        for mw in 0..m {
                            frame_coords.push(((bh * m + mh) as f32, (bw * m + mw) as f32));
                        }
                    }
                }
            }
            for _ in 0..t {
                coords.extend_from_slice(&frame_coords);
            }
        }

        let n = coords.len();
        let mut cos_v = Vec::with_capacity(n * head_dim);
        let mut sin_v = Vec::with_capacity(n * head_dim);
        for &(hp, wp) in &coords {
            let mut c_half = Vec::with_capacity(half_d);
            let mut s_half = Vec::with_capacity(half_d);
            for &inv in &self.inv_freq {
                let ah = hp * inv;
                c_half.push(ah.cos());
                s_half.push(ah.sin());
            }
            for &inv in &self.inv_freq {
                let aw = wp * inv;
                c_half.push(aw.cos());
                s_half.push(aw.sin());
            }
            cos_v.extend_from_slice(&c_half);
            cos_v.extend_from_slice(&c_half);
            sin_v.extend_from_slice(&s_half);
            sin_v.extend_from_slice(&s_half);
        }

        let cos = Array::from_slice(&cos_v, &[n as i32, 1, head_dim as i32]);
        let sin = Array::from_slice(&sin_v, &[n as i32, 1, head_dim as i32]);
        Ok((cos, sin))
    }
}

/// Exact HF `apply_rotary_pos_emb_vision`: standard half-split `rotate_half` in FP32, cast back to input dtype.
fn apply_vision_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array, Exception> {
    let orig = x.dtype();
    let d = *x.shape().last().unwrap();
    let half = d / 2;
    let x32 = x.as_dtype(Dtype::Float32)?;
    let x1 = x32.index((.., .., ..half));
    let x2 = x32.index((.., .., half..));
    let neg_x2 = x2.negative()?;
    let rot = mlx_rs::ops::concatenate_axis(&[&neg_x2, &x1], -1)?;
    let out = x32.multiply(cos)?.add(&rot.multiply(sin)?)?;
    out.as_dtype(orig)
}

/// Exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) in FP32 -> BF16.
fn gelu_exact_bf16(x: &Array) -> Result<Array, Exception> {
    let x32 = x.as_dtype(Dtype::Float32)?;
    let inv_sqrt2 = Array::from_f32(std::f32::consts::FRAC_1_SQRT_2);
    let half = Array::from_f32(0.5);
    let one = Array::from_f32(1.0);
    let e = mlx_rs::ops::erf(&x32.multiply(&inv_sqrt2)?)?;
    x32.multiply(&half)?.multiply(&e.add(&one)?)?.as_dtype(Dtype::Bfloat16)
}

/// CPU-decoded & smart-resized RGB image ready for zero-decode packing on the GPU scheduler thread.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PreprocessedRgb {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub grid_thw: [i32; 3],
}

impl PreprocessedRgb {
    pub fn merged_token_count(&self, merge_size: i32) -> usize {
        ((self.grid_thw[0] * self.grid_thw[1] * self.grid_thw[2]) / (merge_size * merge_size)) as usize
    }
}

/// Pure-CPU image decode & aspect-preserving smart resize (safe to run on HTTP threads; zero MLX calls!).
pub fn decode_and_resize_image_cpu(
    bytes: &[u8],
    proc_cfg: &ImageProcessorConfig,
) -> Result<PreprocessedRgb, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?
        .to_rgb8();
    let (w0, h0) = img.dimensions();
    let factor = (proc_cfg.patch_size * proc_cfg.merge_size) as u32;
    let min_toks = proc_cfg.min_image_tokens.max(1);
    let max_toks = proc_cfg.max_image_tokens.max(min_toks);

    let mut h_bar = ((h0 + factor / 2) / factor).max(1) * factor;
    let mut w_bar = ((w0 + factor / 2) / factor).max(1) * factor;
    let cur_toks = ((h_bar / factor) * (w_bar / factor)) as usize;
    if cur_toks > max_toks {
        let beta = ((h0 as f64 * w0 as f64) / (max_toks as f64 * (factor as f64).powi(2))).sqrt();
        h_bar = (((h0 as f64 / beta) / factor as f64).floor().max(1.0) as u32) * factor;
        w_bar = (((w0 as f64 / beta) / factor as f64).floor().max(1.0) as u32) * factor;
    } else if cur_toks < min_toks {
        let beta = ((min_toks as f64 * (factor as f64).powi(2)) / (h0 as f64 * w0 as f64)).sqrt();
        h_bar = (((h0 as f64 * beta) / factor as f64).ceil().max(1.0) as u32) * factor;
        w_bar = (((w0 as f64 * beta) / factor as f64).ceil().max(1.0) as u32) * factor;
    }

    let resized = if w_bar != w0 || h_bar != h0 {
        image::imageops::resize(&img, w_bar, h_bar, image::imageops::FilterType::CatmullRom)
    } else {
        img
    };

    let ps = proc_cfg.patch_size as u32;
    let grid_h = (h_bar / ps) as i32;
    let grid_w = (w_bar / ps) as i32;
    Ok(PreprocessedRgb {
        rgb: resized.into_raw(),
        width: w_bar,
        height: h_bar,
        grid_thw: [1, grid_h, grid_w],
    })
}

/// Pack a CPU-resized `PreprocessedRgb` into `[N_patches, 3 * tp * ps * ps]` BF16 MLX Array.
pub fn pack_rgb_to_patches(
    pre: &PreprocessedRgb,
    proc_cfg: &ImageProcessorConfig,
) -> Result<Array, Exception> {
    let ps = proc_cfg.patch_size as usize;
    let m = proc_cfg.merge_size as usize;
    let tp = proc_cfg.temporal_patch_size as usize;
    let grid_h = pre.grid_thw[1] as usize;
    let grid_w = pre.grid_thw[2] as usize;
    let w_bar = pre.width as usize;
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * tp * ps * ps;

    let mut flat = Vec::with_capacity(n_patches * patch_dim);
    for bh in 0..(grid_h / m) {
        for bw in 0..(grid_w / m) {
            for mh in 0..m {
                for mw in 0..m {
                    let py0 = (bh * m + mh) * ps;
                    let px0 = (bw * m + mw) * ps;
                    for c in 0..3usize {
                        let mean = proc_cfg.image_mean[c];
                        let std = proc_cfg.image_std[c];
                        for _t in 0..tp {
                            for dy in 0..ps {
                                for dx in 0..ps {
                                    let idx = ((py0 + dy) * w_bar + (px0 + dx)) * 3 + c;
                                    let val = (pre.rgb[idx] as f32 / 255.0 - mean) / std;
                                    flat.push(val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Array::from_slice(&flat, &[n_patches as i32, patch_dim as i32]).as_dtype(Dtype::Bfloat16)
}

/// Preprocess raw RGB image bytes (PNG/JPEG/WebP/etc.) into GLM-5.4 packed patches
/// (`[N_patches, 3 * tp * ps * ps]` BF16) and `grid_thw = [1, grid_h, grid_w]`.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    proc_cfg: &ImageProcessorConfig,
) -> Result<(Array, [i32; 3]), String> {
    let pre = decode_and_resize_image_cpu(bytes, proc_cfg)?;
    let grid = pre.grid_thw;
    let arr = pack_rgb_to_patches(&pre, proc_cfg).map_err(|e| format!("MLX array error: {e}"))?;
    Ok((arr, grid))
}

/// Compute exact 3-axis multimodal MRoPE positions `[3, seq_len]` and `rope_delta` matching
/// HuggingFace `GlmLoopModel.get_rope_index`.
///
/// - `mm_token_type_ids`: per-token modality (`0 = text`, `1 = image`, `2 = video`)
/// - `image_grid_thw`: list of `[t, h, w]` grids (one per contiguous image span)
/// - `spatial_merge_size`: typically `2`
pub fn compute_mrope_positions(
    mm_token_type_ids: &[u8],
    image_grid_thw: &[[i32; 3]],
    spatial_merge_size: i32,
) -> Result<(Array, i32), String> {
    let seq_len = mm_token_type_ids.len();
    let mut pos_t = vec![0i32; seq_len];
    let mut pos_h = vec![0i32; seq_len];
    let mut pos_w = vec![0i32; seq_len];

    let mut cur_pos = 0i32;
    let mut img_idx = 0usize;
    let mut i = 0usize;
    let mut max_pos = -1i32;

    while i < seq_len {
        let ty = mm_token_type_ids[i];
        let mut j = i + 1;
        while j < seq_len && mm_token_type_ids[j] == ty {
            j += 1;
        }
        let span = j - i;
        if ty == 0 {
            for k in 0..span {
                let p = cur_pos + k as i32;
                pos_t[i + k] = p;
                pos_h[i + k] = p;
                pos_w[i + k] = p;
                if p > max_pos {
                    max_pos = p;
                }
            }
            cur_pos += span as i32;
        } else {
            let &[gt, gh, gw] = image_grid_thw.get(img_idx).ok_or_else(|| {
                format!("missing grid_thw for multimodal span #{img_idx}")
            })?;
            img_idx += 1;
            let lt = gt;
            let lh = gh / spatial_merge_size;
            let lw = gw / spatial_merge_size;
            let expected = (lt * lh * lw) as usize;
            if span != expected {
                return Err(format!(
                    "multimodal span length {span} != grid ({lt}x{lh}x{lw} = {expected})"
                ));
            }
            let mut idx = i;
            let mut span_max = cur_pos;
            for t in 0..lt {
                for h in 0..lh {
                    for w in 0..lw {
                        let pt = cur_pos + t;
                        let ph = cur_pos + h;
                        let pw = cur_pos + w;
                        pos_t[idx] = pt;
                        pos_h[idx] = ph;
                        pos_w[idx] = pw;
                        span_max = span_max.max(pt).max(ph).max(pw);
                        idx += 1;
                    }
                }
            }
            max_pos = max_pos.max(span_max);
            cur_pos = span_max + 1;
        }
        i = j;
    }

    let rope_delta = max_pos + 1 - seq_len as i32;
    let mut flat = Vec::with_capacity(3 * seq_len);
    flat.extend_from_slice(&pos_t);
    flat.extend_from_slice(&pos_h);
    flat.extend_from_slice(&pos_w);
    Ok((Array::from_slice(&flat, &[3, seq_len as i32]), rope_delta))
}

/// Build text-only 3-axis MRoPE `position_ids [3, L]` for sequential tokens `[start .. start + len)`.
pub fn text_mrope_positions(start: i32, len: i32) -> Array {
    let mut flat = Vec::with_capacity((3 * len) as usize);
    for _ in 0..3 {
        for i in 0..len {
            flat.push(start + i);
        }
    }
    Array::from_slice(&flat, &[3, len])
}
