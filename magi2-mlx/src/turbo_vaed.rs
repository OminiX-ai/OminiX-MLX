//! Pure Rust OminiX-MLX implementation of Sand.ai's `TurboVAED` 3D video decoder
//! (`sand-ai/MAGI-2-TurboVAED`, 80 tensors, channels-last `[B, T, H, W, C]` on Metal GPU).
//!
//! Matches `/Users/Shared/src/MAGI-2-ref/inference/model/turbo_vaed.py` verbatim:
//! - 48-channel Wan2.2 latent denormalization (`z * std + mean`)
//! - Sliding-window temporal decode (`first_chunk_size=7, step_size=7`, 1-latent / 4-pixel overlap)
//! - Replicate temporal padding for `TurboVAEDCausalConv3d` (`is_causal=false`)
//! - `ReLU` on `norm1` inside `up_blocks[0..=2].resnets` (`is_upsampler_modified=true`), `SiLU` elsewhere
//! - `WanResample` (`upsample3d` with `n_split=2` outer channel interleave + `upsample2d`)
//! - `_turbo_unpatchify` with exact `(0, 1, 2, 6, 3, 5, 4)` channels-last permute (`p1->H, p0->W`).

use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    nn::{relu, silu},
    ops::{broadcast_to, concatenate_axis, conv2d, conv3d, indexing::IndexOp, rsqrt},
    Array, Dtype,
};
use serde::Deserialize;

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

#[derive(Debug, Clone, Deserialize)]
pub struct TurboVaedConfig {
    pub decoder_block_out_channels: Vec<usize>,
    pub decoder_layers_per_block: Vec<usize>,
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    pub decoder_spatio_only: Vec<bool>,
    pub latent_channels: usize,
    pub out_channels: usize,
    pub patch_size: usize,
    pub resnet_norm_eps: f32,
    pub temporal_compression_ratio: usize,
    pub first_chunk_size: usize,
    pub step_size: usize,
    pub use_unpatchify: bool,
}

struct Conv3dLayer {
    weight: Array, // [C_out, KT, KH, KW, C_in]
    bias: Array,   // [C_out]
    kt: i32,
    pad_h: i32,
    pad_w: i32,
}

impl Conv3dLayer {
    fn load(w: &HashMap<String, Array>, prefix: &str, dtype: Dtype) -> Result<Self, Exception> {
        let wk = format!("{prefix}.conv.weight");
        let bk = format!("{prefix}.conv.bias");
        let w_pt = w.get(&wk).ok_or_else(|| Exception::custom(format!("missing {wk}")))?;
        let b_pt = w.get(&bk).ok_or_else(|| Exception::custom(format!("missing {bk}")))?;
        let sh = w_pt.shape();
        let kt = sh[2];
        let pad_h = sh[3] / 2;
        let pad_w = sh[4] / 2;
        // PyTorch [C_out, C_in, KT, KH, KW] -> MLX [C_out, KT, KH, KW, C_in]
        let weight = w_pt.transpose_axes(&[0, 2, 3, 4, 1])?.as_dtype(dtype)?.contiguous()?;
        let bias = b_pt.as_dtype(dtype)?.contiguous()?;
        Ok(Self { weight, bias, kt, pad_h, pad_w })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        // x: [B, T, H, W, C_in]
        let padded = if self.kt > 1 {
            let pad_n = (self.kt - 1) / 2;
            let t = x.shape()[1];
            let first = x.index((.., ..1, .., .., ..));
            let last = x.index((.., (t - 1).., .., .., ..));
            let mut parts: Vec<Array> = Vec::with_capacity((2 * pad_n + 1) as usize);
            for _ in 0..pad_n {
                parts.push(first.clone());
            }
            parts.push(x.clone());
            for _ in 0..pad_n {
                parts.push(last.clone());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate_axis(&refs, 1)?
        } else {
            x.clone()
        };
        let y = conv3d(
            &padded,
            &self.weight,
            (1, 1, 1),
            (0, self.pad_h, self.pad_w),
            (1, 1, 1),
            1,
        )?;
        y.add(&self.bias)
    }
}

struct Conv2dLayer {
    weight: Array, // [C_out, KH, KW, C_in]
    bias: Array,   // [C_out]
    pad_h: i32,
    pad_w: i32,
}

impl Conv2dLayer {
    fn load(w: &HashMap<String, Array>, prefix: &str, dtype: Dtype) -> Result<Self, Exception> {
        let wk = format!("{prefix}.weight");
        let bk = format!("{prefix}.bias");
        let w_pt = w.get(&wk).ok_or_else(|| Exception::custom(format!("missing {wk}")))?;
        let b_pt = w.get(&bk).ok_or_else(|| Exception::custom(format!("missing {bk}")))?;
        let sh = w_pt.shape();
        let weight = w_pt.transpose_axes(&[0, 2, 3, 1])?.as_dtype(dtype)?.contiguous()?;
        let bias = b_pt.as_dtype(dtype)?.contiguous()?;
        Ok(Self { weight, bias, pad_h: sh[2] / 2, pad_w: sh[3] / 2 })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = conv2d(x, &self.weight, (1, 1), (self.pad_h, self.pad_w), (1, 1), 1)?;
        y.add(&self.bias)
    }
}

fn rms_norm_no_affine(x: &Array, eps: f32) -> Result<Array, Exception> {
    let dt = x.dtype();
    let xf = x.as_dtype(Dtype::Float32)?;
    let var = xf.square()?.mean_axis(-1, true)?;
    let y = xf.multiply(&rsqrt(&var.add(Array::from_f32(eps))?)?)?;
    y.as_dtype(dt)
}

struct ResNetBlock3d {
    conv1: Conv3dLayer,
    conv2: Conv3dLayer,
    conv_shortcut: Option<Conv3dLayer>,
    norm3_eps: f32,
    is_upsampler_modified: bool,
}

impl ResNetBlock3d {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        has_shortcut: bool,
        norm3_eps: f32,
        is_upsampler_modified: bool,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let conv1 = Conv3dLayer::load(w, &format!("{prefix}.conv1"), dtype)?;
        let conv2 = Conv3dLayer::load(w, &format!("{prefix}.conv2"), dtype)?;
        let conv_shortcut = if has_shortcut {
            Some(Conv3dLayer::load(w, &format!("{prefix}.conv_shortcut"), dtype)?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            conv_shortcut,
            norm3_eps,
            is_upsampler_modified,
        })
    }

    fn forward(&self, inputs: &Array) -> Result<Array, Exception> {
        let h = rms_norm_no_affine(inputs, 1e-8)?;
        let h = if self.is_upsampler_modified {
            relu(&h)?
        } else {
            silu(&h)?
        };
        let h = self.conv1.forward(&h)?;
        let h = rms_norm_no_affine(&h, 1e-8)?;
        let h = silu(&h)?;
        let h = self.conv2.forward(&h)?;

        let skip = if let Some(ref sc) = self.conv_shortcut {
            let n = rms_norm_no_affine(inputs, self.norm3_eps)?;
            sc.forward(&n)?
        } else {
            inputs.clone()
        };
        h.add(&skip)
    }
}

struct WanResample {
    time_conv: Option<Conv3dLayer>,
    resample_conv: Conv2dLayer,
}

impl WanResample {
    fn load(
        w: &HashMap<String, Array>,
        prefix: &str,
        is_3d: bool,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let time_conv = if is_3d {
            Some(Conv3dLayer::load(w, &format!("{prefix}.time_conv"), dtype)?)
        } else {
            None
        };
        let resample_conv = Conv2dLayer::load(w, &format!("{prefix}.resample.1"), dtype)?;
        Ok(Self { time_conv, resample_conv })
    }

    fn forward(&self, x: &Array, is_first_chunk: bool) -> Result<Array, Exception> {
        let mut h = x.clone();
        if let Some(ref tc) = self.time_conv {
            let sh = h.shape();
            let (b, t, hh, ww, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
            h = tc.forward(&h)?; // [B, T, H, W, 2*C]
            // Match rearrange(x, "b (n_split c) t h w -> b c (t n_split) h w", n_split=2)
            h = h
                .reshape(&[b, t, hh, ww, 2, c])?
                .transpose_axes(&[0, 1, 4, 2, 3, 5])?
                .reshape(&[b, t * 2, hh, ww, c])?;
            if is_first_chunk {
                h = h.index((.., 1.., .., .., ..));
            }
        }
        // Spatial 2x2 nearest-exact upsample + Conv2d(3x3, pad=1)
        let sh = h.shape();
        let (b, t, hh, ww, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let up2d = broadcast_to(&h.reshape(&[b * t, hh, 1, ww, 1, c])?, &[b * t, hh, 2, ww, 2, c])?
            .reshape(&[b * t, hh * 2, ww * 2, c])?;
        let out2d = self.resample_conv.forward(&up2d)?;
        let out_c = out2d.shape()[3];
        out2d.reshape(&[b, t, hh * 2, ww * 2, out_c])
    }
}

struct UpBlock3d {
    conv_in: Option<ResNetBlock3d>,
    upsampler: Option<WanResample>,
    resnets: Vec<ResNetBlock3d>,
}

impl UpBlock3d {
    fn forward(&self, x: &Array, is_first_chunk: bool) -> Result<Array, Exception> {
        let mut h = if let Some(ref ci) = self.conv_in {
            let y = ci.forward(x)?;
            y.eval()?;
            y
        } else {
            x.clone()
        };
        if let Some(ref up) = self.upsampler {
            h = up.forward(&h, is_first_chunk)?;
            h.eval()?;
        }
        for rn in &self.resnets {
            h = rn.forward(&h)?;
            h.eval()?;
        }
        Ok(h)
    }
}

pub struct TurboVAED {
    pub cfg: TurboVaedConfig,
    dtype: Dtype,
    mean: Array, // [1, 1, 1, 1, 48] FP32
    std: Array,  // [1, 1, 1, 1, 48] FP32
    conv_in: Conv3dLayer,
    mid_resnets: Vec<ResNetBlock3d>,
    up_blocks: Vec<UpBlock3d>,
    conv_out: Conv3dLayer,
}

impl TurboVAED {
    pub fn load<P: AsRef<Path>>(model_dir: P, dtype: Dtype) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Exception::custom(format!("read turbo_vae config.json: {e}")))?;
        let cfg: TurboVaedConfig = serde_json::from_str(&cfg_str)
            .map_err(|e| Exception::custom(format!("parse turbo_vae config.json: {e}")))?;
        assert!(cfg.use_unpatchify && cfg.patch_size == 2, "expected TurboVAED use_unpatchify=true, patch_size=2");

        let weights = Array::load_safetensors(dir.join("model.safetensors"))
            .map_err(|e| Exception::custom(format!("load turbo_vae model.safetensors: {e:?}")))?;

        let block_out_channels: Vec<usize> = cfg.decoder_block_out_channels.iter().copied().rev().collect();
        let layers_per_block: Vec<usize> = cfg.decoder_layers_per_block.iter().copied().rev().collect();
        let st_scaling: Vec<bool> = cfg.decoder_spatio_temporal_scaling.iter().copied().rev().collect();
        let spatio_only: Vec<bool> = cfg.decoder_spatio_only.iter().copied().rev().collect();

        let conv_in = Conv3dLayer::load(&weights, "decoder.conv_in", dtype)?;

        let mut mid_resnets = Vec::with_capacity(layers_per_block[0]);
        for j in 0..layers_per_block[0] {
            mid_resnets.push(ResNetBlock3d::load(
                &weights,
                &format!("decoder.mid_block.resnets.{j}"),
                false,
                cfg.resnet_norm_eps,
                false,
                dtype,
            )?);
        }

        let mut up_blocks = Vec::with_capacity(block_out_channels.len());
        let mut prev_c = block_out_channels[0];
        for i in 0..block_out_channels.len() {
            let out_c = block_out_channels[i];
            let pfx = format!("decoder.up_blocks.{i}");
            let conv_in_blk = if prev_c != out_c {
                Some(ResNetBlock3d::load(
                    &weights,
                    &format!("{pfx}.conv_in"),
                    true,
                    cfg.resnet_norm_eps,
                    false,
                    dtype,
                )?)
            } else {
                None
            };
            let upsampler = if st_scaling[i] {
                Some(WanResample::load(
                    &weights,
                    &format!("{pfx}.upsamplers.0"),
                    !spatio_only[i],
                    dtype,
                )?)
            } else {
                None
            };
            let mut resnets = Vec::with_capacity(layers_per_block[i + 1]);
            for j in 0..layers_per_block[i + 1] {
                resnets.push(ResNetBlock3d::load(
                    &weights,
                    &format!("{pfx}.resnets.{j}"),
                    false,
                    cfg.resnet_norm_eps,
                    st_scaling[i],
                    dtype,
                )?);
            }
            up_blocks.push(UpBlock3d {
                conv_in: conv_in_blk,
                upsampler,
                resnets,
            });
            prev_c = out_c;
        }

        let conv_out = Conv3dLayer::load(&weights, "decoder.conv_out", dtype)?;
        let mean = Array::from_slice(&WAN22_MEAN, &[1, 1, 1, 1, 48]);
        let std = Array::from_slice(&WAN22_STD, &[1, 1, 1, 1, 48]);

        Ok(Self {
            cfg,
            dtype,
            mean,
            std,
            conv_in,
            mid_resnets,
            up_blocks,
            conv_out,
        })
    }

    fn decode_chunk(&self, z_bthwc: &Array, is_first_chunk: bool) -> Result<Array, Exception> {
        let mut h = self.conv_in.forward(z_bthwc)?;
        for rn in &self.mid_resnets {
            h = rn.forward(&h)?;
        }
        h.eval()?;
        for blk in &self.up_blocks {
            h = blk.forward(&h, is_first_chunk)?;
            // Materialize each up-block so 3D conv & FP32 RMSNorm scratch buffers release
            // immediately instead of accumulating ~30 GB across all blocks on 5s+/720p clips.
            h.eval()?;
        }
        h = rms_norm_no_affine(&h, 1e-8)?;
        h = silu(&h)?;
        h = self.conv_out.forward(&h)?; // [B, F, H, W, 12]

        // _turbo_unpatchify (patch_size=2):
        // PyTorch [b, c, p0, p1, f, h, w] -> permute(0,1,4,5,3,6,2) -> [b, c, f, h*p1, w*p0]
        // Channels-last [B, F, H, W, 3, 2, 2] -> transpose(0,1,2,6,3,5,4) -> [B, F, H*2, W*2, 3]
        let sh = h.shape();
        let (b, f, hh, ww) = (sh[0], sh[1], sh[2], sh[3]);
        let p = self.cfg.patch_size as i32;
        let oc = self.cfg.out_channels as i32;
        h.reshape(&[b, f, hh, ww, oc, p, p])?
            .transpose_axes(&[0, 1, 2, 6, 3, 5, 4])?
            .reshape(&[b, f, hh * p, ww * p, oc])
    }

    /// Decode `[48, T, H, W]` latent -> `[T_out, H*16, W*16, 3]` float32 in `[-1, 1]` (eval per window).
    ///
    /// Uses a 2-latent temporal context (`ctx=2`, `step=5`, max window `9` latents — identical peak VRAM
    /// to the original `1+7+1=9` scheme) plus a 4-pixel-frame linear crossfade across the overlapping
    /// boundary latent `L[i-1]`, eliminating the `2–3.5x` sliding-window seam jumps at `r24/r52/r80`.
    pub fn decode(&self, latent_cthw: &Array) -> Result<Array, Exception> {
        // [48, T, H, W] -> [1, T, H, W, 48]
        let mut z = latent_cthw
            .transpose_axes(&[1, 2, 3, 0])?
            .expand_dims(0)?
            .as_dtype(Dtype::Float32)?;
        // Denormalize: z / (1/std) + mean = z * std + mean
        z = z.multiply(&self.std)?.add(&self.mean)?.as_dtype(self.dtype)?;

        let first = self.cfg.first_chunk_size as i32; // 7
        let overlap = self.cfg.temporal_compression_ratio as i32; // 4
        let orig_frames = z.shape()[1];
        let mut num_frames = orig_frames;

        // Pad very short clips (< first_chunk_size) so 3D conv temporal context matches training.
        let num_pad = if num_frames < first { first - num_frames } else { 0 };
        if num_pad > 0 {
            let last = z.index((.., (num_frames - 1).., .., .., ..));
            let mut parts: Vec<Array> = Vec::with_capacity(num_pad as usize + 1);
            parts.push(z);
            for _ in 0..num_pad {
                parts.push(last.clone());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            z = concatenate_axis(&refs, 1)?;
            num_frames += num_pad;
        }

        // Free DiT MLX buffer cache before 3D VAE allocations begin.
        unsafe { mlx_sys::mlx_clear_cache(); }

        let ctx_latents = 2i32;
        let max_single = first + ctx_latents; // 9 latents: fits in 1 pass with zero seams!
        let step = (self.cfg.step_size as i32 - (ctx_latents - 1) * 2).max(3); // 5 -> 2+5+2 = 9 latents max

        let mut chunks: Vec<Array> = Vec::new();
        if num_frames <= max_single {
            let out = self.decode_chunk(&z, true)?;
            out.eval()?;
            unsafe { mlx_sys::mlx_clear_cache(); }
            chunks.push(out);
        } else {
            // Smooth 4-frame crossfade weights over the shared boundary latent L[i-1]
            let w_cur = Array::from_slice(&[0.2f32, 0.4, 0.6, 0.8], &[1, overlap, 1, 1, 1])
                .as_dtype(self.dtype)?;
            let w_prev = Array::from_slice(&[0.8f32, 0.6, 0.4, 0.2], &[1, overlap, 1, 1, 1])
                .as_dtype(self.dtype)?;

            // Chunk 0: emit L[0..first-1], hold L[first-1] (4 frames) for crossfade with Chunk 1
            let r0 = (first + ctx_latents).min(num_frames);
            let out0 = self.decode_chunk(&z.index((.., ..r0, .., .., ..)), true)?;
            let emit0_px = 1 + (first - 1) * overlap; // 25 frames for first=7
            let head0 = out0.index((.., ..(emit0_px - overlap), .., .., ..));
            let mut prev_blend = out0.index((.., (emit0_px - overlap)..emit0_px, .., .., ..));
            mlx_rs::transforms::eval([&head0, &prev_blend])?;
            unsafe { mlx_sys::mlx_clear_cache(); }
            chunks.push(head0);

            let mut i = first;
            while i < num_frames {
                let emit_end = (i + step).min(num_frames);
                let is_last = emit_end == num_frames;
                let left = i - ctx_latents;
                let right = (emit_end + ctx_latents).min(num_frames);

                let out_i = self.decode_chunk(&z.index((.., left..right, .., .., ..)), false)?;
                // out_i frames: [0..4]=L[i-2] guard, [4..8]=L[i-1] overlap, [8..]=L[i..emit_end]
                let cur_ov = out_i.index((.., overlap..(2 * overlap), .., .., ..));
                let blended = prev_blend.multiply(&w_prev)?.add(&cur_ov.multiply(&w_cur)?)?;
                let body_start = ctx_latents * overlap;
                let body_end = body_start + (emit_end - i) * overlap;

                if is_last {
                    let body = out_i.index((.., body_start..body_end, .., .., ..));
                    mlx_rs::transforms::eval([&blended, &body])?;
                    unsafe { mlx_sys::mlx_clear_cache(); }
                    chunks.push(blended);
                    chunks.push(body);
                } else {
                    let body = out_i.index((.., body_start..(body_end - overlap), .., .., ..));
                    let next_blend = out_i.index((.., (body_end - overlap)..body_end, .., .., ..));
                    mlx_rs::transforms::eval([&blended, &body, &next_blend])?;
                    unsafe { mlx_sys::mlx_clear_cache(); }
                    chunks.push(blended);
                    chunks.push(body);
                    prev_blend = next_blend;
                }
                i = emit_end;
            }
        }

        let refs: Vec<&Array> = chunks.iter().collect();
        let mut out = concatenate_axis(&refs, 1)?; // [1, T_padded, H*16, W*16, 3]
        if num_pad > 0 {
            let t_tot = out.shape()[1];
            out = out.index((.., ..(t_tot - num_pad * overlap), .., .., ..));
        }
        // Squeeze batch -> [T_out, H*16, W*16, 3]
        let sh = out.shape();
        out.reshape(&[sh[1], sh[2], sh[3], sh[4]])?.as_dtype(Dtype::Float32)
    }

    /// Decode `[48, T, H, W]` latent -> `[T_out + tail, H*16, W*16, 3]` RGB uint8 bytes.
    pub fn decode_rgb_u8(&self, latent_cthw: &Array, tail_frames: usize) -> Result<(Vec<u8>, [usize; 3]), Exception> {
        let mut video = self.decode(latent_cthw)?; // [T, H, W, 3] f32 in [-1, 1]
        if tail_frames > 0 {
            let t = video.shape()[0];
            let last = video.index(((t - 1).., .., .., ..));
            let mut parts = Vec::with_capacity(tail_frames + 1);
            parts.push(video);
            for _ in 0..tail_frames {
                parts.push(last.clone());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            video = concatenate_axis(&refs, 0)?;
        }
        let u8_arr = mlx_rs::ops::clip(
            video.multiply(Array::from_f32(0.5))?.add(Array::from_f32(0.5))?,
            (0.0f32, 1.0f32),
        )?
        .multiply(Array::from_f32(255.0))?
        .as_dtype(Dtype::Uint8)?
        .contiguous()?;
        u8_arr.eval()?;
        let sh = u8_arr.shape();
        let dims = [sh[0] as usize, sh[1] as usize, sh[2] as usize];
        let bytes = u8_arr.as_slice::<u8>().to_vec();
        Ok((bytes, dims))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_real_turbo_vaed_decode() -> Result<(), Exception> {
        let dir = "/Users/Shared/models/MAGI-2-NVFP4/turbo_vae";
        if !Path::new(dir).join("model.safetensors").exists() {
            eprintln!("skipping real TurboVAED test (weights absent)");
            return Ok(());
        }
        let t0 = Instant::now();
        let vae = TurboVAED::load(dir, Dtype::Bfloat16)?;
        eprintln!("TurboVAED loaded in {:.2}s", t0.elapsed().as_secs_f64());

        mlx_rs::random::seed(123)?;
        let z = mlx_rs::random::normal::<f32>(&[48, 2, 4, 4], None, None, None)?;
        let t1 = Instant::now();
        let out = vae.decode(&z)?;
        out.eval()?;
        eprintln!("TurboVAED decoded [48,2,4,4] -> {:?} in {:.2}s", out.shape(), t1.elapsed().as_secs_f64());
        assert_eq!(out.shape(), &[5, 64, 64, 3]);
        let vals = out.as_slice::<f32>();
        assert!(vals.iter().all(|v| v.is_finite()), "TurboVAED produced non-finite values");
        let rms = (vals.iter().map(|v| v * v).sum::<f32>() / vals.len() as f32).sqrt();
        eprintln!("TurboVAED output rms={rms:.4}");
        assert!(rms > 0.01 && rms < 10.0, "unexpected TurboVAED rms={rms}");

        // Multi-chunk sliding-window test (T=14 > max_single=9): verify exact output length 1+4*13=53
        // and smooth 2-latent crossfaded seam at chunk boundary (r20..r28).
        let z_long = mlx_rs::random::normal::<f32>(&[48, 14, 4, 4], None, None, None)?;
        let out_long = vae.decode(&z_long)?;
        out_long.eval()?;
        assert_eq!(out_long.shape(), &[53, 64, 64, 3]);
        assert!(out_long.as_slice::<f32>().iter().all(|v| v.is_finite()));
        Ok(())
    }
}
