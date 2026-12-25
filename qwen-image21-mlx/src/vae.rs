//! `AutoencoderKLQwenImage21` VAE Decoder with 4-Mac Parallel Spatial-Strip Decode.
//!
//! Architecture (100% parity with `OminiX-Ascend/tools/qwen_image21/qwen_image21_vae.cpp`):
//! - Rank 0 runs `post_quant_conv` + `conv_in` + `mid_block` (`res0` + single-head `mid_attn` + `res1`)
//! - Broadcasts `[1, lat_H, lat_W, 1152]` BF16 (~9 MiB at 1024x1024) across TB5 RDMA to all ranks (~0.5 ms)
//! - Each rank decodes ONLY its horizontal strip `[y_core0 - halo .. y_core1 + halo]` through all 5 `up_blocks`
//!   (`1152 -> 1152 -> 1152 -> 576 -> 288 -> 144`) + `DupUp` 2x spatial shortcut + `norm_out + SiLU + conv_out`
//! - Strips are cropped to core rows and gathered on Rank 0 to assemble the final `[out_H, out_W, 3]` RGB image!

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{
        conv2d,
        indexing::{IndexOp, NewAxis},
    },
    Array, Dtype,
};

use crate::dist::Dist;
use crate::kernels::{fused_vae_dupup_add, fused_vae_rmsnorm_silu};

struct ConvW {
    w_ohwi: Array, // [OC, k, k, IC] BF16 (MLX native conv2d layout!)
    b: Array,      // [OC] BF16
    pad: i32,
}

struct ResnetW {
    norm1_g: Array, // [IC] F32 pre-scaled by sqrt(IC)
    conv1: ConvW,
    norm2_g: Array, // [OC] F32 pre-scaled by sqrt(OC)
    conv2: ConvW,
    shortcut: Option<ConvW>,
}

struct UpBlockW {
    resnets: [ResnetW; 3],
    upsample_conv: Option<ConvW>,
}

pub struct QwenImage21VAE {
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
    // Mid-stage weights (only needed on Rank 0 when world > 1, or single Mac)
    post_quant_conv: Option<ConvW>,
    conv_in: Option<ConvW>,
    mid_res0: Option<ResnetW>,
    mid_attn_norm_g: Option<Array>,
    mid_attn_qkv: Option<ConvW>,
    mid_attn_proj: Option<ConvW>,
    mid_res1: Option<ResnetW>,
    // Up-stage weights (replicated on all ranks via Rank-0 TB5 broadcast)
    up_blocks: Vec<UpBlockW>,
    norm_out_g: Array,
    conv_out: ConvW,
}

fn load_conv_bcast(
    weights: Option<&HashMap<String, Array>>,
    prefix: &str,
    ic: i32,
    oc: i32,
    k: i32,
    dist: &Dist,
) -> Result<ConvW, Exception> {
    let w_opt = match weights {
        Some(m) => {
            let raw = m
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| Exception::custom(format!("missing VAE weight {prefix}.weight")))?;
            // Safetensors is OIHW [oc, ic, k, k] -> MLX conv2d expects OHWI [oc, k, k, ic]
            let ohwi = raw.transpose_axes(&[0, 2, 3, 1])?.as_dtype(Dtype::Bfloat16)?.contiguous()?;
            Some(ohwi)
        }
        None => None,
    };
    let b_opt = match weights {
        Some(m) => Some(
            m.get(&format!("{prefix}.bias"))
                .ok_or_else(|| Exception::custom(format!("missing VAE bias {prefix}.bias")))?
                .as_dtype(Dtype::Bfloat16)?
                .contiguous()?,
        ),
        None => None,
    };
    let w_ohwi = dist.broadcast_from_rank0(w_opt.as_ref(), &[oc, k, k, ic], Dtype::Bfloat16)?;
    let b = dist.broadcast_from_rank0(b_opt.as_ref(), &[oc], Dtype::Bfloat16)?;
    mlx_rs::transforms::eval([&w_ohwi, &b])?;
    Ok(ConvW {
        w_ohwi,
        b,
        pad: if k == 3 { 1 } else { 0 },
    })
}

fn load_conv_local(
    m: &HashMap<String, Array>,
    prefix: &str,
    k: i32,
) -> Result<ConvW, Exception> {
    let raw = m
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| Exception::custom(format!("missing VAE weight {prefix}.weight")))?;
    let w_ohwi = raw.transpose_axes(&[0, 2, 3, 1])?.as_dtype(Dtype::Bfloat16)?.contiguous()?;
    let b = m
        .get(&format!("{prefix}.bias"))
        .ok_or_else(|| Exception::custom(format!("missing VAE bias {prefix}.bias")))?
        .as_dtype(Dtype::Bfloat16)?
        .contiguous()?;
    mlx_rs::transforms::eval([&w_ohwi, &b])?;
    Ok(ConvW {
        w_ohwi,
        b,
        pad: if k == 3 { 1 } else { 0 },
    })
}

fn load_norm_bcast(
    weights: Option<&HashMap<String, Array>>,
    key: &str,
    c: i32,
    dist: &Dist,
) -> Result<Array, Exception> {
    let g_opt = match weights {
        Some(m) => {
            let raw = m
                .get(key)
                .ok_or_else(|| Exception::custom(format!("missing VAE norm {key}")))?;
            let scaled = raw
                .reshape(&[c])?
                .as_dtype(Dtype::Float32)?
                .multiply(Array::from_f32((c as f32).sqrt()))?
                .contiguous()?;
            Some(scaled)
        }
        None => None,
    };
    let g = dist.broadcast_from_rank0(g_opt.as_ref(), &[c], Dtype::Float32)?;
    g.eval()?;
    Ok(g)
}

fn load_norm_local(m: &HashMap<String, Array>, key: &str, c: i32) -> Result<Array, Exception> {
    let raw = m
        .get(key)
        .ok_or_else(|| Exception::custom(format!("missing VAE norm {key}")))?;
    let g = raw
        .reshape(&[c])?
        .as_dtype(Dtype::Float32)?
        .multiply(Array::from_f32((c as f32).sqrt()))?
        .contiguous()?;
    g.eval()?;
    Ok(g)
}

fn load_resnet_bcast(
    weights: Option<&HashMap<String, Array>>,
    prefix: &str,
    ic: i32,
    oc: i32,
    dist: &Dist,
) -> Result<ResnetW, Exception> {
    let norm1_g = load_norm_bcast(weights, &format!("{prefix}.norm1.gamma"), ic, dist)?;
    let conv1 = load_conv_bcast(weights, &format!("{prefix}.conv1"), ic, oc, 3, dist)?;
    let norm2_g = load_norm_bcast(weights, &format!("{prefix}.norm2.gamma"), oc, dist)?;
    let conv2 = load_conv_bcast(weights, &format!("{prefix}.conv2"), oc, oc, 3, dist)?;
    let shortcut = if ic != oc {
        Some(load_conv_bcast(weights, &format!("{prefix}.conv_shortcut"), ic, oc, 1, dist)?)
    } else {
        None
    };
    Ok(ResnetW {
        norm1_g,
        conv1,
        norm2_g,
        conv2,
        shortcut,
    })
}

fn load_resnet_local(
    m: &HashMap<String, Array>,
    prefix: &str,
    ic: i32,
    oc: i32,
) -> Result<ResnetW, Exception> {
    Ok(ResnetW {
        norm1_g: load_norm_local(m, &format!("{prefix}.norm1.gamma"), ic)?,
        conv1: load_conv_local(m, &format!("{prefix}.conv1"), 3)?,
        norm2_g: load_norm_local(m, &format!("{prefix}.norm2.gamma"), oc)?,
        conv2: load_conv_local(m, &format!("{prefix}.conv2"), 3)?,
        shortcut: if ic != oc {
            Some(load_conv_local(m, &format!("{prefix}.conv_shortcut"), 1)?)
        } else {
            None
        },
    })
}

fn run_conv(cw: &ConvW, x: &Array) -> Result<Array, Exception> {
    let y = conv2d(x, &cw.w_ohwi, (1, 1), (cw.pad, cw.pad), (1, 1), 1)?;
    y.add(&cw.b)
}

fn run_resnet(rw: &ResnetW, x: &Array) -> Result<Array, Exception> {
    let h = fused_vae_rmsnorm_silu(x, &rw.norm1_g, true)?;
    let h = run_conv(&rw.conv1, &h)?;
    let h = fused_vae_rmsnorm_silu(&h, &rw.norm2_g, true)?;
    let h = run_conv(&rw.conv2, &h)?;
    let skip = match &rw.shortcut {
        Some(sc) => run_conv(sc, x)?,
        None => x.clone(),
    };
    skip.add(&h)
}

fn nearest_2x_nhwc(x: &Array) -> Result<Array, Exception> {
    // [1, H, W, C] -> [1, H, 1, W, 1, C] -> broadcast [1, H, 2, W, 2, C] -> [1, 2H, 2W, C]
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let exp = x.reshape(&[b, h, 1, w, 1, c])?;
    let bcast = mlx_rs::ops::broadcast_to(&exp, &[b, h, 2, w, 2, c])?;
    bcast.reshape(&[b, h * 2, w * 2, c])
}

impl QwenImage21VAE {
    /// Load VAE on Rank 0 and broadcast up-block weights to all peers via dual-wire TB5 RDMA!
    /// Ranks 1..N never touch disk.
    pub fn load(model_dir: &Path, dist: &Dist) -> Result<Self, Exception> {
        let t0 = Instant::now();
        let rank = dist.rank();

        let (latents_mean, latents_std, weights_opt) = if rank == 0 {
            let cfg_str = std::fs::read_to_string(model_dir.join("vae/config.json"))
                .map_err(|e| Exception::custom(format!("read vae/config.json: {e}")))?;
            let j: serde_json::Value = serde_json::from_str(&cfg_str)
                .map_err(|e| Exception::custom(format!("parse vae/config.json: {e}")))?;
            let mean: Vec<f32> = serde_json::from_value(j["latents_mean"].clone())
                .map_err(|e| Exception::custom(format!("latents_mean: {e}")))?;
            let std: Vec<f32> = serde_json::from_value(j["latents_std"].clone())
                .map_err(|e| Exception::custom(format!("latents_std: {e}")))?;
            let w = Array::load_safetensors(model_dir.join("vae/diffusion_pytorch_model.safetensors"))
                .map_err(|e| Exception::custom(format!("load vae safetensors: {e}")))?;
            (mean, std, Some(w))
        } else {
            (vec![0.0; 64], vec![1.0; 64], None)
        };

        // Mid block lives ONLY on Rank 0
        let (post_quant_conv, conv_in, mid_res0, mid_attn_norm_g, mid_attn_qkv, mid_attn_proj, mid_res1) =
            if let Some(m) = weights_opt.as_ref() {
                (
                    Some(load_conv_local(m, "post_quant_conv", 1)?),
                    Some(load_conv_local(m, "decoder.conv_in", 3)?),
                    Some(load_resnet_local(m, "decoder.mid_block.resnets.0", 1152, 1152)?),
                    Some(load_norm_local(m, "decoder.mid_block.attentions.0.norm.gamma", 1152)?),
                    Some(load_conv_local(m, "decoder.mid_block.attentions.0.to_qkv", 1)?),
                    Some(load_conv_local(m, "decoder.mid_block.attentions.0.proj", 1)?),
                    Some(load_resnet_local(m, "decoder.mid_block.resnets.1", 1152, 1152)?),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

        // Up blocks (0..5) + norm_out + conv_out broadcast from Rank 0 to all peers
        let dims = [1152i32, 1152, 1152, 576, 288, 144];
        let mut up_blocks = Vec::with_capacity(5);
        for i in 0..5 {
            let ic = dims[i];
            let oc = dims[i + 1];
            let p = format!("decoder.up_blocks.{i}");
            let r0 = load_resnet_bcast(weights_opt.as_ref(), &format!("{p}.resnets.0"), ic, oc, dist)?;
            let r1 = load_resnet_bcast(weights_opt.as_ref(), &format!("{p}.resnets.1"), oc, oc, dist)?;
            let r2 = load_resnet_bcast(weights_opt.as_ref(), &format!("{p}.resnets.2"), oc, oc, dist)?;
            let up_conv = if i < 4 {
                Some(load_conv_bcast(
                    weights_opt.as_ref(),
                    &format!("{p}.upsampler.resample.1"),
                    oc,
                    oc,
                    3,
                    dist,
                )?)
            } else {
                None
            };
            up_blocks.push(UpBlockW {
                resnets: [r0, r1, r2],
                upsample_conv: up_conv,
            });
        }
        let norm_out_g = load_norm_bcast(weights_opt.as_ref(), "decoder.norm_out.gamma", 144, dist)?;
        let conv_out = load_conv_bcast(weights_opt.as_ref(), "decoder.conv_out", 144, 4, 3, dist)?;

        dist.barrier()?;
        if rank == 0 {
            eprintln!(
                "[qimg21_vae] loaded + TB5-broadcast AutoencoderKLQwenImage21 (world={}) in {:.1} ms",
                dist.world(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }

        Ok(Self {
            latents_mean,
            latents_std,
            post_quant_conv,
            conv_in,
            mid_res0,
            mid_attn_norm_g,
            mid_attn_qkv,
            mid_attn_proj,
            mid_res1,
            up_blocks,
            norm_out_g,
            conv_out,
        })
    }

    fn run_mid(&self, latents_seq_f32: &Array, lat_h: i32, lat_w: i32) -> Result<Array, Exception> {
        let mean = Array::from_slice(&self.latents_mean, &[1, 64]);
        let std = Array::from_slice(&self.latents_std, &[1, 64]);
        let z = latents_seq_f32
            .as_dtype(Dtype::Float32)?
            .multiply(&std)?
            .add(&mean)?
            .reshape(&[1, lat_h, lat_w, 64])?
            .as_dtype(Dtype::Bfloat16)?;

        let x = run_conv(self.post_quant_conv.as_ref().unwrap(), &z)?;
        let x = run_conv(self.conv_in.as_ref().unwrap(), &x)?;
        let x = run_resnet(self.mid_res0.as_ref().unwrap(), &x)?;

        // Single-head global self-attention over S = lat_h * lat_w, C = 1152
        let xn = fused_vae_rmsnorm_silu(&x, self.mid_attn_norm_g.as_ref().unwrap(), false)?;
        let qkv = run_conv(self.mid_attn_qkv.as_ref().unwrap(), &xn)?; // [1, H, W, 3*1152]
        let s = lat_h * lat_w;
        let qkv_flat = qkv.reshape(&[1, s, 3, 1152])?;
        let q = qkv_flat.index((.., .., 0, ..)).reshape(&[1, 1, s, 1152])?;
        let k = qkv_flat.index((.., .., 1, ..)).reshape(&[1, 1, s, 1152])?;
        let v = qkv_flat.index((.., .., 2, ..)).reshape(&[1, 1, s, 1152])?;
        let scale = (1152.0f32).sqrt().recip();
        let ao = mlx_rs::fast::scaled_dot_product_attention(
            q,
            k,
            v,
            scale,
            None::<mlx_rs::fast::ScaledDotProductAttentionMask>,
        )?
        .reshape(&[1, lat_h, lat_w, 1152])?;
        let ao = run_conv(self.mid_attn_proj.as_ref().unwrap(), &ao)?;
        let x = x.add(&ao)?;

        let x = run_resnet(self.mid_res1.as_ref().unwrap(), &x)?;
        x.eval()?;
        Ok(x)
    }

    fn run_up_strip_to_rgb(
        &self,
        mid_nhwc: &Array,
        lat_h: i32,
        y_core0: i32,
        y_core1: i32,
        halo: i32,
    ) -> Result<Vec<u8>, Exception> {
        let y0 = (y_core0 - halo).max(0);
        let y1 = (y_core1 + halo).min(lat_h);
        let mut x = mid_nhwc.index((.., y0..y1, .., ..)).contiguous()?;

        for ub in &self.up_blocks {
            let x_skip = if ub.upsample_conv.is_some() {
                Some(x.clone())
            } else {
                None
            };
            x = run_resnet(&ub.resnets[0], &x)?;
            x = run_resnet(&ub.resnets[1], &x)?;
            x = run_resnet(&ub.resnets[2], &x)?;
            if let Some(uc) = &ub.upsample_conv {
                let up = nearest_2x_nhwc(&x)?;
                let up = run_conv(uc, &up)?;
                x = fused_vae_dupup_add(x_skip.as_ref().unwrap(), &up)?;
            }
        }

        let x = fused_vae_rmsnorm_silu(&x, &self.norm_out_g, true)?;
        let rgba = run_conv(&self.conv_out, &x)?; // [1, strip_h*16, out_W, 4]

        // Crop halo rows and convert RGB [-1, 1] -> uint8 [0, 255]
        let crop_y0 = (y_core0 - y0) * 16;
        let crop_y1 = crop_y0 + (y_core1 - y_core0) * 16;
        let rgb = rgba
            .index((0, crop_y0..crop_y1, .., ..3))
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(127.5))?
            .add(Array::from_f32(127.5))?;
        let rgb_u8 = mlx_rs::ops::clip(&mlx_rs::ops::round(&rgb, None)?, (0.0f32, 255.0f32))?
            .as_dtype(Dtype::Uint8)?
            .contiguous()?;
        rgb_u8.eval()?;
        Ok(rgb_u8.as_slice::<u8>().to_vec())
    }

    /// Decode latents `[lat_H * lat_W, 64]` F32 (only needed on Rank 0!) to RGB `Vec<u8>` `[H, W, 3]` on Rank 0.
    /// When `dist.world() > 1 && halo > 0`, runs **Parallel Spatial-Strip VAE** across all Macs!
    /// Returns `(rgb_on_rank0, mid_ms, strip_ms)`.
    pub fn decode_parallel(
        &self,
        latents_seq_f32: Option<&Array>,
        lat_h: i32,
        lat_w: i32,
        halo: i32,
        dist: &Dist,
    ) -> Result<(Vec<u8>, f64, f64), Exception> {
        let world = dist.world();
        let rank = dist.rank();

        // 1. Mid stage on Rank 0 -> broadcast [1, lat_H, lat_W, 1152] BF16 to all ranks
        let tm0 = Instant::now();
        let mid_opt = if rank == 0 {
            Some(self.run_mid(latents_seq_f32.expect("rank 0 latents"), lat_h, lat_w)?)
        } else {
            None
        };
        let mid = if world > 1 && halo > 0 {
            dist.broadcast_from_rank0(mid_opt.as_ref(), &[1, lat_h, lat_w, 1152], Dtype::Bfloat16)?
        } else {
            if rank != 0 {
                return Ok((Vec::new(), 0.0, 0.0));
            }
            mid_opt.unwrap()
        };
        let mid_ms = tm0.elapsed().as_secs_f64() * 1000.0;

        // 2. Parallel spatial-strip up-blocks across all Macs
        let ts0 = Instant::now();
        if world == 1 || halo <= 0 {
            let rgb = self.run_up_strip_to_rgb(&mid, lat_h, 0, lat_h, 0)?;
            let strip_ms = ts0.elapsed().as_secs_f64() * 1000.0;
            return Ok((rgb, mid_ms, strip_ms));
        }

        let rows_per_rank = (lat_h as usize + world - 1) / world;
        let y_core0 = (rank * rows_per_rank).min(lat_h as usize) as i32;
        let y_core1 = ((rank + 1) * rows_per_rank).min(lat_h as usize) as i32;
        let local_rgb = if y_core0 < y_core1 {
            self.run_up_strip_to_rgb(&mid, lat_h, y_core0, y_core1, halo)?
        } else {
            Vec::new()
        };

        // 3. Gather strips onto Rank 0
        let out_h = (lat_h * 16) as usize;
        let out_w = (lat_w * 16) as usize;
        let mut full_rgb = if rank == 0 {
            vec![0u8; out_h * out_w * 3]
        } else {
            Vec::new()
        };

        if rank == 0 {
            let dst_off = (y_core0 as usize * 16) * out_w * 3;
            full_rgb[dst_off..dst_off + local_rgb.len()].copy_from_slice(&local_rgb);
            for src in 1..world {
                let sy0 = (src * rows_per_rank).min(lat_h as usize);
                let sy1 = ((src + 1) * rows_per_rank).min(lat_h as usize);
                if sy0 < sy1 {
                    let bytes = (sy1 - sy0) * 16 * out_w * 3;
                    let off = sy0 * 16 * out_w * 3;
                    dist.recv_bytes(&mut full_rgb[off..off + bytes], src)?;
                }
            }
        } else if !local_rgb.is_empty() {
            dist.send_bytes(&local_rgb, 0)?;
        }

        let strip_ms = ts0.elapsed().as_secs_f64() * 1000.0;
        Ok((full_rgb, mid_ms, strip_ms))
    }

    /// Unused helper suppression placeholder for NewAxis if needed
    #[allow(dead_code)]
    fn _keep_newaxis(a: &Array) -> Array {
        a.index((.., NewAxis))
    }
}
