//! Native OminiX-MLX support for `Lakonik/pi-H3` (pi-Flow v2 2-step/4-step distillation +
//! DWD `SolH3DWDHead` decoder-free direct pixel prediction + rank-8 pruned AdaLN).
//!
//! Eliminates:
//!   - 26 GB of base AdaLN projections (replaced by rank-8 projections + 17 MB `folded_biases.safetensors`)
//!   - 50% of DiT denoising steps (4 -> 2 steps via `pi_h3_1_5_2step_dwd_adapter`)
//!   - The 36-layer ViT Video VAE (replaced by 8-layer TP=4 `SolH3DWDHead`, ~4.5-10x faster)

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use mlx_rs::{
    error::Exception,
    fast::{layer_norm, scaled_dot_product_attention, ScaledDotProductAttentionMask},
    nn::silu,
    ops::{
        broadcast_to, clip, concatenate_axis, cos, indexing::IndexOp, sin, zeros,
    },
    Array, Dtype,
};

use crate::{
    dist::Dist,
    dit::LinearT,
    kernels::{
        fused_cat2_pad_q8, fused_dwd_patch_affine_u8, fused_dwd_unpatch_u8, fused_swiglu_packed,
        fused_swiglu_packed_q8, fused_vit_qkv_qknorm_rope, fused_vit_rmsnorm_f32,
        fused_vit_rmsnorm_q8_packed_f32, fused_vit_scale_res, fused_vit_scale_res_rmsnorm_f32,
        fused_vit_scale_res_rmsnorm_q8_packed_f32,
    },
    lora::LoRAPair,
};

const SOL_HEADS: i32 = 32;
const SOL_HEAD_DIM: i32 = 64;
const SOL_DIM: i32 = SOL_HEADS * SOL_HEAD_DIM; // 2048
const SOL_FFN: i32 = SOL_DIM * 4; // 8192
const SOL_ROPE_DIM: i32 = 48; // 0.75 * 64
const SOL_ROPE_THETA: f64 = 100.0;
const SOL_NORM_EPS: f32 = 1e-5;
const SOL_WINDOW: usize = 16;
const SOL_BLOCK: usize = 5;
const SOL_T_SHIFT: usize = 2;
const SOL_GLOBAL_S: usize = 5; // 4 registers + 1 zero class token

/// Swap the two halves `[value; gate] -> [gate; value]` along axis 0 of a `[28672, *]` Diffusers `ff.net.0.proj` tensor.
fn swap_swiglu_halves_axis0(w: &Array) -> Result<Array, Exception> {
    let half = w.shape()[0] / 2;
    concatenate_axis(&[&w.index(half..), &w.index(..half)], 0)
}

/// Loaded `pi-H3` adapter (`diffusion_pytorch_model.safetensors`) + pre-baked `folded_biases.safetensors`.
pub struct PiH3Adapter {
    pub raw: HashMap<String, Array>,
    pub folded: HashMap<String, Array>,
}

impl PiH3Adapter {
    pub fn load(adapter_path: impl AsRef<Path>, folded_path: impl AsRef<Path>) -> Result<Self, Exception> {
        let raw = Array::load_safetensors(adapter_path.as_ref())
            .map_err(|e| Exception::custom(format!("load pi-H3 adapter: {e:?}")))?;
        let folded = Array::load_safetensors(folded_path.as_ref())
            .map_err(|e| Exception::custom(format!("load folded_biases: {e:?}")))?;
        Ok(Self { raw, folded })
    }

    /// Interpolate `time_embedder.table [1025, 8]` at `timesteps` in `[0, 1]`. Returns `[T, 8]` f32.
    pub fn eval_pruned_temb(&self, timesteps: &[f32]) -> Result<Array, Exception> {
        let table = self
            .folded
            .get("time_embedder.table")
            .ok_or_else(|| Exception::custom("missing time_embedder.table"))?
            .as_dtype(Dtype::Float32)?;
        table.eval()?;
        let tdata = table.as_slice::<f32>();
        let steps = (table.shape()[0] - 1) as f32;
        let rank = table.shape()[1] as usize;
        let mut out = Vec::with_capacity(timesteps.len() * rank);
        for &t in timesteps {
            let pos = t.clamp(0.0, 1.0) * steps;
            let lo = (pos.floor() as usize).min((steps as usize) - 1);
            let frac = pos - (lo as f32);
            for r in 0..rank {
                let a = tdata[lo * rank + r];
                let b = tdata[(lo + 1) * rank + r];
                out.push(a + (b - a) * frac);
            }
        }
        Ok(Array::from_slice(&out, &[timesteps.len() as i32, rank as i32]))
    }

    /// Fetch block `i`'s rank-8 AdaLN weight `[96768, 8]` and bias `[96768]` (f32).
    pub fn block_adaln(&self, i: usize) -> Result<(Array, Array), Exception> {
        let w = self
            .raw
            .get(&format!("transformer_blocks.{i}.adaln_proj.linear.weight"))
            .ok_or_else(|| Exception::custom(format!("pi-H3 missing block {i} adaln weight")))?
            .as_dtype(Dtype::Float32)?;
        let b = if let Some(b_explicit) = self.raw.get(&format!("transformer_blocks.{i}.adaln_proj.linear.bias")) {
            b_explicit.as_dtype(Dtype::Float32)?
        } else {
            self.folded
                .get(&format!("blocks.{i}.adaln_proj.folded_bias"))
                .ok_or_else(|| Exception::custom(format!("missing folded_bias for block {i}")))?
                .as_dtype(Dtype::Float32)?
        };
        Ok((w, b))
    }

    /// Return full replacement `(out_proj, fc1_swapped, fc2)` for blocks 46..49 if present.
    pub fn block_full_override(&self, i: usize) -> Result<Option<(Array, Array, Array)>, Exception> {
        let k_out = format!("transformer_blocks.{i}.attn.to_out.0.weight");
        let Some(w_out) = self.raw.get(&k_out) else {
            return Ok(None);
        };
        let w_fc1 = self
            .raw
            .get(&format!("transformer_blocks.{i}.ff.net.0.proj.weight"))
            .ok_or_else(|| Exception::custom(format!("missing block {i} ff.net.0.proj.weight")))?;
        let w_fc2 = self
            .raw
            .get(&format!("transformer_blocks.{i}.ff.net.2.weight"))
            .ok_or_else(|| Exception::custom(format!("missing block {i} ff.net.2.weight")))?;
        Ok(Some((
            w_out.as_dtype(Dtype::Bfloat16)?,
            swap_swiglu_halves_axis0(&w_fc1.as_dtype(Dtype::Bfloat16)?)?,
            w_fc2.as_dtype(Dtype::Bfloat16)?,
        )))
    }

    /// Return TP-sharded (or full) LoRA pairs `(out_proj, fc1, fc2)` for blocks 0..45 (scale = 1.0).
    pub fn block_loras(
        &self,
        i: usize,
        rank: usize,
        world: usize,
        sharded: bool,
    ) -> Result<(Option<LoRAPair>, Option<LoRAPair>, Option<LoRAPair>), Exception> {
        let make_row = |key: &str| -> Result<Option<LoRAPair>, Exception> {
            let Some(a) = self.raw.get(&format!("{key}.lora_A.weight")) else {
                return Ok(None);
            };
            let b = self
                .raw
                .get(&format!("{key}.lora_B.weight"))
                .ok_or_else(|| Exception::custom(format!("missing {key}.lora_B.weight")))?;
            let a_use = if sharded && world > 1 {
                let in_dim = a.shape()[1] as usize;
                let local = in_dim / world;
                let lo = (rank * local) as i32;
                let hi = ((rank + 1) * local) as i32;
                a.index((.., lo..hi))
            } else {
                a.clone()
            };
            Ok(Some(LoRAPair {
                a_t: a_use.as_dtype(Dtype::Bfloat16)?.t().contiguous()?,
                b_t_scaled: b.as_dtype(Dtype::Bfloat16)?.t().contiguous()?,
            }))
        };
        let make_fc1 = |key: &str| -> Result<Option<LoRAPair>, Exception> {
            let Some(a) = self.raw.get(&format!("{key}.lora_A.weight")) else {
                return Ok(None);
            };
            let b_raw = self
                .raw
                .get(&format!("{key}.lora_B.weight"))
                .ok_or_else(|| Exception::custom(format!("missing {key}.lora_B.weight")))?;
            let b_swapped = swap_swiglu_halves_axis0(b_raw)?;
            let b_use = if sharded && world > 1 {
                let ffn = (b_swapped.shape()[0] as usize) / 2;
                let fl = ffn / world;
                let g_lo = (rank * fl) as i32;
                let g_hi = ((rank + 1) * fl) as i32;
                let u_lo = (ffn + rank * fl) as i32;
                let u_hi = (ffn + (rank + 1) * fl) as i32;
                concatenate_axis(&[&b_swapped.index(g_lo..g_hi), &b_swapped.index(u_lo..u_hi)], 0)?
            } else {
                b_swapped
            };
            Ok(Some(LoRAPair {
                a_t: a.as_dtype(Dtype::Bfloat16)?.t().contiguous()?,
                b_t_scaled: b_use.as_dtype(Dtype::Bfloat16)?.t().contiguous()?,
            }))
        };

        let l_out = make_row(&format!("transformer_blocks.{i}.attn.to_out.0"))?;
        let l_fc1 = make_fc1(&format!("transformer_blocks.{i}.ff.net.0.proj"))?;
        let l_fc2 = make_row(&format!("transformer_blocks.{i}.ff.net.2"))?;
        Ok((l_out, l_fc1, l_fc2))
    }

    pub fn tensor(&self, key: &str) -> Result<&Array, Exception> {
        self.raw
            .get(key)
            .ok_or_else(|| Exception::custom(format!("pi-H3 missing tensor {key}")))
    }

    /// Compute `(dwd_scale, dwd_shift)` each `[T, 5376]` BF16 from `temb_pruned [T, 8]` f32!
    /// Matches `MiniMaxH3DWDAdaLayerNormOut` (`AdaLayerNormContinuous`: `silu(temb)` -> `scale, shift`).
    pub fn compute_dwd_norm_mod(&self, temb_pruned: &Array) -> Result<(Array, Array), Exception> {
        let w = self.tensor("dwd_norm_out.linear.weight")?.as_dtype(Dtype::Float32)?;
        let b = self.tensor("dwd_norm_out.linear.bias")?.as_dtype(Dtype::Float32)?;
        let h = silu(temb_pruned)?.matmul(&w.t())?.add(&b)?; // [T, 10752]
        let d = h.shape()[1] / 2;
        let scale = h.index((.., ..d)).as_dtype(Dtype::Bfloat16)?.contiguous()?;
        let shift = h.index((.., d..)).as_dtype(Dtype::Bfloat16)?.contiguous()?;
        mlx_rs::transforms::eval([&scale, &shift])?;
        Ok((scale, shift))
    }

    /// Build the 8-layer TP-sharded `SolH3DWDHead` from this adapter!
    pub fn build_dwd_head(&self, dist: &Dist, dtype: Dtype) -> Result<SolH3DWDHead, Exception> {
        SolH3DWDHead::from_map(&self.raw, dist, dtype)
    }
}

// ============================================================================
// SolH3DWDHead: 8-layer shifted-window Sol-H3 pixel refiner (TP=4 across 4 Macs)
// ============================================================================

struct SolDWDBlock {
    norm1_w: Array,
    to_qkv: LinearT,
    to_out: LinearT,
    scale1: Array,
    norm2_w: Array,
    w1: LinearT,
    w2: LinearT,
    scale2: Array,
    local_heads: i32,
    shifted: bool,
}

impl SolDWDBlock {
    fn load(
        raw: &HashMap<String, Array>,
        idx: usize,
        rank: usize,
        world: usize,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let p = format!("dwd_pixel_refiner.blocks.{idx}");
        let get = |k: &str| -> Result<Array, Exception> {
            raw.get(&format!("{p}.{k}"))
                .ok_or_else(|| Exception::custom(format!("missing {p}.{k}")))?
                .as_dtype(dtype)
        };
        let norm1_w = get("norm1.weight")?.as_dtype(Dtype::Float32)?;
        let norm2_w = get("norm2.weight")?.as_dtype(Dtype::Float32)?;
        let scale1 = get("scale1")?; // must match T (dtype) for fused_vit_scale_res*
        let scale2 = get("scale2")?;

        let qkv_w = get("attn.to_qkv.weight")?; // [6144, 2048]
        let qkv_b = get("attn.to_qkv.bias")?;   // [6144]
        let out_w = get("attn.to_out.weight")?; // [2048, 2048]
        let out_b = get("attn.to_out.bias")?;   // [2048]
        let w1_w = get("ff.w1.weight")?;        // [16384, 2048]
        let w1_b = get("ff.w1.bias")?;          // [16384]
        let w2_w = get("ff.w2.weight")?;        // [2048, 8192]
        let w2_b = get("ff.w2.bias")?;          // [2048]

        let lh = SOL_HEADS / (world as i32);
        let dwd_nax = if dtype == Dtype::Bfloat16 { Some(0) } else { None };
        let (to_qkv, to_out, w1, w2) = if world > 1 {
            // QKV is packed as [heads, 3, 64] -> contiguous per-head slices!
            let qkv_rows = lh * 3 * SOL_HEAD_DIM;
            let q_lo = (rank as i32) * qkv_rows;
            let q_hi = q_lo + qkv_rows;
            let to_qkv = LinearT::from_weight_nax(
                qkv_w.index(q_lo..q_hi),
                Some(qkv_b.index(q_lo..q_hi)),
                None,
                dwd_nax,
                true,
            )?;

            let o_cols = lh * SOL_HEAD_DIM;
            let o_lo = (rank as i32) * o_cols;
            let o_hi = o_lo + o_cols;
            // Apply bias only on rank 0 before all_sum!
            let ob = if rank == 0 { Some(out_b) } else { None };
            let to_out = LinearT::from_weight_nax(out_w.index((.., o_lo..o_hi)), ob, None, dwd_nax, true)?;

            // w1 is [gate (8192); up (8192)] -> shard BOTH halves identically!
            let fl = SOL_FFN / (world as i32);
            let g_lo = (rank as i32) * fl;
            let g_hi = g_lo + fl;
            let u_lo = SOL_FFN + g_lo;
            let u_hi = SOL_FFN + g_hi;
            let w1_s = concatenate_axis(&[&w1_w.index(g_lo..g_hi), &w1_w.index(u_lo..u_hi)], 0)?;
            let w1_bs = concatenate_axis(&[&w1_b.index(g_lo..g_hi), &w1_b.index(u_lo..u_hi)], 0)?;
            let w1 = LinearT::from_weight_nax(w1_s, Some(w1_bs), None, dwd_nax, true)?;

            let w2b = if rank == 0 { Some(w2_b) } else { None };
            let w2 = LinearT::from_weight_nax(w2_w.index((.., g_lo..g_hi)), w2b, None, dwd_nax, true)?;
            (to_qkv, to_out, w1, w2)
        } else {
            (
                LinearT::from_weight_nax(qkv_w, Some(qkv_b), None, dwd_nax, true)?,
                LinearT::from_weight_nax(out_w, Some(out_b), None, dwd_nax, true)?,
                LinearT::from_weight_nax(w1_w, Some(w1_b), None, dwd_nax, true)?,
                LinearT::from_weight_nax(w2_w, Some(w2_b), None, dwd_nax, true)?,
            )
        };

        // SolH3DWDHead holds the last 8 of 24 Sol layers (indices 16..23): odd idx = shifted!
        let shifted = (16 + idx) % 2 == 1;
        Ok(Self {
            norm1_w,
            to_qkv,
            to_out,
            scale1,
            norm2_w,
            w1,
            w2,
            scale2,
            local_heads: lh,
            shifted,
        })
    }
}

struct SolGeometry {
    cos: Array,         // [N, 24] f32
    sin: Array,         // [N, 24] f32
    g_k_rows: Array,    // [nb, 5*H*W + 5] i32
    g_k_mask: Array,    // [nb, 1, 1, 5*H*W + 5] dtype (0 or -1e4)
    w_q_rows: Array,    // [nW, 1280] i32
    w_k_rows: Array,    // [nW, 1290] i32
    w_k_mask: Array,    // [nW, 1, 1, 1290] dtype
    w_out_rows: Array,  // [N] i32
    n_win: i32,
}

fn build_sol_geometry(
    t: usize,
    h: usize,
    w: usize,
    shifted: bool,
    dtype: Dtype,
) -> Result<SolGeometry, Exception> {
    let n = t * h * w;
    let nb = (t + SOL_BLOCK - 1) / SOL_BLOCK;
    let (s, st) = if shifted { (SOL_WINDOW / 2, SOL_T_SHIFT) } else { (0, 0) };

    // 1. Exact Sol 3D RoPE angles [N, 24]
    let n_freq = (SOL_ROPE_DIM / 6) as usize; // 8
    let inv_freq: Vec<f64> = (0..n_freq)
        .map(|k| 1.0 / SOL_ROPE_THETA.powf((k as f64) * 6.0 / (SOL_ROPE_DIM as f64)))
        .collect();
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut angles = Vec::with_capacity(n * 24);
    for ti in 0..t {
        let tn = (((ti + st) % SOL_BLOCK) as f64 + 0.5) / (SOL_BLOCK as f64) * 2.0 - 1.0;
        for yi in 0..h {
            let yn = (((yi + s) % SOL_WINDOW) as f64 + 0.5) / (SOL_WINDOW as f64) * 2.0 - 1.0;
            for xi in 0..w {
                let xn = (((xi + s) % SOL_WINDOW) as f64 + 0.5) / (SOL_WINDOW as f64) * 2.0 - 1.0;
                for &c in &[tn, yn, xn] {
                    for &f in &inv_freq {
                        angles.push((two_pi * c * f) as f32);
                    }
                }
            }
        }
    }
    let ang_arr = Array::from_slice(&angles, &[n as i32, 24]);
    let cos24 = cos(&ang_arr)?;
    let sin24 = sin(&ang_arr)?;
    let cos_arr = concatenate_axis(&[&cos24, &cos24], 1)?.reshape(&[1, n as i32, SOL_ROPE_DIM])?;
    let sin_arr = concatenate_axis(&[&sin24, &sin24], 1)?.reshape(&[1, n as i32, SOL_ROPE_DIM])?;

    // 2. Global rows: [nb, 5*H*W + 5]
    let blk_toks = SOL_BLOCK * h * w;
    let g_stride = blk_toks + SOL_GLOBAL_S;
    let mut g_k_rows = Vec::with_capacity(nb * g_stride);
    let mut g_k_mask = Vec::with_capacity(nb * g_stride);
    for b in 0..nb {
        for j in 0..blk_toks {
            let tok = b * blk_toks + j;
            if tok < n {
                g_k_rows.push(tok as i32);
                g_k_mask.push(0.0f32);
            } else {
                g_k_rows.push(0);
                g_k_mask.push(-1e4f32);
            }
        }
        for gi in 0..SOL_GLOBAL_S {
            g_k_rows.push((n + b * SOL_GLOBAL_S + gi) as i32);
            g_k_mask.push(0.0f32);
        }
    }

    // 3. Window rows: [nt * nh * nw, 1280] queries, [nt * nh * nw, 1290] keys, [N] output_rows
    let tp = ((t + st + SOL_BLOCK - 1) / SOL_BLOCK) * SOL_BLOCK;
    let hp = ((h + s + SOL_WINDOW - 1) / SOL_WINDOW) * SOL_WINDOW;
    let wp = ((w + s + SOL_WINDOW - 1) / SOL_WINDOW) * SOL_WINDOW;
    let (nt, nh, nw) = (tp / SOL_BLOCK, hp / SOL_WINDOW, wp / SOL_WINDOW);
    let n_win = nt * nh * nw;
    let w_len = SOL_BLOCK * SOL_WINDOW * SOL_WINDOW; // 1280
    let wk_len = w_len + 2 * SOL_GLOBAL_S; // 1290

    let mut w_q_rows = Vec::with_capacity(n_win * w_len);
    let mut w_k_rows = Vec::with_capacity(n_win * wk_len);
    let mut w_k_mask = Vec::with_capacity(n_win * wk_len);
    let mut w_out_rows = vec![0i32; n];

    let mut win_idx = 0usize;
    for wt in 0..nt {
        let t_lo = (wt * SOL_BLOCK).saturating_sub(st);
        let t_hi = ((wt + 1) * SOL_BLOCK).saturating_sub(st).min(t);
        let b0 = t_lo / SOL_BLOCK;
        let b1 = (t_hi.saturating_sub(1)) / SOL_BLOCK;

        for wy in 0..nh {
            for wx in 0..nw {
                let base_flat = win_idx * w_len;
                let mut local_pos = 0usize;
                for lt in 0..SOL_BLOCK {
                    let pt = wt * SOL_BLOCK + lt;
                    let valid_t = pt >= st && pt < st + t;
                    let orig_t = pt.saturating_sub(st);
                    for ly in 0..SOL_WINDOW {
                        let py = wy * SOL_WINDOW + ly;
                        let valid_y = py >= s && py < s + h;
                        let orig_y = py.saturating_sub(s);
                        for lx in 0..SOL_WINDOW {
                            let px = wx * SOL_WINDOW + lx;
                            let valid_x = px >= s && px < s + w;
                            let orig_x = px.saturating_sub(s);
                            if valid_t && valid_y && valid_x {
                                let orig_idx = (orig_t * h + orig_y) * w + orig_x;
                                w_q_rows.push(orig_idx as i32);
                                w_k_rows.push(orig_idx as i32);
                                w_k_mask.push(0.0f32);
                                w_out_rows[orig_idx] = (base_flat + local_pos) as i32;
                            } else {
                                w_q_rows.push(0);
                                w_k_rows.push(0);
                                w_k_mask.push(-1e4f32);
                            }
                            local_pos += 1;
                        }
                    }
                }
                // Append 2 * S global tokens for native blocks (b0, b1)
                for gi in 0..SOL_GLOBAL_S {
                    w_k_rows.push((n + b0 * SOL_GLOBAL_S + gi) as i32);
                    w_k_mask.push(0.0f32);
                }
                for gi in 0..SOL_GLOBAL_S {
                    w_k_rows.push((n + b1 * SOL_GLOBAL_S + gi) as i32);
                    w_k_mask.push(if b1 != b0 { 0.0f32 } else { -1e4f32 });
                }
                win_idx += 1;
            }
        }
    }

    let g_k_rows_arr = Array::from_slice(&g_k_rows, &[nb as i32, g_stride as i32]);
    let g_k_mask_arr = Array::from_slice(&g_k_mask, &[nb as i32, 1, 1, g_stride as i32]).as_dtype(dtype)?;
    let w_q_rows_arr = Array::from_slice(&w_q_rows, &[n_win as i32, w_len as i32]);
    let w_k_rows_arr = Array::from_slice(&w_k_rows, &[n_win as i32, wk_len as i32]);
    let w_k_mask_arr = Array::from_slice(&w_k_mask, &[n_win as i32, 1, 1, wk_len as i32]).as_dtype(dtype)?;
    let w_out_rows_arr = Array::from_slice(&w_out_rows, &[n as i32]);
    mlx_rs::transforms::eval([
        &cos_arr,
        &sin_arr,
        &g_k_rows_arr,
        &g_k_mask_arr,
        &w_q_rows_arr,
        &w_k_rows_arr,
        &w_k_mask_arr,
        &w_out_rows_arr,
    ])?;

    Ok(SolGeometry {
        cos: cos_arr,
        sin: sin_arr,
        g_k_rows: g_k_rows_arr,
        g_k_mask: g_k_mask_arr,
        w_q_rows: w_q_rows_arr,
        w_k_rows: w_k_rows_arr,
        w_k_mask: w_k_mask_arr,
        w_out_rows: w_out_rows_arr,
        n_win: n_win as i32,
    })
}

pub struct SolH3DWDHead {
    feature_expand: LinearT,
    register_tokens: Array, // [1, 4, 2048]
    blocks: Vec<SolDWDBlock>,
    norm_out_w: Array, // [2048] f32
    norm_out_b: Array, // [2048] f32
    proj_out: LinearT,
    first_frame_proj_out: LinearT,
    dtype: Dtype,
    geom_cache: Mutex<HashMap<(usize, usize, usize), Arc<(SolGeometry, SolGeometry)>>>,
}

enum DwdTrunkOut {
    /// SP+TP sharded post-block-7 hidden states: each rank holds `xg_local [s_local, 2048]`
    /// covering global rows `[rank * s_local .. (rank + 1) * s_local)`.
    Sharded { xg_local: Array, s_local: i32, n: i32 },
    /// Full post-block-7 video hidden states `[N, 2048]` (single-rank or non-SPTP fallback).
    Full(Array),
}

fn partition_rank_patch_rows(lo: i32, hi_x: i32, hw: i32) -> (Vec<i32>, Vec<i32>) {
    let n_local = (hi_x - lo).max(0);
    let mut first_idx = Vec::with_capacity((n_local as usize) / SOL_BLOCK + 1);
    let mut rest_idx = Vec::with_capacity(n_local as usize);
    for k in 0..n_local {
        let ti = ((lo + k) / hw) as usize;
        if ti % SOL_BLOCK == 0 {
            first_idx.push(k);
        } else {
            rest_idx.push(k);
        }
    }
    (first_idx, rest_idx)
}

fn count_rank_patch_rows(lo: i32, hi_x: i32, hw: i32) -> (i32, i32) {
    let n_local = (hi_x - lo).max(0);
    let mut nf = 0i32;
    let mut nr = 0i32;
    for k in 0..n_local {
        let ti = ((lo + k) / hw) as usize;
        if ti % SOL_BLOCK == 0 {
            nf += 1;
        } else {
            nr += 1;
        }
    }
    (nf, nr)
}

impl SolH3DWDHead {
    pub fn from_map(
        raw: &HashMap<String, Array>,
        dist: &Dist,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        let get = |k: &str| -> Result<Array, Exception> {
            raw.get(&format!("dwd_pixel_refiner.{k}"))
                .ok_or_else(|| Exception::custom(format!("missing dwd_pixel_refiner.{k}")))?
                .as_dtype(dtype)
        };
        let dwd_nax = if dtype == Dtype::Bfloat16 { Some(0) } else { None };
        let feature_expand = LinearT::from_weight_nax(
            get("feature_expand.weight")?,
            Some(get("feature_expand.bias")?),
            None,
            dwd_nax,
            true,
        )?;
        let register_tokens = get("register_tokens")?;
        let mut blocks = Vec::with_capacity(8);
        for idx in 0..8 {
            blocks.push(SolDWDBlock::load(raw, idx, dist.rank(), dist.world(), dtype)?);
        }
        let norm_out_w = get("norm_out.weight")?.as_dtype(Dtype::Float32)?;
        let norm_out_b = get("norm_out.bias")?.as_dtype(Dtype::Float32)?;
        // proj_out [3072, 2048] and first_frame_proj_out [768, 2048]: both multiples of 128 -> 194 TOP/s W8A8 NAX!
        let proj_out = LinearT::from_weight_nax(
            get("proj_out.weight")?,
            Some(get("proj_out.bias")?),
            None,
            dwd_nax,
            true,
        )?;
        let first_frame_proj_out = LinearT::from_weight_nax(
            get("first_frame_proj_out.weight")?,
            Some(get("first_frame_proj_out.bias")?),
            None,
            dwd_nax,
            true,
        )?;
        Ok(Self {
            feature_expand,
            register_tokens,
            blocks,
            norm_out_w,
            norm_out_b,
            proj_out,
            first_frame_proj_out,
            dtype,
            geom_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Run Steps 1-3 of `SolH3DWDHead` (sharded `feature_expand` + 8 SolH3Block layers).
    /// Returns sharded `xg_local` in SP+TP mode so `decode_from_dit_hidden_u8` can consume
    /// each rank's slice directly without a full BF16 `all_gather`.
    fn run_dwd_trunk(
        &self,
        x_vid: &Array,
        dwd_scale: &Array, // [5376] bf16 (single video timestep row)
        dwd_shift: &Array, // [5376] bf16
        t_lat: usize,
        patch_h: usize, // latent_h / 2
        patch_w: usize, // latent_w / 2
        dist: &Dist,
    ) -> Result<DwdTrunkOut, Exception> {
        let h_lat = patch_h * 2;
        let w_lat = patch_w * 2;
        let hw = (h_lat * w_lat) as i32;
        let phw = (patch_h * patch_w) as i32;
        let n = (t_lat * h_lat * w_lat) as i32;
        let nb = ((t_lat + SOL_BLOCK - 1) / SOL_BLOCK) as i32;
        let n_glob = nb * (SOL_GLOBAL_S as i32);
        let one_plus_sc = dwd_scale.as_dtype(Dtype::Float32)?.add(Array::from_f32(1.0))?;
        let shift_f32 = dwd_shift.as_dtype(Dtype::Float32)?;

        // Global tokens: [nb * 5, 2048]
        let zero_cls = zeros::<f32>(&[1, 1, SOL_DIM])?.as_dtype(self.dtype)?;
        let g1 = concatenate_axis(&[&self.register_tokens, &zero_cls], 1)?; // [1, 5, 2048]
        let mut g = broadcast_to(&g1, &[nb, SOL_GLOBAL_S as i32, SOL_DIM])?
            .reshape(&[n_glob, SOL_DIM])?
            .contiguous()?;

        // Reuse cached (even, odd) geometries across clips for zero CPU rebuild overhead!
        let geom_pair = {
            let mut guard = self.geom_cache.lock().unwrap();
            if let Some(cached) = guard.get(&(t_lat, h_lat, w_lat)) {
                cached.clone()
            } else {
                let even = build_sol_geometry(t_lat, h_lat, w_lat, false, self.dtype)?;
                let odd = build_sol_geometry(t_lat, h_lat, w_lat, true, self.dtype)?;
                let pair = Arc::new((even, odd));
                guard.insert((t_lat, h_lat, w_lat), pair.clone());
                pair
            }
        };
        let (ref geom_even, ref geom_odd) = *geom_pair;
        let attn_scale = (SOL_HEAD_DIM as f32).powf(-0.5);

        // 3. Run 8 SolH3Block layers (SP+TP Packed-INT8 + Inter-Block Fusion across 4 Macs!)
        let use_sptp = self.dtype == Dtype::Bfloat16
            && dist.world() > 1
            && std::env::var("OMINIX_DWD_SPTP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
            && self.blocks.iter().all(|b| {
                b.to_qkv.nax.as_ref().map_or(false, |n| n.n_dim % 128 == 0)
                    && b.w1.nax.as_ref().map_or(false, |n| n.n_dim % 128 == 0)
            });

        if use_sptp {
            let world = dist.world() as i32;
            let rank = dist.rank() as i32;
            let n_tot = n + n_glob;
            let s_local = (((n_tot + world - 1) / world + 63) / 64) * 64;
            let n_pad = s_local * world;
            let lo = rank * s_local;
            let hi = lo + s_local;

            // Sharded Step 1+2: each rank runs AdaLayerNorm + feature_expand ONLY on the
            // latent frames overlapping [lo, min(hi, n)) (~3.7x less work & memory per Mac).
            let mut local_parts: Vec<Array> = Vec::with_capacity(3);
            if lo < n {
                let hi_x = hi.min(n);
                let t_lo = lo / hw;
                let t_hi = (hi_x - 1) / hw + 1;
                let t_cnt = t_hi - t_lo;
                let x_vid_sub = x_vid.index((t_lo * phw)..(t_hi * phw));
                let normed = layer_norm(&x_vid_sub.as_dtype(Dtype::Float32)?, None, None, SOL_NORM_EPS)?;
                let feat = normed
                    .multiply(&one_plus_sc)?
                    .add(&shift_f32)?
                    .as_dtype(self.dtype)?;
                let x_sub = self
                    .feature_expand
                    .forward(&feat)?
                    .reshape(&[t_cnt, patch_h as i32, patch_w as i32, 2, 2, SOL_DIM])?
                    .transpose_axes(&[0, 1, 3, 2, 4, 5])?
                    .reshape(&[t_cnt * hw, SOL_DIM])?;
                local_parts.push(x_sub.index((lo - t_lo * hw)..(hi_x - t_lo * hw)));
            }
            if hi > n && lo < n_tot {
                let g_lo = (lo - n).max(0);
                let g_hi = (hi - n).min(n_glob);
                if g_hi > g_lo {
                    local_parts.push(g.index(g_lo..g_hi));
                }
            }
            if hi > n_tot {
                let z_cnt = hi - lo.max(n_tot);
                local_parts.push(zeros::<f32>(&[z_cnt, SOL_DIM])?.as_dtype(self.dtype)?);
            }
            let mut xg_local = if local_parts.len() == 1 {
                local_parts.pop().unwrap().contiguous()?
            } else {
                let refs: Vec<&Array> = local_parts.iter().collect();
                concatenate_axis(&refs, 0)?.contiguous()?
            };

            let q1_0 = fused_vit_rmsnorm_q8_packed_f32(&xg_local, &self.blocks[0].norm1_w, SOL_NORM_EPS)?;
            let mut q1_full = dist.all_gather(&q1_0)?;

            let dummy_cs = zeros::<f32>(&[1, n_glob, 1])?;
            let n_blks = self.blocks.len();
            for i in 0..n_blks {
                let blk = &self.blocks[i];
                let geom = if blk.shifted { &geom_odd } else { &geom_even };
                let lh = blk.local_heads;

                let qkv = blk.to_qkv.forward_prescaled_i8_packed(&q1_full)?; // [n_pad, lh*3*64]
                let qkv_tok = qkv.index(..n).reshape(&[1, n, lh * 3 * SOL_HEAD_DIM])?;
                let (q_tok, k_tok, v_tok) = fused_vit_qkv_qknorm_rope(
                    &qkv_tok, &geom.cos, &geom.sin, 1, n, lh, SOL_HEAD_DIM, SOL_ROPE_DIM, SOL_NORM_EPS,
                )?;
                let qkv_g = qkv.index(n..n_tot).reshape(&[1, n_glob, lh * 3 * SOL_HEAD_DIM])?;
                let (q_g, k_g, v_g) = fused_vit_qkv_qknorm_rope(
                    &qkv_g, &dummy_cs, &dummy_cs, 1, n_glob, lh, SOL_HEAD_DIM, 0, SOL_NORM_EPS,
                )?;

                let q_tok_nhd = q_tok.index(0).transpose_axes(&[1, 0, 2])?;
                let k_all_nhd = concatenate_axis(&[&k_tok, &k_g], 2)?
                    .index(0)
                    .transpose_axes(&[1, 0, 2])?
                    .contiguous()?;
                let v_all_nhd = concatenate_axis(&[&v_tok, &v_g], 2)?
                    .index(0)
                    .transpose_axes(&[1, 0, 2])?
                    .contiguous()?;

                let qg_b = q_g
                    .index(0)
                    .reshape(&[lh, nb, SOL_GLOBAL_S as i32, SOL_HEAD_DIM])?
                    .transpose_axes(&[1, 0, 2, 3])?;
                let g_stride = geom.g_k_rows.shape()[1];
                let g_flat_idx = geom.g_k_rows.reshape(&[-1])?;
                let kg_b = k_all_nhd
                    .take_axis(&g_flat_idx, 0)?
                    .reshape(&[nb, g_stride, lh, SOL_HEAD_DIM])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let vg_b = v_all_nhd
                    .take_axis(&g_flat_idx, 0)?
                    .reshape(&[nb, g_stride, lh, SOL_HEAD_DIM])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let og = scaled_dot_product_attention(
                    &qg_b, &kg_b, &vg_b, attn_scale,
                    ScaledDotProductAttentionMask::Array(&geom.g_k_mask),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[n_glob, lh * SOL_HEAD_DIM])?;

                let w_len = geom.w_q_rows.shape()[1];
                let wk_len = geom.w_k_rows.shape()[1];
                let win_chunk = 64i32;
                let mut o_wins: Vec<Array> = Vec::with_capacity(((geom.n_win + win_chunk - 1) / win_chunk) as usize);
                let mut w0 = 0;
                while w0 < geom.n_win {
                    let w1 = (w0 + win_chunk).min(geom.n_win);
                    let wc = w1 - w0;
                    let qr = geom.w_q_rows.index(w0..w1).reshape(&[-1])?;
                    let kr = geom.w_k_rows.index(w0..w1).reshape(&[-1])?;
                    let qw = q_tok_nhd.take_axis(&qr, 0)?.reshape(&[wc, w_len, lh, SOL_HEAD_DIM])?.transpose_axes(&[0, 2, 1, 3])?;
                    let kw = k_all_nhd.take_axis(&kr, 0)?.reshape(&[wc, wk_len, lh, SOL_HEAD_DIM])?.transpose_axes(&[0, 2, 1, 3])?;
                    let vw = v_all_nhd.take_axis(&kr, 0)?.reshape(&[wc, wk_len, lh, SOL_HEAD_DIM])?.transpose_axes(&[0, 2, 1, 3])?;
                    let mw = geom.w_k_mask.index(w0..w1);
                    let ow = scaled_dot_product_attention(
                        &qw, &kw, &vw, attn_scale, ScaledDotProductAttentionMask::Array(&mw),
                    )?
                    .transpose_axes(&[0, 2, 1, 3])?
                    .reshape(&[wc * w_len, lh * SOL_HEAD_DIM])?;
                    o_wins.push(ow);
                    w0 = w1;
                }
                let o_win_flat = if o_wins.len() == 1 {
                    o_wins.pop().unwrap()
                } else {
                    let ow_refs: Vec<&Array> = o_wins.iter().collect();
                    concatenate_axis(&ow_refs, 0)?
                };
                let ox = o_win_flat.take_axis(&geom.w_out_rows, 0)?;

                // Fused cat+pad+INT8 quant -> 193 TOP/s to_out -> HALF-bandwidth sum_scatter -> 1/4-row norm2!
                let (o_q, o_s) = fused_cat2_pad_q8(&ox, &og, n_pad)?;
                let o_partial = blk.to_out.forward_prescaled_i8(&o_q, &o_s)?;
                let attn_local = dist.sum_scatter(&o_partial)?;

                let (xg_mid_local, q2_local) = fused_vit_scale_res_rmsnorm_q8_packed_f32(
                    &xg_local, &attn_local, &blk.scale1, &blk.norm2_w, SOL_NORM_EPS,
                )?;
                let q2_full = dist.all_gather(&q2_local)?;
                let fc1_out = blk.w1.forward_prescaled_i8_packed(&q2_full)?;
                let (swi_q, swi_s) = fused_swiglu_packed_q8(&fc1_out)?;
                let mlp_partial = blk.w2.forward_prescaled_i8(&swi_q, &swi_s)?;
                let mlp_local = dist.sum_scatter(&mlp_partial)?;

                if i + 1 < n_blks {
                    let (xg_next, q1_next) = fused_vit_scale_res_rmsnorm_q8_packed_f32(
                        &xg_mid_local, &mlp_local, &blk.scale2, &self.blocks[i + 1].norm1_w, SOL_NORM_EPS,
                    )?;
                    xg_local = xg_next;
                    q1_full = dist.all_gather(&q1_next)?;
                    mlx_rs::transforms::async_eval([&xg_local, &q1_full])?;
                } else {
                    xg_local = fused_vit_scale_res(&xg_mid_local, &mlp_local, &blk.scale2)?;
                }
            }
            return Ok(DwdTrunkOut::Sharded { xg_local, s_local, n });
        }

        // Single-rank / non-SPTP fallback: full feature_expand + 8 blocks
        let normed = layer_norm(&x_vid.as_dtype(Dtype::Float32)?, None, None, SOL_NORM_EPS)?;
        let feat = normed
            .multiply(&one_plus_sc)?
            .add(&shift_f32)?
            .as_dtype(self.dtype)?;
        let mut x = self
            .feature_expand
            .forward(&feat)?
            .reshape(&[t_lat as i32, patch_h as i32, patch_w as i32, 2, 2, SOL_DIM])?
            .transpose_axes(&[0, 1, 3, 2, 4, 5])?
            .reshape(&[n, SOL_DIM])?
            .contiguous()?;

        for blk in &self.blocks {
            let geom = if blk.shifted { &geom_odd } else { &geom_even };
            let xg = concatenate_axis(&[&x, &g], 0)?; // [N + nb*5, 2048]
            let h1 = fused_vit_rmsnorm_f32(&xg, &blk.norm1_w, SOL_NORM_EPS)?;
            let qkv = blk.to_qkv.forward(&h1)?; // [N + nb*5, local_heads*3*64]
            let lh = blk.local_heads;

            // Split token rows [0..N] (with RoPE) and global rows [N..] (no RoPE)
            let qkv_tok = qkv.index(..n).reshape(&[1, n, lh * 3 * SOL_HEAD_DIM])?;
            let (q_tok, k_tok, v_tok) = fused_vit_qkv_qknorm_rope(
                &qkv_tok,
                &geom.cos,
                &geom.sin,
                1,
                n,
                lh,
                SOL_HEAD_DIM,
                SOL_ROPE_DIM,
                SOL_NORM_EPS,
            )?; // [1, lh, N, 64]

            let qkv_g = qkv.index(n..).reshape(&[1, n_glob, lh * 3 * SOL_HEAD_DIM])?;
            let dummy_cs = zeros::<f32>(&[1, n_glob, 1])?;
            let (q_g, k_g, v_g) = fused_vit_qkv_qknorm_rope(
                &qkv_g,
                &dummy_cs,
                &dummy_cs,
                1,
                n_glob,
                lh,
                SOL_HEAD_DIM,
                0, // rotary_dim = 0: no RoPE on global tokens!
                SOL_NORM_EPS,
            )?; // [1, lh, nb*5, 64]

            // Combine [N + nb*5, lh, 64] for indexed gather!
            let q_tok_nhd = q_tok.index(0).transpose_axes(&[1, 0, 2])?; // [N, lh, 64]
            let k_all_nhd = concatenate_axis(&[&k_tok, &k_g], 2)?
                .index(0)
                .transpose_axes(&[1, 0, 2])?
                .contiguous()?; // [N + nb*5, lh, 64]
            let v_all_nhd = concatenate_axis(&[&v_tok, &v_g], 2)?
                .index(0)
                .transpose_axes(&[1, 0, 2])?
                .contiguous()?;

            // 3a. Global attention: q_g [nb, lh, 5, 64] vs k/v[g_k_rows] [nb, lh, 5*H*W+5, 64]
            let qg_b = q_g
                .index(0)
                .reshape(&[lh, nb, SOL_GLOBAL_S as i32, SOL_HEAD_DIM])?
                .transpose_axes(&[1, 0, 2, 3])?;
            let g_stride = geom.g_k_rows.shape()[1];
            let g_flat_idx = geom.g_k_rows.reshape(&[-1])?;
            let kg_b = k_all_nhd
                .take_axis(&g_flat_idx, 0)?
                .reshape(&[nb, g_stride, lh, SOL_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let vg_b = v_all_nhd
                .take_axis(&g_flat_idx, 0)?
                .reshape(&[nb, g_stride, lh, SOL_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let og = scaled_dot_product_attention(
                &qg_b,
                &kg_b,
                &vg_b,
                attn_scale,
                ScaledDotProductAttentionMask::Array(&geom.g_k_mask),
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[nb * (SOL_GLOBAL_S as i32), lh * SOL_HEAD_DIM])?;

            // 3b. Window attention (chunked by 64 windows)
            let w_len = geom.w_q_rows.shape()[1];
            let wk_len = geom.w_k_rows.shape()[1];
            let win_chunk = 64i32;
            let mut o_wins: Vec<Array> = Vec::with_capacity(((geom.n_win + win_chunk - 1) / win_chunk) as usize);
            let mut w0 = 0;
            while w0 < geom.n_win {
                let w1 = (w0 + win_chunk).min(geom.n_win);
                let wc = w1 - w0;
                let qr = geom.w_q_rows.index(w0..w1).reshape(&[-1])?;
                let kr = geom.w_k_rows.index(w0..w1).reshape(&[-1])?;
                let qw = q_tok_nhd
                    .take_axis(&qr, 0)?
                    .reshape(&[wc, w_len, lh, SOL_HEAD_DIM])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let kw = k_all_nhd
                    .take_axis(&kr, 0)?
                    .reshape(&[wc, wk_len, lh, SOL_HEAD_DIM])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let vw = v_all_nhd
                    .take_axis(&kr, 0)?
                    .reshape(&[wc, wk_len, lh, SOL_HEAD_DIM])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                let mw = geom.w_k_mask.index(w0..w1);
                let ow = scaled_dot_product_attention(
                    &qw,
                    &kw,
                    &vw,
                    attn_scale,
                    ScaledDotProductAttentionMask::Array(&mw),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[wc * w_len, lh * SOL_HEAD_DIM])?;
                o_wins.push(ow);
                w0 = w1;
            }
            let ow_refs: Vec<&Array> = o_wins.iter().collect();
            let o_win_flat = concatenate_axis(&ow_refs, 0)?;
            let ox = o_win_flat.take_axis(&geom.w_out_rows, 0)?; // [N, lh * 64]

            // 3c. TP=4 out_proj + all_sum + fused scale_res_rmsnorm + TP=4 SwiGLU FFN + all_sum
            let o_cat = concatenate_axis(&[&ox, &og], 0)?;
            let mut attn_out = blk.to_out.forward(&o_cat)?;
            if dist.world() > 1 {
                attn_out = dist.all_sum(&attn_out)?;
            }
            let (xg_mid, h2) = fused_vit_scale_res_rmsnorm_f32(
                &xg,
                &attn_out,
                &blk.scale1,
                &blk.norm2_w,
                SOL_NORM_EPS,
            )?;
            let fc1_out = blk.w1.forward(&h2)?;
            let swi = fused_swiglu_packed(&fc1_out)?;
            let mut mlp_out = blk.w2.forward(&swi)?;
            if dist.world() > 1 {
                mlp_out = dist.all_sum(&mlp_out)?;
            }
            let xg_next = fused_vit_scale_res(&xg_mid, &mlp_out, &blk.scale2)?;
            x = xg_next.index(..n).contiguous()?;
            g = xg_next.index(n..).contiguous()?;
            mlx_rs::transforms::async_eval([&x, &g])?;
        }

        Ok(DwdTrunkOut::Full(x))
    }

    /// Decode DiT post-block target video hidden states directly into `[num_frames, H, W, 3]`
    /// `Uint8` RGB on rank 0 by consuming each rank's SP+TP slice directly (4-Mac sharded
    /// `norm_out + proj_out + first_frame_proj_out + fused_dwd_patch_affine_u8`, point-to-point
    /// `Uint8` gather to rank 0, and fused `fused_dwd_unpatch_u8` — zero full-video FP32 buffers!).
    pub fn decode_from_dit_hidden_u8(
        &self,
        x_vid: &Array,
        dwd_scale: &Array,
        dwd_shift: &Array,
        t_lat: usize,
        patch_h: usize,
        patch_w: usize,
        num_frames: usize,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let h_lat = patch_h * 2;
        let w_lat = patch_w * 2;
        let hw = (h_lat * w_lat) as i32;
        let dummy_u8 = Array::from_slice(&[0u8, 0u8], &[2]);

        match self.run_dwd_trunk(x_vid, dwd_scale, dwd_shift, t_lat, patch_h, patch_w, dist)? {
            DwdTrunkOut::Sharded { xg_local, s_local, n } => {
                let world = dist.world() as i32;
                let rank = dist.rank() as i32;
                let lo = rank * s_local;
                let hi_x = (lo + s_local).min(n);
                let n_local = (hi_x - lo).max(0);

                let (first_local, rest_local) = if n_local > 0 {
                    let x_norm = layer_norm(
                        &xg_local.index(..n_local).as_dtype(Dtype::Float32)?,
                        Some(&self.norm_out_w),
                        Some(&self.norm_out_b),
                        SOL_NORM_EPS,
                    )?
                    .as_dtype(self.dtype)?;

                    let (first_idx, rest_idx) = partition_rank_patch_rows(lo, hi_x, hw);
                    let f_opt = if !first_idx.is_empty() {
                        let nf = first_idx.len() as i32;
                        let idx_a = Array::from_slice(&first_idx, &[nf]);
                        let raw = self.first_frame_proj_out.forward(&x_norm.take_axis(&idx_a, 0)?)?;
                        Some(fused_dwd_patch_affine_u8(&raw, 1)?)
                    } else {
                        None
                    };
                    let r_opt = if !rest_idx.is_empty() {
                        let nr = rest_idx.len() as i32;
                        let idx_a = Array::from_slice(&rest_idx, &[nr]);
                        let raw = self.proj_out.forward(&x_norm.take_axis(&idx_a, 0)?)?;
                        Some(fused_dwd_patch_affine_u8(&raw, 4)?)
                    } else {
                        None
                    };
                    (f_opt, r_opt)
                } else {
                    (None, None)
                };

                if rank != 0 {
                    let mut to_eval: Vec<&Array> = Vec::with_capacity(2);
                    if let Some(ref f) = first_local { to_eval.push(f); }
                    if let Some(ref r) = rest_local { to_eval.push(r); }
                    if !to_eval.is_empty() {
                        mlx_rs::transforms::eval(to_eval)?;
                    }
                    if let Some(ref f) = first_local {
                        let tok = dist.send(f, 0)?;
                        tok.eval()?;
                    }
                    if let Some(ref r) = rest_local {
                        let tok = dist.send(r, 0)?;
                        tok.eval()?;
                    }
                    return Ok(zeros::<u8>(&[1])?);
                }

                // Rank 0 overlaps its own local Step-4 GPU execution with RDMA receives from ranks 1..world!
                let mut r0_eval: Vec<&Array> = Vec::with_capacity(2);
                if let Some(ref f) = first_local { r0_eval.push(f); }
                if let Some(ref r) = rest_local { r0_eval.push(r); }
                if !r0_eval.is_empty() {
                    mlx_rs::transforms::async_eval(r0_eval)?;
                }

                let mut all_first: Vec<Array> = Vec::with_capacity(world as usize);
                let mut all_rest: Vec<Array> = Vec::with_capacity(world as usize);
                if let Some(f) = first_local { all_first.push(f); }
                if let Some(r) = rest_local { all_rest.push(r); }

                for src in 1..world {
                    let src_lo = src * s_local;
                    let src_hi_x = (src_lo + s_local).min(n);
                    let (nf_src, nr_src) = count_rank_patch_rows(src_lo, src_hi_x, hw);
                    if nf_src > 0 {
                        let rx = dist.recv(&[nf_src, 768], Dtype::Uint8, src)?;
                        rx.eval()?;
                        all_first.push(rx);
                    }
                    if nr_src > 0 {
                        let rx = dist.recv(&[nr_src, 3072], Dtype::Uint8, src)?;
                        rx.eval()?;
                        all_rest.push(rx);
                    }
                }

                let first_cat = if all_first.is_empty() {
                    dummy_u8.clone()
                } else if all_first.len() == 1 {
                    all_first.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = all_first.iter().collect();
                    concatenate_axis(&refs, 0)?
                };
                let rest_cat = if all_rest.is_empty() {
                    dummy_u8
                } else if all_rest.len() == 1 {
                    all_rest.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = all_rest.iter().collect();
                    concatenate_axis(&refs, 0)?
                };

                let rgb_u8 = fused_dwd_unpatch_u8(
                    &first_cat,
                    &rest_cat,
                    h_lat as i32,
                    w_lat as i32,
                    num_frames as i32,
                )?;
                rgb_u8.eval()?;
                Ok(rgb_u8)
            }
            DwdTrunkOut::Full(x) => {
                if dist.rank() != 0 {
                    return Ok(zeros::<u8>(&[1])?);
                }
                let x_norm = layer_norm(
                    &x.as_dtype(Dtype::Float32)?,
                    Some(&self.norm_out_w),
                    Some(&self.norm_out_b),
                    SOL_NORM_EPS,
                )?
                .as_dtype(self.dtype)?
                .reshape(&[t_lat as i32, hw, SOL_DIM])?;

                let mut first_idx: Vec<i32> = Vec::new();
                let mut rest_idx: Vec<i32> = Vec::new();
                for ti in 0..t_lat {
                    if ti % SOL_BLOCK == 0 { first_idx.push(ti as i32); } else { rest_idx.push(ti as i32); }
                }
                let first_u8 = if !first_idx.is_empty() {
                    let nf = first_idx.len() as i32;
                    let idx_a = Array::from_slice(&first_idx, &[nf]);
                    let xf = x_norm.take_axis(&idx_a, 0)?.reshape(&[nf * hw, SOL_DIM])?;
                    let raw = self.first_frame_proj_out.forward(&xf)?;
                    fused_dwd_patch_affine_u8(&raw, 1)?
                } else {
                    dummy_u8.clone()
                };
                let rest_u8 = if !rest_idx.is_empty() {
                    let nr = rest_idx.len() as i32;
                    let idx_a = Array::from_slice(&rest_idx, &[nr]);
                    let xr = x_norm.take_axis(&idx_a, 0)?.reshape(&[nr * hw, SOL_DIM])?;
                    let raw = self.proj_out.forward(&xr)?;
                    fused_dwd_patch_affine_u8(&raw, 4)?
                } else {
                    dummy_u8
                };
                let rgb_u8 = fused_dwd_unpatch_u8(
                    &first_u8,
                    &rest_u8,
                    h_lat as i32,
                    w_lat as i32,
                    num_frames as i32,
                )?;
                rgb_u8.eval()?;
                Ok(rgb_u8)
            }
        }
    }

    /// Decode DiT post-block target video hidden states `x_vid [t*h*w, 5376]` directly into
    /// `[num_frames, 2*h*16, 2*w*16, 3]` float32 RGB in `[0, 1]` using 8-layer TP=4 SolH3DWDHead!
    pub fn decode_from_dit_hidden(
        &self,
        x_vid: &Array,
        dwd_scale: &Array, // [5376] bf16 (single video timestep row)
        dwd_shift: &Array, // [5376] bf16
        t_lat: usize,
        patch_h: usize, // latent_h / 2
        patch_w: usize, // latent_w / 2
        num_frames: usize,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let h_lat = patch_h * 2;
        let w_lat = patch_w * 2;
        let x = match self.run_dwd_trunk(x_vid, dwd_scale, dwd_shift, t_lat, patch_h, patch_w, dist)? {
            DwdTrunkOut::Sharded { xg_local, n, .. } => {
                let xg_full = dist.all_gather(&xg_local)?;
                xg_full.eval()?;
                xg_full.index(..n).contiguous()?
            }
            DwdTrunkOut::Full(x) => x,
        };

        // 4. Final LayerNorm + BATCHED first-frame / rest-frame pixel projections (2 giant 194 TOP/s NAX matmuls instead of 31!)
        if dist.rank() != 0 {
            return Ok(zeros::<f32>(&[1])?);
        }
        let x_norm = layer_norm(
            &x.as_dtype(Dtype::Float32)?,
            Some(&self.norm_out_w),
            Some(&self.norm_out_b),
            SOL_NORM_EPS,
        )?
        .as_dtype(self.dtype)?
        .reshape(&[t_lat as i32, (h_lat * w_lat) as i32, SOL_DIM])?;

        let mut first_idx: Vec<i32> = Vec::new();
        let mut rest_idx: Vec<i32> = Vec::new();
        for ti in 0..t_lat {
            if ti % SOL_BLOCK == 0 { first_idx.push(ti as i32); } else { rest_idx.push(ti as i32); }
        }
        let hw = (h_lat * w_lat) as i32;
        let first_out = if !first_idx.is_empty() {
            let nf = first_idx.len() as i32;
            let idx_a = Array::from_slice(&first_idx, &[nf]);
            let xf = x_norm.take_axis(&idx_a, 0)?.reshape(&[nf * hw, SOL_DIM])?;
            Some(
                self.first_frame_proj_out
                    .forward(&xf)?
                    .reshape(&[nf, h_lat as i32, w_lat as i32, 3, 1, 16, 16])?
                    .transpose_axes(&[0, 4, 1, 5, 2, 6, 3])?
                    .reshape(&[nf, 1, (h_lat * 16) as i32, (w_lat * 16) as i32, 3])?,
            )
        } else {
            None
        };
        let rest_out = if !rest_idx.is_empty() {
            let nr = rest_idx.len() as i32;
            let idx_a = Array::from_slice(&rest_idx, &[nr]);
            let xr = x_norm.take_axis(&idx_a, 0)?.reshape(&[nr * hw, SOL_DIM])?;
            Some(
                self.proj_out
                    .forward(&xr)?
                    .reshape(&[nr, h_lat as i32, w_lat as i32, 3, 4, 16, 16])?
                    .transpose_axes(&[0, 4, 1, 5, 2, 6, 3])?
                    .reshape(&[nr, 4, (h_lat * 16) as i32, (w_lat * 16) as i32, 3])?,
            )
        } else {
            None
        };

        let mut frame_groups: Vec<Array> = Vec::with_capacity(t_lat);
        let (mut fi, mut ri) = (0i32, 0i32);
        for ti in 0..t_lat {
            if ti % SOL_BLOCK == 0 {
                frame_groups.push(first_out.as_ref().unwrap().index(fi));
                fi += 1;
            } else {
                frame_groups.push(rest_out.as_ref().unwrap().index(ri));
                ri += 1;
            }
        }
        let f_refs: Vec<&Array> = frame_groups.iter().collect();
        let raw_px = concatenate_axis(&f_refs, 0)?
            .index(..num_frames as i32)
            .as_dtype(Dtype::Float32)?;

        // 5. RGBColorEncoder affine decode folded to [0, 1]:
        //    0.5 * (clip(raw * std + mean, -1, 1) + 1) == clip(raw * (std/2) + (mean+1)/2, 0, 1)
        let half_std = Array::from_slice(&[0.229f32, 0.224, 0.225], &[1, 1, 1, 3]);
        let half_bias = Array::from_slice(&[0.485f32, 0.456, 0.406], &[1, 1, 1, 3]);
        let decoded = clip(raw_px.multiply(&half_std)?.add(&half_bias)?, (0.0f32, 1.0f32))?;
        decoded.eval()?;
        Ok(decoded)
    }
}
