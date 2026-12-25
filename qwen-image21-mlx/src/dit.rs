//! 32-Layer `QwenImage21Transformer2DModel` (DiT) for 4-Mac Apple Silicon.
//!
//! Features:
//! - Metal 4 NAX W8A8 (`64x128 sg=4`, 194 TOP/s) on all 4 block projections (`qkv`, `o`, `gu`, `dn`)
//! - Rank-0 concurrent dual-wire TB5 RDMA weight broadcast (only Rank 0 reads safetensors from SSD!)
//! - Prefix KV Cache: Step 0 caches post-RoPE text K/V; Steps 1..N-1 run IMG-only unmasked SDPA!
//! - 4-Mac Ulysses SP=4 + half-bandwidth INT8 All-to-All over native C++ `jaccl-a2a` (90.5 GB/s!)
//! - Inter-block fused `gated_residual + LayerNorm + AdaLN + INT8 quant`

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    fast::ScaledDotProductAttentionMask,
    nn,
    ops::{concatenate_axis, indexing::IndexOp, zeros},
    Array, Dtype,
};

use crate::dist::Dist;
use crate::kernels::{
    fused_adaln_mod_bf16, fused_adaln_mod_q8, fused_qkv_qknorm_rope3d_bnsd,
    fused_qkv_qknorm_rope3d_pack_ulysses_i8, fused_swiglu_q8, fused_ulysses_pack_out_i8,
    fused_ulysses_unpack_out_i8_q8, fused_ulysses_unpack_qkv_i8,
};
use crate::nax_w8a8::NaxW8A8Weight;

pub const N_LAYERS: usize = 32;
pub const D: i32 = 4096;
pub const N_HEADS: i32 = 32;
pub const HD: i32 = 128;
pub const INTER: i32 = 12288;
pub const IN_CH: i32 = 64;

fn qimg21_sage_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QIMG21_SAGE").map(|v| v == "1").unwrap_or(false))
}
pub const EPS: f32 = 1e-6;

struct DitLayer {
    norm_q_w: Array, // [128] BF16
    norm_k_w: Array, // [128] BF16
    qkv: NaxW8A8Weight, // [4096, 12288]
    o: NaxW8A8Weight,   // [4096, 4096]
    gu: NaxW8A8Weight,  // [4096, 24576]
    dn: NaxW8A8Weight,  // [12288, 4096]
}

pub struct StepModulation {
    pub s1_p1: Array, // [2, 4096] F32
    pub g1_th: Array, // [2, 4096] F32
    pub s2_p1: Array, // [2, 4096] F32
    pub g2_th: Array, // [2, 4096] F32
    pub no_p1: Array, // [4096] F32 (row 0 = image timestep)
}

pub struct PreparedGen {
    pub l_txt: i32,
    pub lat_h: i32,
    pub lat_w: i32,
    pub s_img: i32,
    pub s_tot: i32,
    pub sl0: i32,
    pub sl_img: i32,
    pub txt_proj: Array,         // [L_txt, 4096] BF16
    pub cos_full: Array,         // [S_tot, 128] F32
    pub sin_full: Array,         // [S_tot, 128] F32
    pub cos_loc0: Array,         // [SL0, 128] F32
    pub sin_loc0: Array,         // [SL0, 128] F32
    pub cos_img_loc: Array,      // [SL_img, 128] F32
    pub sin_img_loc: Array,      // [SL_img, 128] F32
    pub block_mask: Array,       // [1, 1, S_tot, S_tot] BF16 additive mask (0 or -1e4)
    pub k_cache: Vec<Array>,     // 32 x [1, H_loc, L_txt, 128] BF16 (populated on Step 0)
    pub v_cache: Vec<Array>,     // 32 x [1, H_loc, L_txt, 128] BF16
}

pub struct QwenImage21DiT {
    img_in_t: Array,    // [64, 4096] BF16
    proj_out_t: Array,  // [4096, 64] BF16
    txt_norm_w: Array,  // [4096] BF16 = weight + 1.0 (ZeroCenterRMSNorm!)
    txt_in1_t: Array,   // [4096, 4096] BF16
    txt_in2_t: Array,   // [4096, 4096] BF16
    t_lin1_t: Array,    // [256, 4096] BF16
    t_lin2_t: Array,    // [4096, 4096] BF16
    mod_w_t: Array,     // [4096, 16384] BF16
    norm_out_w_t: Array,// [4096, 4096] BF16
    layers: Vec<DitLayer>,
}

fn load_transformer_map(model_dir: &Path) -> Result<HashMap<String, Array>, Exception> {
    let dir = model_dir.join("transformer");
    let single = dir.join("diffusion_pytorch_model.safetensors");
    if single.exists() {
        return Array::load_safetensors(&single)
            .map_err(|e| Exception::custom(format!("load {}: {e}", single.display())));
    }
    let idx_path = dir.join("diffusion_pytorch_model.safetensors.index.json");
    let raw = std::fs::read_to_string(&idx_path)
        .map_err(|e| Exception::custom(format!("read {}: {e}", idx_path.display())))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| Exception::custom(format!("parse index: {e}")))?;
    let wm = val["weight_map"]
        .as_object()
        .ok_or_else(|| Exception::custom("missing weight_map"))?;
    let mut files: Vec<String> = wm
        .values()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    files.sort();
    files.dedup();
    let mut all = HashMap::new();
    for f in files {
        let p = dir.join(&f);
        let m = Array::load_safetensors(&p)
            .map_err(|e| Exception::custom(format!("load {}: {e}", p.display())))?;
        all.extend(m);
    }
    Ok(all)
}

fn bcast_w8a8(
    w_opt: Option<NaxW8A8Weight>,
    k_dim: i32,
    n_dim: i32,
    dist: &Dist,
) -> Result<NaxW8A8Weight, Exception> {
    let (wi_opt, ws_opt) = match w_opt {
        Some(w) => (Some(w.w_i8), Some(w.w_scale)),
        None => (None, None),
    };
    let w_i8 = dist.broadcast_from_rank0(wi_opt.as_ref(), &[k_dim, n_dim], Dtype::Int8)?;
    let w_scale = dist.broadcast_from_rank0(ws_opt.as_ref(), &[n_dim], Dtype::Bfloat16)?;
    mlx_rs::transforms::eval([&w_i8, &w_scale])?;
    Ok(NaxW8A8Weight {
        w_i8,
        w_scale,
        group_size: 0,
        k_dim,
        n_dim,
    })
}

fn bcast_bf16_t(
    weights: Option<&HashMap<String, Array>>,
    key: &str,
    rows: i32,
    cols: i32,
    dist: &Dist,
) -> Result<Array, Exception> {
    let opt = match weights {
        Some(m) => {
            let a = m
                .get(key)
                .ok_or_else(|| Exception::custom(format!("missing DiT weight {key}")))?;
            Some(a.as_dtype(Dtype::Bfloat16)?.t().contiguous()?)
        }
        None => None,
    };
    let out = dist.broadcast_from_rank0(opt.as_ref(), &[rows, cols], Dtype::Bfloat16)?;
    out.eval()?;
    Ok(out)
}

impl QwenImage21DiT {
    /// Load 32-layer DiT on Rank 0, quantize to per-channel W8A8 NAX, and broadcast
    /// across all ranks over dual-wire TB5 RDMA (`18 GB/s`)!
    pub fn load(model_dir: &Path, dist: &Dist) -> Result<Self, Exception> {
        let t0 = Instant::now();
        let rank = dist.rank();

        let weights_opt = if rank == 0 {
            Some(load_transformer_map(model_dir)?)
        } else {
            None
        };

        let img_in_t = bcast_bf16_t(weights_opt.as_ref(), "img_in.weight", IN_CH, D, dist)?;
        let proj_out_t = bcast_bf16_t(weights_opt.as_ref(), "proj_out.weight", D, IN_CH, dist)?;
        let txt_norm_opt = match weights_opt.as_ref() {
            Some(m) => {
                let raw = m
                    .get("txt_in.text_norm.weight")
                    .ok_or_else(|| Exception::custom("missing txt_in.text_norm.weight"))?;
                // ZeroCenterRMSNorm: effective gamma = weight + 1.0!
                Some(
                    raw.as_dtype(Dtype::Float32)?
                        .add(Array::from_f32(1.0))?
                        .as_dtype(Dtype::Bfloat16)?
                        .contiguous()?,
                )
            }
            None => None,
        };
        let txt_norm_w = dist.broadcast_from_rank0(txt_norm_opt.as_ref(), &[D], Dtype::Bfloat16)?;
        txt_norm_w.eval()?;

        let txt_in1_t = bcast_bf16_t(weights_opt.as_ref(), "txt_in.in_layer.weight", D, D, dist)?;
        let txt_in2_t = bcast_bf16_t(weights_opt.as_ref(), "txt_in.out_layer.weight", D, D, dist)?;
        let t_lin1_t = bcast_bf16_t(
            weights_opt.as_ref(),
            "time_text_embed.timestep_embedder.linear_1.weight",
            256,
            D,
            dist,
        )?;
        let t_lin2_t = bcast_bf16_t(
            weights_opt.as_ref(),
            "time_text_embed.timestep_embedder.linear_2.weight",
            D,
            D,
            dist,
        )?;
        let mod_w_t = bcast_bf16_t(weights_opt.as_ref(), "modulation.1.weight", D, 4 * D, dist)?;
        let norm_out_w_t = bcast_bf16_t(weights_opt.as_ref(), "norm_out.linear.weight", D, D, dist)?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for il in 0..N_LAYERS {
            let p = format!("transformer_blocks.{il}");

            let (nq_opt, nk_opt, qkv_opt, o_opt, gu_opt, dn_opt) = if let Some(m) = weights_opt.as_ref() {
                let nq = m
                    .get(&format!("{p}.attn.norm_q.weight"))
                    .ok_or_else(|| Exception::custom("missing norm_q"))?
                    .as_dtype(Dtype::Bfloat16)?
                    .contiguous()?;
                let nk = m
                    .get(&format!("{p}.attn.norm_k.weight"))
                    .ok_or_else(|| Exception::custom("missing norm_k"))?
                    .as_dtype(Dtype::Bfloat16)?
                    .contiguous()?;

                let wq = m.get(&format!("{p}.attn.to_q.weight")).unwrap();
                let wk = m.get(&format!("{p}.attn.to_k.weight")).unwrap();
                let wv = m.get(&format!("{p}.attn.to_v.weight")).unwrap();
                let qkv_nk = concatenate_axis(&[wq, wk, wv], 0)?;
                let qkv_w = NaxW8A8Weight::from_bf16_nk(&qkv_nk, 0)?;

                let o_nk = m.get(&format!("{p}.attn.to_out.0.weight")).unwrap();
                let o_w = NaxW8A8Weight::from_bf16_nk(o_nk, 0)?;

                let wg = m.get(&format!("{p}.img_mlp.gate_layer.weight")).unwrap();
                let wp = m.get(&format!("{p}.img_mlp.proj.weight")).unwrap();
                let gu_nk = concatenate_axis(&[wg, wp], 0)?;
                let gu_w = NaxW8A8Weight::from_bf16_nk(&gu_nk, 0)?;

                let dn_nk = m.get(&format!("{p}.img_mlp.out.weight")).unwrap();
                let dn_w = NaxW8A8Weight::from_bf16_nk(dn_nk, 0)?;

                (Some(nq), Some(nk), Some(qkv_w), Some(o_w), Some(gu_w), Some(dn_w))
            } else {
                (None, None, None, None, None, None)
            };

            let norm_q_w = dist.broadcast_from_rank0(nq_opt.as_ref(), &[HD], Dtype::Bfloat16)?;
            let norm_k_w = dist.broadcast_from_rank0(nk_opt.as_ref(), &[HD], Dtype::Bfloat16)?;
            let qkv = bcast_w8a8(qkv_opt, D, 3 * D, dist)?;
            let o = bcast_w8a8(o_opt, D, D, dist)?;
            let gu = bcast_w8a8(gu_opt, D, 2 * INTER, dist)?;
            let dn = bcast_w8a8(dn_opt, INTER, D, dist)?;
            mlx_rs::transforms::eval([&norm_q_w, &norm_k_w])?;

            layers.push(DitLayer {
                norm_q_w,
                norm_k_w,
                qkv,
                o,
                gu,
                dn,
            });
            // Keep MLX temporary cache clean during load on Rank 0
            if rank == 0 && (il + 1) % 8 == 0 {
                unsafe { mlx_sys::mlx_clear_cache() };
            }
        }
        drop(weights_opt);
        unsafe { mlx_sys::mlx_clear_cache() };
        dist.barrier()?;

        if rank == 0 {
            eprintln!(
                "[qimg21_dit] loaded + quantized W8A8 NAX + TB5-broadcast 32L DiT (world={}) in {:.2}s",
                dist.world(),
                t0.elapsed().as_secs_f64()
            );
        }

        Ok(Self {
            img_in_t,
            proj_out_t,
            txt_norm_w,
            txt_in1_t,
            txt_in2_t,
            t_lin1_t,
            t_lin2_t,
            mod_w_t,
            norm_out_w_t,
            layers,
        })
    }

    /// Precompute text projection, 3D Axial Complex-Pair RoPE, and Step-0 block-causal mask.
    pub fn prepare_generation(
        &self,
        txt_hidden: &Array, // [L_txt, 4096] BF16 (already broadcast to all ranks)
        lat_h: i32,
        lat_w: i32,
        dist: &Dist,
    ) -> Result<PreparedGen, Exception> {
        let l_txt = txt_hidden.shape()[0];
        let s_img = lat_h * lat_w;
        let s_tot = l_txt + s_img;
        let world = dist.world() as i32;
        let rank = dist.rank() as i32;

        // Round per-rank sequence slices up to multiple of 64 (for 194 TOP/s NAX W8A8 64x128!)
        let sl0 = (((s_tot + world - 1) / world + 63) / 64) * 64;
        let sl_img = (((s_img + world - 1) / world + 63) / 64) * 64;

        // 1. Project text embeddings once: out_layer(GELU_tanh(in_layer(ZeroCenterRMSNorm(txt))))
        let tn = mlx_rs::fast::rms_norm(txt_hidden, &self.txt_norm_w, EPS)?;
        let t1 = tn.matmul(&self.txt_in1_t)?;
        let t1_g = nn::gelu_approximate(&t1)?;
        let txt_proj = t1_g.matmul(&self.txt_in2_t)?.as_dtype(Dtype::Bfloat16)?.contiguous()?;

        // 2. Exact 3D Axial Complex-Pair RoPE (axes=[16, 56, 56], theta=10000)
        let axes = [16usize, 56, 56];
        let mut inv_f: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for a in 0..3 {
            inv_f[a] = (0..axes[a] / 2)
                .map(|k| 1.0 / 10000.0f64.powf((2.0 * k as f64) / (axes[a] as f64)))
                .collect();
        }
        let h_start = -(lat_h - lat_h / 2);
        let w_start = -(lat_w - lat_w / 2);

        let mut cos_h = vec![0.0f32; (s_tot as usize) * (HD as usize)];
        let mut sin_h = vec![0.0f32; (s_tot as usize) * (HD as usize)];
        for s in 0..s_tot as usize {
            let idx3 = if (s as i32) < l_txt {
                [s as i32, s as i32, s as i32]
            } else {
                let p = (s as i32) - l_txt;
                let y = p / lat_w;
                let x = p % lat_w;
                [l_txt, h_start + y, w_start + x]
            };
            let mut col = 0usize;
            for a in 0..3 {
                for k in 0..axes[a] / 2 {
                    let ang = (idx3[a] as f64) * inv_f[a][k];
                    let c = ang.cos() as f32;
                    let sv = ang.sin() as f32;
                    cos_h[s * (HD as usize) + col] = c;
                    cos_h[s * (HD as usize) + col + 1] = c;
                    sin_h[s * (HD as usize) + col] = -sv;
                    sin_h[s * (HD as usize) + col + 1] = sv;
                    col += 2;
                }
            }
        }
        let cos_full = Array::from_slice(&cos_h, &[s_tot, HD]);
        let sin_full = Array::from_slice(&sin_h, &[s_tot, HD]);

        // Pad RoPE slices for rank's local Step-0 and Step-1+ shards
        let pad0 = sl0 * world - s_tot;
        let cos_pad0 = if pad0 > 0 {
            let z = zeros::<f32>(&[pad0, HD])?;
            concatenate_axis(&[&cos_full, &z], 0)?
        } else {
            cos_full.clone()
        };
        let sin_pad0 = if pad0 > 0 {
            let z = zeros::<f32>(&[pad0, HD])?;
            concatenate_axis(&[&sin_full, &z], 0)?
        } else {
            sin_full.clone()
        };
        let lo0 = rank * sl0;
        let cos_loc0 = cos_pad0.index((lo0..lo0 + sl0, ..)).contiguous()?;
        let sin_loc0 = sin_pad0.index((lo0..lo0 + sl0, ..)).contiguous()?;

        let cos_img = cos_full.index((l_txt.., ..));
        let sin_img = sin_full.index((l_txt.., ..));
        let pad_img = sl_img * world - s_img;
        let cos_img_pad = if pad_img > 0 {
            let z = zeros::<f32>(&[pad_img, HD])?;
            concatenate_axis(&[&cos_img, &z], 0)?
        } else {
            cos_img.contiguous()?
        };
        let sin_img_pad = if pad_img > 0 {
            let z = zeros::<f32>(&[pad_img, HD])?;
            concatenate_axis(&[&sin_img, &z], 0)?
        } else {
            sin_img.contiguous()?
        };
        let loi = rank * sl_img;
        let cos_img_loc = cos_img_pad.index((loi..loi + sl_img, ..)).contiguous()?;
        let sin_img_loc = sin_img_pad.index((loi..loi + sl_img, ..)).contiguous()?;

        // 3. Step-0 additive block-causal mask [1, 1, S_tot, S_tot] BF16:
        //    text q < L_txt attends causally to k <= q; image q >= L_txt attends to ALL k.
        let mut mask_v = vec![0.0f32; (s_tot as usize) * (s_tot as usize)];
        for q in 0..l_txt as usize {
            for k in (q + 1)..(s_tot as usize) {
                mask_v[q * (s_tot as usize) + k] = -1e4f32;
            }
        }
        let block_mask = Array::from_slice(&mask_v, &[1, 1, s_tot, s_tot]).as_dtype(Dtype::Bfloat16)?;

        mlx_rs::transforms::eval([
            &txt_proj,
            &cos_loc0,
            &sin_loc0,
            &cos_img_loc,
            &sin_img_loc,
            &block_mask,
        ])?;

        Ok(PreparedGen {
            l_txt,
            lat_h,
            lat_w,
            s_img,
            s_tot,
            sl0,
            sl_img,
            txt_proj,
            cos_full,
            sin_full,
            cos_loc0,
            sin_loc0,
            cos_img_loc,
            sin_img_loc,
            block_mask,
            k_cache: Vec::with_capacity(N_LAYERS),
            v_cache: Vec::with_capacity(N_LAYERS),
        })
    }

    /// Precompute per-step AdaLN modulation tables `(1+scale, tanh(gate))` for all sigmas.
    pub fn compute_modulation(&self, sigma: f32) -> Result<StepModulation, Exception> {
        let half = 128usize;
        let ts = [sigma as f64 * 1000.0, 0.0f64];
        let mut t_emb = vec![0.0f32; 2 * 256];
        for r in 0..2 {
            for k in 0..half {
                let freq = (-10000.0f64.ln() * (k as f64) / (half as f64)).exp();
                let arg = ts[r] * freq;
                t_emb[r * 256 + k] = arg.cos() as f32;
                t_emb[r * 256 + half + k] = arg.sin() as f32;
            }
        }
        let t_arr = Array::from_slice(&t_emb, &[2, 256]).as_dtype(Dtype::Bfloat16)?;
        let temb = nn::silu(&t_arr.matmul(&self.t_lin1_t)?)?
            .matmul(&self.t_lin2_t)?;
        let temb = nn::silu(&temb)?;
        let mod_raw = temb.matmul(&self.mod_w_t)?.as_dtype(Dtype::Float32)?; // [2, 16384]
        let nout_raw = temb.matmul(&self.norm_out_w_t)?.as_dtype(Dtype::Float32)?; // [2, 4096]

        let s1_p1 = mod_raw.index((.., 0..D)).add(Array::from_f32(1.0))?.contiguous()?;
        let g1_th = mlx_rs::ops::tanh(&mod_raw.index((.., D..2 * D)))?.contiguous()?;
        let s2_p1 = mod_raw.index((.., 2 * D..3 * D)).add(Array::from_f32(1.0))?.contiguous()?;
        let g2_th = mlx_rs::ops::tanh(&mod_raw.index((.., 3 * D..4 * D)))?.contiguous()?;
        let no_p1 = nout_raw.index((0, ..)).add(Array::from_f32(1.0))?.contiguous()?;

        mlx_rs::transforms::eval([&s1_p1, &g1_th, &s2_p1, &g2_th, &no_p1])?;
        Ok(StepModulation {
            s1_p1,
            g1_th,
            s2_p1,
            g2_th,
            no_p1,
        })
    }

    /// Run Step 0 (full `[txt | img]` with block-causal attention) — populates Prefix KV Cache!
    /// Input: full `latents_bf16` `[S_img, 64]` BF16.
    /// Output: local rank's image noise prediction `[SL_img, 64]` BF16 (or `[S_img, 64]` when world == 1).
    pub fn forward_step0(
        &self,
        latents_bf16: &Array,
        m: &StepModulation,
        prep: &mut PreparedGen,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let world = dist.world() as i32;
        let rank = dist.rank() as i32;
        let h_per_rank = N_HEADS / world;
        let attn_scale = (HD as f32).sqrt().recip();

        let img_emb = latents_bf16.matmul(&self.img_in_t)?; // [S_img, 4096] BF16
        let full_h = concatenate_axis(&[&prep.txt_proj, &img_emb], 0)?; // [S_tot, 4096]
        let pad0 = prep.sl0 * world - prep.s_tot;
        let full_h_pad = if pad0 > 0 {
            let z = zeros::<f32>(&[pad0, D])?.as_dtype(Dtype::Bfloat16)?;
            concatenate_axis(&[&full_h, &z], 0)?
        } else {
            full_h
        };
        let lo0 = rank * prep.sl0;
        let mut h = full_h_pad.index((lo0..lo0 + prep.sl0, ..)).contiguous()?;
        let l_txt_loc = (prep.l_txt - lo0).clamp(0, prep.sl0);

        prep.k_cache.clear();
        prep.v_cache.clear();

        let mut prev_mlp: Option<Array> = None;

        for il in 0..N_LAYERS {
            let l = &self.layers[il];
            let (h_cur, x_q, x_s) = if let Some(ref mlp_prev) = prev_mlp {
                fused_adaln_mod_q8(&h, Some(mlp_prev), &m.s1_p1, Some(&m.g2_th), l_txt_loc)?
            } else {
                fused_adaln_mod_q8(&h, None, &m.s1_p1, None, l_txt_loc)?
            };
            h = h_cur;

            let qkv = l.qkv.matmul_prescaled_i8(&x_q, &x_s)?;

            let (ao_q, ao_s) = if world > 1 {
                let tx1 = fused_qkv_qknorm_rope3d_pack_ulysses_i8(
                    &qkv,
                    &l.norm_q_w,
                    &l.norm_k_w,
                    &prep.cos_loc0,
                    &prep.sin_loc0,
                    world,
                    N_HEADS,
                )?;
                let rx1 = dist.all_to_all(&tx1)?;
                let (q, k, v) =
                    fused_ulysses_unpack_qkv_i8(&rx1, prep.sl0, prep.s_tot, h_per_rank)?;

                // Cache Prefix Text KV for Steps 1..N-1!
                prep.k_cache
                    .push(k.index((.., .., ..prep.l_txt, ..)).contiguous()?);
                prep.v_cache
                    .push(v.index((.., .., ..prep.l_txt, ..)).contiguous()?);

                let attn = mlx_rs::fast::scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_scale,
                    ScaledDotProductAttentionMask::Array(&prep.block_mask),
                )?;

                let tx2 = fused_ulysses_pack_out_i8(&attn, world, prep.sl0, prep.s_tot, h_per_rank)?;
                let rx2 = dist.all_to_all(&tx2)?;
                fused_ulysses_unpack_out_i8_q8(&rx2, prep.sl0, h_per_rank, N_HEADS)?
            } else {
                let (q, k, v) = fused_qkv_qknorm_rope3d_bnsd(
                    &qkv,
                    &l.norm_q_w,
                    &l.norm_k_w,
                    &prep.cos_loc0,
                    &prep.sin_loc0,
                    N_HEADS,
                )?;
                let q_r = q.index((.., .., ..prep.s_tot, ..));
                let k_r = k.index((.., .., ..prep.s_tot, ..));
                let v_r = v.index((.., .., ..prep.s_tot, ..));
                prep.k_cache
                    .push(k_r.index((.., .., ..prep.l_txt, ..)).contiguous()?);
                prep.v_cache
                    .push(v_r.index((.., .., ..prep.l_txt, ..)).contiguous()?);

                let attn = mlx_rs::fast::scaled_dot_product_attention(
                    q_r,
                    k_r,
                    v_r,
                    attn_scale,
                    ScaledDotProductAttentionMask::Array(&prep.block_mask),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[prep.s_tot, D])?;
                let attn_pad = if pad0 > 0 {
                    let z = zeros::<f32>(&[pad0, D])?.as_dtype(Dtype::Bfloat16)?;
                    concatenate_axis(&[&attn, &z], 0)?
                } else {
                    attn
                };
                crate::nax_w8a8::quantize_per_row(&attn_pad)?
            };

            let o_out = l.o.matmul_prescaled_i8(&ao_q, &ao_s)?;
            let (h_mid, x2_q, x2_s) =
                fused_adaln_mod_q8(&h, Some(&o_out), &m.s2_p1, Some(&m.g1_th), l_txt_loc)?;
            h = h_mid;

            let gu_out = l.gu.matmul_prescaled_i8(&x2_q, &x2_s)?;
            let (swi_q, swi_s) = fused_swiglu_q8(&gu_out)?;
            prev_mlp = Some(l.dn.matmul_prescaled_i8(&swi_q, &swi_s)?);
        }

        // Final layer 31 gated residual add (row 0 gate for image tokens) + norm_out + proj_out
        let g2_row0 = m.g2_th.index((0..1, ..)).as_dtype(Dtype::Bfloat16)?;
        let h_final = h.add(&prev_mlp.unwrap().multiply(&g2_row0)?)?;
        let h_norm = fused_adaln_mod_bf16(&h_final, &m.no_p1)?;
        let pred0_loc = h_norm.matmul(&self.proj_out_t)?; // [SL0, 64] BF16

        // Gather full Step-0 prediction across ranks so each rank slices its exact Step-1+ image shard!
        let pred_full = if world > 1 {
            dist.all_gather(&pred0_loc)?
        } else {
            pred0_loc
        };
        let pred_img = pred_full.index((prep.l_txt..prep.s_tot, ..));
        let pad_img = prep.sl_img * world - prep.s_img;
        let pred_img_pad = if pad_img > 0 {
            let z = zeros::<f32>(&[pad_img, IN_CH])?.as_dtype(Dtype::Bfloat16)?;
            concatenate_axis(&[&pred_img, &z], 0)?
        } else {
            pred_img.contiguous()?
        };
        let loi = rank * prep.sl_img;
        let out_loc = pred_img_pad.index((loi..loi + prep.sl_img, ..)).contiguous()?;
        out_loc.eval()?;
        Ok(out_loc)
    }

    /// Run Steps 1..N-1: **IMG-ONLY + Cached Prefix Text KV + UNMASKED SDPA + Ulysses SP=4 INT8 A2A!**
    /// Input & output: local rank's `[SL_img, 64]` BF16 slice!
    pub fn forward_step_cached(
        &self,
        latents_loc_bf16: &Array,
        m: &StepModulation,
        prep: &PreparedGen,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let world = dist.world() as i32;
        let h_per_rank = N_HEADS / world;
        let attn_scale = (HD as f32).sqrt().recip();
        let pad_img = prep.sl_img * world - prep.s_img;

        let mut h = latents_loc_bf16.matmul(&self.img_in_t)?; // [SL_img, 4096] BF16
        let mut prev_mlp: Option<Array> = None;

        for il in 0..N_LAYERS {
            let l = &self.layers[il];
            // l_txt = 0 on ALL ranks -> 100% row 0 (image) modulation!
            let (h_cur, x_q, x_s) = if let Some(ref mlp_prev) = prev_mlp {
                fused_adaln_mod_q8(&h, Some(mlp_prev), &m.s1_p1, Some(&m.g2_th), 0)?
            } else {
                fused_adaln_mod_q8(&h, None, &m.s1_p1, None, 0)?
            };
            h = h_cur;

            let qkv = l.qkv.matmul_prescaled_i8(&x_q, &x_s)?;

            let (ao_q, ao_s) = if world > 1 {
                let tx1 = fused_qkv_qknorm_rope3d_pack_ulysses_i8(
                    &qkv,
                    &l.norm_q_w,
                    &l.norm_k_w,
                    &prep.cos_img_loc,
                    &prep.sin_img_loc,
                    world,
                    N_HEADS,
                )?;
                let rx1 = dist.all_to_all(&tx1)?;
                let (q_img, k_img, v_img) =
                    fused_ulysses_unpack_qkv_i8(&rx1, prep.sl_img, prep.s_img, h_per_rank)?;

                // Prepend cached text K/V -> UNMASKED attention!
                let k_all = concatenate_axis(&[&prep.k_cache[il], &k_img], 2)?;
                let v_all = concatenate_axis(&[&prep.v_cache[il], &v_img], 2)?;

                let attn = if qimg21_sage_enabled() {
                    ominix_ops::nax_sage::sage2_attention(&q_img, &k_all, &v_all, attn_scale, None)?
                } else {
                    mlx_rs::fast::scaled_dot_product_attention(
                        q_img,
                        k_all,
                        v_all,
                        attn_scale,
                        None::<ScaledDotProductAttentionMask>,
                    )?
                };

                let tx2 =
                    fused_ulysses_pack_out_i8(&attn, world, prep.sl_img, prep.s_img, h_per_rank)?;
                let rx2 = dist.all_to_all(&tx2)?;
                fused_ulysses_unpack_out_i8_q8(&rx2, prep.sl_img, h_per_rank, N_HEADS)?
            } else {
                let (q, k, v) = fused_qkv_qknorm_rope3d_bnsd(
                    &qkv,
                    &l.norm_q_w,
                    &l.norm_k_w,
                    &prep.cos_img_loc,
                    &prep.sin_img_loc,
                    N_HEADS,
                )?;
                let q_r = q.index((.., .., ..prep.s_img, ..));
                let k_r = k.index((.., .., ..prep.s_img, ..));
                let v_r = v.index((.., .., ..prep.s_img, ..));
                let k_all = concatenate_axis(&[&prep.k_cache[il], &k_r], 2)?;
                let v_all = concatenate_axis(&[&prep.v_cache[il], &v_r], 2)?;

                let attn = if qimg21_sage_enabled() {
                    ominix_ops::nax_sage::sage2_attention(&q_r, &k_all, &v_all, attn_scale, None)?
                } else {
                    mlx_rs::fast::scaled_dot_product_attention(
                        q_r,
                        k_all,
                        v_all,
                        attn_scale,
                        None::<ScaledDotProductAttentionMask>,
                    )?
                }
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[prep.s_img, D])?;
                let attn_pad = if pad_img > 0 {
                    let z = zeros::<f32>(&[pad_img, D])?.as_dtype(Dtype::Bfloat16)?;
                    concatenate_axis(&[&attn, &z], 0)?
                } else {
                    attn
                };
                crate::nax_w8a8::quantize_per_row(&attn_pad)?
            };

            let o_out = l.o.matmul_prescaled_i8(&ao_q, &ao_s)?;
            let (h_mid, x2_q, x2_s) =
                fused_adaln_mod_q8(&h, Some(&o_out), &m.s2_p1, Some(&m.g1_th), 0)?;
            h = h_mid;

            let gu_out = l.gu.matmul_prescaled_i8(&x2_q, &x2_s)?;
            let (swi_q, swi_s) = fused_swiglu_q8(&gu_out)?;
            prev_mlp = Some(l.dn.matmul_prescaled_i8(&swi_q, &swi_s)?);
        }

        let g2_row0 = m.g2_th.index((0..1, ..)).as_dtype(Dtype::Bfloat16)?;
        let h_final = h.add(&prev_mlp.unwrap().multiply(&g2_row0)?)?;
        let h_norm = fused_adaln_mod_bf16(&h_final, &m.no_p1)?;
        let pred_loc = h_norm.matmul(&self.proj_out_t)?;
        pred_loc.eval()?;
        Ok(pred_loc)
    }
}
