//! Native OminiX-MLX 40-layer `Magi2Transformer` (482B / ~27B active Multi-Head NVFP4 MoE
//! + 4-stream mHC + Ulysses CP GQA 64Q/8KV with attention sinks).
//!
//! 1-to-1 port of `SandAI-org/MAGI-2/inference/model/magi2.py` running `DAGroup-PKU/RBA-MAGI-2-NVFP4`
//! EP=4 pre-unswizzled shards directly on Apple Silicon Metal 4 NAX `nvfp4_qmm_t_nax`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rs::{
    error::Exception,
    ops::{
        abs, argpartition_axis, argsort, concatenate_axis,
        indexing::{take_along_axis, IndexOp},
        maximum, quantize, quantized_matmul, sigmoid, zeros,
    },
    Array, Dtype,
};

use crate::{
    config::ArchConfig,
    dist::Dist,
    kernels::{
        fused_bf16_row_inv_rms, fused_mhc_post_spread, fused_mhc_pre_mix,
        fused_mhc_scale_bias_sinkhorn_4x4, fused_moe_combine_t, fused_moe_gather_scale,
        fused_qkv_norm_rope_pack, fused_sigmoid_bias_topk_route, fused_sigmoid_gate_perm_bf16,
        fused_swiglu7, fused_swiglu7_scaled,
    },
    nvfp4::{
        nvfp4_gather_qmm, resolve_sol_keep_frac, resolve_step0_sol_keep_frac,
        sdpa_with_sinks_sol, RBA_NVFP4_INV_GAIN,
    },
    safetensors_io::SafetensorsFile,
    sequence::{compute_fourier_rope_cpu, AUDIO, NUM_MODALITY, TEXT, VIDEO},
};

fn moe_token_chunk() -> i32 {
    std::env::var("MAGI2_MOE_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32768)
}

/// Flat row slice size along the globally sorted expert axis for per-head expert-sorted MoE
/// (`MAGI2_MOE_FLAT_CHUNK`, default `32768` — 1/4 the `131072` rows of legacy `chunk=4096` at
/// `top_k=8`, reading each expert weight ONCE/layer vs 15-23x while bounding `gu`/`act` to ~0.40 GB!).
fn moe_flat_chunk() -> i32 {
    std::env::var("MAGI2_MOE_FLAT_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0)
        .unwrap_or(32768)
}

fn moe_expert_sort_enabled() -> bool {
    std::env::var("MAGI2_MOE_EXPERT_SORT")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Optional step-scheduled MoE Top-K shrinking (`MAGI2_LATE_TOP_K`, default `0` = full `top_k=8`).
/// Keeps Step 0 (and optionally the final step if `MAGI2_LATE_TOP_K_KEEP_LAST=1`) at full `top_k`
/// to preserve global composition & fine details, while using the top-`K` highest-scoring experts
/// (with exact re-normalization to `route_scale`) on steps `>= MAGI2_LATE_TOP_K_START` (default `1`).
fn resolve_effective_top_k(base_top_k: i32, step_idx: usize, total_steps: usize) -> i32 {
    let late_k: i32 = std::env::var("MAGI2_LATE_TOP_K")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    if late_k <= 0 || late_k >= base_top_k {
        return base_top_k;
    }
    let start_step: usize = std::env::var("MAGI2_LATE_TOP_K_START")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(1);
    let keep_last = std::env::var("MAGI2_LATE_TOP_K_KEEP_LAST")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if step_idx >= start_step && (!keep_last || step_idx + 1 < total_steps) {
        late_k
    } else {
        base_top_k
    }
}

fn profile_enabled() -> bool {
    std::env::var("MAGI2_PROFILE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn dense_quant_bits() -> i32 {
    std::env::var("MAGI2_DENSE_BITS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
}

fn stream_moe_enabled() -> bool {
    std::env::var("MAGI2_STREAM_MOE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn rms_norm_unweighted(x: &Array, eps: f32, out_dtype: Dtype) -> Result<Array, Exception> {
    let t = x.as_dtype(Dtype::Float32)?;
    let ms = t.square()?.mean_axis(-1, true)?;
    let inv = ms.add(Array::from_f32(eps))?.rsqrt()?;
    t.multiply(&inv)?.as_dtype(out_dtype)
}

/// Modality-sorted forward context for this rank's rows `[start..end)`.
pub struct ForwardContext {
    pub perm: Array,            // [s_local] i32
    pub inv_perm: Array,        // [s_local] i32
    pub is_identity_perm: bool, // true when modality_local is already sorted (100% of T2V & I2V!)
    pub sizes: [i32; 3],        // [n_vid, n_aud, n_txt]
    pub valid: i32,             // total valid tokens across all ranks
    pub video_tokens: i32,      // leading video tokens [0..video_tokens) for Sol-Sage2 suffix pinning
    pub rows_per_frame: i32,    // spatial tokens per video latent frame (H_lat * W_lat)
    pub step_idx: usize,        // current denoising step index
    pub total_steps: usize,     // total denoising steps
}

impl ForwardContext {
    pub fn build(
        modality_local: &[i32],
        valid: usize,
        video_tokens: usize,
        rows_per_frame: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> Self {
        let s = modality_local.len();
        let mut idx: Vec<usize> = (0..s).collect();
        idx.sort_by_key(|&i| modality_local[i]); // Rust sort_by_key is guaranteed stable!
        let mut perm_i32 = Vec::with_capacity(s);
        let mut inv_i32 = vec![0i32; s];
        let mut sizes = [0i32; 3];
        let mut is_identity_perm = true;
        for (new_pos, &orig_pos) in idx.iter().enumerate() {
            if new_pos != orig_pos {
                is_identity_perm = false;
            }
            perm_i32.push(orig_pos as i32);
            inv_i32[orig_pos] = new_pos as i32;
            let m = modality_local[orig_pos] as usize;
            if m < 3 {
                sizes[m] += 1;
            }
        }
        Self {
            perm: Array::from_slice(&perm_i32, &[s as i32]),
            inv_perm: Array::from_slice(&inv_i32, &[s as i32]),
            is_identity_perm,
            sizes,
            valid: valid as i32,
            video_tokens: video_tokens as i32,
            rows_per_frame: rows_per_frame as i32,
            step_idx,
            total_steps,
        }
    }
}

struct ModalityRmsNorm {
    /// `[num_modality, dim]` FP32 & BF16 (BF16 enables single-pass `mlx_rs::fast::rms_norm`!)
    weights_f32: Vec<Array>,
    weights_bf16: Vec<Array>,
    out_dtype: Option<Dtype>,
    eps: f32,
}

impl ModalityRmsNorm {
    fn load(
        raw: &SafetensorsFile,
        key: &str,
        dim: i32,
        num_modality: usize,
        out_dtype: Option<Dtype>,
    ) -> Result<Self, Exception> {
        let w = raw
            .load(key)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[num_modality as i32, dim])?;
        let mut weights_f32 = Vec::with_capacity(num_modality);
        let mut weights_bf16 = Vec::with_capacity(num_modality);
        for m in 0..num_modality {
            let wm = w.index(m as i32).contiguous()?;
            let wm_bf = wm.as_dtype(Dtype::Bfloat16)?;
            mlx_rs::transforms::eval([&wm, &wm_bf])?;
            weights_f32.push(wm);
            weights_bf16.push(wm_bf);
        }
        Ok(Self { weights_f32, weights_bf16, out_dtype, eps: 1e-6 })
    }

    fn forward(&self, x: &Array, sizes: &[i32; 3]) -> Result<Array, Exception> {
        let target_dt = self.out_dtype.unwrap_or_else(|| x.dtype());
        // Single-pass Metal `fast::rms_norm` (computes RMS in FP32 internally, 0 temp FP32 tensors!)
        if x.dtype() == Dtype::Bfloat16 && target_dt == Dtype::Bfloat16 {
            if self.weights_bf16.len() == 1 {
                return mlx_rs::fast::rms_norm(x, &self.weights_bf16[0], self.eps);
            }
            let mut parts: Vec<Array> = Vec::with_capacity(3);
            let mut off = 0i32;
            for m in 0..3 {
                let sz = sizes[m];
                if sz > 0 {
                    let slice = x.index(off..(off + sz));
                    parts.push(mlx_rs::fast::rms_norm(&slice, &self.weights_bf16[m], self.eps)?);
                    off += sz;
                }
            }
            return if parts.len() == 1 {
                Ok(parts.pop().unwrap())
            } else {
                let refs: Vec<&Array> = parts.iter().collect();
                concatenate_axis(&refs, 0)
            };
        }
        let t = x.as_dtype(Dtype::Float32)?;
        let ms = t.square()?.mean_axis(-1, true)?;
        let normed = t.multiply(&ms.add(Array::from_f32(self.eps))?.rsqrt()?)?;
        if self.weights_f32.len() == 1 {
            return normed.multiply(&self.weights_f32[0])?.as_dtype(target_dt);
        }
        let mut parts: Vec<Array> = Vec::with_capacity(3);
        let mut off = 0i32;
        for m in 0..3 {
            let sz = sizes[m];
            if sz > 0 {
                let slice = normed.index(off..(off + sz));
                parts.push(slice.multiply(&self.weights_f32[m])?);
                off += sz;
            }
        }
        let out = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };
        out.as_dtype(target_dt)
    }
}

enum LinearWeight {
    /// Zero-copy transposed view `[in, out]`.
    DenseT(Array),
    /// On-the-fly MLX affine Q8 (`group_size=64, bits=8`) saving 50% RAM on dense/attn weights.
    Q8 { w: Array, scales: Array, biases: Array },
}

impl LinearWeight {
    fn matmul(&self, x: &Array) -> Result<Array, Exception> {
        match self {
            LinearWeight::DenseT(wt) => x.matmul(wt),
            LinearWeight::Q8 { w, scales, biases } => {
                quantized_matmul(x, w, scales, biases, true, 64, 8, "affine")
            }
        }
    }
}

struct GroupedLinear {
    /// Per-modality weight (len 1 or 3).
    weights: Vec<LinearWeight>,
}

impl GroupedLinear {
    fn load(
        raw: &SafetensorsFile,
        key: &str,
        in_features: i32,
        out_features: i32,
        num_modality: usize,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        Self::load_opt(raw, key, in_features, out_features, num_modality, dtype, true)
    }

    fn load_no_q8(
        raw: &SafetensorsFile,
        key: &str,
        in_features: i32,
        out_features: i32,
        num_modality: usize,
        dtype: Dtype,
    ) -> Result<Self, Exception> {
        Self::load_opt(raw, key, in_features, out_features, num_modality, dtype, false)
    }

    fn load_opt(
        raw: &SafetensorsFile,
        key: &str,
        in_features: i32,
        out_features: i32,
        num_modality: usize,
        dtype: Dtype,
        allow_q8: bool,
    ) -> Result<Self, Exception> {
        let w = raw
            .load(key)?
            .as_dtype(dtype)?
            .reshape(&[num_modality as i32, out_features, in_features])?;
        let use_q8 = allow_q8 && dtype == Dtype::Bfloat16 && dense_quant_bits() == 8 && in_features % 64 == 0;
        let mut weights = Vec::with_capacity(num_modality);
        for m in 0..num_modality {
            let wm = w.index(m as i32);
            if use_q8 {
                let (qw, sc, bi) = quantize(&wm, 64, 8, "affine")?;
                mlx_rs::transforms::eval([&qw, &sc, &bi])?;
                weights.push(LinearWeight::Q8 { w: qw, scales: sc, biases: bi });
            } else {
                // Zero-copy transposed view avoids doubling shard1's 34.81 GiB during load!
                weights.push(LinearWeight::DenseT(wm.t()));
            }
        }
        Ok(Self { weights })
    }

    fn forward(&self, x: &Array, sizes: &[i32; 3]) -> Result<Array, Exception> {
        if self.weights.len() == 1 {
            return self.weights[0].matmul(x);
        }
        let mut parts: Vec<Array> = Vec::with_capacity(3);
        let mut off = 0i32;
        for m in 0..3 {
            let sz = sizes[m];
            if sz > 0 {
                parts.push(self.weights[m].matmul(&x.index(off..(off + sz)))?);
                off += sz;
            }
        }
        if parts.len() == 1 {
            Ok(parts.pop().unwrap())
        } else {
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate_axis(&refs, 0)
        }
    }
}

struct Magi2Attention {
    num_heads_q: i32,
    num_heads_kv: i32,
    head_dim: i32,
    #[allow(dead_code)]
    q_size: i32,
    #[allow(dead_code)]
    kv_size: i32,
    pre_norm: ModalityRmsNorm,
    linear_g: GroupedLinear,
    linear_qkv: GroupedLinear,
    linear_proj: GroupedLinear,
    local_sinks: Array, // [H_q / world] bf16
    q_norm_w: Array,    // [num_modality, head_dim] f32
    k_norm_w: Array,    // [num_modality, head_dim] f32
    is_boundary_layer: bool, // mm_layers (0, 1, 38, 39) stay 100% dense on Step 0
}

impl Magi2Attention {
    fn load(
        raw: &SafetensorsFile,
        prefix: &str,
        cfg: &ArchConfig,
        num_modality: usize,
        is_boundary_layer: bool,
        dist: &Dist,
    ) -> Result<Self, Exception> {
        let hidden = cfg.hidden_size as i32;
        let d = cfg.head_dim as i32;
        let hq = cfg.num_heads_q as i32;
        let hkv = cfg.num_heads_kv as i32;
        let q_size = hq * d;
        let kv_size = hkv * d;

        let sinks_all = raw.load(&format!("{prefix}.sinks"))?.as_dtype(Dtype::Bfloat16)?;
        let h_loc = hq / (dist.world() as i32);
        let s_lo = (dist.rank() as i32) * h_loc;
        let local_sinks = sinks_all.index(s_lo..(s_lo + h_loc)).contiguous()?;

        let q_norm_w = raw
            .load(&format!("{prefix}.q_norm.weight"))?
            .as_dtype(Dtype::Float32)?
            .reshape(&[num_modality as i32, d])?
            .contiguous()?;
        let k_norm_w = raw
            .load(&format!("{prefix}.k_norm.weight"))?
            .as_dtype(Dtype::Float32)?
            .reshape(&[num_modality as i32, d])?
            .contiguous()?;
        mlx_rs::transforms::eval([&q_norm_w, &k_norm_w])?;

        Ok(Self {
            num_heads_q: hq,
            num_heads_kv: hkv,
            head_dim: d,
            q_size,
            kv_size,
            pre_norm: ModalityRmsNorm::load(raw, &format!("{prefix}.pre_norm.weight"), hidden, num_modality, None)?,
            // BF16 NAX matmul (exact FP32 accum, avoids 354 MB FP32 x_n copy every layer!)
            linear_g: GroupedLinear::load_no_q8(raw, &format!("{prefix}.linear_g.weight"), hidden, hq, num_modality, Dtype::Bfloat16)?,
            linear_qkv: GroupedLinear::load(raw, &format!("{prefix}.linear_qkv.weight"), hidden, q_size + 2 * kv_size, num_modality, Dtype::Bfloat16)?,
            linear_proj: GroupedLinear::load(raw, &format!("{prefix}.linear_proj.weight"), q_size, hidden, num_modality, Dtype::Bfloat16)?,
            local_sinks,
            q_norm_w,
            k_norm_w,
            is_boundary_layer,
        })
    }

    fn forward(
        &self,
        x: &Array,
        rope: &Array, // [s_local, 96] f32
        ctx: &ForwardContext,
        dist: &Dist,
        prof: bool,
    ) -> Result<Array, Exception> {
        let t0 = Instant::now();
        let (hq, hkv, d) = (self.num_heads_q, self.num_heads_kv, self.head_dim);
        let ws = dist.world() as i32;
        let hq_loc = hq / ws;
        let hkv_loc = hkv / ws;

        let x_n = self.pre_norm.forward(x, &ctx.sizes)?;
        let g = self.linear_g.forward(&x_n, &ctx.sizes)?;
        let qkv = self.linear_qkv.forward(&x_n, &ctx.sizes)?;

        // Single-pass fused Q/K FP32 RMSNorm + 96-dim Partial RoPE + modality->sequence unpermute +
        // Ulysses All-to-All pack `[ws, rows, hq_loc + 2*hkv_loc, 128]`!
        // Eliminates ~3.5 GB FP32/BF16 temps + transpose copy per layer!
        let packed_send = fused_qkv_norm_rope_pack(
            &qkv,
            &self.q_norm_w,
            &self.k_norm_w,
            rope,
            &ctx.inv_perm,
            &ctx.sizes,
            hq,
            hkv,
            ws,
            ctx.is_identity_perm,
        )?;
        let tp_qkv = if prof {
            mlx_rs::transforms::eval([&packed_send, &g])?;
            t0.elapsed().as_secs_f64() * 1000.0
        } else { 0.0 };

        let t1 = Instant::now();
        // Overlap independent attention gate `g = linear_g(x_n)` (~22.9ms) on GPU while QKV
        // TB5 DMA flies across all 4 Macs (100% bit-exact comm/compute overlap!), then drop
        // pre-SDPA intermediates (`x_n`, `qkv`, `packed_send`) immediately before SDPA.
        let recv = dist.all_to_all_rank_first_with_overlap(
            &packed_send,
            if prof { None } else { Some(&g) },
        )?;
        drop(packed_send);
        drop(qkv);
        drop(x_n);
        let q_h = recv.index((.., ..hq_loc, ..));
        let k_h = recv.index((.., hq_loc..(hq_loc + hkv_loc), ..));
        let v_h = recv.index((.., (hq_loc + hkv_loc).., ..));
        let tp_a2a_in = if prof {
            mlx_rs::transforms::eval([&q_h, &k_h, &v_h])?;
            t1.elapsed().as_secs_f64() * 1000.0
        } else { 0.0 };

        let t2 = Instant::now();
        let s_all = q_h.shape()[0];
        let valid = ctx.valid.min(s_all);

        let q_v = q_h.index(..valid).transpose_axes(&[1, 0, 2])?.reshape(&[1, hq_loc, valid, d])?;
        let k_v = k_h.index(..valid).transpose_axes(&[1, 0, 2])?.reshape(&[1, hkv_loc, valid, d])?;
        let v_v = v_h.index(..valid).transpose_axes(&[1, 0, 2])?.reshape(&[1, hkv_loc, valid, d])?;
        let scale = (d as f32).powf(-0.5);
        // Step 0 starts from pure Gaussian noise: keep boundary mm_layers (0, 1, 38, 39) 100% dense
        // to establish global scene layout, and allow high-keep Sol-Sage2 on middle MoE layers (2..37)
        // once L0–L1 have established global text-conditioned structure.
        let sol_keep = if ctx.step_idx == 0 {
            if self.is_boundary_layer {
                0.0
            } else {
                resolve_step0_sol_keep_frac(valid)
            }
        } else {
            resolve_sol_keep_frac(valid)
        };

        let attn_v = sdpa_with_sinks_sol(
            &q_v,
            &k_v,
            &v_v,
            scale,
            &self.local_sinks,
            ctx.video_tokens,
            ctx.rows_per_frame,
            sol_keep,
        )?
        .index(0)
        .transpose_axes(&[1, 0, 2])?; // [valid, hq_loc, d] bf16

        let attn_all = if valid < s_all {
            let z = zeros::<f32>(&[s_all - valid, hq_loc, d])?.as_dtype(Dtype::Bfloat16)?;
            concatenate_axis(&[&attn_v, &z], 0)?
        } else {
            attn_v
        };
        let tp_sdpa = if prof {
            attn_all.eval()?;
            t2.elapsed().as_secs_f64() * 1000.0
        } else { 0.0 };

        let t3 = Instant::now();
        // Ulysses head-to-seq: [S_all, hq_loc, d] -> [s_local, hq, d]
        let out_seq = dist.head_to_seq(&attn_all)?;
        let tp_a2a_out = if prof {
            out_seq.eval()?;
            t3.elapsed().as_secs_f64() * 1000.0
        } else { 0.0 };

        let t4 = Instant::now();
        // Single-pass fused sequence->modality permute + FP32 sigmoid gate (0 FP32 full-tensor alloc!)
        let gated = fused_sigmoid_gate_perm_bf16(&out_seq, &g, &ctx.perm, ctx.is_identity_perm)?;
        let out = self.linear_proj.forward(&gated, &ctx.sizes)?;
        if prof {
            out.eval()?;
            let tp_proj = t4.elapsed().as_secs_f64() * 1000.0;
            eprintln!("  [attn-sub] qkv_rope={tp_qkv:.1}ms  a2a_in={tp_a2a_in:.1}ms  sdpa={tp_sdpa:.1}ms  a2a_out={tp_a2a_out:.1}ms  proj={tp_proj:.1}ms");
        }
        Ok(out)
    }
}

struct DenseMLP {
    pre_norm: ModalityRmsNorm,
    gate_up_proj: GroupedLinear,
    down_proj: GroupedLinear,
}

impl DenseMLP {
    fn load(
        raw: &SafetensorsFile,
        prefix: &str,
        hidden: i32,
        intermediate: i32,
        num_modality: usize,
    ) -> Result<Self, Exception> {
        Ok(Self {
            pre_norm: ModalityRmsNorm::load(raw, &format!("{prefix}.pre_norm.weight"), hidden, num_modality, None)?,
            gate_up_proj: GroupedLinear::load(raw, &format!("{prefix}.gate_up_proj.weight"), hidden, 2 * intermediate, num_modality, Dtype::Bfloat16)?,
            down_proj: GroupedLinear::load(raw, &format!("{prefix}.down_proj.weight"), intermediate, hidden, num_modality, Dtype::Bfloat16)?,
        })
    }

    fn forward(&self, x: &Array, ctx: &ForwardContext) -> Result<Array, Exception> {
        let xn = self.pre_norm.forward(x, &ctx.sizes)?;
        let gu = self.gate_up_proj.forward(&xn, &ctx.sizes)?;
        let act = fused_swiglu7(&gu)?;
        self.down_proj.forward(&act, &ctx.sizes)
    }
}

struct MoEBank {
    /// Unified `[local_heads * num_experts, ...]` NVFP4 banks
    w_gu_u32: Array,
    w_gu_sc: Array,
    w_dn_u32: Array,
    w_dn_sc: Array,
    /// Zero-copy per-head views `[num_experts, ...]` for per-head expert-sorted MoE (0 extra RAM!)
    w_gu_u32_h: Vec<Array>,
    w_gu_sc_h: Vec<Array>,
    w_dn_u32_h: Vec<Array>,
    w_dn_sc_h: Vec<Array>,
}

impl MoEBank {
    fn load(ep_layer_path: &Path, local_heads: i32, num_experts: i32) -> Result<Self, Exception> {
        let sf = SafetensorsFile::open(ep_layer_path)?;
        let w_gu_u32 = sf.load("W_gate_up.qweight_u32")?;
        let w_gu_sc = sf.load("W_gate_up.scales_u8")?;
        let w_dn_u32 = sf.load("W_down.qweight_u32")?;
        let w_dn_sc = sf.load("W_down.scales_u8")?;
        let mut w_gu_u32_h = Vec::with_capacity(local_heads as usize);
        let mut w_gu_sc_h = Vec::with_capacity(local_heads as usize);
        let mut w_dn_u32_h = Vec::with_capacity(local_heads as usize);
        let mut w_dn_sc_h = Vec::with_capacity(local_heads as usize);
        for h in 0..local_heads {
            let lo = h * num_experts;
            let hi = (h + 1) * num_experts;
            w_gu_u32_h.push(w_gu_u32.index(lo..hi));
            w_gu_sc_h.push(w_gu_sc.index(lo..hi));
            w_dn_u32_h.push(w_dn_u32.index(lo..hi));
            w_dn_sc_h.push(w_dn_sc.index(lo..hi));
        }
        Ok(Self {
            w_gu_u32,
            w_gu_sc,
            w_dn_u32,
            w_dn_sc,
            w_gu_u32_h,
            w_gu_sc_h,
            w_dn_u32_h,
            w_dn_sc_h,
        })
    }
}

enum MoEStorage {
    Resident(MoEBank),
    Streaming(PathBuf),
}

struct MultiHeadNvfp4MoE {
    num_heads: i32,
    local_heads: i32,
    num_experts: i32,
    top_k: i32,
    route_scale: f32,
    d_head: i32,
    /// `[local_heads, d_head, num_experts]` FP32 (fallback when `top_k != 2` or `MAGI2_MOE_EXPERT_SORT=0`)
    router_weight_t: Array,
    /// `[local_heads, 1, num_experts]` FP32
    router_expert_bias: Array,
    /// Per-head `[d_head, num_experts]` FP32 router weights (exact FP32 routing with 4x less RAM!)
    router_weight_t_f32_h: Vec<Array>,
    /// Per-head `[num_experts]` FP32 router biases
    router_expert_bias_h: Vec<Array>,
    /// `[local_heads, 1, 1]` u32 expert bank offsets (`[0, E, 2E, ...]`) for legacy token-chunk path
    head_expert_offsets: Array,
    /// Resident in GPU RAM (`MAGI2_STREAM_MOE=0`) or streamed per layer (`MAGI2_STREAM_MOE=1`).
    storage: MoEStorage,
}

impl MultiHeadNvfp4MoE {
    fn load(
        shard1: &SafetensorsFile,
        ep_layer_path: &Path,
        prefix: &str,
        cfg: &ArchConfig,
        dist: &Dist,
    ) -> Result<Self, Exception> {
        let moe = &cfg.moe_config;
        let mid = moe.split_merge_intermediate_size.unwrap_or(cfg.hidden_size) as i32;
        let num_heads = moe.num_heads as i32;
        let world = dist.world() as i32;
        let rank = dist.rank() as i32;
        assert_eq!(num_heads % world, 0, "MoE heads {num_heads} must divide world {world}");
        let local_heads = num_heads / world;
        let head_start = rank * local_heads;
        let num_experts = moe.num_experts as i32;
        let d_head = mid / num_heads;

        let rw_all = shard1.load(&format!("{prefix}.router.weight"))?.as_dtype(Dtype::Float32)?;
        let rb_all = shard1.load(&format!("{prefix}.router.expert_bias"))?.as_dtype(Dtype::Float32)?;
        let r_lo = head_start * num_experts;
        let r_hi = (head_start + local_heads) * num_experts;
        let router_weight_t = rw_all
            .index(r_lo..r_hi)
            .reshape(&[local_heads, num_experts, d_head])?
            .transpose_axes(&[0, 2, 1])?
            .contiguous()?;
        let router_expert_bias = rb_all
            .index(r_lo..r_hi)
            .reshape(&[local_heads, 1, num_experts])?
            .contiguous()?;
        let mut router_weight_t_f32_h = Vec::with_capacity(local_heads as usize);
        let mut router_expert_bias_h = Vec::with_capacity(local_heads as usize);
        for h in 0..local_heads {
            let w_f32 = router_weight_t.index(h).contiguous()?;
            let b_h = router_expert_bias.index((h, 0)).contiguous()?;
            mlx_rs::transforms::eval([&w_f32, &b_h])?;
            router_weight_t_f32_h.push(w_f32);
            router_expert_bias_h.push(b_h);
        }

        let off_vec: Vec<u32> = (0..local_heads).map(|h| (h * num_experts) as u32).collect();
        let head_expert_offsets = Array::from_slice(&off_vec, &[local_heads, 1, 1]);

        let storage = if stream_moe_enabled() {
            if !ep_layer_path.exists() {
                return Err(Exception::custom(format!("missing EP4 shard: {}", ep_layer_path.display())));
            }
            MoEStorage::Streaming(ep_layer_path.to_path_buf())
        } else {
            MoEStorage::Resident(MoEBank::load(ep_layer_path, local_heads, num_experts)?)
        };

        Ok(Self {
            num_heads,
            local_heads,
            num_experts,
            top_k: moe.top_k as i32,
            route_scale: moe.route_scale,
            d_head,
            router_weight_t,
            router_expert_bias,
            router_weight_t_f32_h,
            router_expert_bias_h,
            head_expert_offsets,
            storage,
        })
    }

    #[cfg(test)]
    fn forward(&self, x: &Array, dist: &Dist, prof: bool) -> Result<Array, Exception> {
        self.forward_with_opts(x, dist, self.top_k, None, None, prof)
    }

    fn forward_with_opts(
        &self,
        x: &Array,
        dist: &Dist,
        eff_top_k: i32,
        overlap_in_gpu: Option<&Array>,
        overlap_out_gpu: Option<&Array>,
        prof: bool,
    ) -> Result<Array, Exception> {
        let t0 = Instant::now();
        let s_loc = x.shape()[0];
        let heads_loc = x.reshape(&[s_loc, self.num_heads, self.d_head])?;
        let heads = dist.seq_to_head_with_overlap(&heads_loc, overlap_in_gpu)?; // [S_all, local_heads, d_head] bf16
        let s_all = heads.shape()[0];
        let tp_a2a_in = if prof { heads.eval()?; t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        let streamed_bank = match &self.storage {
            MoEStorage::Resident(_) => None,
            MoEStorage::Streaming(p) => Some(MoEBank::load(p, self.local_heads, self.num_experts)?),
        };
        let bank = match &self.storage {
            MoEStorage::Resident(b) => b,
            MoEStorage::Streaming(_) => streamed_bank.as_ref().unwrap(),
        };

        let d_exp = bank.w_gu_u32.shape()[1] / 2; // 2048
        let heads_hsd = heads.transpose_axes(&[1, 0, 2])?; // [lH, S_all, d_head] bf16
        let (mut tp_route, mut tp_sort, mut tp_gu, mut tp_act, mut tp_dn, mut tp_unp) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

        // Fast path: per-head FP32 fused Top-K router (-2.6 GB RAM, 5.5x faster) + global-sorted
        // expert-bucket chunking (reads each expert weight ONCE/layer vs 15-23x -> faster MoE
        // with LOWER peak RAM than legacy token-chunk=4096!).
        let out_heads = if moe_expert_sort_enabled()
            && eff_top_k >= 1
            && eff_top_k <= 16
            && self.num_experts <= 256
            && heads_hsd.dtype() == Dtype::Bfloat16
        {
            let flat_chunk = moe_flat_chunk();
            let flat_h = s_all * eff_top_k;
            let mut head_outs: Vec<Array> = Vec::with_capacity(self.local_heads as usize);

            for h in 0..(self.local_heads as usize) {
                let x_h = heads_hsd.index(h as i32).contiguous()?; // [S_all, d_head] bf16

                let tr = Instant::now();
                let logits_h = x_h.as_dtype(Dtype::Float32)?.matmul(&self.router_weight_t_f32_h[h])?; // [S_all, E] f32
                let (ids_h, probs_h) = fused_sigmoid_bias_topk_route(
                    &logits_h,
                    &self.router_expert_bias_h[h],
                    eff_top_k,
                    self.route_scale,
                )?;
                if prof {
                    mlx_rs::transforms::eval([&ids_h, &probs_h])?;
                    tp_route += tr.elapsed().as_secs_f64() * 1000.0;
                }

                let ts = Instant::now();
                let id_flat = ids_h.reshape(&[flat_h])?;
                let order_h = argsort(&id_flat)?;
                let sorted_rhs_all = id_flat.take_axis(&order_h, 0)?;
                if prof {
                    mlx_rs::transforms::eval([&order_h, &sorted_rhs_all])?;
                    tp_sort += ts.elapsed().as_secs_f64() * 1000.0;
                }

                let mut dn_parts: Vec<Array> = Vec::new();
                let mut p0 = 0i32;
                while p0 < flat_h {
                    let p1 = (p0 + flat_chunk).min(flat_h);
                    let fn_c = p1 - p0;
                    let ts2 = Instant::now();
                    let ord_s = order_h.index(p0..p1);
                    let srhs = sorted_rhs_all.index(p0..p1).reshape(&[fn_c, 1])?;
                    let x_in = fused_moe_gather_scale(&x_h, &ord_s, eff_top_k, RBA_NVFP4_INV_GAIN)?
                        .reshape(&[fn_c, 1, 1, self.d_head])?;
                    if prof {
                        mlx_rs::transforms::eval([&x_in, &srhs])?;
                        tp_sort += ts2.elapsed().as_secs_f64() * 1000.0;
                    }

                    let tg = Instant::now();
                    let gu = nvfp4_gather_qmm(
                        &x_in,
                        &bank.w_gu_u32_h[h],
                        &bank.w_gu_sc_h[h],
                        None,
                        Some(&srhs),
                        true,
                        true,
                    )?
                    .reshape(&[fn_c, 2 * d_exp])?;
                    if prof { gu.eval()?; tp_gu += tg.elapsed().as_secs_f64() * 1000.0; }

                    let ta = Instant::now();
                    let act = fused_swiglu7_scaled(&gu, RBA_NVFP4_INV_GAIN)?
                        .reshape(&[fn_c, 1, 1, d_exp])?;
                    if prof { act.eval()?; tp_act += ta.elapsed().as_secs_f64() * 1000.0; }

                    let td = Instant::now();
                    let dn_s = nvfp4_gather_qmm(
                        &act,
                        &bank.w_dn_u32_h[h],
                        &bank.w_dn_sc_h[h],
                        None,
                        Some(&srhs),
                        true,
                        true,
                    )?
                    .reshape(&[fn_c, self.d_head])?;
                    // Strict single-slice eval bounds live gu/act scratch to ~0.40 GB (zero OOM!).
                    dn_s.eval()?;
                    if prof {
                        tp_dn += td.elapsed().as_secs_f64() * 1000.0;
                    }
                    dn_parts.push(dn_s);
                    p0 = p1;
                }

                let tu = Instant::now();
                let dn_h = if dn_parts.len() == 1 {
                    dn_parts.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = dn_parts.iter().collect();
                    concatenate_axis(&refs, 0)?
                };
                let out_h = fused_moe_combine_t(
                    &dn_h,
                    &order_h,
                    &probs_h,
                    1,
                    s_all,
                    eff_top_k,
                    self.d_head,
                )?;
                // Materialize head h immediately so dn_h/order_h/logits_h release before head h+1!
                out_h.eval()?;
                if prof {
                    tp_unp += tu.elapsed().as_secs_f64() * 1000.0;
                }
                head_outs.push(out_h);
            }
            let refs: Vec<&Array> = head_outs.iter().collect();
            concatenate_axis(&refs, 1)?
        } else {
            let t1 = Instant::now();
            // Fallback FP32 router + token-chunked path (`MAGI2_MOE_EXPERT_SORT=0` or `top_k != 2`)
            let scores = sigmoid(&heads_hsd.as_dtype(Dtype::Float32)?.matmul(&self.router_weight_t)?)?;
            let biased = scores.add(&self.router_expert_bias)?;
            let part = argpartition_axis(&biased.negative()?, self.top_k - 1, -1)?;
            let ids = part.index((.., .., ..self.top_k)).as_dtype(Dtype::Uint32)?;
            let sel = take_along_axis(&scores, &ids, -1)?;
            let denom = maximum(&sel.sum_axis(-1, true)?, &Array::from_f32(1e-12))?;
            let probs = sel.divide(&denom)?.multiply(Array::from_f32(self.route_scale))?;
            tp_route = if prof { mlx_rs::transforms::eval([&ids, &probs])?; t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

            let chunk_sz = moe_token_chunk();
            let global_ids = ids.add(&self.head_expert_offsets)?;
            let mut chunks: Vec<Array> = Vec::new();
            let mut s0 = 0i32;
            while s0 < s_all {
                let s1 = (s0 + chunk_sz).min(s_all);
                let cs = s1 - s0;
                let rows_c = self.local_heads * cs;
                let flat_n = rows_c * self.top_k;

                let ts = Instant::now();
                let x_c = heads_hsd
                    .index((.., s0..s1, ..))
                    .reshape(&[rows_c, self.d_head])?;
                let id_c = global_ids
                    .index((.., s0..s1, ..))
                    .reshape(&[flat_n])?;
                let pr_c = probs
                    .index((.., s0..s1, ..))
                    .reshape(&[rows_c, self.top_k])?;

                let order = argsort(&id_c)?;
                let sorted_rhs = id_c.take_axis(&order, 0)?.reshape(&[flat_n, 1])?;
                let x_in = fused_moe_gather_scale(&x_c, &order, self.top_k, RBA_NVFP4_INV_GAIN)?
                    .reshape(&[flat_n, 1, 1, self.d_head])?;
                if prof { mlx_rs::transforms::eval([&x_in, &sorted_rhs, &order])?; tp_sort += ts.elapsed().as_secs_f64() * 1000.0; }

                let tg = Instant::now();
                let gu = nvfp4_gather_qmm(
                    &x_in,
                    &bank.w_gu_u32,
                    &bank.w_gu_sc,
                    None,
                    Some(&sorted_rhs),
                    true,
                    true,
                )?
                .reshape(&[flat_n, 2 * d_exp])?;
                if prof { gu.eval()?; tp_gu += tg.elapsed().as_secs_f64() * 1000.0; }

                let ta = Instant::now();
                let act = fused_swiglu7_scaled(&gu, RBA_NVFP4_INV_GAIN)?
                    .reshape(&[flat_n, 1, 1, d_exp])?;
                if prof { act.eval()?; tp_act += ta.elapsed().as_secs_f64() * 1000.0; }

                let td = Instant::now();
                let dn = nvfp4_gather_qmm(
                    &act,
                    &bank.w_dn_u32,
                    &bank.w_dn_sc,
                    None,
                    Some(&sorted_rhs),
                    true,
                    true,
                )?
                .reshape(&[flat_n, self.d_head])?;
                if prof { dn.eval()?; tp_dn += td.elapsed().as_secs_f64() * 1000.0; }

                let tu = Instant::now();
                let out_c = fused_moe_combine_t(
                    &dn,
                    &order,
                    &pr_c,
                    self.local_heads,
                    cs,
                    self.top_k,
                    self.d_head,
                )?;
                if prof {
                    out_c.eval()?;
                    tp_unp += tu.elapsed().as_secs_f64() * 1000.0;
                } else if chunk_sz < s_all {
                    mlx_rs::transforms::async_eval([&out_c])?;
                    if let Some(prev) = chunks.last() {
                        prev.eval()?;
                    }
                }
                chunks.push(out_c);
                s0 = s1;
            }
            if !prof && chunk_sz < s_all {
                if let Some(last) = chunks.last() {
                    last.eval()?;
                }
            }
            if chunks.len() == 1 {
                chunks.pop().unwrap()
            } else {
                let refs: Vec<&Array> = chunks.iter().collect();
                concatenate_axis(&refs, 0)?
            }
        };
        if streamed_bank.is_some() {
            out_heads.eval()?;
            drop(streamed_bank);
            unsafe { mlx_sys::mlx_clear_cache(); }
        }
        let t_out = Instant::now();
        let out_seq = dist.head_to_seq_with_overlap(&out_heads, overlap_out_gpu)?; // [s_loc, 16, d_head]
        let tp_a2a_out = if prof { out_seq.eval()?; t_out.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        if prof {
            eprintln!("  [moe-sub] a2a_in={tp_a2a_in:.1}ms  route={tp_route:.1}ms  sort={tp_sort:.1}ms  gu={tp_gu:.1}ms  swiglu={tp_act:.1}ms  dn={tp_dn:.1}ms  unp={tp_unp:.1}ms  a2a_out={tp_a2a_out:.1}ms");
        }
        out_seq.reshape(&[s_loc, self.num_heads * self.d_head])
    }
}

struct Magi2MoELayer {
    pre_norm: ModalityRmsNorm,
    split_linear: GroupedLinear,
    merge_linear: GroupedLinear,
    moe_mlp: MultiHeadNvfp4MoE,
    shared_gate_up: GroupedLinear,
    shared_down: GroupedLinear,
    modality_gate_up: GroupedLinear,
    modality_down: GroupedLinear,
}

impl Magi2MoELayer {
    fn load(
        shard1: &SafetensorsFile,
        ep_layer_path: &Path,
        prefix: &str,
        cfg: &ArchConfig,
        dist: &Dist,
    ) -> Result<Self, Exception> {
        let hidden = cfg.hidden_size as i32;
        let moe = &cfg.moe_config;
        let mid = moe.split_merge_intermediate_size.unwrap_or(cfg.hidden_size) as i32;
        let sh = moe.shared_expert_intermediate_size as i32;
        let sp = moe.modality_specific_expert_intermediate_size as i32;

        Ok(Self {
            pre_norm: ModalityRmsNorm::load(shard1, &format!("{prefix}.pre_norm.weight"), hidden, NUM_MODALITY, None)?,
            split_linear: GroupedLinear::load(shard1, &format!("{prefix}.split_linear.weight"), hidden, mid, 1, Dtype::Bfloat16)?,
            merge_linear: GroupedLinear::load(shard1, &format!("{prefix}.merge_linear.weight"), mid, hidden, 1, Dtype::Bfloat16)?,
            moe_mlp: MultiHeadNvfp4MoE::load(shard1, ep_layer_path, &format!("{prefix}.moe_mlp"), cfg, dist)?,
            shared_gate_up: GroupedLinear::load(shard1, &format!("{prefix}.shared_gate_up_proj.weight"), hidden, 2 * sh, 1, Dtype::Bfloat16)?,
            shared_down: GroupedLinear::load(shard1, &format!("{prefix}.shared_down_proj.weight"), sh, hidden, 1, Dtype::Bfloat16)?,
            modality_gate_up: GroupedLinear::load(shard1, &format!("{prefix}.modality_gate_up_proj.weight"), hidden, 2 * sp, NUM_MODALITY, Dtype::Bfloat16)?,
            modality_down: GroupedLinear::load(shard1, &format!("{prefix}.modality_down_proj.weight"), sp, hidden, NUM_MODALITY, Dtype::Bfloat16)?,
        })
    }

    fn forward(&self, x: &Array, ctx: &ForwardContext, dist: &Dist, prof: bool) -> Result<Array, Exception> {
        let xn = self.pre_norm.forward(x, &ctx.sizes)?;
        let split = self.split_linear.forward(&xn, &ctx.sizes)?;
        // Split lazy dense FFN across BOTH MoE TB5 transfers (100% bit-exact comm/compute overlap!):
        // - `shared` (~17.1ms) runs on GPU during `seq_to_head` (`a2a_in`, ~16ms)
        // - `spec`   (~17.1ms) runs on GPU during `head_to_seq` (`a2a_out`, ~16ms)
        let shared = self.shared_down.forward(&fused_swiglu7(&self.shared_gate_up.forward(&xn, &ctx.sizes)?)?, &ctx.sizes)?;
        let spec_act = fused_swiglu7(&self.modality_gate_up.forward(&xn, &ctx.sizes)?)?;
        let spec = self.modality_down.forward(&spec_act, &ctx.sizes)?;

        let eff_top_k = resolve_effective_top_k(self.moe_mlp.top_k, ctx.step_idx, ctx.total_steps);
        let moe_out = self.moe_mlp.forward_with_opts(
            &split,
            dist,
            eff_top_k,
            if prof { None } else { Some(&shared) },
            if prof { None } else { Some(&spec) },
            prof,
        )?;
        let routed = self.merge_linear.forward(&moe_out, &ctx.sizes)?;
        routed.add(&shared)?.add(&spec)
    }
}

enum LayerMLP {
    Dense(DenseMLP),
    MoE(Magi2MoELayer),
}

struct HyperConnection {
    proj: GroupedLinear,
    bias: Array, // [2*n + n*n] f32
}

impl HyperConnection {
    fn load(
        raw: &SafetensorsFile,
        prefix: &str,
        n: usize,
        c: usize,
        num_modality: usize,
    ) -> Result<Self, Exception> {
        let out_dim = (2 * n + n * n) as i32;
        Ok(Self {
            // BF16 NAX matmul (exact FP32 accum, eliminates 4.3 GB FP32 rms_norm temp twice/layer!)
            proj: GroupedLinear::load_no_q8(raw, &format!("{prefix}.proj.weight"), (n * c) as i32, out_dim, num_modality, Dtype::Bfloat16)?,
            bias: raw.load(&format!("{prefix}.bias"))?.as_dtype(Dtype::Float32)?,
        })
    }

    fn pre(&self, s: &Array, ctx: &ForwardContext) -> Result<(Array, Array, Array), Exception> {
        let t = s.shape()[0];
        let s_flat = s.reshape(&[t, -1])?;
        // Linearity of RMSNorm: (s / rms(s)) @ W + b == (s @ W) * inv_rms(s) + b!
        // Reads BF16 s directly with ZERO 1.42 GB FP32 cast/square/norm allocations!
        let inv_rms = fused_bf16_row_inv_rms(&s_flat, 1e-6)?;
        let raw_h = self.proj.forward(&s_flat, &ctx.sizes)?;
        let (h_pre, h_post, h_res) = fused_mhc_scale_bias_sinkhorn_4x4(&raw_h, &inv_rms, &self.bias)?;
        let mixed = fused_mhc_pre_mix(s, &h_pre)?;
        Ok((h_post, h_res, mixed))
    }

    fn post(s: &Array, branch_out: &Array, h_post: &Array, h_res: &Array) -> Result<Array, Exception> {
        fused_mhc_post_spread(s, branch_out, h_post, h_res)
    }
}

struct TransformerLayer {
    n_stream: i32,
    attention: Magi2Attention,
    mlp: LayerMLP,
    mhc_attn: HyperConnection,
    mhc_mlp: HyperConnection,
}

impl TransformerLayer {
    fn forward(
        &self,
        x: &Array,
        rope: &Array,
        ctx: &ForwardContext,
        dist: &Dist,
        prof: bool,
    ) -> Result<Array, Exception> {
        let rows = x.shape()[0];
        let c = x.shape()[1] / self.n_stream;
        let s = x.reshape(&[rows, self.n_stream, c])?;

        let t0 = Instant::now();
        let (h_post, h_res, inp) = self.mhc_attn.pre(&s, ctx)?;
        let attn_out = self.attention.forward(&inp, rope, ctx, dist, prof)?;
        let s = HyperConnection::post(&s, &attn_out, &h_post, &h_res)?;
        let t_attn = if prof {
            s.eval()?;
            t0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        let t1 = Instant::now();
        let (h_post, h_res, inp) = self.mhc_mlp.pre(&s, ctx)?;
        let mlp_out = match &self.mlp {
            LayerMLP::Dense(d) => d.forward(&inp, ctx)?,
            LayerMLP::MoE(m) => m.forward(&inp, ctx, dist, prof)?,
        };
        let s = HyperConnection::post(&s, &mlp_out, &h_post, &h_res)?;
        if prof {
            s.eval()?;
            let t_mlp = t1.elapsed().as_secs_f64() * 1000.0;
            let kind = match &self.mlp {
                LayerMLP::Dense(_) => "Dense",
                LayerMLP::MoE(_) => "MoE",
            };
            eprintln!("[magi2-prof] {kind}: attn={t_attn:.1}ms  mlp={t_mlp:.1}ms  total={:.1}ms", t_attn + t_mlp);
        }
        s.reshape(&[rows, self.n_stream * c])
    }
}

struct LinearF32 {
    w_t: Array,
    bias: Option<Array>,
    in_features: i32,
}

impl LinearF32 {
    fn load(raw: &SafetensorsFile, prefix: &str, with_bias: bool) -> Result<Self, Exception> {
        let w = raw.load(&format!("{prefix}.weight"))?.as_dtype(Dtype::Float32)?;
        let in_features = w.shape()[1];
        let bias = if with_bias {
            Some(raw.load(&format!("{prefix}.bias"))?.as_dtype(Dtype::Float32)?)
        } else {
            None
        };
        Ok(Self {
            w_t: w.t(),
            bias,
            in_features,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let y = x.as_dtype(Dtype::Float32)?.matmul(&self.w_t)?;
        if let Some(ref b) = self.bias {
            y.add(b)
        } else {
            Ok(y)
        }
    }
}

/// 4-Mac synchronized adaptive TeaCache for MAGI-2 DiT.
///
/// Runs PreAdapter + Layer 0 every Euler step (`h1`), reduces the exact global relative L1 delta
/// `||h1(t) - h1(t-1)||_1 / ||h1(t-1)||_1` across all 4 Macs, broadcasts the rank-0 skip decision
/// (guaranteeing zero cross-rank divergence), and when the accumulated delta stays below `threshold`
/// reuses `prev_residual = h_last - h1_last` — skipping all remaining 39 layers (`layers[1..]`).
pub struct TeaCacheState {
    pub threshold: f32,
    pub max_consec_skips: usize,
    pub min_step: usize,
    prev_h1: Option<Array>,
    prev_residual: Option<Array>,
    accum_rel_l1: f32,
    consec_skips: usize,
    pub skipped_steps: usize,
    pub total_steps_run: usize,
    pub step_log: Vec<(usize, f32, bool)>,
}

impl TeaCacheState {
    pub fn new(threshold: f32) -> Self {
        let max_consec_skips = std::env::var("MAGI2_TEACACHE_MAX_CONSEC")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2);
        Self {
            threshold,
            max_consec_skips,
            min_step: 2,
            prev_h1: None,
            prev_residual: None,
            accum_rel_l1: 0.0,
            consec_skips: 0,
            skipped_steps: 0,
            total_steps_run: 0,
            step_log: Vec::new(),
        }
    }

    pub fn last_was_skipped(&self) -> bool {
        self.step_log.last().map(|&(_, _, s)| s).unwrap_or(false)
    }

    pub fn reset(&mut self) {
        self.prev_h1 = None;
        self.prev_residual = None;
        self.accum_rel_l1 = 0.0;
        self.consec_skips = 0;
        self.skipped_steps = 0;
        self.total_steps_run = 0;
        self.step_log.clear();
    }
}

pub struct Magi2Transformer {
    pub cfg: ArchConfig,
    video_embedder: LinearF32,
    text_embedder: LinearF32,
    audio_embedder: LinearF32,
    final_linear_video: LinearF32,
    final_linear_audio: LinearF32,
    layers: Vec<TransformerLayer>,
}

impl Magi2Transformer {
    /// Load layers `0..n_layers` from `model_dir` (`model-00001-of-00037.safetensors` +
    /// `ep4/layer_{L:02d}_rank{rank}.safetensors`). Pass `max_layers = None` for all 40 layers.
    pub fn load(
        model_dir: impl AsRef<Path>,
        cfg: ArchConfig,
        dist: &Dist,
        max_layers: Option<usize>,
    ) -> Result<Self, Exception> {
        let dir = model_dir.as_ref();
        let shard1_path = dir.join("model-00001-of-00037.safetensors");
        let shard1 = SafetensorsFile::open(&shard1_path)?;

        let video_embedder = LinearF32::load(&shard1, "pre_adapter.video_embedder", true)?;
        let text_embedder = LinearF32::load(&shard1, "pre_adapter.text_embedder", true)?;
        let audio_embedder = LinearF32::load(&shard1, "pre_adapter.audio_embedder", true)?;
        let final_linear_video = LinearF32::load(&shard1, "post_adapter.final_linear_video", false)?;
        let final_linear_audio = LinearF32::load(&shard1, "post_adapter.final_linear_audio", false)?;

        let n_layers = max_layers.unwrap_or(cfg.num_layers).min(cfg.num_layers);
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let is_mm = cfg.mm_layers.contains(&l);
            let num_mod = if is_mm { NUM_MODALITY } else { 1 };
            let lp = format!("block.layers.{l}");
            let attention = Magi2Attention::load(&shard1, &format!("{lp}.attention"), &cfg, num_mod, is_mm, dist)?;
            let mlp = if cfg.moe_config.moe_layers.contains(&l) {
                let ep_path = dir.join("ep4").join(format!("layer_{l:02}_rank{}.safetensors", dist.rank()));
                LayerMLP::MoE(Magi2MoELayer::load(&shard1, &ep_path, &format!("{lp}.mlp"), &cfg, dist)?)
            } else {
                LayerMLP::Dense(DenseMLP::load(
                    &shard1,
                    &format!("{lp}.mlp"),
                    cfg.hidden_size as i32,
                    cfg.intermediate_size as i32,
                    num_mod,
                )?)
            };
            let mhc_attn = HyperConnection::load(&shard1, &format!("{lp}.mhc_attn"), cfg.mhc_config.num_stream, cfg.hidden_size, num_mod)?;
            let mhc_mlp = HyperConnection::load(&shard1, &format!("{lp}.mhc_mlp"), cfg.mhc_config.num_stream, cfg.hidden_size, num_mod)?;
            layers.push(TransformerLayer {
                n_stream: cfg.mhc_config.num_stream as i32,
                attention,
                mlp,
                mhc_attn,
                mhc_mlp,
            });
            if dense_quant_bits() == 8 || (l + 1) % 4 == 0 {
                unsafe { mlx_sys::mlx_clear_cache(); }
            }
            if dist.is_main() && ((l + 1) % 10 == 0 || l + 1 == n_layers) {
                eprintln!(
                    "[magi2] loaded {}/{} layers (dense_bits={}, stream_moe={})",
                    l + 1, n_layers, dense_quant_bits(), stream_moe_enabled()
                );
            }
        }
        drop(shard1);
        unsafe { mlx_sys::mlx_clear_cache(); }

        Ok(Self {
            cfg,
            video_embedder,
            text_embedder,
            audio_embedder,
            final_linear_video,
            final_linear_audio,
            layers,
        })
    }

    /// One full 40-layer denoising step across all 4 Macs (exact, no TeaCache).
    pub fn forward(
        &self,
        x_all: &Array,
        text_all: &Array,
        coords_all: &[f32],
        modality_all: &[i32],
        time_features_all: &Array,
        valid: usize,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        self.forward_step(
            x_all,
            text_all,
            coords_all,
            modality_all,
            time_features_all,
            valid,
            dist,
            0,
            1,
            None,
        )
    }

    /// One denoising step across all 4 Macs with optional 4-Mac synchronized TeaCache.
    /// Inputs (full sequence, identical on all ranks):
    ///   `x_all`: `[total, 64]` FP32 (video rows use `..48`, audio rows use `..64`)
    ///   `text_all`: `[n_text_total, 5120]` BF16
    ///   `coords_all`: `[total * 10]` FP32 (CPU slice)
    ///   `modality_all`: `[total]` i32 (CPU slice)
    ///   `time_features_all`: `[total, 64]` FP32
    /// Returns `[total, 64]` FP32 velocity gathered on every rank.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &self,
        x_all: &Array,
        text_all: &Array,
        coords_all: &[f32],
        modality_all: &[i32],
        time_features_all: &Array,
        valid: usize,
        dist: &Dist,
        step_idx: usize,
        total_steps: usize,
        mut teacache: Option<&mut TeaCacheState>,
    ) -> Result<Array, Exception> {
        let total = modality_all.len();
        let (start, end) = dist.row_range(total);
        let s_loc = (end - start) as i32;
        let mod_loc = &modality_all[start..end];

        // Slice this rank's text rows
        let txt_start: i32 = modality_all[..start].iter().filter(|&&m| m == TEXT).count() as i32;
        let txt_count: i32 = mod_loc.iter().filter(|&&m| m == TEXT).count() as i32;
        let text_loc = if txt_count > 0 {
            Some(text_all.index(txt_start..(txt_start + txt_count)))
        } else {
            None
        };

        let x_loc = x_all.index((start as i32)..(end as i32));
        let tf_loc = time_features_all.index((start as i32)..(end as i32));

        // Infer leading video token count & spatial frame size from modality_all / coords_all
        let video_tokens = modality_all.iter().take_while(|&&m| m == VIDEO).count();
        let c_stride = if self.cfg.use_multimodal_rope { 10 } else { 9 };
        let rows_per_frame = if video_tokens > 0 && coords_all.len() >= c_stride {
            let first = if self.cfg.use_multimodal_rope { 1 } else { 0 };
            let h = coords_all[first + 4].round().max(1.0) as usize;
            let w = coords_all[first + 5].round().max(1.0) as usize;
            h * w
        } else {
            0
        };

        // FourierRope for this rank's rows (96-dim partial RoPE = hidden / num_heads_q)
        let rope_dim = self.cfg.hidden_size / self.cfg.num_heads_q;
        let rope_vec = compute_fourier_rope_cpu(
            &coords_all[start * c_stride..end * c_stride],
            s_loc as usize,
            rope_dim,
            self.cfg.use_multimodal_rope,
        );
        let rope_w = (rope_vec.len() / (s_loc as usize)) as i32;
        let rope = Array::from_slice(&rope_vec, &[s_loc, rope_w]);

        // PreAdapter: sort by modality, embed each contiguous modality slice, then overwrite [:, :time_dim]
        let ctx = ForwardContext::build(mod_loc, valid, video_tokens, rows_per_frame, step_idx, total_steps);
        let x_sorted = if ctx.is_identity_perm { x_loc.clone() } else { x_loc.take_axis(&ctx.perm, 0)? };
        let mut emb_parts: Vec<Array> = Vec::with_capacity(3);
        let mut off = 0i32;
        if ctx.sizes[VIDEO as usize] > 0 {
            let sz = ctx.sizes[VIDEO as usize];
            let xv = x_sorted.index((off..(off + sz), ..self.video_embedder.in_features));
            emb_parts.push(self.video_embedder.forward(&xv)?.as_dtype(Dtype::Bfloat16)?);
            off += sz;
        }
        if ctx.sizes[AUDIO as usize] > 0 {
            let sz = ctx.sizes[AUDIO as usize];
            let xa = x_sorted.index((off..(off + sz), ..self.audio_embedder.in_features));
            emb_parts.push(self.audio_embedder.forward(&xa)?.as_dtype(Dtype::Bfloat16)?);
        }
        if ctx.sizes[TEXT as usize] > 0 {
            let xt = text_loc.as_ref().expect("text_loc present when text size > 0");
            emb_parts.push(self.text_embedder.forward(xt)?.as_dtype(Dtype::Bfloat16)?);
        }
        let hidden_sorted = if emb_parts.len() == 1 {
            emb_parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = emb_parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };

        // Overwrite first `time_channel_dim` channels with `time_features` (in modality-sorted order!)
        let td = tf_loc.shape()[1];
        let tf_sorted = if ctx.is_identity_perm {
            tf_loc.as_dtype(Dtype::Bfloat16)?
        } else {
            tf_loc.take_axis(&ctx.perm, 0)?.as_dtype(Dtype::Bfloat16)?
        };
        let mut hidden = concatenate_axis(&[&tf_sorted, &hidden_sorted.index((.., td..))], 1)?;

        let prof = profile_enabled() && dist.is_main();
        if dist.is_main() && step_idx == 0 {
            let base_k = self.cfg.moe_config.top_k as i32;
            let k1 = resolve_effective_top_k(base_k, 1, total_steps);
            let k_last = resolve_effective_top_k(base_k, total_steps.saturating_sub(1), total_steps);
            if k1 != base_k || k_last != base_k {
                eprintln!(
                    "[magi2-dit] MoE top_k schedule: step0={base_k}, mid={k1}, last={k_last} (total_steps={total_steps})"
                );
            }
        }
        let use_tc = teacache
            .as_ref()
            .map(|tc| tc.threshold > 0.0 && self.layers.len() > 1)
            .unwrap_or(false);

        if use_tc {
            let tc = teacache.as_mut().unwrap();
            // Always run Layer 0 to capture exact time/input modulation state h1
            let h1 = self.layers[0].forward(&hidden, &rope, &ctx, dist, prof)?;
            h1.eval()?;

            let mut rel_l1 = f32::INFINITY;
            if let Some(ref prev) = tc.prev_h1 {
                let h1_f = h1.as_dtype(Dtype::Float32)?;
                let prev_f = prev.as_dtype(Dtype::Float32)?;
                let diff_s = abs(&h1_f.subtract(&prev_f)?)?.sum(None)?;
                let denom_s = abs(&prev_f)?.sum(None)?;
                mlx_rs::transforms::eval([&diff_s, &denom_s])?;
                let sums = dist.all_sum_f32(&[diff_s.item::<f32>(), denom_s.item::<f32>()])?;
                rel_l1 = sums[0] / sums[1].max(1e-8);
            }

            // Rank 0 makes the authoritative skip decision and broadcasts it to all ranks.
            // Final 2 steps always stay full; a 2nd consecutive skip only fires in the flat
            // middle plateau (`step_idx >= 3` and tighter `0.80 * threshold` budget).
            let skip_flag_r0 = if dist.is_main() {
                let eligible = step_idx >= tc.min_step
                    && step_idx + 2 < total_steps
                    && tc.prev_residual.is_some()
                    && tc.consec_skips < tc.max_consec_skips
                    && (tc.consec_skips == 0 || step_idx >= 3);
                let eff_thresh = if tc.consec_skips == 0 {
                    tc.threshold
                } else {
                    tc.threshold * 0.80
                };
                let do_skip = eligible && (tc.accum_rel_l1 + rel_l1 < eff_thresh);
                Some(Array::from_slice(&[if do_skip { 1i32 } else { 0i32 }], &[1]))
            } else {
                None
            };
            let skip_flag = dist.broadcast_from_rank0(skip_flag_r0.as_ref(), &[1], Dtype::Int32)?;
            skip_flag.eval()?;
            let do_skip = skip_flag.as_slice::<i32>()[0] != 0;

            tc.total_steps_run += 1;
            if do_skip {
                tc.accum_rel_l1 += rel_l1;
                tc.consec_skips += 1;
                tc.skipped_steps += 1;
                tc.step_log.push((step_idx, rel_l1, true));
                hidden = h1.add(tc.prev_residual.as_ref().unwrap())?;
                tc.prev_h1 = Some(h1);
                if dist.is_main() {
                    eprintln!(
                        "[magi2-teacache] step {}/{}: SKIP 39 layers (rel_l1={rel_l1:.4}, accum={:.4} < {:.4}, skipped={})",
                        step_idx + 1, total_steps, tc.accum_rel_l1, tc.threshold, tc.skipped_steps
                    );
                }
            } else {
                tc.accum_rel_l1 = 0.0;
                tc.consec_skips = 0;
                tc.step_log.push((step_idx, rel_l1, false));
                hidden = h1.clone();
                for (li, layer) in self.layers.iter().enumerate().skip(1) {
                    let p_this = prof && (li == 2 || li == 3);
                    hidden = layer.forward(&hidden, &rope, &ctx, dist, p_this)?;
                    mlx_rs::transforms::async_eval([&hidden])?;
                }
                let residual = hidden.subtract(&h1)?;
                residual.eval()?;
                tc.prev_h1 = Some(h1);
                tc.prev_residual = Some(residual);
                if dist.is_main() && rel_l1.is_finite() {
                    eprintln!(
                        "[magi2-teacache] step {}/{}: FULL 40 layers (rel_l1={rel_l1:.4}, thresh={:.4})",
                        step_idx + 1, total_steps, tc.threshold
                    );
                }
            }
        } else {
            // Run all layers with async_eval per layer to bound peak activation memory
            let trace0 = step_idx == 0
                && std::env::var("MAGI2_TRACE_STEP0").map(|v| v == "1").unwrap_or(false);
            for (li, layer) in self.layers.iter().enumerate() {
                let tl = Instant::now();
                let p_this = prof && (li == 0 || li == 2 || li == 3);
                hidden = layer.forward(&hidden, &rope, &ctx, dist, p_this)?;
                mlx_rs::transforms::async_eval([&hidden])?;
                if trace0 {
                    eprintln!("[step0-r{}] L{:02} {:.0}ms", dist.rank(), li, tl.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }

        // PostAdapter in modality-sorted order -> permute back to sequence order -> gather across ranks!
        let out_dim = self.cfg.video_in_channels.max(self.cfg.audio_in_channels) as i32;
        let mut out_parts: Vec<Array> = Vec::with_capacity(3);
        let mut off = 0i32;
        if ctx.sizes[VIDEO as usize] > 0 {
            let sz = ctx.sizes[VIDEO as usize];
            let hv = rms_norm_unweighted(&hidden.index(off..(off + sz)), 1e-6, Dtype::Float32)?;
            let mut yv = self.final_linear_video.forward(&hv)?;
            if yv.shape()[1] < out_dim {
                let z = zeros::<f32>(&[sz, out_dim - yv.shape()[1]])?;
                yv = concatenate_axis(&[&yv, &z], 1)?;
            }
            out_parts.push(yv);
            off += sz;
        }
        if ctx.sizes[AUDIO as usize] > 0 {
            let sz = ctx.sizes[AUDIO as usize];
            let ha = rms_norm_unweighted(&hidden.index(off..(off + sz)), 1e-6, Dtype::Float32)?;
            let ya = self.final_linear_audio.forward(&ha)?;
            out_parts.push(ya);
        }
        if ctx.sizes[TEXT as usize] > 0 {
            let sz = ctx.sizes[TEXT as usize];
            out_parts.push(zeros::<f32>(&[sz, out_dim])?);
        }
        let out_sorted = if out_parts.len() == 1 {
            out_parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = out_parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };
        let out_seq = if ctx.is_identity_perm {
            out_sorted
        } else {
            out_sorted.take_axis(&ctx.inv_perm, 0)?
        };
        let gathered = dist.gather_rows(&out_seq)?;
        gathered.eval()?;
        Ok(gathered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Magi2Config;

    #[test]
    fn test_per_head_expert_sorted_moe_matches_legacy_on_real_layer2() -> Result<(), Exception> {
        let model_dir = Path::new("/Users/Shared/models/MAGI-2-NVFP4");
        let ep_path = model_dir.join("ep4/layer_02_rank0.safetensors");
        let shard1_path = model_dir.join("model-00001-of-00037.safetensors");
        if !ep_path.exists() || !shard1_path.exists() {
            eprintln!("skipping real Layer-2 MoE parity test (weights absent)");
            return Ok(());
        }
        unsafe {
            let mut prev = 0usize;
            mlx_sys::mlx_set_cache_limit(&mut prev, 4usize << 30);
        }
        let cfg = Magi2Config::load(model_dir.join("config.json"))?;
        let shard1 = SafetensorsFile::open(&shard1_path)?;
        // Test with single-rank 4-head slice (`num_heads=16` -> construct directly with 4 local heads!)
        let moe = &cfg.arch_config.moe_config;
        let local_heads = 4i32;
        let num_experts = moe.num_experts as i32;
        let d_head = (moe.split_merge_intermediate_size.unwrap_or(cfg.arch_config.hidden_size)
            / moe.num_heads) as i32;

        let rw_all = shard1.load("block.layers.2.mlp.moe_mlp.router.weight")?.as_dtype(Dtype::Float32)?;
        let rb_all = shard1.load("block.layers.2.mlp.moe_mlp.router.expert_bias")?.as_dtype(Dtype::Float32)?;
        let r_hi = local_heads * num_experts;
        let router_weight_t = rw_all.index(..r_hi).reshape(&[local_heads, num_experts, d_head])?.transpose_axes(&[0, 2, 1])?.contiguous()?;
        let router_expert_bias = rb_all.index(..r_hi).reshape(&[local_heads, 1, num_experts])?.contiguous()?;
        let mut router_weight_t_f32_h = Vec::new();
        let mut router_expert_bias_h = Vec::new();
        for h in 0..local_heads {
            router_weight_t_f32_h.push(router_weight_t.index(h).contiguous()?);
            router_expert_bias_h.push(router_expert_bias.index((h, 0)).contiguous()?);
        }
        let off_vec: Vec<u32> = (0..local_heads).map(|h| (h * num_experts) as u32).collect();
        let moe_mod = MultiHeadNvfp4MoE {
            num_heads: local_heads,
            local_heads,
            num_experts,
            top_k: moe.top_k as i32,
            route_scale: moe.route_scale,
            d_head,
            router_weight_t,
            router_expert_bias,
            router_weight_t_f32_h,
            router_expert_bias_h,
            head_expert_offsets: Array::from_slice(&off_vec, &[local_heads, 1, 1]),
            storage: MoEStorage::Resident(MoEBank::load(&ep_path, local_heads, num_experts)?),
        };

        let dist = Dist::single();
        mlx_rs::random::seed(777)?;
        let x = mlx_rs::random::normal::<f32>(&[512, local_heads * d_head], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        x.eval()?;

        std::env::set_var("MAGI2_MOE_EXPERT_SORT", "0");
        std::env::set_var("MAGI2_MOE_CHUNK", "256");
        let y_old = moe_mod.forward(&x, &dist, false)?.as_dtype(Dtype::Float32)?;
        y_old.eval()?;

        std::env::set_var("MAGI2_MOE_EXPERT_SORT", "1");
        std::env::set_var("MAGI2_MOE_FLAT_CHUNK", "512");
        let y_new = moe_mod.forward(&x, &dist, false)?.as_dtype(Dtype::Float32)?;
        y_new.eval()?;
        std::env::remove_var("MAGI2_MOE_CHUNK");
        std::env::remove_var("MAGI2_MOE_FLAT_CHUNK");

        let a = y_old.as_slice::<f32>();
        let b = y_new.as_slice::<f32>();
        let dot: f64 = a.iter().zip(b.iter()).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
        let na: f64 = a.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        eprintln!("[real L2 MoE per-head expert-sorted + FP32 fused Top-K router vs legacy] cosine={cos:.7}");
        assert!(cos > 0.999, "MoE parity cosine too low: {cos}");
        unsafe { mlx_sys::mlx_clear_cache(); }
        Ok(())
    }

    #[test]
    fn test_resolve_effective_top_k_schedule() {
        std::env::remove_var("MAGI2_LATE_TOP_K");
        std::env::remove_var("MAGI2_LATE_TOP_K_START");
        std::env::remove_var("MAGI2_LATE_TOP_K_KEEP_LAST");
        assert_eq!(resolve_effective_top_k(8, 0, 12), 8);
        assert_eq!(resolve_effective_top_k(8, 5, 12), 8);

        std::env::set_var("MAGI2_LATE_TOP_K", "6");
        std::env::set_var("MAGI2_LATE_TOP_K_START", "1");
        std::env::set_var("MAGI2_LATE_TOP_K_KEEP_LAST", "1");
        assert_eq!(resolve_effective_top_k(8, 0, 12), 8);
        assert_eq!(resolve_effective_top_k(8, 1, 12), 6);
        assert_eq!(resolve_effective_top_k(8, 10, 12), 6);
        assert_eq!(resolve_effective_top_k(8, 11, 12), 8);

        std::env::set_var("MAGI2_LATE_TOP_K_KEEP_LAST", "0");
        assert_eq!(resolve_effective_top_k(8, 11, 12), 6);

        std::env::remove_var("MAGI2_LATE_TOP_K");
        std::env::remove_var("MAGI2_LATE_TOP_K_START");
        std::env::remove_var("MAGI2_LATE_TOP_K_KEEP_LAST");
    }

    #[test]
    #[ignore = "8s Layer-2 MoE A/B microbench; run with -- --ignored --nocapture"]
    fn bench_real_l2_moe_8s() -> Result<(), Exception> {
        let model_dir = Path::new("/Users/Shared/models/MAGI-2-NVFP4");
        let ep_path = model_dir.join("ep4/layer_02_rank0.safetensors");
        let shard1_path = model_dir.join("model-00001-of-00037.safetensors");
        if !ep_path.exists() || !shard1_path.exists() { return Ok(()); }
        unsafe {
            let mut prev = 0usize;
            mlx_sys::mlx_set_cache_limit(&mut prev, 4usize << 30);
        }
        let cfg = Magi2Config::load(model_dir.join("config.json"))?;
        let shard1 = SafetensorsFile::open(&shard1_path)?;
        let moe = &cfg.arch_config.moe_config;
        let local_heads = 4i32;
        let num_experts = moe.num_experts as i32;
        let d_head = (moe.split_merge_intermediate_size.unwrap_or(cfg.arch_config.hidden_size)
            / moe.num_heads) as i32;

        let rw_all = shard1.load("block.layers.2.mlp.moe_mlp.router.weight")?.as_dtype(Dtype::Float32)?;
        let rb_all = shard1.load("block.layers.2.mlp.moe_mlp.router.expert_bias")?.as_dtype(Dtype::Float32)?;
        let r_hi = local_heads * num_experts;
        let router_weight_t = rw_all.index(..r_hi).reshape(&[local_heads, num_experts, d_head])?.transpose_axes(&[0, 2, 1])?.contiguous()?;
        let router_expert_bias = rb_all.index(..r_hi).reshape(&[local_heads, 1, num_experts])?.contiguous()?;
        let mut router_weight_t_f32_h = Vec::new();
        let mut router_expert_bias_h = Vec::new();
        for h in 0..local_heads {
            let w_f32 = router_weight_t.index(h).contiguous()?;
            let b_h = router_expert_bias.index((h, 0)).contiguous()?;
            mlx_rs::transforms::eval([&w_f32, &b_h])?;
            router_weight_t_f32_h.push(w_f32);
            router_expert_bias_h.push(b_h);
        }
        let off_vec: Vec<u32> = (0..local_heads).map(|h| (h * num_experts) as u32).collect();
        let moe_mod = MultiHeadNvfp4MoE {
            num_heads: local_heads,
            local_heads,
            num_experts,
            top_k: moe.top_k as i32,
            route_scale: moe.route_scale,
            d_head,
            router_weight_t,
            router_expert_bias,
            router_weight_t_f32_h,
            router_expert_bias_h,
            head_expert_offsets: Array::from_slice(&off_vec, &[local_heads, 1, 1]),
            storage: MoEStorage::Resident(MoEBank::load(&ep_path, local_heads, num_experts)?),
        };
        let dist = Dist::single();
        mlx_rs::random::seed(123)?;
        let x = mlx_rs::random::normal::<f32>(&[92160, local_heads * d_head], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        x.eval()?;

        for (label, esort, fchunk) in [
            ("OLD token-chunk=4096", "0", "65536"),
            ("NEW expert-sort flat=32768 (k=8)", "1", "32768"),
            ("NEW expert-sort flat=32768 (k=6)", "1", "32768"),
            ("NEW expert-sort flat=32768 (k=5)", "1", "32768"),
        ] {
            std::env::set_var("MAGI2_MOE_EXPERT_SORT", esort);
            std::env::set_var("MAGI2_MOE_CHUNK", "4096");
            std::env::set_var("MAGI2_MOE_FLAT_CHUNK", fchunk);
            let k_val = if label.contains("k=6") { 6 } else if label.contains("k=5") { 5 } else { 8 };
            let y0 = moe_mod.forward_with_opts(&x, &dist, k_val, None, None, false)?;
            y0.eval()?;
            let t0 = Instant::now();
            let y1 = moe_mod.forward_with_opts(&x, &dist, k_val, None, None, false)?;
            y1.eval()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("=== {label}: end-to-end={ms:.1} ms ===");
            let yp = moe_mod.forward_with_opts(&x, &dist, k_val, None, None, true)?;
            yp.eval()?;
        }
        // Check Layer-2 output cosine of top_k=6 & top_k=5 vs top_k=8 on 512 tokens
        let xs = x.index(..512).contiguous()?;
        let y8 = moe_mod.forward_with_opts(&xs, &dist, 8, None, None, false)?.as_dtype(Dtype::Float32)?;
        let y6 = moe_mod.forward_with_opts(&xs, &dist, 6, None, None, false)?.as_dtype(Dtype::Float32)?;
        let y5 = moe_mod.forward_with_opts(&xs, &dist, 5, None, None, false)?.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&y8, &y6, &y5])?;
        let cos_fn = |a: &Array, b: &Array| -> f64 {
            let av = a.as_slice::<f32>(); let bv = b.as_slice::<f32>();
            let dot: f64 = av.iter().zip(bv).map(|(&u,&v)| (u as f64)*(v as f64)).sum();
            let na: f64 = av.iter().map(|&u| (u as f64)*(u as f64)).sum::<f64>().sqrt();
            let nb: f64 = bv.iter().map(|&v| (v as f64)*(v as f64)).sum::<f64>().sqrt();
            dot / (na * nb + 1e-12)
        };
        eprintln!("[real L2 cosine vs top_k=8] top_k=6: {:.6} | top_k=5: {:.6}", cos_fn(&y8, &y6), cos_fn(&y8, &y5));
        unsafe { mlx_sys::mlx_clear_cache(); }
        Ok(())
    }
}
