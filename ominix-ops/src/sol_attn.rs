//! Native OminiX-MLX Sol-Attn: training-free block-sparse 3D video attention with exact
//! omitted-block centroid residual running on Apple Metal 4 NAX SDPA.
//!
//! For every query tile of size `bq` (typically 1 latent video frame):
//!   1. Prefix rows (text + keyframe cond + audio) stay dense and act as a forced KV sink.
//!   2. Video queries route against 64-token K centroids (`kc`) and pick top `keep_frac` blocks.
//!   3. A single vectorized `uint4` Metal kernel packs `[K_exact | kc_omitted]`,
//!      `[V_exact | vc_omitted]`, and the exact `log(block_len)` additive bias mask.
//!   4. MLX's native 80 TF/s Metal 4 NAX `scaled_dot_product_attention` computes both exact
//!      attention and omitted-block centroid residual in ONE fused pass (~3-4x faster at 768p
//!      with >0.995 cosine similarity to dense attention).

use std::sync::OnceLock;

use mlx_rs::{
    error::Exception,
    fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask},
    ops::{
        arange, argpartition_axis, concatenate_axis, indexing::IndexOp, log, maximum, minimum,
        zeros,
    },
    Array, Dtype,
};

use crate::fastk::{Launch, MetalKernel};

#[derive(Debug, Clone, Copy)]
pub struct SolAttnConfig {
    /// Number of leading non-video prefix tokens (text + keyframe cond + audio).
    pub prefix: i32,
    /// Query tile size (e.g. `rows_per_frame`: 1008 at 768p, 448 at 512p, 336 at 448p).
    pub bq: i32,
    /// KV block size (64, matching upstream Sol-Attn).
    pub bk: i32,
    /// Fraction of KV blocks computed exactly (e.g. `0.20` = 80% sparse).
    pub keep_frac: f32,
    /// Number of query tiles dispatched per batched SDPA chunk (bounds peak scratch RAM).
    pub chunk_q: i32,
    /// Pin prefix sinks, self frame, 5-latent (17-frame) chunk-seam bridges, Frame-0 global scene
    /// anchor, and +/-1 temporal neighbors into top-k to eliminate background & mod-17 seam flicker.
    pub temporal_anchor: bool,
}

const SOL_KV_MEANS_SRC: &str = r#"
    uint d    = thread_position_in_grid.x;
    uint b    = thread_position_in_grid.y;
    uint h    = thread_position_in_grid.z;
    uint S    = params[0];
    uint nb_k = params[1];
    uint bk   = params[2];
    if (d >= 128 || b >= nb_k) return;

    uint tok_lo = b * bk;
    uint tok_hi = min(tok_lo + bk, S);
    float acc_k = 0.0f;
    float acc_v = 0.0f;
    ulong h_base = ulong(h) * ulong(S);
    for (uint t = tok_lo; t < tok_hi; ++t) {
        ulong off = (h_base + ulong(t)) * 128 + ulong(d);
        acc_k += float(K[off]);
        acc_v += float(V[off]);
    }
    float inv = 1.0f / float(max(tok_hi - tok_lo, 1u));
    ulong out_off = (ulong(h) * ulong(nb_k) + ulong(b)) * 128 + ulong(d);
    KC_bf[out_off]  = bfloat(acc_k * inv);
    VC_bf[out_off]  = bfloat(acc_v * inv);
"#;

const SOL_Q_MEANS_SRC: &str = r#"
    uint d      = thread_position_in_grid.x;
    uint b      = thread_position_in_grid.y;
    uint h      = thread_position_in_grid.z;
    uint S      = params[0];
    uint prefix = params[1];
    uint nb_q   = params[2];
    uint bq     = params[3];
    if (d >= 128 || b >= nb_q) return;

    uint tok_lo = prefix + b * bq;
    uint tok_hi = min(tok_lo + bq, S);
    float acc = 0.0f;
    ulong h_base = ulong(h) * ulong(S);
    for (uint t = tok_lo; t < tok_hi; ++t) {
        acc += float(Q[(h_base + ulong(t)) * 128 + ulong(d)]);
    }
    float inv = 1.0f / float(max(tok_hi - tok_lo, 1u));
    Q_bar[(ulong(h) * ulong(nb_q) + ulong(b)) * 128 + ulong(d)] = bfloat(acc * inv);
"#;

fn sol_kv_means_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_kv_means_bf16_v2",
        &["K", "V", "params"],
        &["KC_bf", "VC_bf"],
        SOL_KV_MEANS_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_q_means_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_q_means_bf16_v2",
        &["Q", "params"],
        &["Q_bar"],
        SOL_Q_MEANS_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

const SOL_GATHER_KV_SRC: &str = r#"
    uint d_vec = thread_position_in_grid.x;
    uint k_pos = thread_position_in_grid.y;
    uint hc    = thread_position_in_grid.z;
    uint C     = params[0];
    uint k_top = params[1];
    uint n_om  = params[2];
    uint bk    = params[3];
    uint S     = params[4];
    uint nb_k  = params[5];
    uint h     = hc / C;
    uint k_ex_len = k_top * bk;
    uint K_eff = k_ex_len + n_om;
    uint out_row = hc * K_eff + k_pos;
    uint out_off = out_row * 16 + d_vec;

    const device uint4* K4  = (const device uint4*)K;
    const device uint4* V4  = (const device uint4*)V;
    const device uint4* KC4 = (const device uint4*)KC;
    const device uint4* VC4 = (const device uint4*)VC;
    device uint4* KO4 = (device uint4*)K_out;
    device uint4* VO4 = (device uint4*)V_out;

    if (k_pos < k_ex_len) {
        uint bi = k_pos / bk;
        uint off = k_pos - bi * bk;
        uint blk = top_idx[hc * k_top + bi];
        uint tok = blk * bk + off;
        if (tok < S) {
            uint src = (h * S + tok) * 16 + d_vec;
            KO4[out_off] = K4[src];
            VO4[out_off] = V4[src];
        } else {
            KO4[out_off] = uint4(0);
            VO4[out_off] = uint4(0);
        }
        if (d_vec == 0) {
            mask_out[out_row] = (tok < S) ? bfloat16_t(0.0f) : bfloat16_t(-1e4f);
        }
    } else {
        uint oi = k_pos - k_ex_len;
        uint blk = omit_idx[hc * n_om + oi];
        uint src = (h * nb_k + blk) * 16 + d_vec;
        KO4[out_off] = KC4[src];
        VO4[out_off] = VC4[src];
        if (d_vec == 0) {
            mask_out[out_row] = log_lens[blk];
        }
    }
"#;

fn sol_gather_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() {
        return Ok(k);
    }
    let built = MetalKernel::new(
        "sol_gather_kv_bf16",
        &["K", "V", "KC", "VC", "top_idx", "omit_idx", "log_lens", "params"],
        &["K_out", "V_out", "mask_out"],
        SOL_GATHER_KV_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

/// Compute BF16 block-averaged Q centroids `[H, nb_q, 128]` for coarse routing (`Sol-Attn` / `Sol-Sage2`).
pub fn compute_q_means(
    q_all_h: &Array,
    s: i32,
    prefix: i32,
    nb_q: i32,
    bq: i32,
    h: i32,
) -> Result<Array, Exception> {
    let q_params = Array::from_slice(&[s as u32, prefix as u32, nb_q as u32, bq as u32], &[4]);
    Ok(sol_q_means_kernel()?
        .apply(
            &[q_all_h, &q_params],
            &Launch {
                outputs: &[(&[h, nb_q, 128], q_all_h.dtype())],
                grid: [128, nb_q, h],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap())
}

/// Build Temporal-Anchored Sol-Attn routing boost matrix `[1, nb_q, nb_k]`:
///   +4e4 prefix sinks -> +3e4 self frame -> +2.5e4 5-latent (17f) seam bridge -> +2e4 Frame-0 -> +1.5e4 +/-1 neighbors.
pub fn build_sol_boost(
    s: i32,
    prefix: i32,
    nb_q: i32,
    nb_k: i32,
    bq: i32,
    bk: i32,
    sink_blocks: i32,
    temporal_anchor: bool,
) -> Result<Array, Exception> {
    if temporal_anchor {
        let nb_q_u = nb_q as usize;
        let nb_k_u = nb_k as usize;
        let pre_u = prefix as usize;
        let bq_u = bq as usize;
        let bk_u = bk as usize;
        let sink_u = sink_blocks as usize;
        let mut bm = vec![0.0f32; nb_q_u * nb_k_u];
        let mut blk_frames: Vec<(usize, usize)> = Vec::with_capacity(nb_k_u);
        for bi in 0..nb_k_u {
            if bi < sink_u {
                blk_frames.push((usize::MAX, usize::MAX));
            } else {
                let tok_lo = bi * bk_u;
                let tok_hi = ((bi + 1) * bk_u).min(s as usize).saturating_sub(1);
                let f_lo = tok_lo.saturating_sub(pre_u) / bq_u;
                let f_hi = tok_hi.saturating_sub(pre_u) / bq_u;
                blk_frames.push((f_lo, f_hi));
            }
        }
        for qi in 0..nb_q_u {
            let row_off = qi * nb_k_u;
            let seam_prev = (qi % 5 == 0) && qi > 0;
            let seam_next = (qi % 5 == 4) && (qi + 1 < nb_q_u);
            for bi in 0..nb_k_u {
                if bi < sink_u {
                    bm[row_off + bi] = 4e4f32;
                    continue;
                }
                let (f_lo, f_hi) = blk_frames[bi];
                let touches = |f: usize| f >= f_lo && f <= f_hi;
                if touches(qi) {
                    bm[row_off + bi] = 3e4f32;
                } else if (seam_prev && touches(qi - 1)) || (seam_next && touches(qi + 1)) {
                    bm[row_off + bi] = 2.5e4f32;
                } else if touches(0) {
                    bm[row_off + bi] = 2e4f32;
                } else if (qi > 0 && touches(qi - 1)) || (qi + 1 < nb_q_u && touches(qi + 1)) {
                    bm[row_off + bi] = 1.5e4f32;
                }
            }
        }
        Ok(Array::from_slice(&bm, &[1, nb_q, nb_k]))
    } else {
        let blk_idx = arange::<i32, f32>(0, nb_k, 1)?;
        blk_idx
            .lt(&Array::from_f32(sink_blocks as f32))?
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(1e4f32))?
            .reshape(&[1, 1, nb_k])
    }
}

/// Sol-Attn over `q, k, v` in EITHER `[1, H, S, 128]` OR `[H, 1, S, 128]` (BF16).
/// Uses zero-gather direct Block-Sparse NAX `Sol-Sage2` by default (`OMINIX_SOL_SAGE2=1`),
/// or falls back cleanly to dense Sage2 / BF16 `sol_gather_kv` when disabled.
pub fn sol_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    cfg: &SolAttnConfig,
) -> Result<Array, Exception> {
    if crate::nax_sage::sol_sage2_enabled() && crate::nax_sage::sage_attn_enabled() && q.dtype() == Dtype::Bfloat16 {
        return crate::nax_sage::sol_sage2_attention(q, k, v, scale, cfg);
    }
    let sh = q.shape();
    let h_in_axis0 = sh[0] > 1 && sh[1] == 1;
    let h = if h_in_axis0 { sh[0] } else { sh[1] };
    let s = sh[2];
    let d = sh[3];
    let bk = cfg.bk.max(32);
    let nb_k = (s + bk - 1) / bk;
    let prefix = cfg.prefix.clamp(0, s);
    let sink_blocks = (prefix + bk - 1) / bk;
    let k_top = (((nb_k as f32) * cfg.keep_frac).ceil() as i32)
        .max(sink_blocks + 8)
        .min(nb_k);

    // If sequence is short or sparsity doesn't save meaningful compute, run exact dense attention (NAX Sage2 or MLX SDPA).
    if d != 128 || k_top >= nb_k - 2 || s - prefix <= cfg.bq {
        return crate::nax_sage::sage2_attention(q, k, v, scale, None);
    }

    let dtype = q.dtype();
    let k_h = k.reshape(&[h, s, d])?.contiguous()?; // [H, S, 128]
    let v_h = v.reshape(&[h, s, d])?.contiguous()?; // [H, S, 128]

    let blk_idx = arange::<i32, f32>(0, nb_k, 1)?;
    let rem = Array::from_f32(s as f32).subtract(&blk_idx.multiply(Array::from_f32(bk as f32))?)?;
    let lens = minimum(&Array::from_f32(bk as f32), &maximum(&Array::from_f32(1.0), &rem)?)?; // [nb_k] f32
    let log_lens = log(&lens)?.as_dtype(dtype)?.contiguous()?;

    // Fused single-pass Metal block centroids in BF16 (ZERO giant FP32 tensor copies!)
    let kv_params = Array::from_slice(&[s as u32, nb_k as u32, bk as u32], &[3]);
    let mut kv_means = sol_kv_means_kernel()?.apply(
        &[&k_h, &v_h, &kv_params],
        &Launch {
            outputs: &[
                (&[h, nb_k, d], dtype),
                (&[h, nb_k, d], dtype),
            ],
            grid: [128, nb_k, h],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let vc_bf = kv_means.pop().unwrap();
    let kc_bf = kv_means.pop().unwrap();

    // 1. Prefix queries attend densely to full K, V (prefix is tiny: ~500-1700 tokens)
    let mut parts: Vec<Array> = Vec::with_capacity(2);
    if prefix > 0 {
        let q_pre = q.index((.., .., ..prefix, ..));
        let o_pre = crate::nax_sage::sage2_attention(&q_pre, k, v, scale, None)?;
        parts.push(o_pre);
    }

    // 2. Video queries grouped into tiles of `bq` (typically 1 latent frame)
    let sv = s - prefix;
    let bq = cfg.bq.max(64);
    let nb_q = (sv + bq - 1) / bq;
    let pad_q = nb_q * bq - sv;
    let q_all_h = q.reshape(&[h, s, d])?.contiguous()?;
    let q_params = Array::from_slice(&[s as u32, prefix as u32, nb_q as u32, bq as u32], &[4]);
    let q_bar = sol_q_means_kernel()?
        .apply(
            &[&q_all_h, &q_params],
            &Launch {
                outputs: &[(&[h, nb_q, d], dtype)],
                grid: [128, nb_q, h],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    let qv_h = q_all_h.index((.., prefix.., ..));
    let qvp = if pad_q > 0 {
        let z = zeros::<f32>(&[h, pad_q, d])?.as_dtype(dtype)?;
        concatenate_axis(&[&qv_h, &z], 1)?
    } else {
        qv_h.contiguous()?
    };
    let qb = qvp.reshape(&[h, nb_q, bq, d])?; // [H, nb_q, bq, 128]

    // Coarse block routing scores [H, nb_q, nb_k] in fast BF16 -> tiny f32 cast for argpartition
    let scores = q_bar
        .matmul(&kc_bf.transpose_axes(&[0, 2, 1])?)?
        .as_dtype(Dtype::Float32)?
        .multiply(Array::from_f32(scale))?;

    // Build routing boost matrix [1, nb_q, nb_k]:
    //   - Always force prefix sink blocks (text + audio) into top-k
    //   - When temporal_anchor=true, also force a tiered temporal ladder:
    //       +4e4 prefix sinks -> +3e4 self frame -> +2.5e4 5-latent (17f) chunk-seam bridge
    //       -> +2e4 Frame-0 global scene anchor -> +1.5e4 +/-1 temporal neighbors
    let boost = if cfg.temporal_anchor {
        let nb_q_u = nb_q as usize;
        let nb_k_u = nb_k as usize;
        let pre_u = prefix as usize;
        let bq_u = bq as usize;
        let bk_u = bk as usize;
        let sink_u = sink_blocks as usize;
        let mut bm = vec![0.0f32; nb_q_u * nb_k_u];
        // Precompute latent frame interval [tk_lo, tk_hi] touched by each KV block
        let mut blk_frames: Vec<(usize, usize)> = Vec::with_capacity(nb_k_u);
        for bi in 0..nb_k_u {
            if bi < sink_u {
                blk_frames.push((usize::MAX, usize::MAX));
            } else {
                let tok_lo = bi * bk_u;
                let tok_hi = ((bi + 1) * bk_u).min(s as usize).saturating_sub(1);
                let f_lo = tok_lo.saturating_sub(pre_u) / bq_u;
                let f_hi = tok_hi.saturating_sub(pre_u) / bq_u;
                blk_frames.push((f_lo, f_hi));
            }
        }
        for qi in 0..nb_q_u {
            let row_off = qi * nb_k_u;
            let seam_prev = (qi % 5 == 0) && qi > 0;
            let seam_next = (qi % 5 == 4) && (qi + 1 < nb_q_u);
            for bi in 0..nb_k_u {
                if bi < sink_u {
                    bm[row_off + bi] = 4e4f32;
                    continue;
                }
                let (f_lo, f_hi) = blk_frames[bi];
                let touches = |f: usize| f >= f_lo && f <= f_hi;
                if touches(qi) {
                    bm[row_off + bi] = 3e4f32;
                } else if (seam_prev && touches(qi - 1)) || (seam_next && touches(qi + 1)) {
                    bm[row_off + bi] = 2.5e4f32;
                } else if touches(0) {
                    bm[row_off + bi] = 2e4f32;
                } else if (qi > 0 && touches(qi - 1)) || (qi + 1 < nb_q_u && touches(qi + 1)) {
                    bm[row_off + bi] = 1.5e4f32;
                }
            }
        }
        Array::from_slice(&bm, &[1, nb_q, nb_k])
    } else {
        blk_idx
            .lt(&Array::from_f32(sink_blocks as f32))?
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(1e4f32))?
            .reshape(&[1, 1, nb_k])?
    };
    let neg_scores = scores.add(&boost)?.negative()?;
    let part = argpartition_axis(&neg_scores, k_top - 1, -1)?;
    let top_idx = part.index((.., .., ..k_top)).as_dtype(Dtype::Uint32)?; // [H, nb_q, k_top]
    let omit_idx = part.index((.., .., k_top..)).as_dtype(Dtype::Uint32)?; // [H, nb_q, n_omit]
    let n_omit = nb_k - k_top;
    let k_eff = k_top * bk + n_omit;

    let kern = sol_gather_kernel()?;
    let chunk_q = cfg.chunk_q.max(1);
    let mut out_chunks: Vec<Array> = Vec::with_capacity(((nb_q + chunk_q - 1) / chunk_q) as usize);

    let mut c0 = 0;
    while c0 < nb_q {
        let c1 = (c0 + chunk_q).min(nb_q);
        let c = c1 - c0;
        let qc = qb.index((.., c0..c1, .., ..)).reshape(&[h * c, 1, bq, d])?;
        let ti = top_idx.index((.., c0..c1, ..)).contiguous()?;
        let oi = omit_idx.index((.., c0..c1, ..)).contiguous()?;
        let params = Array::from_slice(
            &[c as u32, k_top as u32, n_omit as u32, bk as u32, s as u32, nb_k as u32],
            &[6],
        );
        let gathered = kern.apply(
            &[&k_h, &v_h, &kc_bf, &vc_bf, &ti, &oi, &log_lens, &params],
            &Launch {
                outputs: &[
                    (&[h * c, 1, k_eff, d], dtype),
                    (&[h * c, 1, k_eff, d], dtype),
                    (&[h * c, 1, 1, k_eff], dtype),
                ],
                grid: [16, k_eff, h * c],
                threadgroup: [16, 16, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let oc = if crate::nax_sage::sage_sol_enabled() {
            crate::nax_sage::sage2_attention(&qc, &gathered[0], &gathered[1], scale, Some(&gathered[2]))?
        } else {
            scaled_dot_product_attention(
                &qc,
                &gathered[0],
                &gathered[1],
                scale,
                ScaledDotProductAttentionMask::Array(&gathered[2]),
            )?
        };
        out_chunks.push(oc.reshape(&[h, c, bq, d])?);
        c0 = c1;
    }

    let ov_shape = if h_in_axis0 { [h, 1, nb_q * bq, d] } else { [1, h, nb_q * bq, d] };
    let ov = if out_chunks.len() == 1 {
        out_chunks.pop().unwrap().reshape(&ov_shape)?.index((.., .., ..sv, ..))
    } else {
        let refs: Vec<&Array> = out_chunks.iter().collect();
        concatenate_axis(&refs, 1)?.reshape(&ov_shape)?.index((.., .., ..sv, ..))
    };
    parts.push(ov);

    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        concatenate_axis(&[&parts[0], &parts[1]], 2)
    }
}
