//! Custom Metal kernels for Sand.ai MAGI-2:
//!   1. `fused_swiglu7` / `fused_swiglu7_pair`: clamped QuickGELU-gated SwiGLU (+1) in FP32
//!   2. `fused_mhc_sinkhorn_pre` / `fused_mhc_post`: 4-stream Manifold Hyper-Connection (20-iter
//!      Sinkhorn-Knopp in 16 thread registers + stream mixing/spreading in 1 Metal pass!)
//!   3. `fused_magi2_partial_rope`: 96-dim partial RoPE on `[S, H, 128]` with `[sin|cos]` table

use std::sync::OnceLock;

use mlx_rs::{error::Exception, Array, Dtype};
use ominix_ops::fastk::{Launch, MetalKernel};

const NO_FMA_HEADER: &str = "#pragma clang fp contract(off)\n";

// ============================================================================
// 1. Fused swiglu7: gate = min(g, 7), lin = clamp(u, -7, 7), g * sig(1.702*g) * (lin + 1)
// ============================================================================

const SWIGLU7_SRC: &str = r#"
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint rows = params[0];
    uint f    = params[1];
    float out_scale = as_type<float>(params[2]);
    if (col >= f || row >= rows) return;

    ulong base = ulong(row) * ulong(2u * f);
    float g = min(float(x[base + ulong(col)]), 7.0f);
    float u = clamp(float(x[base + ulong(f + col)]), -7.0f, 7.0f);
    float sig = 1.0f / (1.0f + metal::exp(-1.702f * g));
    out[ulong(row) * ulong(f) + ulong(col)] = T(g * sig * (u + 1.0f) * out_scale);
"#;

pub fn fused_swiglu7(x: &Array) -> Result<Array, Exception> {
    fused_swiglu7_scaled(x, 1.0)
}

/// Fused clamped SwiGLU7 with register-fused output scalar `out_scale` (eliminates a separate
/// `[flat_n, 2048]` BF16 multiply pass for `RBA_NVFP4_INV_GAIN` inside NVFP4 MoE!).
pub fn fused_swiglu7_scaled(x: &Array, out_scale: f32) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_swiglu7_scaled_v2",
            &["x", "params"],
            &["out"],
            SWIGLU7_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_swiglu7_scaled_v2")
    });
    let x_c = x.contiguous()?;
    let sh = x_c.shape();
    let ndim = sh.len();
    let last = sh[ndim - 1];
    let f = last / 2;
    let rows: i32 = sh[..ndim - 1].iter().product();
    let dtype = x_c.dtype();
    let params = Array::from_slice(&[rows as u32, f as u32, out_scale.to_bits()], &[3]);
    let mut out_sh = sh.to_vec();
    out_sh[ndim - 1] = f;
    let tg_x = f.min(256).max(1);
    let outs = k.apply(
        &[&x_c.reshape(&[rows, last])?, &params],
        &Launch {
            outputs: &[(&[rows, f], dtype)],
            grid: [f, rows, 1],
            threadgroup: [tg_x, 1, 1],
            ints: &[],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    outs.into_iter().next().unwrap().reshape(&out_sh)
}

// ============================================================================
// 1b. Zero-copy MoE helpers: O(N) perm invert + fused gather-weighted-sum-transpose
// ============================================================================

/// Fused MoE gather + `inv_gain` scale: `out[i, d] = bfloat4(float4(x_c[order[i] / top_k, d]) * scale)`.
/// Eliminates `floor_divide`, intermediate `x_c * inv_gain`, and `take_axis`, while outputting a
/// contiguous `[flat_n, D]` tensor so MLX `nvfp4_gather_qmm` hits the 12.3x faster `lhs_indices=None` NAX path!
/// Grid: `[D/4, flat_n, 1]`, TG: `[min(D/4, 128), 1, 1]`.
const MOE_GATHER_SCALE_SRC: &str = r#"
    uint d4  = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint d_vec  = params[0]; // D / 4
    uint flat_n = params[1];
    uint top_k  = params[2];
    float sc    = as_type<float>(params[3]);
    if (d4 >= d_vec || row >= flat_n) return;

    uint src_row = order[row] / top_k;
    const device bfloat4* x4 = (const device bfloat4*)x_c;
    device bfloat4* o4       = (device bfloat4*)out;
    o4[ulong(row) * ulong(d_vec) + ulong(d4)] = bfloat4(float4(x4[ulong(src_row) * ulong(d_vec) + ulong(d4)]) * sc);
"#;

/// Fused vectorized `bfloat4` gather + scalar multiply for MoE `W_gate_up` input (`[rows_c, D] -> [flat_n, D]`).
pub fn fused_moe_gather_scale(
    x_c: &Array,
    order: &Array,
    top_k: i32,
    scale: f32,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_moe_gather_scale_v1",
            &["x_c", "order", "params"],
            &["out"],
            MOE_GATHER_SCALE_SRC,
            "",
        )
        .expect("create magi2_moe_gather_scale_v1")
    });
    let xc = x_c.contiguous()?;
    let ord_u32 = if order.dtype() == Dtype::Uint32 {
        order.contiguous()?
    } else {
        order.as_dtype(Dtype::Uint32)?.contiguous()?
    };
    let d_head = xc.shape()[1];
    let d_vec = d_head / 4;
    let flat_n = ord_u32.shape()[0];
    let params = Array::from_slice(
        &[d_vec as u32, flat_n as u32, top_k as u32, scale.to_bits()],
        &[4],
    );
    let outs = k.apply(
        &[&xc, &ord_u32, &params],
        &Launch {
            outputs: &[(&[flat_n, d_head], Dtype::Bfloat16)],
            grid: [d_vec, flat_n, 1],
            threadgroup: [d_vec.min(128).max(1), 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// O(N) permutation inverter: `inv_order[order[i]] = i`, replacing a full 2nd `argsort(&order)`!
const INVERT_PERM_U32_SRC: &str = r#"
    uint i = thread_position_in_grid.x;
    uint n = params[0];
    if (i >= n) return;
    inv_order[order[i]] = i;
"#;

/// Fused MoE unpermute + FP32 weighted top-k reduction + `[lH, cs, D] -> [cs, lH, D]` transpose!
/// Vectorized `bfloat4` loads/stores (zero intermediate `[flat_n, D]` gather or FP32 buffers!).
/// Grid: `[D/4, local_heads, cs]`, TG: `[min(D/4, 128), 1, 1]`.
const MOE_COMBINE_T_SRC: &str = r#"
    uint d4 = thread_position_in_grid.x;
    uint h  = thread_position_in_grid.y;
    uint s  = thread_position_in_grid.z;
    uint d_vec = params[0]; // D / 4
    uint lH    = params[1];
    uint cs    = params[2];
    uint top_k = params[3];
    if (d4 >= d_vec || h >= lH || s >= cs) return;

    ulong row_r = ulong(h) * ulong(cs) + ulong(s);
    const device bfloat4* dn4 = (const device bfloat4*)dn_sorted;
    device bfloat4* out4      = (device bfloat4*)out;

    float4 acc = float4(0.0f);
    ulong pk_base = row_r * ulong(top_k);
    for (uint k = 0u; k < top_k; ++k) {
        uint src_row = inv_order[pk_base + ulong(k)];
        float w      = probs[pk_base + ulong(k)];
        acc += w * float4(dn4[ulong(src_row) * ulong(d_vec) + ulong(d4)]);
    }
    out4[(ulong(s) * ulong(lH) + ulong(h)) * ulong(d_vec) + ulong(d4)] = bfloat4(acc);
"#;

/// Invert a `[N]` permutation `order` (`u32` or `i32` casted to `u32`) in one O(N) Metal pass.
pub fn invert_perm_u32(order: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_invert_perm_u32_v1",
            &["order", "params"],
            &["inv_order"],
            INVERT_PERM_U32_SRC,
            "",
        )
        .expect("create magi2_invert_perm_u32_v1")
    });
    let ord_u32 = if order.dtype() == Dtype::Uint32 {
        order.contiguous()?
    } else {
        order.as_dtype(Dtype::Uint32)?.contiguous()?
    };
    let n = ord_u32.shape()[0];
    let params = Array::from_slice(&[n as u32, 0u32], &[2]);
    let outs = k.apply(
        &[&ord_u32, &params],
        &Launch {
            outputs: &[(&[n], Dtype::Uint32)],
            grid: [n, 1, 1],
            threadgroup: [n.min(256).max(1), 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused MoE unpermute + FP32 weighted top-k sum + `[lH, cs, D] -> [cs, lH, D]` transpose in ONE pass!
/// - `dn_sorted`: `[lH * cs * top_k, D]` BF16 (`D % 4 == 0`)
/// - `order`: `[lH * cs * top_k]` permutation returned by `argsort(&id_c)`
/// - `probs`: `[lH * cs, top_k]` FP32 routing probabilities
/// Returns `[cs, lH, D]` BF16.
pub fn fused_moe_combine_t(
    dn_sorted: &Array,
    order: &Array,
    probs: &Array,
    local_heads: i32,
    cs: i32,
    top_k: i32,
    d_head: i32,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_moe_combine_t_v1",
            &["dn_sorted", "inv_order", "probs", "params"],
            &["out"],
            MOE_COMBINE_T_SRC,
            "",
        )
        .expect("create magi2_moe_combine_t_v1")
    });
    let inv_order = invert_perm_u32(order)?;
    let dn_c = dn_sorted.contiguous()?;
    let pr_c = probs.as_dtype(Dtype::Float32)?.contiguous()?;
    let d_vec = d_head / 4;
    let params = Array::from_slice(
        &[d_vec as u32, local_heads as u32, cs as u32, top_k as u32],
        &[4],
    );
    let outs = k.apply(
        &[&dn_c, &inv_order, &pr_c, &params],
        &Launch {
            outputs: &[(&[cs, local_heads, d_head], Dtype::Bfloat16)],
            grid: [d_vec, local_heads, cs],
            threadgroup: [d_vec.min(128).max(1), 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

// ============================================================================
// 2. Fused 4-stream mHC Sinkhorn (20 iters in registers) + pre mix / post spread
// ============================================================================

/// Input `h [T, 24]` (FP32 = pre[4] | post[4] | res[16]) ->
///   `h_pre [T, 4]` (BF16 = sigmoid(pre)),
///   `h_post [T, 4]` (BF16 = 2 * sigmoid(post)),
///   `h_res [T, 4, 4]` (BF16 = Sinkhorn_20(softmax(res) + 1e-12)).
const MHC_SINKHORN_4X4_SRC: &str = r#"
    uint row = thread_position_in_grid.x;
    uint T   = params[0];
    if (row >= T) return;

    ulong base = ulong(row) * 24ul;
    for (uint i = 0; i < 4; ++i) {
        float vp = h[base + i];
        float vo = h[base + 4u + i];
        h_pre[ulong(row) * 4ul + i]  = bfloat16_t(1.0f / (1.0f + metal::exp(-vp)));
        h_post[ulong(row) * 4ul + i] = bfloat16_t(2.0f / (1.0f + metal::exp(-vo)));
    }

    float m[16];
    constexpr float EPS = 1e-12f;
    // Row-wise softmax of res [4, 4] + EPS
    for (uint r = 0; r < 4; ++r) {
        float mx = h[base + 8u + r * 4u];
        for (uint c = 1; c < 4; ++c) mx = max(mx, h[base + 8u + r * 4u + c]);
        float sum = 0.0f;
        for (uint c = 0; c < 4; ++c) {
            float e = metal::exp(h[base + 8u + r * 4u + c] - mx);
            m[r * 4u + c] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (uint c = 0; c < 4; ++c) m[r * 4u + c] = m[r * 4u + c] * inv + EPS;
    }

    // 20 Sinkhorn-Knopp iterations: column-normalize then row-normalize
    for (uint it = 0; it < 20; ++it) {
        for (uint c = 0; c < 4; ++c) {
            float s = m[c] + m[4u + c] + m[8u + c] + m[12u + c] + EPS;
            float inv = 1.0f / s;
            m[c] *= inv; m[4u + c] *= inv; m[8u + c] *= inv; m[12u + c] *= inv;
        }
        for (uint r = 0; r < 4; ++r) {
            uint o = r * 4u;
            float s = m[o] + m[o + 1u] + m[o + 2u] + m[o + 3u] + EPS;
            float inv = 1.0f / s;
            m[o] *= inv; m[o + 1u] *= inv; m[o + 2u] *= inv; m[o + 3u] *= inv;
        }
    }

    ulong ob = ulong(row) * 16ul;
    for (uint i = 0; i < 16; ++i) {
        h_res[ob + i] = bfloat16_t(m[i]);
    }
"#;

/// Mix 4 streams `s [T, 4, C]` with `h_pre [T, 4]` -> `mixed [T, C]` in 1 Metal pass.
const MHC_PRE_MIX_SRC: &str = r#"
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint C = params[0];
    uint T = params[1];
    if (c >= C || t >= T) return;

    ulong pb = ulong(t) * 4ul;
    float p0 = float(h_pre[pb + 0ul]);
    float p1 = float(h_pre[pb + 1ul]);
    float p2 = float(h_pre[pb + 2ul]);
    float p3 = float(h_pre[pb + 3ul]);

    ulong sb = ulong(t) * 4ul * ulong(C) + ulong(c);
    float acc = p0 * float(s[sb])
              + p1 * float(s[sb + ulong(C)])
              + p2 * float(s[sb + 2ul * ulong(C)])
              + p3 * float(s[sb + 3ul * ulong(C)]);
    out[ulong(t) * ulong(C) + ulong(c)] = bfloat16_t(acc);
"#;

/// Spread `branch_out [T, C]` and mix 4 streams `s [T, 4, C]` with `h_post [T, 4]`, `h_res [T, 4, 4]`.
const MHC_POST_SPREAD_SRC: &str = r#"
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint C = params[0];
    uint T = params[1];
    if (c >= C || t >= T) return;

    ulong sb = ulong(t) * 4ul * ulong(C) + ulong(c);
    float s0 = float(s[sb]);
    float s1 = float(s[sb + ulong(C)]);
    float s2 = float(s[sb + 2ul * ulong(C)]);
    float s3 = float(s[sb + 3ul * ulong(C)]);
    float bv = float(branch_out[ulong(t) * ulong(C) + ulong(c)]);

    ulong pb = ulong(t) * 4ul;
    ulong rb = ulong(t) * 16ul;
    for (uint i = 0; i < 4; ++i) {
        ulong ri = rb + ulong(i) * 4ul;
        float acc = float(h_res[ri + 0ul]) * s0
                  + float(h_res[ri + 1ul]) * s1
                  + float(h_res[ri + 2ul]) * s2
                  + float(h_res[ri + 3ul]) * s3
                  + float(h_post[pb + ulong(i)]) * bv;
        out[sb + ulong(i) * ulong(C)] = bfloat16_t(acc);
    }
"#;

pub fn fused_mhc_sinkhorn_4x4(h_logits_f32: &Array) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_sinkhorn_4x4_v1",
            &["h", "params"],
            &["h_pre", "h_post", "h_res"],
            MHC_SINKHORN_4X4_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_sinkhorn_4x4_v1")
    });
    let hc = h_logits_f32.contiguous()?;
    let t = hc.shape()[0];
    let params = Array::from_slice(&[t as u32, 0u32], &[2]);
    let tg = t.min(256).max(1);
    let mut outs = k.apply(
        &[&hc, &params],
        &Launch {
            outputs: &[
                (&[t, 4], Dtype::Bfloat16),
                (&[t, 4], Dtype::Bfloat16),
                (&[t, 4, 4], Dtype::Bfloat16),
            ],
            grid: [t, 1, 1],
            threadgroup: [tg, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let h_res = outs.pop().unwrap();
    let h_post = outs.pop().unwrap();
    let h_pre = outs.pop().unwrap();
    Ok((h_pre, h_post, h_res))
}

pub fn fused_mhc_pre_mix(s: &Array, h_pre: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_pre_mix_v1",
            &["s", "h_pre", "params"],
            &["out"],
            MHC_PRE_MIX_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_pre_mix_v1")
    });
    let sc = s.contiguous()?;
    let pc = h_pre.contiguous()?;
    let t = sc.shape()[0];
    let c = sc.shape()[2];
    let params = Array::from_slice(&[c as u32, t as u32], &[2]);
    let tg_x = c.min(256).max(1);
    let outs = k.apply(
        &[&sc, &pc, &params],
        &Launch {
            outputs: &[(&[t, c], Dtype::Bfloat16)],
            grid: [c, t, 1],
            threadgroup: [tg_x, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_mhc_post_spread(
    s: &Array,
    branch_out: &Array,
    h_post: &Array,
    h_res: &Array,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_post_spread_v1",
            &["s", "branch_out", "h_post", "h_res", "params"],
            &["out"],
            MHC_POST_SPREAD_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_post_spread_v1")
    });
    let sc = s.contiguous()?;
    let bc = branch_out.contiguous()?;
    let pc = h_post.contiguous()?;
    let rc = h_res.contiguous()?;
    let t = sc.shape()[0];
    let c = sc.shape()[2];
    let params = Array::from_slice(&[c as u32, t as u32], &[2]);
    let tg_x = c.min(256).max(1);
    let outs = k.apply(
        &[&sc, &bc, &pc, &rc, &params],
        &Launch {
            outputs: &[(&[t, 4, c], Dtype::Bfloat16)],
            grid: [c, t, 1],
            threadgroup: [tg_x, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

// ============================================================================
// 3. Fused partial RoPE: rotates first 2*half dims of [S, H, D] with [S, 2*half] [sin|cos]
// ============================================================================

const PARTIAL_ROPE_SRC: &str = r#"
    uint d      = thread_position_in_grid.x;
    uint h      = thread_position_in_grid.y;
    uint row    = thread_position_in_grid.z;
    uint S      = params[0];
    uint H      = params[1];
    uint D      = params[2];
    uint half_d = params[3];
    if (d >= D || h >= H || row >= S) return;

    ulong base = (ulong(row) * ulong(H) + ulong(h)) * ulong(D);
    if (d < half_d) {
        ulong rb = ulong(row) * ulong(2u * half_d);
        float sv = float(rope[rb + ulong(d)]);
        float cv = float(rope[rb + ulong(half_d + d)]);
        float x1 = float(x[base + ulong(d)]);
        float x2 = float(x[base + ulong(half_d + d)]);
        out[base + ulong(d)] = bfloat16_t(x1 * cv - x2 * sv);
    } else if (d < 2u * half_d) {
        uint k = d - half_d;
        ulong rb = ulong(row) * ulong(2u * half_d);
        float sv = float(rope[rb + ulong(k)]);
        float cv = float(rope[rb + ulong(half_d + k)]);
        float x1 = float(x[base + ulong(k)]);
        float x2 = float(x[base + ulong(d)]);
        out[base + ulong(d)] = bfloat16_t(x2 * cv + x1 * sv);
    } else {
        out[base + ulong(d)] = bfloat16_t(float(x[base + ulong(d)]));
    }
"#;

pub fn fused_magi2_partial_rope(x: &Array, rope_f32: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_partial_rope_v1",
            &["x", "rope", "params"],
            &["out"],
            PARTIAL_ROPE_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_partial_rope_v1")
    });
    let xc = x.contiguous()?;
    let rc = rope_f32.contiguous()?;
    let sh = xc.shape();
    let [s, h, d] = [sh[0], sh[1], sh[2]];
    let half = rc.shape()[1] / 2;
    let params = Array::from_slice(&[s as u32, h as u32, d as u32, half as u32], &[4]);
    let outs = k.apply(
        &[&xc, &rc, &params],
        &Launch {
            outputs: &[(&[s, h, d], Dtype::Bfloat16)],
            grid: [d, h, s],
            threadgroup: [d.min(128), 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

// ============================================================================
// 4. Fused SnakeBeta (EAR_VAE 44.1 kHz audio decoder):
//    x [N, T, C] (FP32) + exp_alpha [C] + inv_beta [C] -> x + sin^2(x * exp_alpha) * inv_beta
// ============================================================================

const SNAKE_BETA_F32_SRC: &str = r#"
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint C = params[0];
    uint T = params[1];
    if (c >= C || t >= T) return;

    ulong idx = ulong(t) * ulong(C) + ulong(c);
    float v = x[idx];
    float s = metal::sin(v * exp_alpha[c]);
    out[idx] = v + (s * s) * inv_beta[c];
"#;

pub fn fused_snake_beta_f32(
    x: &Array,
    exp_alpha: &Array,
    inv_beta: &Array,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_snake_beta_f32_v1",
            &["x", "exp_alpha", "inv_beta", "params"],
            &["out"],
            SNAKE_BETA_F32_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_snake_beta_f32_v1")
    });
    let xc = x.contiguous()?;
    let ea = exp_alpha.contiguous()?;
    let ib = inv_beta.contiguous()?;
    let sh = xc.shape();
    let ndim = sh.len();
    let c = sh[ndim - 1];
    let t: i32 = sh[..ndim - 1].iter().product();
    let params = Array::from_slice(&[c as u32, t as u32], &[2]);
    let tg_x = c.min(256).max(1);
    let outs = k.apply(
        &[&xc.reshape(&[t, c])?, &ea, &ib, &params],
        &Launch {
            outputs: &[(&[t, c], Dtype::Float32)],
            grid: [c, t, 1],
            threadgroup: [tg_x, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    outs.into_iter().next().unwrap().reshape(sh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{clip, concatenate_axis, indexing::IndexOp, sigmoid, softmax_axis};

    #[test]
    fn test_fused_swiglu7_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(7)?;
        let x = mlx_rs::random::normal::<f32>(&[32, 256], None, None, None)?
            .multiply(Array::from_f32(4.0))?
            .as_dtype(Dtype::Bfloat16)?;
        let got = fused_swiglu7(&x)?.as_dtype(Dtype::Float32)?;

        let xf = x.as_dtype(Dtype::Float32)?;
        let g = mlx_rs::ops::minimum(&xf.index((.., ..128)), &Array::from_f32(7.0))?;
        let u = clip(xf.index((.., 128..)), (-7.0f32, 7.0f32))?;
        let ref_y = g
            .multiply(&sigmoid(&g.multiply(Array::from_f32(1.702))?)?)?
            .multiply(&u.add(Array::from_f32(1.0))?)?
            .as_dtype(Dtype::Bfloat16)?
            .as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&got, &ref_y])?;
        let max_diff = got
            .as_slice::<f32>()
            .iter()
            .zip(ref_y.as_slice::<f32>().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-4, "swiglu7 max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn test_fused_mhc_sinkhorn_and_mix_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(19)?;
        let (t, c) = (16i32, 64i32);
        let h = mlx_rs::random::normal::<f32>(&[t, 24], None, None, None)?;
        let s = mlx_rs::random::normal::<f32>(&[t, 4, c], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let bout = mlx_rs::random::normal::<f32>(&[t, c], None, None, None)?.as_dtype(Dtype::Bfloat16)?;

        let (hp, ho, hr) = fused_mhc_sinkhorn_4x4(&h)?;
        let mixed = fused_mhc_pre_mix(&s, &hp)?.as_dtype(Dtype::Float32)?;
        let post = fused_mhc_post_spread(&s, &bout, &ho, &hr)?.as_dtype(Dtype::Float32)?;

        // Reference Sinkhorn 20 iters
        let pre_ref = sigmoid(&h.index((.., ..4)))?.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let post_ref = sigmoid(&h.index((.., 4..8)))?.multiply(Array::from_f32(2.0))?.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let mut m = softmax_axis(&h.index((.., 8..)).reshape(&[t, 4, 4])?, -1, true)?
            .add(Array::from_f32(1e-12))?;
        for _ in 0..20 {
            let cs = m.sum_axis(1, true)?.add(Array::from_f32(1e-12))?;
            m = m.divide(&cs)?;
            let rs = m.sum_axis(2, true)?.add(Array::from_f32(1e-12))?;
            m = m.divide(&rs)?;
        }
        let m_bf = m.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let s_f32 = s.as_dtype(Dtype::Float32)?;
        let mixed_ref = pre_ref.reshape(&[t, 1, 4])?.matmul(&s_f32)?.reshape(&[t, c])?.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let spread_ref = post_ref.reshape(&[t, 4, 1])?.multiply(&bout.as_dtype(Dtype::Float32)?.reshape(&[t, 1, c])?)?;
        let post_out_ref = m_bf.matmul(&s_f32)?.add(&spread_ref)?.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;

        mlx_rs::transforms::eval([&mixed, &mixed_ref, &post, &post_out_ref])?;
        let md = mixed.as_slice::<f32>().iter().zip(mixed_ref.as_slice::<f32>()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let pd = post.as_slice::<f32>().iter().zip(post_out_ref.as_slice::<f32>()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(md < 1e-2, "mhc mixed max_diff={md}");
        assert!(pd < 2e-2, "mhc post max_diff={pd}");
        Ok(())
    }

    #[test]
    fn test_fused_magi2_partial_rope_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(33)?;
        let (s, h, d, half) = (12i32, 8i32, 128i32, 48i32);
        let x = mlx_rs::random::normal::<f32>(&[s, h, d], None, None, None)?;
        let rope = mlx_rs::random::normal::<f32>(&[s, 2 * half], None, None, None)?;

        let got = fused_magi2_partial_rope(&x, &rope)?.as_dtype(Dtype::Float32)?;
        let sv = rope.index((.., ..half)).reshape(&[s, 1, half])?;
        let cv = rope.index((.., half..)).reshape(&[s, 1, half])?;
        let x1 = x.index((.., .., ..half));
        let x2 = x.index((.., .., half..2 * half));
        let rest = x.index((.., .., 2 * half..));
        let r1 = x1.multiply(&cv)?.subtract(&x2.multiply(&sv)?)?;
        let r2 = x2.multiply(&cv)?.add(&x1.multiply(&sv)?)?;
        let ref_y = concatenate_axis(&[&r1, &r2, &rest], -1)?.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&got, &ref_y])?;
        let max_diff = got.as_slice::<f32>().iter().zip(ref_y.as_slice::<f32>()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff == 0.0, "partial_rope expected 0-bit-diff, got {max_diff}");
        Ok(())
    }
}
