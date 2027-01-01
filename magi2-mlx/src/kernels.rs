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

const SWIGLU7_BF4_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint row  = thread_position_in_grid.y;
    uint rows = params[0];
    uint f4   = params[1];
    float out_scale = as_type<float>(params[2]);
    if (col4 >= f4 || row >= rows) return;

    const device bfloat4* x4 = (const device bfloat4*)x;
    device bfloat4* o4       = (device bfloat4*)out;
    ulong base4 = ulong(row) * ulong(2u * f4);
    float4 g = min(float4(x4[base4 + ulong(col4)]), float4(7.0f));
    float4 u = clamp(float4(x4[base4 + ulong(f4 + col4)]), float4(-7.0f), float4(7.0f));
    float4 sig = 1.0f / (1.0f + metal::exp(-1.702f * g));
    o4[ulong(row) * ulong(f4) + ulong(col4)] = bfloat4(g * sig * (u + 1.0f) * out_scale);
"#;

pub fn fused_swiglu7(x: &Array) -> Result<Array, Exception> {
    fused_swiglu7_scaled(x, 1.0)
}

/// Fused clamped SwiGLU7 with register-fused output scalar `out_scale` (eliminates a separate
/// `[flat_n, 2048]` BF16 multiply pass for `RBA_NVFP4_INV_GAIN` inside NVFP4 MoE!).
pub fn fused_swiglu7_scaled(x: &Array, out_scale: f32) -> Result<Array, Exception> {
    static K_SCALAR: OnceLock<MetalKernel> = OnceLock::new();
    static K_BF4: OnceLock<MetalKernel> = OnceLock::new();
    let x_c = x.contiguous()?;
    let sh = x_c.shape();
    let ndim = sh.len();
    let last = sh[ndim - 1];
    let f = last / 2;
    let rows: i32 = sh[..ndim - 1].iter().product();
    let dtype = x_c.dtype();
    let mut out_sh = sh.to_vec();
    out_sh[ndim - 1] = f;

    if dtype == Dtype::Bfloat16 && f % 4 == 0 {
        let f4 = f / 4;
        let k = K_BF4.get_or_init(|| {
            MetalKernel::new(
                "magi2_swiglu7_scaled_bf4_v1",
                &["x", "params"],
                &["out"],
                SWIGLU7_BF4_SRC,
                NO_FMA_HEADER,
            )
            .expect("create magi2_swiglu7_scaled_bf4_v1")
        });
        let params = Array::from_slice(&[rows as u32, f4 as u32, out_scale.to_bits()], &[3]);
        let tg_x = f4.min(256).max(1);
        let outs = k.apply(
            &[&x_c.reshape(&[rows, last])?, &params],
            &Launch {
                outputs: &[(&[rows, f], dtype)],
                grid: [f4, rows, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        return outs.into_iter().next().unwrap().reshape(&out_sh);
    }

    let k = K_SCALAR.get_or_init(|| {
        MetalKernel::new(
            "magi2_swiglu7_scaled_v2",
            &["x", "params"],
            &["out"],
            SWIGLU7_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_swiglu7_scaled_v2")
    });
    let params = Array::from_slice(&[rows as u32, f as u32, out_scale.to_bits()], &[3]);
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

/// Single-pass per-row inverse RMS (`rsqrt(mean(x^2) + eps)`) directly on BF16 `[T, K]` (`K % 4 == 0`).
/// Avoids allocating `4.3 GB` FP32 intermediates in `HyperConnection::pre` (0.9ms vs ~60ms)!
/// Grid: `[256, T, 1]`, TG: `[256, 1, 1]`.
const BF16_ROW_INV_RMS_SRC: &str = r#"
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint row = threadgroup_position_in_grid.y;
    uint k4  = params[0]; // K / 4
    uint K   = params[1];
    float eps = as_type<float>(params[2]);
    const device bfloat4* x4 = (const device bfloat4*)x + ulong(row) * ulong(k4);
    float ss = 0.0f;
    for (uint i = tid; i < k4; i += 256u) {
        float4 v = float4(x4[i]);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float sg_sum = simd_sum(ss);
    threadgroup float sh[8];
    if (thread_index_in_simdgroup == 0) sh[simdgroup_index_in_threadgroup] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
        inv_rms[row] = rsqrt(tot / float(K) + eps);
    }
"#;

/// Fused `h = float(raw_h[row, i]) * inv_rms[row] + bias[i]` + 20-iter 4x4 Sinkhorn-Knopp in registers!
const MHC_SCALE_BIAS_SINKHORN_4X4_SRC: &str = r#"
    uint row = thread_position_in_grid.x;
    uint T   = params[0];
    if (row >= T) return;

    float r = inv_rms[row];
    ulong base = ulong(row) * 24ul;
    for (uint i = 0; i < 4; ++i) {
        float vp = float(raw_h[base + i]) * r + bias[i];
        float vo = float(raw_h[base + 4u + i]) * r + bias[4u + i];
        h_pre[ulong(row) * 4ul + i]  = bfloat16_t(1.0f / (1.0f + metal::exp(-vp)));
        h_post[ulong(row) * 4ul + i] = bfloat16_t(2.0f / (1.0f + metal::exp(-vo)));
    }

    float hr[16];
    for (uint i = 0; i < 16; ++i) {
        hr[i] = float(raw_h[base + 8u + i]) * r + bias[8u + i];
    }

    float m[16];
    constexpr float EPS = 1e-12f;
    for (uint rr = 0; rr < 4; ++rr) {
        float mx = hr[rr * 4u];
        for (uint c = 1; c < 4; ++c) mx = max(mx, hr[rr * 4u + c]);
        float sum = 0.0f;
        for (uint c = 0; c < 4; ++c) {
            float e = metal::exp(hr[rr * 4u + c] - mx);
            m[rr * 4u + c] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (uint c = 0; c < 4; ++c) m[rr * 4u + c] = m[rr * 4u + c] * inv + EPS;
    }

    for (uint it = 0; it < 20; ++it) {
        for (uint c = 0; c < 4; ++c) {
            float s = m[c] + m[4u + c] + m[8u + c] + m[12u + c] + EPS;
            float inv = 1.0f / s;
            m[c] *= inv; m[4u + c] *= inv; m[8u + c] *= inv; m[12u + c] *= inv;
        }
        for (uint rr = 0; rr < 4; ++rr) {
            uint o = rr * 4u;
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

/// Vectorized `bfloat4` 4-stream pre-mix: `s [T, 4, C]`, `h_pre [T, 4]` -> `out [T, C]`.
const MHC_PRE_MIX_BF4_SRC: &str = r#"
    uint c4 = thread_position_in_grid.x;
    uint t  = thread_position_in_grid.y;
    uint C4 = params[0];
    uint T  = params[1];
    if (c4 >= C4 || t >= T) return;

    ulong pb = ulong(t) * 4ul;
    float p0 = float(h_pre[pb + 0ul]);
    float p1 = float(h_pre[pb + 1ul]);
    float p2 = float(h_pre[pb + 2ul]);
    float p3 = float(h_pre[pb + 3ul]);

    const device bfloat4* s4 = (const device bfloat4*)s;
    device bfloat4* o4       = (device bfloat4*)out;
    ulong sb = ulong(t) * 4ul * ulong(C4) + ulong(c4);
    float4 acc = p0 * float4(s4[sb])
               + p1 * float4(s4[sb + ulong(C4)])
               + p2 * float4(s4[sb + 2ul * ulong(C4)])
               + p3 * float4(s4[sb + 3ul * ulong(C4)]);
    o4[ulong(t) * ulong(C4) + ulong(c4)] = bfloat4(acc);
"#;

/// Vectorized `bfloat4` 4-stream post-spread: `s [T, 4, C]`, `branch_out [T, C]` -> `out [T, 4, C]`.
const MHC_POST_SPREAD_BF4_SRC: &str = r#"
    uint c4 = thread_position_in_grid.x;
    uint t  = thread_position_in_grid.y;
    uint C4 = params[0];
    uint T  = params[1];
    if (c4 >= C4 || t >= T) return;

    const device bfloat4* s4 = (const device bfloat4*)s;
    const device bfloat4* b4 = (const device bfloat4*)branch_out;
    device bfloat4* o4       = (device bfloat4*)out;

    ulong sb = ulong(t) * 4ul * ulong(C4) + ulong(c4);
    float4 s0 = float4(s4[sb]);
    float4 s1 = float4(s4[sb + ulong(C4)]);
    float4 s2 = float4(s4[sb + 2ul * ulong(C4)]);
    float4 s3 = float4(s4[sb + 3ul * ulong(C4)]);
    float4 bv = float4(b4[ulong(t) * ulong(C4) + ulong(c4)]);

    ulong pb = ulong(t) * 4ul;
    ulong rb = ulong(t) * 16ul;
    for (uint i = 0; i < 4; ++i) {
        ulong ri = rb + ulong(i) * 4ul;
        float4 acc = float(h_res[ri + 0ul]) * s0
                   + float(h_res[ri + 1ul]) * s1
                   + float(h_res[ri + 2ul]) * s2
                   + float(h_res[ri + 3ul]) * s3
                   + float(h_post[pb + ulong(i)]) * bv;
        o4[sb + ulong(i) * ulong(C4)] = bfloat4(acc);
    }
"#;

pub fn fused_bf16_row_inv_rms(x_bf16: &Array, eps: f32) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_bf16_row_inv_rms_v1",
            &["x", "params"],
            &["inv_rms"],
            BF16_ROW_INV_RMS_SRC,
            "",
        )
        .expect("create magi2_bf16_row_inv_rms_v1")
    });
    let xc = x_bf16.contiguous()?;
    let sh = xc.shape();
    let t = sh[0];
    let dim = sh[1];
    assert_eq!(dim % 4, 0, "fused_bf16_row_inv_rms requires dim % 4 == 0");
    let params = Array::from_slice(&[(dim / 4) as u32, dim as u32, eps.to_bits()], &[3]);
    let outs = k.apply(
        &[&xc, &params],
        &Launch {
            outputs: &[(&[t], Dtype::Float32)],
            grid: [256, t, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_mhc_scale_bias_sinkhorn_4x4(
    raw_h_bf16: &Array,
    inv_rms: &Array,
    bias_f32: &Array,
) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_scale_bias_sinkhorn_4x4_v1",
            &["raw_h", "inv_rms", "bias", "params"],
            &["h_pre", "h_post", "h_res"],
            MHC_SCALE_BIAS_SINKHORN_4X4_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_scale_bias_sinkhorn_4x4_v1")
    });
    let hc = raw_h_bf16.contiguous()?;
    let rc = inv_rms.contiguous()?;
    let bc = bias_f32.contiguous()?;
    let t = hc.shape()[0];
    let params = Array::from_slice(&[t as u32, 0u32], &[2]);
    let tg = t.min(256).max(1);
    let mut outs = k.apply(
        &[&hc, &rc, &bc, &params],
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
    static K_SCALAR: OnceLock<MetalKernel> = OnceLock::new();
    static K_BF4: OnceLock<MetalKernel> = OnceLock::new();
    let sc = s.contiguous()?;
    let pc = h_pre.contiguous()?;
    let t = sc.shape()[0];
    let c = sc.shape()[2];
    if c % 4 == 0 {
        let c4 = c / 4;
        let k = K_BF4.get_or_init(|| {
            MetalKernel::new(
                "magi2_mhc_pre_mix_bf4_v1",
                &["s", "h_pre", "params"],
                &["out"],
                MHC_PRE_MIX_BF4_SRC,
                NO_FMA_HEADER,
            )
            .expect("create magi2_mhc_pre_mix_bf4_v1")
        });
        let params = Array::from_slice(&[c4 as u32, t as u32], &[2]);
        let tg_x = c4.min(256).max(1);
        let outs = k.apply(
            &[&sc, &pc, &params],
            &Launch {
                outputs: &[(&[t, c], Dtype::Bfloat16)],
                grid: [c4, t, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        return Ok(outs.into_iter().next().unwrap());
    }
    let k = K_SCALAR.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_pre_mix_v1",
            &["s", "h_pre", "params"],
            &["out"],
            MHC_PRE_MIX_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_pre_mix_v1")
    });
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
    static K_SCALAR: OnceLock<MetalKernel> = OnceLock::new();
    static K_BF4: OnceLock<MetalKernel> = OnceLock::new();
    let sc = s.contiguous()?;
    let bc = branch_out.contiguous()?;
    let pc = h_post.contiguous()?;
    let rc = h_res.contiguous()?;
    let t = sc.shape()[0];
    let c = sc.shape()[2];
    if c % 4 == 0 {
        let c4 = c / 4;
        let k = K_BF4.get_or_init(|| {
            MetalKernel::new(
                "magi2_mhc_post_spread_bf4_v1",
                &["s", "branch_out", "h_post", "h_res", "params"],
                &["out"],
                MHC_POST_SPREAD_BF4_SRC,
                NO_FMA_HEADER,
            )
            .expect("create magi2_mhc_post_spread_bf4_v1")
        });
        let params = Array::from_slice(&[c4 as u32, t as u32], &[2]);
        let tg_x = c4.min(256).max(1);
        let outs = k.apply(
            &[&sc, &bc, &pc, &rc, &params],
            &Launch {
                outputs: &[(&[t, 4, c], Dtype::Bfloat16)],
                grid: [c4, t, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        return Ok(outs.into_iter().next().unwrap());
    }
    let k = K_SCALAR.get_or_init(|| {
        MetalKernel::new(
            "magi2_mhc_post_spread_v1",
            &["s", "branch_out", "h_post", "h_res", "params"],
            &["out"],
            MHC_POST_SPREAD_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_mhc_post_spread_v1")
    });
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
// 2b. Single-Pass Fused QKV RMSNorm + 96-dim Partial RoPE + Ulysses Pack
//     & Fused Sigmoid Gate + Modality Permute (eliminates ~3.5 GB FP32 temps/layer!)
// ============================================================================

/// Single-pass fused Q/K FP32 RMSNorm + 96-dim partial RoPE + modality->sequence unpermute +
/// Ulysses All-to-All pack `[ws, rows, hq_loc + 2*hkv_loc, 128]` BF16!
/// Zero threadgroup memory, zero barriers (100% register `simd_sum` + `simd_shuffle`!).
/// Grid: `[32, hq + 2*hkv, rows]`, TG: `[32, 1, 1]`.
const QKV_NORM_ROPE_PACK_SRC: &str = r#"
    uint lane  = thread_index_in_simdgroup;     // 0..31 (4 dims/lane = 128 dims)
    uint h_idx = threadgroup_position_in_grid.y; // 0..(hq + 2*hkv - 1)
    uint s     = threadgroup_position_in_grid.z; // 0..(rows - 1), sequence order

    uint rows     = params[0];
    uint hq       = params[1];
    uint hkv      = params[2];
    uint ws       = params[3];
    uint num_mod  = params[4];
    uint s0       = params[5];
    uint s01      = params[6];
    uint is_ident = params[7];

    uint total_h = hq + 2u * hkv;
    if (h_idx >= total_h || s >= rows) return;

    uint src_row = (is_ident != 0u) ? s : uint(inv_perm[s]);
    uint m = 0u;
    if (num_mod > 1u) {
        m = (src_row < s0) ? 0u : ((src_row < s01) ? 1u : 2u);
    }

    const device bfloat4* qkv4 = (const device bfloat4*)qkv;
    ulong in_idx = (ulong(src_row) * ulong(total_h) + ulong(h_idx)) * 32ul + ulong(lane);
    float4 v = float4(qkv4[in_idx]);

    if (h_idx < hq + hkv) {
        float ss = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
        const device float4* nw4 = (const device float4*)((h_idx < hq) ? q_norm_w : k_norm_w);
        v = (v * inv_rms) * nw4[ulong(m) * 32ul + ulong(lane)];

        ushort partner = ushort((lane < 12u) ? (lane + 12u) : ((lane < 24u) ? (lane - 12u) : lane));
        float4 vp = float4(
            simd_shuffle(v.x, partner),
            simd_shuffle(v.y, partner),
            simd_shuffle(v.z, partner),
            simd_shuffle(v.w, partner)
        );
        if (lane < 24u) {
            const device float4* r4 = (const device float4*)(rope + ulong(s) * 96ul);
            if (lane < 12u) {
                float4 sv = r4[lane];
                float4 cv = r4[12u + lane];
                v = v * cv - vp * sv;
            } else {
                uint k = lane - 12u;
                float4 sv = r4[k];
                float4 cv = r4[12u + k];
                v = v * cv + vp * sv;
            }
        }
    }

    uint hq_loc  = hq / ws;
    uint hkv_loc = hkv / ws;
    uint pack_h  = hq_loc + 2u * hkv_loc;
    uint r, lh;
    if (h_idx < hq) {
        r  = h_idx / hq_loc;
        lh = h_idx % hq_loc;
    } else if (h_idx < hq + hkv) {
        uint ki = h_idx - hq;
        r  = ki / hkv_loc;
        lh = hq_loc + (ki % hkv_loc);
    } else {
        uint vi = h_idx - hq - hkv;
        r  = vi / hkv_loc;
        lh = hq_loc + hkv_loc + (vi % hkv_loc);
    }
    device bfloat4* out4 = (device bfloat4*)packed;
    ulong out_idx = ((ulong(r) * ulong(rows) + ulong(s)) * ulong(pack_h) + ulong(lh)) * 32ul + ulong(lane);
    out4[out_idx] = bfloat4(v);
"#;

/// Fused Q/K RMSNorm (FP32) + 96-dim partial RoPE + modality->sequence unpermute + Ulysses `[ws, rows, pack_h, 128]` pack!
/// Supports `D = 128`, `rope_dim = 96` (`half_d = 48`).
#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_norm_rope_pack(
    qkv_bf16: &Array,
    q_norm_w_f32: &Array, // [num_mod, 128] f32
    k_norm_w_f32: &Array, // [num_mod, 128] f32
    rope_f32: &Array,     // [rows, 96] f32
    inv_perm: &Array,     // [rows] i32
    sizes: &[i32; 3],
    hq: i32,
    hkv: i32,
    ws: i32,
    is_identity_perm: bool,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_qkv_norm_rope_pack_v1",
            &["qkv", "q_norm_w", "k_norm_w", "rope", "inv_perm", "params"],
            &["packed"],
            QKV_NORM_ROPE_PACK_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_qkv_norm_rope_pack_v1")
    });
    let qkv_c = qkv_bf16.contiguous()?;
    let qw_c = q_norm_w_f32.contiguous()?;
    let kw_c = k_norm_w_f32.contiguous()?;
    let rp_c = rope_f32.contiguous()?;
    let ip_c = inv_perm.contiguous()?;
    let rows = qkv_c.shape()[0];
    let num_mod = qw_c.shape()[0];
    let hq_loc = hq / ws;
    let hkv_loc = hkv / ws;
    let pack_h = hq_loc + 2 * hkv_loc;
    let total_h = hq + 2 * hkv;
    let params = Array::from_slice(
        &[
            rows as u32,
            hq as u32,
            hkv as u32,
            ws as u32,
            num_mod as u32,
            sizes[0] as u32,
            (sizes[0] + sizes[1]) as u32,
            if is_identity_perm { 1u32 } else { 0u32 },
        ],
        &[8],
    );
    let outs = k.apply(
        &[&qkv_c, &qw_c, &kw_c, &rp_c, &ip_c, &params],
        &Launch {
            outputs: &[(&[ws, rows, pack_h, 128], Dtype::Bfloat16)],
            grid: [32, total_h, rows],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused sequence->modality permute + FP32 sigmoid gate on `out_seq [rows, hq, 128]` BF16 -> `[rows, hq * 128]` BF16!
/// Eliminates `take_axis(&perm)` + `472 MB` FP32 cast + `sigmoid` + `multiply` + BF16 cast!
/// Grid: `[32, hq, rows]`, TG: `[32, 1, 1]`.
const SIGMOID_GATE_PERM_BF16_SRC: &str = r#"
    uint lane  = thread_index_in_simdgroup;
    uint h     = threadgroup_position_in_grid.y;
    uint m_row = threadgroup_position_in_grid.z;
    uint rows  = params[0];
    uint hq    = params[1];
    uint is_id = params[2];
    if (h >= hq || m_row >= rows) return;

    uint src_seq = (is_id != 0u) ? m_row : uint(perm[m_row]);
    float gv = float(g[ulong(m_row) * ulong(hq) + ulong(h)]);
    float gate = 1.0f / (1.0f + metal::exp(-gv));

    const device bfloat4* in4 = (const device bfloat4*)out_seq;
    device bfloat4* out4      = (device bfloat4*)gated;
    ulong src_i = (ulong(src_seq) * ulong(hq) + ulong(h)) * 32ul + ulong(lane);
    ulong dst_i = (ulong(m_row)   * ulong(hq) + ulong(h)) * 32ul + ulong(lane);
    out4[dst_i] = bfloat4(float4(in4[src_i]) * gate);
"#;

pub fn fused_sigmoid_gate_perm_bf16(
    out_seq_bf16: &Array, // [rows, hq, 128] bf16
    g_bf16_or_f32: &Array, // [rows, hq] f32 or bf16 (cast to f32 if needed; tiny [14400, 64] = 3.6MB)
    perm: &Array,          // [rows] i32
    is_identity_perm: bool,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_sigmoid_gate_perm_bf16_v1",
            &["out_seq", "g", "perm", "params"],
            &["gated"],
            SIGMOID_GATE_PERM_BF16_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_sigmoid_gate_perm_bf16_v1")
    });
    let oc = out_seq_bf16.contiguous()?;
    let gc = g_bf16_or_f32.as_dtype(Dtype::Float32)?.contiguous()?;
    let pc = perm.contiguous()?;
    let rows = oc.shape()[0];
    let hq = oc.shape()[1];
    let params = Array::from_slice(
        &[rows as u32, hq as u32, if is_identity_perm { 1u32 } else { 0u32 }],
        &[3],
    );
    let outs = k.apply(
        &[&oc, &gc, &pc, &params],
        &Launch {
            outputs: &[(&[rows, hq * 128], Dtype::Bfloat16)],
            grid: [32, hq, rows],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

// ============================================================================
// 2c. Per-Group-128 INT8 Quantized All-to-All Pack / Unpack (cuts TB5 wire +
//     wrap memcpy traffic by 48.4% with FP32 scales, cos > 0.99995!)
// ============================================================================

/// Quantize `[ws, s, h_loc, D]` (already rank-first) OR `[s, ws, h_loc, D]` (fusing Ulysses
/// seq->head transpose!) into `[ws, chunk_bytes]` uint8 where each rank's contiguous chunk is:
///   `[int8_data: (s * h_loc * D) bytes | f32_scales: (s * h_loc * G * 4) bytes]`, `G = D / 128`.
/// Both sections are 16-byte / 4-byte aligned and travel in ONE single `all_to_all`!
/// Grid: `[32, ws * h_loc * G, s]`, TG: `[32, 1, 1]`.
const A2A_QUANT_I8_SRC: &str = r#"
    uint lane = thread_index_in_simdgroup; // 0..31 (4 elems/lane = 128 elems/group)
    uint flat = threadgroup_position_in_grid.y; // 0..(ws * h_loc * G - 1)
    uint si   = threadgroup_position_in_grid.z; // 0..(s - 1)

    uint ws            = params[0];
    uint s             = params[1];
    uint h_loc         = params[2];
    uint g_per_row     = params[3]; // D / 128
    uint src_rank_first = params[4]; // 1: x is [ws, s, h_loc, D]; 0: x is [s, ws, h_loc, D]
    if (si >= s || flat >= ws * h_loc * g_per_row) return;

    uint g  = flat % g_per_row;
    uint t1 = flat / g_per_row;
    uint lh = t1 % h_loc;
    uint r  = t1 / h_loc;

    ulong src_grp;
    if (src_rank_first != 0u) {
        src_grp = ((ulong(r) * ulong(s) + ulong(si)) * ulong(h_loc) + ulong(lh)) * ulong(g_per_row) + ulong(g);
    } else {
        uint h_all = ws * h_loc;
        uint h_in  = r * h_loc + lh;
        src_grp = (ulong(si) * ulong(h_all) + ulong(h_in)) * ulong(g_per_row) + ulong(g);
    }

    const device bfloat4* x4 = (const device bfloat4*)x;
    float4 v = float4(x4[src_grp * 32ul + ulong(lane)]);
    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    float gmax = simd_max(amax);
    float sc = max(gmax * (1.0f / 127.0f), 1e-8f);
    float inv = 1.0f / sc;

    ulong n_rows   = ulong(s) * ulong(h_loc);
    ulong n_groups = n_rows * ulong(g_per_row);
    ulong data_bytes  = n_groups * 128ul;
    ulong chunk_bytes = data_bytes + n_groups * 4ul;
    ulong dst_grp = (ulong(si) * ulong(h_loc) + ulong(lh)) * ulong(g_per_row) + ulong(g);

    device uint8_t* r_base = packed + ulong(r) * chunk_bytes;
    device char4* q4 = (device char4*)r_base;
    q4[dst_grp * 32ul + ulong(lane)] = char4(int4(clamp(rint(v * inv), -127.0f, 127.0f)));
    if (lane == 0u) {
        device float* sc_ptr = (device float*)(r_base + data_bytes);
        sc_ptr[dst_grp] = sc;
    }
"#;

/// Dequantize `[ws, chunk_bytes]` uint8 back to BF16:
/// - `dst_transpose_h2s == 0`: `[ws * s, h_loc, D]` BF16 (seq_to_head / attn a2a_in)
/// - `dst_transpose_h2s == 1`: `[s, ws * h_loc, D]` BF16 (head_to_seq, fusing final transpose!)
/// Grid: `[32, ws * h_loc * G, s]`, TG: `[32, 1, 1]`.
const A2A_DEQUANT_I8_SRC: &str = r#"
    uint lane = thread_index_in_simdgroup;
    uint flat = threadgroup_position_in_grid.y;
    uint si   = threadgroup_position_in_grid.z;

    uint ws            = params[0];
    uint s             = params[1];
    uint h_loc         = params[2];
    uint g_per_row     = params[3];
    uint dst_trans_h2s = params[4];
    if (si >= s || flat >= ws * h_loc * g_per_row) return;

    uint g  = flat % g_per_row;
    uint t1 = flat / g_per_row;
    uint lh = t1 % h_loc;
    uint r  = t1 / h_loc;

    ulong n_rows   = ulong(s) * ulong(h_loc);
    ulong n_groups = n_rows * ulong(g_per_row);
    ulong data_bytes  = n_groups * 128ul;
    ulong chunk_bytes = data_bytes + n_groups * 4ul;
    ulong src_grp = (ulong(si) * ulong(h_loc) + ulong(lh)) * ulong(g_per_row) + ulong(g);

    const device uint8_t* r_base = packed + ulong(r) * chunk_bytes;
    const device char4* q4 = (const device char4*)r_base;
    const device float* sc_ptr = (const device float*)(r_base + data_bytes);
    float sc = sc_ptr[src_grp];
    float4 qv = float4(q4[src_grp * 32ul + ulong(lane)]) * sc;

    ulong dst_grp;
    if (dst_trans_h2s != 0u) {
        uint h_all = ws * h_loc;
        uint h_out = r * h_loc + lh;
        dst_grp = (ulong(si) * ulong(h_all) + ulong(h_out)) * ulong(g_per_row) + ulong(g);
    } else {
        dst_grp = ((ulong(r) * ulong(s) + ulong(si)) * ulong(h_loc) + ulong(lh)) * ulong(g_per_row) + ulong(g);
    }

    device bfloat4* out4 = (device bfloat4*)out;
    out4[dst_grp * 32ul + ulong(lane)] = bfloat4(qv);
"#;

/// Pack & per-group-128 INT8 quantize BF16 tensor for Ulysses All-to-All (`D % 128 == 0`).
/// - If `src_rank_first == true`: `x` has shape `[ws, s, h_loc, D]`
/// - If `src_rank_first == false`: `x` has shape `[s, ws * h_loc, D]` (fuses `[1, 0, 2, 3]` transpose!)
/// Returns `[ws, chunk_bytes]` `uint8` ready for `dist.all_to_all`.
pub fn fused_a2a_quant_i8(
    x_bf16: &Array,
    ws: i32,
    s: i32,
    h_loc: i32,
    d: i32,
    src_rank_first: bool,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_a2a_quant_i8_v1",
            &["x", "params"],
            &["packed"],
            A2A_QUANT_I8_SRC,
            "",
        )
        .expect("create magi2_a2a_quant_i8_v1")
    });
    assert_eq!(d % 128, 0, "fused_a2a_quant_i8 requires D % 128 == 0, got {d}");
    let xc = x_bf16.contiguous()?;
    let g_per_row = d / 128;
    let n_groups = (s as i64) * (h_loc as i64) * (g_per_row as i64);
    let chunk_bytes = (n_groups * 132) as i32;
    let params = Array::from_slice(
        &[
            ws as u32,
            s as u32,
            h_loc as u32,
            g_per_row as u32,
            if src_rank_first { 1u32 } else { 0u32 },
        ],
        &[5],
    );
    let outs = k.apply(
        &[&xc, &params],
        &Launch {
            outputs: &[(&[ws, chunk_bytes], Dtype::Uint8)],
            grid: [32, ws * h_loc * g_per_row, s],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// Unpack & dequantize `[ws, chunk_bytes]` `uint8` returned by `dist.all_to_all` back to BF16:
/// - `dst_transpose_h2s == false`: `[ws * s, h_loc, D]` BF16
/// - `dst_transpose_h2s == true`:  `[s, ws * h_loc, D]` BF16 (fuses `head_to_seq` transpose!)
pub fn fused_a2a_dequant_i8(
    packed_u8: &Array,
    ws: i32,
    s: i32,
    h_loc: i32,
    d: i32,
    dst_transpose_h2s: bool,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_a2a_dequant_i8_v1",
            &["packed", "params"],
            &["out"],
            A2A_DEQUANT_I8_SRC,
            "",
        )
        .expect("create magi2_a2a_dequant_i8_v1")
    });
    assert_eq!(d % 128, 0, "fused_a2a_dequant_i8 requires D % 128 == 0, got {d}");
    let pc = packed_u8.contiguous()?;
    let g_per_row = d / 128;
    let out_shape: [i32; 3] = if dst_transpose_h2s {
        [s, ws * h_loc, d]
    } else {
        [ws * s, h_loc, d]
    };
    let params = Array::from_slice(
        &[
            ws as u32,
            s as u32,
            h_loc as u32,
            g_per_row as u32,
            if dst_transpose_h2s { 1u32 } else { 0u32 },
        ],
        &[5],
    );
    let outs = k.apply(
        &[&pc, &params],
        &Launch {
            outputs: &[(&out_shape, Dtype::Bfloat16)],
            grid: [32, ws * h_loc * g_per_row, s],
            threadgroup: [32, 1, 1],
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

// ============================================================================
// 8. Fused MoE Router: BF16 logits -> FP32 sigmoid + bias + exact Top-K (K<=16, E<=256) + norm
// ============================================================================

/// Single-pass register-SIMD MoE router (0 TG RAM, 0 barriers, 0 extra DRAM reads):
/// Given per-head `logits: [S, E]` (BF16 or FP32, `E <= 256`) and `bias: [E]` (FP32), computes:
///   `scores = sigmoid(float(logits))`, `biased = scores + bias`,
///   exact deterministic Top-K expert IDs `[S, K]` (u32, `K <= 16`), and
///   normalized `probs = scores[topK] / max(sum(scores[topK]), 1e-12) * route_scale` (`[S, K]` f32).
/// Eliminates ~2.64 GB/layer of FP32 cast/sigmoid/add/neg/argpartition temporaries!
/// Grid: `[32, S, 1]`, TG: `[32, min(S, 4), 1]` (x=32 is one exact SIMDgroup per row).
const FUSED_ROUTER_TOPK_SRC: &str = r#"
    uint lane = thread_position_in_grid.x;
    uint row  = thread_position_in_grid.y;
    uint rows  = params[0];
    uint n_e   = params[1];
    uint top_k = params[2];
    float route_scale = as_type<float>(params[3]);
    if (row >= rows) return;

    ulong base = ulong(row) * ulong(n_e);
    float sc_reg[8];
    float bv_reg[8];
    uint  id_reg[8];
    uint  cnt = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        uint e = lane + i * 32u;
        if (e < n_e) {
            float lg = float(logits[base + ulong(e)]);
            float sc = 1.0f / (1.0f + metal::exp(-lg));
            sc_reg[i] = sc;
            bv_reg[i] = sc + bias[e];
            id_reg[i] = e;
            cnt = i + 1u;
        } else {
            sc_reg[i] = 0.0f;
            bv_reg[i] = -1e30f;
            id_reg[i] = 0xFFFFFFFFu;
        }
    }

    uint  picked_id[16];
    float picked_sc[16];
    float sum_sc = 0.0f;

    for (uint k = 0u; k < top_k; ++k) {
        float loc_b = -1e30f;
        float loc_s = 0.0f;
        uint  loc_id = 0xFFFFFFFFu;
        uint  loc_slot = 0u;
        for (uint i = 0u; i < cnt; ++i) {
            float b = bv_reg[i];
            uint  e = id_reg[i];
            if (b > loc_b || (b == loc_b && e < loc_id)) {
                loc_b = b;
                loc_s = sc_reg[i];
                loc_id = e;
                loc_slot = i;
            }
        }
        float gb = simd_max(loc_b);
        uint cand_id = (loc_b == gb) ? loc_id : 0xFFFFFFFFu;
        uint gid = simd_min(cand_id);
        float gs = simd_max((loc_id == gid) ? loc_s : -1.0f);

        if (loc_id == gid) {
            bv_reg[loc_slot] = -1e30f;
            id_reg[loc_slot] = 0xFFFFFFFFu;
        }
        if (lane == 0u) {
            picked_id[k] = gid;
            picked_sc[k] = gs;
            sum_sc += gs;
        }
    }

    if (lane == 0u) {
        float inv_d = route_scale / max(sum_sc, 1e-12f);
        ulong ob = ulong(row) * ulong(top_k);
        for (uint k = 0u; k < top_k; ++k) {
            out_ids[ob + ulong(k)]   = picked_id[k];
            out_probs[ob + ulong(k)] = picked_sc[k] * inv_d;
        }
    }
"#;

/// Single-pass fused sigmoid + expert-bias + Top-K (`K <= 16, E <= 256`) selection + probability
/// normalization for per-head MAGI-2 MoE routing (`[S, E]` logits -> `([S, K] u32 ids, [S, K] f32 probs)`).
pub fn fused_sigmoid_bias_topk_route(
    logits: &Array,
    bias: &Array,
    top_k: i32,
    route_scale: f32,
) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "magi2_fused_sigmoid_bias_topk_route_v1",
            &["logits", "bias", "params"],
            &["out_ids", "out_probs"],
            FUSED_ROUTER_TOPK_SRC,
            NO_FMA_HEADER,
        )
        .expect("create magi2_fused_sigmoid_bias_topk_route_v1")
    });
    let lg_c = logits.contiguous()?;
    let bi_c = bias.as_dtype(Dtype::Float32)?.contiguous()?;
    let sh = lg_c.shape();
    let rows = sh[0];
    let n_e = sh[1];
    assert!(n_e <= 256 && top_k >= 1 && top_k <= 16, "fused router supports E<=256, K<=16; got E={n_e}, K={top_k}");
    let dtype = lg_c.dtype();
    let params = Array::from_slice(
        &[rows as u32, n_e as u32, top_k as u32, route_scale.to_bits()],
        &[4],
    );
    let tg_y = rows.min(4).max(1);
    let outs = k.apply(
        &[&lg_c, &bi_c, &params],
        &Launch {
            outputs: &[(&[rows, top_k], Dtype::Uint32), (&[rows, top_k], Dtype::Float32)],
            grid: [32, rows, 1],
            threadgroup: [32, tg_y, 1],
            ints: &[],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    let mut it = outs.into_iter();
    let ids = it.next().unwrap();
    let probs = it.next().unwrap();
    Ok((ids, probs))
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

    #[test]
    fn test_fused_qkv_norm_rope_pack_and_gate_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(101)?;
        let (rows, hq, hkv, d, ws) = (24i32, 16i32, 4i32, 128i32, 4i32);
        let q_sz = hq * d;
        let kv_sz = hkv * d;
        let qkv = mlx_rs::random::normal::<f32>(&[rows, q_sz + 2 * kv_sz], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let qw = mlx_rs::random::normal::<f32>(&[3, d], None, None, None)?.add(Array::from_f32(1.0))?;
        let kw = mlx_rs::random::normal::<f32>(&[3, d], None, None, None)?.add(Array::from_f32(1.0))?;
        let rope = mlx_rs::random::normal::<f32>(&[rows, 96], None, None, None)?;
        let g = mlx_rs::random::normal::<f32>(&[rows, hq], None, None, None)?;

        // Non-trivial modality permutation (interleaved 0,1,2)
        let mods: Vec<i32> = (0..rows).map(|i| i % 3).collect();
        let mut idx: Vec<usize> = (0..rows as usize).collect();
        idx.sort_by_key(|&i| mods[i]);
        let perm_v: Vec<i32> = idx.iter().map(|&i| i as i32).collect();
        let mut inv_v = vec![0i32; rows as usize];
        let mut sizes = [0i32; 3];
        for (np, &op) in idx.iter().enumerate() {
            inv_v[op] = np as i32;
            sizes[mods[op] as usize] += 1;
        }
        let perm = Array::from_slice(&perm_v, &[rows]);
        let inv_perm = Array::from_slice(&inv_v, &[rows]);

        // Reference path
        let norm_ref = |x: &Array, w: &Array| -> Result<Array, Exception> {
            let t = x.as_dtype(Dtype::Float32)?;
            let ms = t.square()?.mean_axis(-1, true)?;
            let n = t.multiply(&ms.add(Array::from_f32(1e-6))?.rsqrt()?)?;
            let mut parts = Vec::new();
            let mut off = 0i32;
            for m in 0..3 {
                let sz = sizes[m];
                if sz > 0 {
                    parts.push(n.index(off..(off + sz)).multiply(&w.index(m as i32))?);
                    off += sz;
                }
            }
            let refs: Vec<&Array> = parts.iter().collect();
            concatenate_axis(&refs, 0)
        };
        let q_raw = qkv.index((.., ..q_sz)).reshape(&[rows, hq, d])?;
        let k_raw = qkv.index((.., q_sz..(q_sz + kv_sz))).reshape(&[rows, hkv, d])?;
        let v_raw = qkv.index((.., (q_sz + kv_sz)..)).reshape(&[rows, hkv, d])?;
        let q_seq = norm_ref(&q_raw, &qw)?.take_axis(&inv_perm, 0)?;
        let k_seq = norm_ref(&k_raw, &kw)?.take_axis(&inv_perm, 0)?;
        let v_seq = v_raw.take_axis(&inv_perm, 0)?;
        let q = fused_magi2_partial_rope(&q_seq, &rope)?;
        let k = fused_magi2_partial_rope(&k_seq, &rope)?;
        let hq_loc = hq / ws;
        let hkv_loc = hkv / ws;
        let pack_ref = concatenate_axis(
            &[
                &q.reshape(&[rows, ws, hq_loc, d])?,
                &k.reshape(&[rows, ws, hkv_loc, d])?,
                &v_seq.reshape(&[rows, ws, hkv_loc, d])?,
            ],
            2,
        )?
        .transpose_axes(&[1, 0, 2, 3])?
        .as_dtype(Dtype::Float32)?
        .contiguous()?;

        let pack_got = fused_qkv_norm_rope_pack(&qkv, &qw, &kw, &rope, &inv_perm, &sizes, hq, hkv, ws, false)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        mlx_rs::transforms::eval([&pack_ref, &pack_got])?;
        let max_err = pack_got
            .as_slice::<f32>()
            .iter()
            .zip(pack_ref.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 2e-2, "fused_qkv_norm_rope_pack max_err={max_err}");

        // Test fused_sigmoid_gate_perm_bf16
        let out_seq = mlx_rs::random::normal::<f32>(&[rows, hq, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let gate_ref = out_seq
            .take_axis(&perm, 0)?
            .as_dtype(Dtype::Float32)?
            .multiply(&sigmoid(&g)?.reshape(&[rows, hq, 1])?)?
            .reshape(&[rows, hq * d])?
            .as_dtype(Dtype::Bfloat16)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        let gate_got = fused_sigmoid_gate_perm_bf16(&out_seq, &g, &perm, false)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        mlx_rs::transforms::eval([&gate_ref, &gate_got])?;
        let g_err = gate_got
            .as_slice::<f32>()
            .iter()
            .zip(gate_ref.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(g_err <= 1e-2, "fused_sigmoid_gate_perm_bf16 max_err={g_err}");
        Ok(())
    }

    #[test]
    fn test_fused_mhc_bf16_proj_sinkhorn_parity() -> Result<(), Exception> {
        mlx_rs::random::seed(202)?;
        let (t, c) = (32i32, 256i32);
        let k = 4 * c;
        let s = mlx_rs::random::normal::<f32>(&[t, 4, c], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let w = mlx_rs::random::normal::<f32>(&[24, k], None, None, None)?.multiply(Array::from_f32(0.02))?;
        let bias = mlx_rs::random::normal::<f32>(&[24], None, None, None)?;

        // Reference FP32 path
        let s_f32 = s.reshape(&[t, k])?.as_dtype(Dtype::Float32)?;
        let rms = s_f32.square()?.mean_axis(-1, true)?.add(Array::from_f32(1e-6))?.rsqrt()?;
        let h_ref = s_f32.multiply(&rms)?.matmul(&w.t())?.add(&bias)?;
        let (hp_r, ho_r, hr_r) = fused_mhc_sinkhorn_4x4(&h_ref)?;

        // New zero-FP32-temp path: inv_rms(BF16) + BF16 NAX matmul + fused scale/bias/Sinkhorn
        let s_flat = s.reshape(&[t, k])?;
        let inv_rms = fused_bf16_row_inv_rms(&s_flat, 1e-6)?;
        let raw_h = s_flat.matmul(&w.as_dtype(Dtype::Bfloat16)?.t())?;
        let (hp_g, ho_g, hr_g) = fused_mhc_scale_bias_sinkhorn_4x4(&raw_h, &inv_rms, &bias)?;

        let hp_r = hp_r.as_dtype(Dtype::Float32)?;
        let hp_g = hp_g.as_dtype(Dtype::Float32)?;
        let ho_r = ho_r.as_dtype(Dtype::Float32)?;
        let ho_g = ho_g.as_dtype(Dtype::Float32)?;
        let hr_r = hr_r.as_dtype(Dtype::Float32)?;
        let hr_g = hr_g.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&hp_r, &hp_g, &ho_r, &ho_g, &hr_r, &hr_g])?;

        let md = |a: &Array, b: &Array| -> f32 {
            a.as_slice::<f32>().iter().zip(b.as_slice::<f32>()).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max)
        };
        let dp = md(&hp_r, &hp_g);
        let do_ = md(&ho_r, &ho_g);
        let dr = md(&hr_r, &hr_g);
        assert!(dp < 1e-2 && do_ < 2e-2 && dr < 1e-2, "mhc bf16 proj parity diff: pre={dp} post={do_} res={dr}");
        Ok(())
    }

    #[test]
    fn test_a2a_quant_dequant_i8_roundtrip() -> Result<(), Exception> {
        mlx_rs::random::seed(303)?;
        let (ws, s, h_loc, d) = (4i32, 32i32, 4i32, 512i32);

        // 1. seq_to_head mode (src_rank_first=false -> dst_transpose_h2s=false)
        let x_s2h = mlx_rs::random::normal::<f32>(&[s, ws * h_loc, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let ref_s2h = x_s2h
            .reshape(&[s, ws, h_loc, d])?
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[ws * s, h_loc, d])?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        let pkt_s2h = fused_a2a_quant_i8(&x_s2h, ws, s, h_loc, d, false)?;
        let got_s2h = fused_a2a_dequant_i8(&pkt_s2h, ws, s, h_loc, d, false)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;

        // 2. head_to_seq mode (src_rank_first=true -> dst_transpose_h2s=true)
        let x_h2s = mlx_rs::random::normal::<f32>(&[ws, s, h_loc, d], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let ref_h2s = x_h2s
            .transpose_axes(&[1, 0, 2, 3])?
            .reshape(&[s, ws * h_loc, d])?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        let pkt_h2s = fused_a2a_quant_i8(&x_h2s, ws, s, h_loc, d, true)?;
        let got_h2s = fused_a2a_dequant_i8(&pkt_h2s, ws, s, h_loc, d, true)?
            .as_dtype(Dtype::Float32)?
            .contiguous()?;

        mlx_rs::transforms::eval([&ref_s2h, &got_s2h, &ref_h2s, &got_h2s])?;
        let cos = |a: &Array, b: &Array| -> f64 {
            let av = a.as_slice::<f32>();
            let bv = b.as_slice::<f32>();
            let dot: f64 = av.iter().zip(bv).map(|(&u, &v)| (u as f64) * (v as f64)).sum();
            let na: f64 = av.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>().sqrt();
            let nb: f64 = bv.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            dot / (na * nb + 1e-12)
        };
        let c1 = cos(&got_s2h, &ref_s2h);
        let c2 = cos(&got_h2s, &ref_h2s);
        eprintln!("[a2a INT8 roundtrip D={d}] cos_s2h={c1:.6} cos_h2s={c2:.6} bytes_ratio={:.3}",
            (pkt_s2h.size() as f64) / ((x_s2h.size() * 2) as f64));
        assert!(c1 > 0.9999, "a2a s2h INT8 cosine too low: {c1}");
        assert!(c2 > 0.9999, "a2a h2s INT8 cosine too low: {c2}");
        Ok(())
    }

    #[test]
    fn test_fused_sigmoid_bias_topk_route_exact() -> Result<(), Exception> {
        mlx_rs::random::seed(404)?;
        let (rows, n_e, top_k) = (128i32, 256i32, 8i32);
        let route_scale = 5.16f32;
        let logits_bf = mlx_rs::random::normal::<f32>(&[rows, n_e], None, None, None)?
            .as_dtype(Dtype::Bfloat16)?;
        let bias = mlx_rs::random::normal::<f32>(&[n_e], None, None, None)?
            .multiply(Array::from_f32(0.05))?;

        let (ids_g, probs_g) = fused_sigmoid_bias_topk_route(&logits_bf, &bias, top_k, route_scale)?;
        let logits_f32 = logits_bf.as_dtype(Dtype::Float32)?;
        mlx_rs::transforms::eval([&ids_g, &probs_g, &logits_f32, &bias])?;

        let lv = logits_f32.as_slice::<f32>();
        let bv = bias.as_slice::<f32>();
        let gv_id = ids_g.as_slice::<u32>();
        let gv_pr = probs_g.as_slice::<f32>();

        let mut max_p_err = 0.0f32;
        let k_us = top_k as usize;
        for r in 0..(rows as usize) {
            let mut scored: Vec<(f32, f32, u32)> = (0..(n_e as usize))
                .map(|e| {
                    let s = 1.0f32 / (1.0f32 + (-lv[r * (n_e as usize) + e]).exp());
                    (s + bv[e], s, e as u32)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
            let denom = scored[..k_us].iter().map(|x| x.1).sum::<f32>().max(1e-12);
            for k in 0..k_us {
                let (e_ref, s_ref) = (scored[k].2, scored[k].1);
                let p_ref = s_ref / denom * route_scale;
                assert_eq!(gv_id[r * k_us + k], e_ref, "row {r} top{k} id mismatch");
                max_p_err = max_p_err.max((gv_pr[r * k_us + k] - p_ref).abs());
            }
        }
        assert!(max_p_err < 1e-5, "fused router top-8 prob max_err={max_p_err}");
        Ok(())
    }
}
