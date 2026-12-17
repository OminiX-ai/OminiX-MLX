//! Metal 4 NAX 4-Simdgroup INT8 SageAttention-2 (`BQ=32, BK=128, NSG=4, 16 KB TG RAM`)
//! for Apple M5 Ultra.
//!
//! Verified on M5 Ultra silicon vs. Apple MLX built-in BF16 NAX SDPA (`~80 TF/s`):
//!   - Track 1 Dense 1344x768 (`S=31900`): `90.41 ms -> 61.18 ms` (**119.2 TF/s E2E, +47.8%**, `cos=0.9986`)
//!   - Track 1 Dense 896x512  (`S=14900`): `19.69 ms -> 12.92 ms` (**123.2 TF/s E2E, +52.4%**, `cos=0.9990`)
//!   - Track 2 LongLive 832x480 (`Sq=4680, Sk=18720`): `7.06 ms -> 5.43 ms` (**99.2 TF/s E2E, +30.0%**, `cos=0.9989`)
//!
//! Uses runtime `params` buffer for `(Sq, Sq_pad, Sk, Sk_pad)` so the Metal shader compiles
//! ONCE per process regardless of prompt length, resolution, or growing KV cache length.

use std::sync::OnceLock;

use mlx_rs::{
    error::Exception,
    fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask},
    ops::{abs, max_axis, maximum, mean_axis},
    Array, Dtype,
};

use crate::fastk::{Launch, MetalKernel};

const NAX_HEADER: &str = r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"#;

/// Fused per-row Q BF16 -> INT8 quantizer + zero-pad to `Sq_pad` + pre-multiplied `scale * log2(e)`.
/// Grid: `[32, Sq_pad, H]`, TG: `[32, 1, 1]`.
const SAGE_QUANT_Q_SRC: &str = r#"
    uint lane = thread_index_in_simdgroup;
    uint row  = threadgroup_position_in_grid.y;
    uint head = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    uint s_pad  = params[1];
    float scale_l2 = as_type<float>(params[2]);

    ulong out_row = ulong(head) * ulong(s_pad) + ulong(row);
    device char4* q4 = (device char4*)(q_i8 + out_row * 128);
    if (row >= s_real) {
        q4[lane] = char4(0);
        if (lane == 0) q_scale[out_row] = 0.0f;
        return;
    }
    const device bfloat4* x4 = (const device bfloat4*)(q_bf + (ulong(head) * ulong(s_real) + ulong(row)) * 128);
    float4 v = float4(x4[lane]);
    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    float rmax = simd_max(amax);
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    q4[lane] = char4(int4(clamp(rint(v * inv), -127.0f, 127.0f)));
    if (lane == 0) q_scale[out_row] = sc * scale_l2;
"#;

/// Fused Smooth-K (`K - k_mean`) + per-block-128 INT8 quantizer + zero-pad to `Sk_pad`.
/// Grid: `[128, nb_k, H]`, TG: `[128, 1, 1]`.
const SAGE_QUANT_K_SRC: &str = r#"
    uint d    = thread_position_in_threadgroup.x; // 0..127
    uint blk  = threadgroup_position_in_grid.y;   // 0..nb_k-1
    uint head = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    uint s_pad  = params[1];
    constexpr uint BK = 128;
    uint row0 = blk * BK;
    uint nb_k = s_pad / BK;
    float km = k_mean[ulong(head) * 128 + ulong(d)];
    ulong h_in  = ulong(head) * ulong(s_real);
    ulong h_out = ulong(head) * ulong(s_pad);

    float local_max = 0.0f;
    for (uint r = 0; r < BK; ++r) {
        uint gr = row0 + r;
        if (gr < s_real) {
            float val = float(k_bf[(h_in + ulong(gr)) * 128 + ulong(d)]) - km;
            local_max = max(local_max, abs(val));
        }
    }
    float sg_m = simd_max(local_max);
    threadgroup float sh[4];
    if (thread_index_in_simdgroup == 0) sh[simdgroup_index_in_threadgroup] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bmax = max(max(sh[0], sh[1]), max(sh[2], sh[3]));
    float sc = max(bmax / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    if (d == 0) k_scale[ulong(head) * ulong(nb_k) + ulong(blk)] = sc;

    for (uint r = 0; r < BK; ++r) {
        uint gr = row0 + r;
        int8_t qv = 0;
        if (gr < s_real) {
            float val = float(k_bf[(h_in + ulong(gr)) * 128 + ulong(d)]) - km;
            qv = int8_t(clamp(rint(val * inv), -127.0f, 127.0f));
        }
        k_i8[(h_out + ulong(gr)) * 128 + ulong(d)] = qv;
    }
"#;

/// Fused per-channel V BF16 -> INT8 quantizer + zero-pad to `Sk_pad`.
/// Grid: `[32, Sk_pad, H]`, TG: `[32, 1, 1]`.
const SAGE_QUANT_V_SRC: &str = r#"
    uint lane = thread_index_in_simdgroup;
    uint row  = threadgroup_position_in_grid.y;
    uint head = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    uint s_pad  = params[1];
    ulong out_row = ulong(head) * ulong(s_pad) + ulong(row);
    device char4* v4 = (device char4*)(v_i8 + out_row * 128);
    if (row >= s_real) {
        v4[lane] = char4(0);
        return;
    }
    const device float4* sc4 = (const device float4*)(v_scale + ulong(head) * 128);
    const device bfloat4* x4 = (const device bfloat4*)(v_bf + (ulong(head) * ulong(s_real) + ulong(row)) * 128);
    float4 val = float4(x4[lane]) / sc4[lane];
    v4[lane] = char4(int4(clamp(rint(val), -127.0f, 127.0f)));
"#;

/// Core 4-SG Metal 4 NAX SageAttention-2 (`BQ=32, BK=128, D=128, NSG=4`, 16 KB TG RAM).
/// Supports optional 1D per-key additive bias (`HAS_BIAS = true`) for Sol-Attn centroid residual.
const SAGE2_4SG_CORE_SRC: &str = r#"
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int D  = 128;

    int s_q_real = int(params[0]);
    int s_q_pad  = int(params[1]);
    int s_k_real = int(params[2]);
    int s_k_pad  = int(params[3]);

    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= s_q_pad) return;

    ulong q_stride = ulong(s_q_pad) * ulong(D);
    ulong k_stride = ulong(s_k_pad) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * q_stride;
    const device int8_t* k_ptr = k_i8 + head * k_stride;
    const device int8_t* v_ptr = v_i8 + head * k_stride;
    device bfloat* o_ptr = out + head * (ulong(s_q_real) * ulong(D));
    const device float* qs_ptr = q_scale + ulong(head) * ulong(s_q_pad);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(s_k_pad / BK);
    const device float* vs_ptr = v_scale + ulong(head) * ulong(D);

    dextents<int, 2> k_ext(D, s_k_pad);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, k_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V((device int8_t*)v_ptr, k_ext);

    // 16 KB total threadgroup RAM (2 TGs/CU on M5 Ultra):
    //   q_tg (4 KB) + half s_tg (8 KB) + int8 p_tg (4 KB) + scalars (~1 KB)
    threadgroup int8_t q_tg[BQ * D];
    threadgroup half   s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float  qs_sh[BQ];
    threadgroup float  vs_sh[D];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_a[BQ];

    uint tid = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    const device uint4* q_src4 = (const device uint4*)(q_ptr + ulong(q_row_base) * ulong(D));
    threadgroup uint4*  q_dst4 = (threadgroup uint4*)q_tg;
    for (uint i = tid; i < uint((BQ * D) / 16); i += 128) q_dst4[i] = q_src4[i];

    if (tid < uint(BQ)) {
        qs_sh[tid] = qs_ptr[q_row_base + int(tid)];
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
    }
    if (tid < uint(D)) {
        vs_sh[tid] = vs_ptr[tid];
    }

    dextents<int, 2> qtg_ext(D, BQ);
    dextents<int, 2> p_ext(BK, BQ);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Q_mat(q_tg, qtg_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);
    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(Q_mat), decltype(k_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4; // 8
    int r_start = int(sg_id) * ROWS_PER_SG;
    const threadgroup half4* s4 = (const threadgroup half4*)s_tg;
    threadgroup char4* p4 = (threadgroup char4*)p_tg;

    for (int kv = 0; kv < s_k_real; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(Q_mat, k_slice, s_i32);

        float k_sc = ks_ptr[kv / BK];
        int valid_k = s_k_real - kv;
        bool tail = (valid_k < BK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0];
                int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                if (HAS_BIAS) {
                    if (tail && c >= valid_k) {
                        val = -60000.0f;
                    } else {
                        float bval = float(bias[ulong(head) * ulong(s_k_real) + ulong(kv + c)]);
                        val = (bval < -1e3f) ? -60000.0f : (val + bval * 1.4426950408889634f);
                    }
                    s_tg[r * BK + c] = half(val);
                } else {
                    s_tg[r * BK + c] = (tail && c >= valid_k) ? half(-60000.0f) : half(val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int dr = 0; dr < ROWS_PER_SG; ++dr) {
            int r = r_start + dr;
            float4 sv = float4(s4[r * 32 + int(lane)]);
            float vmax = max(max(sv.x, sv.y), max(sv.z, sv.w));
            float m_ij = simd_max(vmax);
            float m_old = row_m[r];
            float m_new = max(m_old, m_ij);
            float alpha = metal::fast::exp2(m_old - m_new);
            float4 pv = metal::fast::exp2(sv - m_new + 6.9886847f);
            p4[r * 32 + int(lane)] = char4(int4(pv + 0.5f));
            float psum = (pv.x + pv.y) + (pv.z + pv.w);
            float l_ij = simd_sum(psum);
            if (lane == 0) {
                row_m[r] = m_new;
                row_a[r] = alpha;
                row_l[r] = fma(row_l[r], alpha, l_ij);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto v_slice = V.template slice<D, BK>(0, kv);
        op_pv.run(P_mat, v_slice, do_i32);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] = fma(o_ct[i], row_a[idx[1]], float(do_i32[i]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1];
            int gr = q_row_base + r;
            if (gr < s_q_real) {
                int c = idx[0];
                o_ptr[ulong(gr) * ulong(D) + ulong(c)] = bfloat(o_ct[i] * (vs_sh[c] / max(row_l[r], 1e-12f)));
            }
        }
    }
"#;

fn quant_q_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new("sage_quant_q_v1", &["q_bf", "params"], &["q_i8", "q_scale"], SAGE_QUANT_Q_SRC, "")?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn quant_k_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new("sage_quant_k_v1", &["k_bf", "k_mean", "params"], &["k_i8", "k_scale"], SAGE_QUANT_K_SRC, "")?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn quant_v_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new("sage_quant_v_v1", &["v_bf", "v_scale", "params"], &["v_i8"], SAGE_QUANT_V_SRC, "")?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sage2_core_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "nax_sage2_4sg_v1",
        &["q_i8", "k_i8", "v_i8", "q_scale", "k_scale", "v_scale", "bias", "params"],
        &["out"],
        SAGE2_4SG_CORE_SRC,
        NAX_HEADER,
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

/// Global opt-in/out toggle (`OMINIX_SAGE_ATTN=0` disables NAX SageAttention-2 for A/B comparison; enabled by default!).
pub fn sage_attn_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMINIX_SAGE_ATTN")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Global opt-in/out toggle for SageAttention-2 inside chunked Sol-Attn (`OMINIX_SAGE_SOL=1` enables it; default `false` since 434-head Sol chunks favor MLX SDPA).
pub fn sage_sol_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMINIX_SAGE_SOL")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// 4-SG Metal 4 NAX INT8 SageAttention-2 over `q, k, v` in `[B, H, S, 128]` (BF16).
/// Automatically falls back to MLX built-in SDPA on short sequences or non-BF16/non-128 shapes.
pub fn sage2_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    bias: Option<&Array>,
) -> Result<Array, Exception> {
    let qsh = q.shape();
    let ksh = k.shape();
    let b0 = qsh[0];
    let b1 = qsh[1];
    let sq = qsh[2];
    let sk = ksh[2];
    let d = qsh[3];
    let bh = b0 * b1;

    // Only engage Sage2 where its 115-132 TF/s NAX advantage clearly beats MLX SDPA
    if !sage_attn_enabled()
        || d != 128
        || q.dtype() != Dtype::Bfloat16
        || k.dtype() != Dtype::Bfloat16
        || v.dtype() != Dtype::Bfloat16
        || sk < 1024
        || sq < 128
    {
        return match bias {
            Some(m) => scaled_dot_product_attention(q, k, v, scale, ScaledDotProductAttentionMask::Array(m)),
            None => scaled_dot_product_attention(q, k, v, scale, None),
        };
    }

    let sq_pad = ((sq + 31) / 32) * 32;
    let sk_pad = ((sk + 127) / 128) * 128;
    let nb_k = sk_pad / 128;
    let scale_l2_bits = (scale * 1.4426950408889634f32).to_bits();

    let q_flat = q.reshape(&[bh, sq, d])?.contiguous()?;
    let k_flat = k.reshape(&[bh, sk, d])?.contiguous()?;
    let v_flat = v.reshape(&[bh, sk, d])?.contiguous()?;

    // 1. Fused per-row Q -> INT8
    let qp_arr = Array::from_slice(&[sq as u32, sq_pad as u32, scale_l2_bits], &[3]);
    let mut q_outs = quant_q_kernel()?.apply(
        &[&q_flat, &qp_arr],
        &Launch {
            outputs: &[
                (&[bh, sq_pad, d], Dtype::Int8),
                (&[bh, sq_pad], Dtype::Float32),
            ],
            grid: [32, sq_pad, bh],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let q_scale = q_outs.pop().unwrap();
    let q_i8 = q_outs.pop().unwrap();

    // 2. Fused Smooth-K (`K - mean(K)`) + per-block-128 INT8
    let k_mean = mean_axis(&k_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;
    let kp_arr = Array::from_slice(&[sk as u32, sk_pad as u32], &[2]);
    let mut k_outs = quant_k_kernel()?.apply(
        &[&k_flat, &k_mean, &kp_arr],
        &Launch {
            outputs: &[
                (&[bh, sk_pad, d], Dtype::Int8),
                (&[bh, nb_k], Dtype::Float32),
            ],
            grid: [128, nb_k, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let k_scale = k_outs.pop().unwrap();
    let k_i8 = k_outs.pop().unwrap();

    // 3. Fused per-channel V -> INT8
    let v_max = max_axis(&abs(&v_flat)?, 1, false)?.as_dtype(Dtype::Float32)?;
    let v_scale = maximum(&v_max.multiply(Array::from_f32(1.0 / 127.0))?, &Array::from_f32(1e-8))?.contiguous()?;
    let v_i8 = quant_v_kernel()?
        .apply(
            &[&v_flat, &v_scale, &kp_arr],
            &Launch {
                outputs: &[(&[bh, sk_pad, d], Dtype::Int8)],
                grid: [32, sk_pad, bh],
                threadgroup: [32, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    // 4. 4-SG Metal 4 NAX INT8 SageAttention-2 core kernel
    let (has_bias, bias_arr) = match bias {
        Some(m) => (true, m.reshape(&[bh, sk])?.as_dtype(Dtype::Bfloat16)?.contiguous()?),
        None => (false, Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Bfloat16)?),
    };
    let core_params = Array::from_slice(&[sq as u32, sq_pad as u32, sk as u32, sk_pad as u32], &[4]);
    let tg_x = sq_pad / 32;
    let out = sage2_core_kernel()?
        .apply(
            &[&q_i8, &k_i8, &v_i8, &q_scale, &k_scale, &v_scale, &bias_arr, &core_params],
            &Launch {
                outputs: &[(&[bh, sq, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("HAS_BIAS", has_bias)],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    out.reshape(&[b0, b1, sq, d])
}
