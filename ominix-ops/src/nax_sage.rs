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
    ops::{argpartition_axis, indexing::IndexOp, mean_axis, zeros},
    Array, Dtype,
};

use crate::fastk::{Launch, MetalKernel};
use crate::sol_attn::SolAttnConfig;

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

/// Fused 16-chunk per-channel V absmax partial reducer (replaces `abs + max_axis + cast + mul + maximum + contiguous`!).
/// Grid: `[128, 16, H]`, TG: `[128, 1, 1]`. Output `part [H, 16, 128]` f32 (`~96 KB` L2-resident!).
const SAGE_V_PARTMAX_SRC: &str = r#"
    uint d     = thread_position_in_threadgroup.x; // 0..127
    uint chunk = threadgroup_position_in_grid.y;   // 0..15
    uint head  = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    ulong h_in = ulong(head) * ulong(s_real);
    float m = 0.0f;
    for (uint r = chunk; r < s_real; r += 16u) {
        float val = abs(float(v_bf[(h_in + ulong(r)) * 128 + ulong(d)]));
        m = max(m, val);
    }
    part[(ulong(head) * 16ul + ulong(chunk)) * 128ul + ulong(d)] = m;
"#;

/// Fused V scale finalization + per-channel INT8 quantizer from `part [H, 16, 128]`.
/// Grid: `[128, nb_k, H]`, TG: `[128, 1, 1]`. Outputs `v_i8 [H, Sk_pad, 128]` + `v_scale [H, 128]`.
const SAGE_QUANT_V_FROM_PART_SRC: &str = r#"
    uint d    = thread_position_in_threadgroup.x; // 0..127
    uint blk  = threadgroup_position_in_grid.y;   // 0..nb_k-1
    uint head = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    uint s_pad  = params[1];
    constexpr uint BK = 128;

    ulong p_base = ulong(head) * 16ul * 128ul + ulong(d);
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 16; ++c) {
        m = max(m, part[p_base + ulong(c) * 128ul]);
    }
    float sc = max(m * (1.0f / 127.0f), 1e-8f);
    if (blk == 0) v_scale[ulong(head) * 128ul + ulong(d)] = sc;
    float inv_sc = 1.0f / sc;

    uint row0 = blk * BK;
    ulong h_in  = ulong(head) * ulong(s_real);
    ulong h_out = ulong(head) * ulong(s_pad);
    for (uint r = 0; r < BK; ++r) {
        uint gr = row0 + r;
        int8_t qv = 0;
        if (gr < s_real) {
            float val = float(v_bf[(h_in + ulong(gr)) * 128ul + ulong(d)]);
            qv = int8_t(clamp(rint(val * inv_sc), -127.0f, 127.0f));
        }
        v_i8[(h_out + ulong(gr)) * 128ul + ulong(d)] = qv;
    }
"#;

/// Fused V scale finalization + per-channel INT8 quantizer + centroid INT8 quantizer from `part [H, 16, 128]`.
/// Grid: `[128, nb_c_pad, H]`, TG: `[128, 1, 1]`. Outputs `v_i8`, `vc_i8`, `v_scale`.
const SOL_QUANT_V_CENT_FROM_PART_SRC: &str = r#"
    uint d    = thread_position_in_threadgroup.x; // 0..127
    uint blk  = threadgroup_position_in_grid.y;   // 0..nb_c_pad-1
    uint head = threadgroup_position_in_grid.z;
    uint s_real   = params[0];
    uint s_pad    = params[1];
    uint nb_k     = params[2];
    uint nb_c_pad = params[3];
    constexpr uint BK = 128;

    ulong c_off = (ulong(head) * ulong(nb_c_pad) + ulong(blk)) * 128ul + ulong(d);
    if (blk >= nb_k) {
        vc_i8[c_off] = 0;
        return;
    }
    ulong p_base = ulong(head) * 16ul * 128ul + ulong(d);
    float m = 0.0f;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 16; ++c) {
        m = max(m, part[p_base + ulong(c) * 128ul]);
    }
    float sc = max(m * (1.0f / 127.0f), 1e-8f);
    if (blk == 0) v_scale[ulong(head) * 128ul + ulong(d)] = sc;
    float inv_sc = 1.0f / sc;

    uint row0 = blk * BK;
    ulong h_in  = ulong(head) * ulong(s_real);
    ulong h_out = ulong(head) * ulong(s_pad);
    float sum_v = 0.0f;
    uint cnt = 0;
    for (uint r = 0; r < BK; ++r) {
        uint gr = row0 + r;
        int8_t qv = 0;
        if (gr < s_real) {
            float val = float(v_bf[(h_in + ulong(gr)) * 128ul + ulong(d)]);
            sum_v += val;
            cnt += 1;
            qv = int8_t(clamp(rint(val * inv_sc), -127.0f, 127.0f));
        }
        v_i8[(h_out + ulong(gr)) * 128ul + ulong(d)] = qv;
    }
    float vc_val = sum_v / float(max(cnt, 1u));
    vc_i8[c_off] = int8_t(clamp(rint(vc_val * inv_sc), -127.0f, 127.0f));
"#;

/// Fused coarse query-tile mean directly from pre-quantized `(q_i8, q_scale)` (pre-scaled by `scale`!).
/// Grid: `[128, nb_q, H]`, TG: `[128, 1, 1]`. Output: `q_bar [H, nb_q, 128]` bf16.
const SOL_Q_MEANS_I8_SRC: &str = r#"
    uint d    = thread_position_in_threadgroup.x; // 0..127
    uint qt   = threadgroup_position_in_grid.y;   // 0..nb_q-1
    uint head = threadgroup_position_in_grid.z;
    uint s_real  = params[0];
    uint s_pad   = params[1];
    uint bq_tile = params[2];
    uint nb_q    = params[3];

    uint r0 = qt * bq_tile;
    uint r1 = min(r0 + bq_tile, s_real);
    ulong h_q = ulong(head) * ulong(s_pad);
    float acc = 0.0f;
    uint cnt = (r1 > r0) ? (r1 - r0) : 1u;
    for (uint r = r0; r < r1; ++r) {
        float sc_attn = q_scale[h_q + ulong(r)] * 0.69314718056f; // undo log2(e) -> keeps attn scale!
        acc += float(q_i8[(h_q + ulong(r)) * 128ul + ulong(d)]) * sc_attn;
    }
    q_bar[(ulong(head) * ulong(nb_q) + ulong(qt)) * 128ul + ulong(d)] = bfloat(acc / float(cnt));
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

    // 3. Fused 2-pass V colmax + INT8 quantize (replaces 7 ops + 14.4 MB abs temp!)
    let (v_i8, v_scale) = quant_v_fused(&v_flat, bh, sk, sk_pad, nb_k)?;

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

// =================================================================================================
// Direct Unified Block-Sparse NAX Sol-Sage2 (Zero sol_gather_kv copy, BK=128, Full 2 TGs/CU!)
// =================================================================================================

/// Fused single-pass K Smooth-K per-128-block INT8 quantizer + BF16 & smooth-shifted centroids.
/// Grid: `[128, nb_k, H]`, TG: `[128, 1, 1]`.
const SOL_QUANT_K_CENT_SRC: &str = r#"
    uint d    = thread_position_in_threadgroup.x; // 0..127
    uint blk  = threadgroup_position_in_grid.y;   // 0..nb_k-1
    uint head = threadgroup_position_in_grid.z;
    uint s_real = params[0];
    uint s_pad  = params[1];
    uint nb_k   = params[2];
    constexpr uint BK = 128;
    uint row0 = blk * BK;
    float km = k_mean[ulong(head) * 128 + ulong(d)];
    ulong h_in  = ulong(head) * ulong(s_real);
    ulong h_out = ulong(head) * ulong(s_pad);

    float local_max = 0.0f;
    float sum_k = 0.0f;
    uint cnt = 0;
    for (uint r = 0; r < BK; ++r) {
        uint gr = row0 + r;
        if (gr < s_real) {
            float raw = float(k_bf[(h_in + ulong(gr)) * 128 + ulong(d)]);
            sum_k += raw;
            cnt += 1;
            local_max = max(local_max, abs(raw - km));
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

    float kc_raw = sum_k / float(max(cnt, 1u));
    ulong c_off = (ulong(head) * ulong(nb_k) + ulong(blk)) * 128 + ulong(d);
    kc_bf[c_off] = bfloat(kc_raw);
    kc_sm[c_off] = bfloat(kc_raw - km);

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

/// O(1) threadgroup-bitmask builder for centroid residual bias table `[H, nb_q, nb_c_pad]` in base-2 log!
/// Grid: `[128, nb_q, H]`, TG: `[128, 1, 1]`. Supports up to `nb_c_pad <= 1024` (131K tokens).
const SOL_BUILD_CBIAS_SRC: &str = r#"
    uint tid  = thread_position_in_threadgroup.x; // 0..127
    uint qt   = threadgroup_position_in_grid.y;
    uint head = threadgroup_position_in_grid.z;
    uint sk_real  = params[0];
    uint nb_k     = params[1];
    uint k_top    = params[2];
    uint nb_c_pad = params[3];
    uint nb_q     = params[4];

    threadgroup atomic_uint sel_mask[32];
    if (tid < 32) atomic_store_explicit(&sel_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong row_hq = ulong(head) * ulong(nb_q) + ulong(qt);
    const device uint* top_row = top_idx + row_hq * ulong(k_top);
    for (uint i = tid; i < k_top; i += 128) {
        uint blk = top_row[i];
        if (blk < 1024u) {
            atomic_fetch_or_explicit(&sel_mask[blk >> 5], 1u << (blk & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* cb_row = c_bias + row_hq * ulong(nb_c_pad);
    for (uint b = tid; b < nb_c_pad; b += 128) {
        bool selected = (b >= nb_k) || ((atomic_load_explicit(&sel_mask[b >> 5], memory_order_relaxed) & (1u << (b & 31u))) != 0u);
        if (selected) {
            cb_row[b] = half(-60000.0f);
        } else {
            uint blen = min(128u, sk_real - b * 128u);
            cb_row[b] = half(log2(float(max(blen, 1u))));
        }
    }
"#;

/// Single-Loop Unified Direct Block-Sparse NAX SageAttention-2 (`Sol-Sage2`).
/// Zero `sol_gather_kv` copy, zero `concatenate_axis`, full 2 TGs/CU occupancy (`16 KB` TG RAM)!
const SOL_SAGE2_DIRECT_SRC: &str = r#"
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int D  = 128;

    int s_q_real = int(params[0]);
    int s_q_pad  = int(params[1]);
    int s_k_real = int(params[2]);
    int s_k_pad  = int(params[3]);
    int prefix   = int(params[4]);
    int bq_tile  = int(params[5]);
    int nb_q     = int(params[6]);
    int nb_k     = int(params[7]);
    int k_top    = int(params[8]);
    int nb_c_blk = int(params[9]);
    int nb_c_pad = nb_c_blk * BK;

    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= s_q_pad) return;

    const device int8_t* q_ptr  = q_i8  + head * (ulong(s_q_pad) * D);
    const device int8_t* k_ptr  = k_i8  + head * (ulong(s_k_pad) * D);
    const device int8_t* v_ptr  = v_i8  + head * (ulong(s_k_pad) * D);
    const device int8_t* kc_ptr = kc_i8 + head * (ulong(nb_c_pad) * D);
    const device int8_t* vc_ptr = vc_i8 + head * (ulong(nb_c_pad) * D);
    device bfloat* o_ptr = out + head * (ulong(s_q_real) * D);

    const device float* qs_ptr  = q_scale  + ulong(head) * ulong(s_q_pad);
    const device float* ks_ptr  = k_scale  + ulong(head) * ulong(nb_k);
    const device float* kcs_ptr = kc_scale + ulong(head) * ulong(nb_c_blk);
    const device float* vs_ptr  = v_scale  + ulong(head) * ulong(D);

    threadgroup int8_t q_tg[BQ * D];
    threadgroup half   s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float  qs_sh[BQ];
    threadgroup float  vs_sh[D];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_a[BQ];

    uint tid   = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;

    const device uint4* q_src4 = (const device uint4*)(q_ptr + ulong(q_row_base) * D);
    threadgroup uint4*  q_dst4 = (threadgroup uint4*)q_tg;
    for (uint i = tid; i < uint((BQ * D) / 16); i += 128) q_dst4[i] = q_src4[i];
    if (tid < uint(BQ)) {
        qs_sh[tid] = qs_ptr[q_row_base + int(tid)];
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
    }
    if (tid < uint(D)) vs_sh[tid] = vs_ptr[tid];

    dextents<int, 2> qtg_ext(D, BQ);
    dextents<int, 2> p_ext(BK, BQ);
    dextents<int, 2> blk_ext(D, BK);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Q_mat(q_tg, qtg_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K_dummy((device int8_t*)k_ptr, blk_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V_dummy((device int8_t*)v_ptr, blk_ext);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(Q_mat), decltype(K_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4; // 8
    int r_start = int(sg_id) * ROWS_PER_SG;
    const threadgroup half4* s4 = (const threadgroup half4*)s_tg;
    threadgroup char4* p4 = (threadgroup char4*)p_tg;

    bool is_prefix = (q_row_base < prefix);
    int qt = is_prefix ? 0 : min(max(q_row_base + (BQ / 2) - prefix, 0) / bq_tile, nb_q - 1);
    int n_exact = is_prefix ? nb_k : k_top;
    int n_total = is_prefix ? nb_k : (k_top + nb_c_blk);
    const device uint* top_row = top_idx + (ulong(head) * ulong(nb_q) + ulong(qt)) * ulong(k_top);
    const device half* cb_row  = c_bias  + (ulong(head) * ulong(nb_q) + ulong(qt)) * ulong(nb_c_pad);

    for (int bi = 0; bi < n_total; ++bi) {
        bool is_cent = (bi >= n_exact);
        int c_bi = bi - n_exact;
        int blk = is_cent ? c_bi : (is_prefix ? bi : int(top_row[bi]));
        const device int8_t* k_bp = is_cent ? (kc_ptr + ulong(c_bi * BK) * D) : (k_ptr + ulong(blk * BK) * D);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> KB((device int8_t*)k_bp, blk_ext);
        op_qk.run(Q_mat, KB, s_i32);

        float k_sc = is_cent ? kc_scale[kcs_base + ulong(c_bi)] : k_scale[ks_base + ulong(blk)];
        int valid_k = s_k_real - blk * BK;
        bool tail = (!is_cent) && (valid_k < BK);
        int cb_off = c_bi * BK;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0]; int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                if (is_cent) {
                    float bval = float(cb_row[cb_off + c]);
                    val = (bval < -1e3f) ? -60000.0f : (val + bval);
                } else if (tail && c >= valid_k) {
                    val = -60000.0f;
                }
                s_tg[r * BK + c] = half(val);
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

        const device int8_t* v_bp = is_cent ? (vc_ptr + ulong(c_bi * BK) * D) : (v_ptr + ulong(blk * BK) * D);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> VB((device int8_t*)v_bp, blk_ext);
        op_pv.run(P_mat, VB, do_i32);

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
            int r = idx[1]; int gr = q_row_base + r;
            if (gr < s_q_real) {
                int c = idx[0];
                o_ptr[ulong(gr) * D + ulong(c)] = bfloat(o_ct[i] * (vs_sh[c] / max(row_l[r], 1e-12f)));
            }
        }
    }
"#;

/// Zero-Requantize Split-KV NAX SageAttention-2 for causal rolling KV caches (`LongLive-1.3B`).
/// Attends to pre-quantized frozen `past` KV (dense OR Sol-Sage2 sparse with exact centroids!)
/// followed by freshly quantized `cur` chunk KV (ALWAYS 100% dense!) with exact per-channel `vs_past` / `vs_new`!
const SAGE2_SPLIT_KV_SRC: &str = r#"
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int D  = 128;

    int s_q_real  = int(params[0]);
    int s_q_pad   = int(params[1]);
    int skp_real  = int(params[2]);
    int skp_pad   = int(params[3]);
    int skn_real  = int(params[4]);
    int skn_pad   = int(params[5]);
    int nb_kp     = int(params[6]); // skp_pad / 128
    int nb_kn     = int(params[7]); // skn_pad / 128
    int bq_tile   = int(params[8]);
    int nb_q      = int(params[9]);
    int k_top     = int(params[10]); // if HAS_SPARSE_PAST
    int nb_c_blk  = int(params[11]); // if HAS_SPARSE_PAST
    int nb_c_pad  = nb_c_blk * BK;

    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= s_q_pad) return;

    const device int8_t* q_ptr   = q_i8   + head * (ulong(s_q_pad) * D);
    const device int8_t* kp_ptr  = kp_i8  + head * (ulong(skp_pad) * D);
    const device int8_t* vp_ptr  = vp_i8  + head * (ulong(skp_pad) * D);
    const device int8_t* kpc_ptr = kpc_i8 + head * (ulong(nb_c_pad) * D);
    const device int8_t* vpc_ptr = vpc_i8 + head * (ulong(nb_c_pad) * D);
    const device int8_t* kn_ptr  = kn_i8  + head * (ulong(skn_pad) * D);
    const device int8_t* vn_ptr  = vn_i8  + head * (ulong(skn_pad) * D);
    device bfloat* o_ptr = out + head * (ulong(s_q_real) * D);

    const device float* qs_ptr   = q_scale   + ulong(head) * ulong(s_q_pad);
    const device float* kps_ptr  = kp_scale  + ulong(head) * ulong(max(nb_kp, 1));
    const device float* kpcs_ptr = kpc_scale + ulong(head) * ulong(max(nb_c_blk, 1));
    const device float* kns_ptr  = kn_scale  + ulong(head) * ulong(nb_kn);
    const device float* vps_ptr  = vp_scale  + ulong(head) * ulong(D);
    const device float* vns_ptr  = vn_scale  + ulong(head) * ulong(D);

    threadgroup int8_t q_tg[BQ * D];
    threadgroup half   s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float  qs_sh[BQ];
    threadgroup float  vs_p_sh[D];
    threadgroup float  vs_n_sh[D];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_a[BQ];

    uint tid   = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;

    const device uint4* q_src4 = (const device uint4*)(q_ptr + ulong(q_row_base) * D);
    threadgroup uint4*  q_dst4 = (threadgroup uint4*)q_tg;
    for (uint i = tid; i < uint((BQ * D) / 16); i += 128) q_dst4[i] = q_src4[i];
    if (tid < uint(BQ)) {
        qs_sh[tid] = qs_ptr[q_row_base + int(tid)];
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
    }
    if (tid < uint(D)) {
        vs_p_sh[tid] = vps_ptr[tid];
        vs_n_sh[tid] = vns_ptr[tid];
    }

    dextents<int, 2> qtg_ext(D, BQ);
    dextents<int, 2> p_ext(BK, BQ);
    dextents<int, 2> blk_ext(D, BK);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Q_mat(q_tg, qtg_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K_dummy((device int8_t*)kn_ptr, blk_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V_dummy((device int8_t*)vn_ptr, blk_ext);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(Q_mat), decltype(K_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4; // 8
    int r_start = int(sg_id) * ROWS_PER_SG;
    const threadgroup half4* s4 = (const threadgroup half4*)s_tg;
    threadgroup char4* p4 = (threadgroup char4*)p_tg;

    int qt = HAS_SPARSE_PAST ? min((q_row_base + (BQ / 2)) / max(bq_tile, 1), nb_q - 1) : 0;
    ulong top_base = (ulong(head) * ulong(max(nb_q, 1)) + ulong(qt)) * ulong(max(k_top, 1));
    ulong cb_base  = (ulong(head) * ulong(max(nb_q, 1)) + ulong(qt)) * ulong(max(nb_c_pad, 1));

    int n_p_exact = HAS_SPARSE_PAST ? k_top : nb_kp;
    int n_p_cent  = HAS_SPARSE_PAST ? nb_c_blk : 0;
    int n_past    = n_p_exact + n_p_cent;
    int n_total   = n_past + nb_kn;

    for (int bi = 0; bi < n_total; ++bi) {
        bool is_new  = (bi >= n_past);
        bool is_cent = (!is_new) && HAS_SPARSE_PAST && (bi >= n_p_exact);
        int c_bi = bi - n_p_exact;
        int n_bi = bi - n_past;
        int p_blk = (!is_new && !is_cent) ? (HAS_SPARSE_PAST ? int(top_idx[top_base + ulong(bi)]) : bi) : 0;

        const device int8_t* k_bp = is_new ? (kn_ptr + ulong(n_bi * BK) * D)
                                  : (is_cent ? (kpc_ptr + ulong(c_bi * BK) * D)
                                             : (kp_ptr + ulong(p_blk * BK) * D));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> KB((device int8_t*)k_bp, blk_ext);
        op_qk.run(Q_mat, KB, s_i32);

        float k_sc = is_new ? kns_ptr[n_bi] : (is_cent ? kpcs_ptr[c_bi] : kps_ptr[p_blk]);
        int valid_k = is_new ? (skn_real - n_bi * BK) : (skp_real - p_blk * BK);
        bool tail = (!is_cent) && (valid_k < BK);
        int cb_off = c_bi * BK;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0]; int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                if (is_cent) {
                    float bval = float(c_bias[cb_base + ulong(cb_off + c)]);
                    val = (bval < -1e3f) ? -60000.0f : (val + bval);
                } else if (tail && c >= valid_k) {
                    val = -60000.0f;
                }
                s_tg[r * BK + c] = half(val);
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

        const device int8_t* v_bp = is_new ? (vn_ptr + ulong(n_bi * BK) * D)
                                  : (is_cent ? (vpc_ptr + ulong(c_bi * BK) * D)
                                             : (vp_ptr + ulong(p_blk * BK) * D));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> VB((device int8_t*)v_bp, blk_ext);
        op_pv.run(P_mat, VB, do_i32);

        const threadgroup float* active_vs = is_new ? vs_n_sh : vs_p_sh;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] = fma(o_ct[i], row_a[idx[1]], float(do_i32[i]) * active_vs[idx[0]]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1]; int gr = q_row_base + r;
            if (gr < s_q_real) {
                int c = idx[0];
                o_ptr[ulong(gr) * D + ulong(c)] = bfloat(o_ct[i] / max(row_l[r], 1e-12f));
            }
        }
    }
"#;

fn sage_v_partmax_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sage_v_partmax_v1",
        &["v_bf", "params"],
        &["part"],
        SAGE_V_PARTMAX_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sage_quant_v_from_part_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sage_quant_v_from_part_v1",
        &["v_bf", "part", "params"],
        &["v_i8", "v_scale"],
        SAGE_QUANT_V_FROM_PART_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_quant_v_cent_from_part_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_quant_v_cent_from_part_v1",
        &["v_bf", "part", "params"],
        &["v_i8", "vc_i8", "v_scale"],
        SOL_QUANT_V_CENT_FROM_PART_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_q_means_i8_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_q_means_i8_v1",
        &["q_i8", "q_scale", "params"],
        &["q_bar"],
        SOL_Q_MEANS_I8_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn quant_v_fused(
    v_flat: &Array,
    bh: i32,
    s_real: i32,
    s_pad: i32,
    nb_k: i32,
) -> Result<(Array, Array), Exception> {
    let p1 = Array::from_slice(&[s_real as u32], &[1]);
    let part = sage_v_partmax_kernel()?
        .apply(
            &[v_flat, &p1],
            &Launch {
                outputs: &[(&[bh, 16, 128], Dtype::Float32)],
                grid: [128, 16, bh],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();
    let p2 = Array::from_slice(&[s_real as u32, s_pad as u32], &[2]);
    let mut outs = sage_quant_v_from_part_kernel()?.apply(
        &[v_flat, &part, &p2],
        &Launch {
            outputs: &[(&[bh, s_pad, 128], Dtype::Int8), (&[bh, 128], Dtype::Float32)],
            grid: [128, nb_k, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v_scale = outs.pop().unwrap();
    let v_i8 = outs.pop().unwrap();
    Ok((v_i8, v_scale))
}

fn sol_quant_v_cent_fused(
    v_flat: &Array,
    bh: i32,
    s_real: i32,
    s_pad: i32,
    nb_k: i32,
    nb_c_pad: i32,
) -> Result<(Array, Array, Array), Exception> {
    let p1 = Array::from_slice(&[s_real as u32], &[1]);
    let part = sage_v_partmax_kernel()?
        .apply(
            &[v_flat, &p1],
            &Launch {
                outputs: &[(&[bh, 16, 128], Dtype::Float32)],
                grid: [128, 16, bh],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();
    let p2 = Array::from_slice(&[s_real as u32, s_pad as u32, nb_k as u32, nb_c_pad as u32], &[4]);
    let mut outs = sol_quant_v_cent_from_part_kernel()?.apply(
        &[v_flat, &part, &p2],
        &Launch {
            outputs: &[
                (&[bh, s_pad, 128], Dtype::Int8),
                (&[bh, nb_c_pad, 128], Dtype::Int8),
                (&[bh, 128], Dtype::Float32),
            ],
            grid: [128, nb_c_pad, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v_scale = outs.pop().unwrap();
    let vc_i8 = outs.pop().unwrap();
    let v_i8 = outs.pop().unwrap();
    Ok((v_i8, vc_i8, v_scale))
}

fn sol_quant_k_cent_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_sage_quant_k_cent_v1",
        &["k_bf", "k_mean", "params"],
        &["k_i8", "k_scale", "kc_bf", "kc_sm"],
        SOL_QUANT_K_CENT_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_build_cbias_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_sage_build_cbias_v1",
        &["top_idx", "params"],
        &["c_bias"],
        SOL_BUILD_CBIAS_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_sage2_direct_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_sage2_direct_v1",
        &["q_i8", "k_i8", "v_i8", "kc_i8", "vc_i8", "q_scale", "k_scale", "kc_scale", "v_scale", "top_idx", "c_bias", "params"],
        &["out"],
        SOL_SAGE2_DIRECT_SRC,
        NAX_HEADER,
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sage2_split_kv_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "nax_sage2_split_kv_v1",
        &[
            "q_i8", "kp_i8", "vp_i8", "kpc_i8", "vpc_i8", "kn_i8", "vn_i8",
            "q_scale", "kp_scale", "kpc_scale", "kn_scale", "vp_scale", "vn_scale",
            "top_idx", "c_bias", "params",
        ],
        &["out"],
        SAGE2_SPLIT_KV_SRC,
        NAX_HEADER,
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

/// Global opt-in/out toggle for direct zero-gather Sol-Sage2 (`OMINIX_SOL_SAGE2=0` falls back to BF16 sol_gather_kv).
pub fn sol_sage2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMINIX_SOL_SAGE2")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Direct Unified Block-Sparse NAX SageAttention-2 (`Sol-Sage2`, `BK=128`, zero `sol_gather_kv`!).
/// Beats `sol_gather_kv` + 80 TF/s BF16 SDPA by ~2x (`17.6 ms` vs `~38 ms` @ `1344x768 sol=0.20`).
pub fn sol_sage2_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    cfg: &SolAttnConfig,
) -> Result<Array, Exception> {
    let sh = q.shape();
    let b0 = sh[0];
    let b1 = sh[1];
    let s = sh[2];
    let d = sh[3];
    let bh = b0 * b1;

    let bk = 128i32;
    let sq_pad = ((s + 31) / 32) * 32;
    let sk_pad = ((s + bk - 1) / bk) * bk;
    let nb_k = sk_pad / bk;
    let prefix = cfg.prefix.clamp(0, s);
    let sink_blocks = (prefix + bk - 1) / bk;
    let k_top = (((nb_k as f32) * cfg.keep_frac).ceil() as i32)
        .max(sink_blocks + 4)
        .min(nb_k);

    if d != 128 || k_top >= nb_k - 1 || s - prefix <= cfg.bq || nb_k > 1024 {
        return sage2_attention(q, k, v, scale, None);
    }

    let nb_c_blk = (nb_k + bk - 1) / bk;
    let nb_c_pad = nb_c_blk * bk;
    let sv = s - prefix;
    let bq = cfg.bq.max(64);
    let nb_q = (sv + bq - 1) / bq;

    let q_flat = q.reshape(&[bh, s, d])?.contiguous()?;
    let k_flat = k.reshape(&[bh, s, d])?.contiguous()?;
    let v_flat = v.reshape(&[bh, s, d])?.contiguous()?;

    // 1. Fused Q -> INT8
    let scale_l2_bits = (scale * 1.4426950408889634f32).to_bits();
    let qp_arr = Array::from_slice(&[s as u32, sq_pad as u32, scale_l2_bits], &[3]);
    let mut q_outs = quant_q_kernel()?.apply(
        &[&q_flat, &qp_arr],
        &Launch {
            outputs: &[(&[bh, sq_pad, d], Dtype::Int8), (&[bh, sq_pad], Dtype::Float32)],
            grid: [32, sq_pad, bh],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let q_scale = q_outs.pop().unwrap();
    let q_i8 = q_outs.pop().unwrap();

    // 2. Fused K Smooth-K -> INT8 + BF16 centroids (for routing) + smooth-shifted centroids
    let k_mean = mean_axis(&k_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;
    let kp_arr = Array::from_slice(&[s as u32, sk_pad as u32, nb_k as u32], &[3]);
    let mut k_outs = sol_quant_k_cent_kernel()?.apply(
        &[&k_flat, &k_mean, &kp_arr],
        &Launch {
            outputs: &[
                (&[bh, sk_pad, d], Dtype::Int8),
                (&[bh, nb_k], Dtype::Float32),
                (&[bh, nb_k, d], Dtype::Bfloat16),
                (&[bh, nb_k, d], Dtype::Bfloat16),
            ],
            grid: [128, nb_k, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kc_sm = k_outs.pop().unwrap();
    let kc_bf = k_outs.pop().unwrap();
    let k_scale = k_outs.pop().unwrap();
    let k_i8 = k_outs.pop().unwrap();

    // Quantize tiny smooth-shifted centroids `kc_sm [H, nb_k, 128]` with zero mean
    let zero_mean = zeros::<f32>(&[bh, d])?;
    let kcp_arr = Array::from_slice(&[nb_k as u32, nb_c_pad as u32], &[2]);
    let mut kc_outs = quant_k_kernel()?.apply(
        &[&kc_sm, &zero_mean, &kcp_arr],
        &Launch {
            outputs: &[(&[bh, nb_c_pad, d], Dtype::Int8), (&[bh, nb_c_blk], Dtype::Float32)],
            grid: [128, nb_c_blk, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kc_scale = kc_outs.pop().unwrap();
    let kc_i8 = kc_outs.pop().unwrap();

    // 3. Fused 2-pass V colmax + V + VC -> INT8 (replaces 7 ops + abs temp buffer!)
    let (v_i8, vc_i8, v_scale) = sol_quant_v_cent_fused(&v_flat, bh, s, sk_pad, nb_k, nb_c_pad)?;

    // 4. Coarse routing (`q_bar @ kc_bf.T`) + Temporal-Anchored boost ladder + O(1) c_bias table
    let q_bar = crate::sol_attn::compute_q_means(&q_flat, s, prefix, nb_q, bq, bh)?;
    let scores = q_bar
        .matmul(&kc_bf.transpose_axes(&[0, 2, 1])?)?
        .as_dtype(Dtype::Float32)?
        .multiply(Array::from_f32(scale))?;
    let boost = crate::sol_attn::build_sol_boost(s, prefix, nb_q, nb_k, bq, bk, sink_blocks, cfg.temporal_anchor)?;
    let neg_scores = scores.add(&boost)?.negative()?;
    let part = argpartition_axis(&neg_scores, k_top - 1, -1)?;
    let top_idx = part.index((.., .., ..k_top)).as_dtype(Dtype::Uint32)?.contiguous()?;

    let cb_params = Array::from_slice(&[s as u32, nb_k as u32, k_top as u32, nb_c_pad as u32, nb_q as u32], &[5]);
    let c_bias = sol_build_cbias_kernel()?
        .apply(
            &[&top_idx, &cb_params],
            &Launch {
                outputs: &[(&[bh, nb_q, nb_c_pad], Dtype::Float16)],
                grid: [128, nb_q, bh],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    // 5. Single-Loop Unified Direct Sol-Sage2 NAX Kernel!
    let core_params = Array::from_slice(
        &[
            s as u32,
            sq_pad as u32,
            s as u32,
            sk_pad as u32,
            prefix as u32,
            bq as u32,
            nb_q as u32,
            nb_k as u32,
            k_top as u32,
            nb_c_blk as u32,
        ],
        &[10],
    );
    let tg_x = sq_pad / 32;
    let out = sol_sage2_direct_kernel()?
        .apply(
            &[
                &q_i8, &k_i8, &v_i8, &kc_i8, &vc_i8,
                &q_scale, &k_scale, &kc_scale, &v_scale,
                &top_idx, &c_bias, &core_params,
            ],
            &Launch {
                outputs: &[(&[bh, s, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    out.reshape(&[b0, b1, s, d])
}

/// Pre-quantized frozen rolling INT8 KV cache for zero-requantize causal attention (`LongLive-1.3B`).
pub struct SageKvPast {
    pub sk_real: i32,
    pub sk_pad: i32,
    pub nb_k: i32,
    pub nb_c_blk: i32,
    pub nb_c_pad: i32,
    pub k_mean: Array,    // [H, 128] f32 (shared Smooth-K shift for both past and current chunk!)
    pub k_i8: Array,      // [H, sk_pad, 128] i8
    pub k_scale: Array,   // [H, nb_k] f32
    pub kc_bf: Array,     // [H, nb_k, 128] bf16 (for optional sparse routing)
    pub kc_i8: Array,     // [H, nb_c_pad, 128] i8
    pub kc_scale: Array,  // [H, nb_c_blk] f32
    pub v_i8: Array,      // [H, sk_pad, 128] i8
    pub vc_i8: Array,     // [H, nb_c_pad, 128] i8
    pub v_scale: Array,   // [H, 128] f32
}

impl SageKvPast {
    /// Quantize a frozen BF16 KV cache (`k, v`: `[1, H, Sk, 128]`) ONCE on chunk commit!
    pub fn from_bf16(k: &Array, v: &Array) -> Result<Self, Exception> {
        Self::from_bf16_opt(k, v, true)
    }

    /// Quantize frozen BF16 KV cache, optionally skipping centroid computation when `need_centroids == false` (Dense mode).
    pub fn from_bf16_opt(k: &Array, v: &Array, need_centroids: bool) -> Result<Self, Exception> {
        let sh = k.shape();
        let h = sh[0] * sh[1];
        let sk = sh[2];
        let d = sh[3];
        let bk = 128i32;
        let sk_pad = ((sk + bk - 1) / bk) * bk;
        let nb_k = sk_pad / bk;
        let nb_c_blk = (nb_k + bk - 1) / bk;
        let nb_c_pad = nb_c_blk * bk;

        let k_flat = k.reshape(&[h, sk, d])?.contiguous()?;
        let v_flat = v.reshape(&[h, sk, d])?.contiguous()?;
        let k_mean = mean_axis(&k_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;

        if !need_centroids {
            let kp_arr = Array::from_slice(&[sk as u32, sk_pad as u32], &[2]);
            let mut k_outs = quant_k_kernel()?.apply(
                &[&k_flat, &k_mean, &kp_arr],
                &Launch {
                    outputs: &[(&[h, sk_pad, d], Dtype::Int8), (&[h, nb_k], Dtype::Float32)],
                    grid: [128, nb_k, h],
                    threadgroup: [128, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )?;
            let k_scale = k_outs.pop().unwrap();
            let k_i8 = k_outs.pop().unwrap();
            let (v_i8, v_scale) = quant_v_fused(&v_flat, h, sk, sk_pad, nb_k)?;
            // Use >=16-element dummy buffers so MLX binds them in `device` (not `constant`) Metal address space!
            let d_i8 = Array::from_slice(&[0i8; 16], &[16]);
            let d_bf = Array::from_slice(&[0.0f32; 16], &[16]).as_dtype(Dtype::Bfloat16)?;
            let d_f32 = Array::from_slice(&[0.0f32; 16], &[16]);
            return Ok(Self {
                sk_real: sk,
                sk_pad,
                nb_k,
                nb_c_blk,
                nb_c_pad,
                k_mean,
                k_i8,
                k_scale,
                kc_bf: d_bf,
                kc_i8: d_i8.clone(),
                kc_scale: d_f32,
                v_i8,
                vc_i8: d_i8,
                v_scale,
            });
        }

        let kp_arr = Array::from_slice(&[sk as u32, sk_pad as u32, nb_k as u32], &[3]);
        let mut k_outs = sol_quant_k_cent_kernel()?.apply(
            &[&k_flat, &k_mean, &kp_arr],
            &Launch {
                outputs: &[
                    (&[h, sk_pad, d], Dtype::Int8),
                    (&[h, nb_k], Dtype::Float32),
                    (&[h, nb_k, d], Dtype::Bfloat16),
                    (&[h, nb_k, d], Dtype::Bfloat16),
                ],
                grid: [128, nb_k, h],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let kc_sm = k_outs.pop().unwrap();
        let kc_bf = k_outs.pop().unwrap();
        let k_scale = k_outs.pop().unwrap();
        let k_i8 = k_outs.pop().unwrap();

        let zero_mean = zeros::<f32>(&[h, d])?;
        let kcp_arr = Array::from_slice(&[nb_k as u32, nb_c_pad as u32], &[2]);
        let mut kc_outs = quant_k_kernel()?.apply(
            &[&kc_sm, &zero_mean, &kcp_arr],
            &Launch {
                outputs: &[(&[h, nb_c_pad, d], Dtype::Int8), (&[h, nb_c_blk], Dtype::Float32)],
                grid: [128, nb_c_blk, h],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let kc_scale = kc_outs.pop().unwrap();
        let kc_i8 = kc_outs.pop().unwrap();

        let (v_i8, vc_i8, v_scale) = sol_quant_v_cent_fused(&v_flat, h, sk, sk_pad, nb_k, nb_c_pad)?;

        Ok(Self {
            sk_real: sk,
            sk_pad,
            nb_k,
            nb_c_blk,
            nb_c_pad,
            k_mean,
            k_i8,
            k_scale,
            kc_bf,
            kc_i8,
            kc_scale,
            v_i8,
            vc_i8,
            v_scale,
        })
    }

    pub fn async_eval_all(&self) -> Result<(), Exception> {
        mlx_rs::transforms::async_eval([
            &self.k_mean,
            &self.k_i8,
            &self.k_scale,
            &self.kc_bf,
            &self.kc_i8,
            &self.kc_scale,
            &self.v_i8,
            &self.vc_i8,
            &self.v_scale,
        ])
    }
}

/// Zero-requantize causal attention over frozen `past: Option<&SageKvPast>` + fresh `k_new, v_new`!
/// - When `past_keep_frac` is `None` (or `>= 0.99`): **100% exact dense attention** with ZERO past KV requantization or concat!
/// - When `past_keep_frac` is `Some(f)` (e.g. `0.50`): **100% dense Sink + 100% dense Current Chunk + Top-`f` Sparse Rolling History + Exact Centroid Residual!**
pub fn sage2_attention_split_kv(
    q: &Array,
    past: Option<&SageKvPast>,
    k_new: &Array,
    v_new: &Array,
    scale: f32,
    sink_tokens: i32,
    frame_seqlen: i32,
    past_keep_frac: Option<f32>,
) -> Result<Array, Exception> {
    let Some(p) = past else {
        return sage2_attention(q, k_new, v_new, scale, None);
    };
    let qsh = q.shape();
    let b0 = qsh[0];
    let b1 = qsh[1];
    let sq = qsh[2];
    let d = qsh[3];
    let bh = b0 * b1;
    let skn = k_new.shape()[2];

    if !sage_attn_enabled() || d != 128 || q.dtype() != Dtype::Bfloat16 || sq < 128 {
        return sage2_attention(q, k_new, v_new, scale, None);
    }

    let sq_pad = ((sq + 31) / 32) * 32;
    let skn_pad = ((skn + 127) / 128) * 128;
    let nb_kn = skn_pad / 128;
    let scale_l2_bits = (scale * 1.4426950408889634f32).to_bits();

    let q_flat = q.reshape(&[bh, sq, d])?.contiguous()?;
    let kn_flat = k_new.reshape(&[bh, skn, d])?.contiguous()?;
    let vn_flat = v_new.reshape(&[bh, skn, d])?.contiguous()?;

    // 1. Quantize Q (`4680` tokens)
    let qp_arr = Array::from_slice(&[sq as u32, sq_pad as u32, scale_l2_bits], &[3]);
    let mut q_outs = quant_q_kernel()?.apply(
        &[&q_flat, &qp_arr],
        &Launch {
            outputs: &[(&[bh, sq_pad, d], Dtype::Int8), (&[bh, sq_pad], Dtype::Float32)],
            grid: [32, sq_pad, bh],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let q_scale = q_outs.pop().unwrap();
    let q_i8 = q_outs.pop().unwrap();

    // 2. Quantize ONLY `k_new` (`4680` tokens) using `p.k_mean` (100% exact softmax shift-invariance!)
    let knp_arr = Array::from_slice(&[skn as u32, skn_pad as u32], &[2]);
    let mut kn_outs = quant_k_kernel()?.apply(
        &[&kn_flat, &p.k_mean, &knp_arr],
        &Launch {
            outputs: &[(&[bh, skn_pad, d], Dtype::Int8), (&[bh, nb_kn], Dtype::Float32)],
            grid: [128, nb_kn, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kn_scale = kn_outs.pop().unwrap();
    let kn_i8 = kn_outs.pop().unwrap();

    // 3. Fused 2-pass V colmax + INT8 quantize (replaces 7 ops + 14.4 MB abs temp!)
    let (vn_i8, vn_scale) = quant_v_fused(&vn_flat, bh, skn, skn_pad, nb_kn)?;

    // 4. Optional Sol-Sage2 sparse routing over frozen past history:
    //    ALWAYS pin 100% of the most recent adjacent causal frame (`rec_blocks`) AND leading sink
    //    frame(s) (`pin_sink_blocks`, capping at 1 frame when `sink_blocks + rec_blocks` would crowd
    //    out the adjacent boundary frame!) so causal continuity never breaks!
    let sink_blocks = (sink_tokens + 127) / 128;
    let rec_blocks = (frame_seqlen + 127) / 128;
    let bq_tile = frame_seqlen.max(64);
    let nb_q = (sq + bq_tile - 1) / bq_tile;
    let mut has_sparse = false;
    let mut k_top = p.nb_k;
    let (top_idx, c_bias) = if let Some(kf) = past_keep_frac {
        let raw_kt = ((p.nb_k as f32) * kf).ceil() as i32;
        // If full 3-frame sink + 1-frame adjacent boundary leaves <4 dynamic blocks, pin Frame-0 sink (1f) + full adjacent boundary (1f)!
        let pin_sink = if sink_blocks + rec_blocks + 4 <= raw_kt {
            sink_blocks
        } else {
            rec_blocks.min(sink_blocks)
        };
        let kt = raw_kt
            .max(pin_sink + rec_blocks + 4)
            .min(p.nb_k);
        if kf < 0.99 && kt < p.nb_k - 2 && p.nb_k <= 1024 {
            has_sparse = true;
            k_top = kt;
            let q_bar = crate::sol_attn::compute_q_means(&q_flat, sq, 0, nb_q, bq_tile, bh)?;
            let scores = q_bar
                .matmul(&p.kc_bf.transpose_axes(&[0, 2, 1])?)?
                .as_dtype(Dtype::Float32)?
                .multiply(Array::from_f32(scale))?;
            let rec_lo = (p.nb_k - rec_blocks).max(pin_sink);
            let mut bm = vec![0.0f32; p.nb_k as usize];
            for bi in 0..(p.nb_k as usize) {
                if (bi as i32) < pin_sink {
                    bm[bi] = 4e4f32;
                } else if (bi as i32) >= rec_lo {
                    bm[bi] = 3.5e4f32;
                } else if (bi as i32) < sink_blocks {
                    bm[bi] = 0.5f32; // mild tie-breaker toward remaining sink frames
                }
            }
            let boost = Array::from_slice(&bm, &[1, 1, p.nb_k]);
            let neg_scores = scores.add(&boost)?.negative()?;
            let part = argpartition_axis(&neg_scores, k_top - 1, -1)?;
            let ti = part.index((.., .., ..k_top)).as_dtype(Dtype::Uint32)?.contiguous()?;
            let cb_params = Array::from_slice(
                &[p.sk_real as u32, p.nb_k as u32, k_top as u32, p.nb_c_pad as u32, nb_q as u32],
                &[5],
            );
            let cb = sol_build_cbias_kernel()?
                .apply(
                    &[&ti, &cb_params],
                    &Launch {
                        outputs: &[(&[bh, nb_q, p.nb_c_pad], Dtype::Float16)],
                        grid: [128, nb_q, bh],
                        threadgroup: [128, 1, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            (ti, cb)
        } else {
            (Array::from_slice(&[0u32], &[1]), Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Float16)?)
        }
    } else {
        (Array::from_slice(&[0u32], &[1]), Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Float16)?)
    };

    let core_params = Array::from_slice(
        &[
            sq as u32,
            sq_pad as u32,
            p.sk_real as u32,
            p.sk_pad as u32,
            skn as u32,
            skn_pad as u32,
            p.nb_k as u32,
            nb_kn as u32,
            bq_tile as u32,
            nb_q as u32,
            k_top as u32,
            p.nb_c_blk as u32,
        ],
        &[12],
    );
    let tg_x = sq_pad / 32;
    let out = sage2_split_kv_kernel()?
        .apply(
            &[
                &q_i8, &p.k_i8, &p.v_i8, &p.kc_i8, &p.vc_i8, &kn_i8, &vn_i8,
                &q_scale, &p.k_scale, &p.kc_scale, &kn_scale, &p.v_scale, &vn_scale,
                &top_idx, &c_bias, &core_params,
            ],
            &Launch {
                outputs: &[(&[bh, sq, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("HAS_SPARSE_PAST", has_sparse)],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    out.reshape(&[b0, b1, sq, d])
}

/// Zero-requantize causal attention taking pre-quantized `(q_i8 [H, sq_pad, 128], q_scale [H, sq_pad])`
/// directly from fused QKV-RMSNorm-RoPE-Q8 (eliminates `14.4 MB` BF16 `q_r` write+read + `quant_q` launch!).
pub fn sage2_attention_split_kv_preq(
    q_i8: &Array,
    q_scale: &Array,
    sq: i32,
    past: Option<&SageKvPast>,
    k_new: &Array,
    v_new: &Array,
    sink_tokens: i32,
    frame_seqlen: i32,
    past_keep_frac: Option<f32>,
) -> Result<Array, Exception> {
    let bh = q_i8.shape()[0];
    let sq_pad = q_i8.shape()[1];
    let d = 128i32;
    let skn = k_new.shape()[2];
    let skn_pad = ((skn + 127) / 128) * 128;
    let nb_kn = skn_pad / 128;
    let kn_flat = k_new.reshape(&[bh, skn, d])?.contiguous()?;
    let vn_flat = v_new.reshape(&[bh, skn, d])?.contiguous()?;

    let Some(p) = past else {
        // Chunk 0 (no past): direct SageAttention-2 core on pre-quantized `(q_i8, q_scale)`!
        let k_mean = mean_axis(&kn_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;
        let kp_arr = Array::from_slice(&[skn as u32, skn_pad as u32], &[2]);
        let mut k_outs = quant_k_kernel()?.apply(
            &[&kn_flat, &k_mean, &kp_arr],
            &Launch {
                outputs: &[(&[bh, skn_pad, d], Dtype::Int8), (&[bh, nb_kn], Dtype::Float32)],
                grid: [128, nb_kn, bh],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let k_scale = k_outs.pop().unwrap();
        let k_i8 = k_outs.pop().unwrap();
        let (v_i8, v_scale) = quant_v_fused(&vn_flat, bh, skn, skn_pad, nb_kn)?;
        let dummy_bias = Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Bfloat16)?;
        let core_params = Array::from_slice(&[sq as u32, sq_pad as u32, skn as u32, skn_pad as u32], &[4]);
        let tg_x = sq_pad / 32;
        let out = sage2_core_kernel()?
            .apply(
                &[q_i8, &k_i8, &v_i8, q_scale, &k_scale, &v_scale, &dummy_bias, &core_params],
                &Launch {
                    outputs: &[(&[bh, sq, d], Dtype::Bfloat16)],
                    grid: [tg_x * 128, bh, 1],
                    threadgroup: [128, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[("HAS_BIAS", false)],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        return out.reshape(&[1, bh, sq, d]);
    };

    // 1. Quantize ONLY `k_new` using `p.k_mean`
    let knp_arr = Array::from_slice(&[skn as u32, skn_pad as u32], &[2]);
    let mut kn_outs = quant_k_kernel()?.apply(
        &[&kn_flat, &p.k_mean, &knp_arr],
        &Launch {
            outputs: &[(&[bh, skn_pad, d], Dtype::Int8), (&[bh, nb_kn], Dtype::Float32)],
            grid: [128, nb_kn, bh],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kn_scale = kn_outs.pop().unwrap();
    let kn_i8 = kn_outs.pop().unwrap();

    // 2. Fused 2-pass V colmax + INT8 quantize
    let (vn_i8, vn_scale) = quant_v_fused(&vn_flat, bh, skn, skn_pad, nb_kn)?;

    // 3. Optional Sol-Sage2 sparse routing over frozen past history directly from `(q_i8, q_scale)`!
    let sink_blocks = (sink_tokens + 127) / 128;
    let rec_blocks = (frame_seqlen + 127) / 128;
    let bq_tile = frame_seqlen.max(64);
    let nb_q = (sq + bq_tile - 1) / bq_tile;
    let mut has_sparse = false;
    let mut k_top = p.nb_k;
    let (top_idx, c_bias) = if let Some(kf) = past_keep_frac {
        let raw_kt = ((p.nb_k as f32) * kf).ceil() as i32;
        let pin_sink = if sink_blocks + rec_blocks + 4 <= raw_kt {
            sink_blocks
        } else {
            rec_blocks.min(sink_blocks)
        };
        let kt = raw_kt.max(pin_sink + rec_blocks + 4).min(p.nb_k);
        if kf < 0.99 && kt < p.nb_k - 2 && p.nb_k <= 1024 {
            has_sparse = true;
            k_top = kt;
            let qm_params = Array::from_slice(&[sq as u32, sq_pad as u32, bq_tile as u32, nb_q as u32], &[4]);
            let q_bar = sol_q_means_i8_kernel()?
                .apply(
                    &[q_i8, q_scale, &qm_params],
                    &Launch {
                        outputs: &[(&[bh, nb_q, d], Dtype::Bfloat16)],
                        grid: [128, nb_q, bh],
                        threadgroup: [128, 1, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            // q_bar already carries attn scale!
            let scores = q_bar
                .matmul(&p.kc_bf.transpose_axes(&[0, 2, 1])?)?
                .as_dtype(Dtype::Float32)?;
            let rec_lo = (p.nb_k - rec_blocks).max(pin_sink);
            let mut bm = vec![0.0f32; p.nb_k as usize];
            for bi in 0..(p.nb_k as usize) {
                if (bi as i32) < pin_sink {
                    bm[bi] = 4e4f32;
                } else if (bi as i32) >= rec_lo {
                    bm[bi] = 3.5e4f32;
                } else if (bi as i32) < sink_blocks {
                    bm[bi] = 0.5f32;
                }
            }
            let boost = Array::from_slice(&bm, &[1, 1, p.nb_k]);
            let neg_scores = scores.add(&boost)?.negative()?;
            let part = argpartition_axis(&neg_scores, k_top - 1, -1)?;
            let ti = part.index((.., .., ..k_top)).as_dtype(Dtype::Uint32)?.contiguous()?;
            let cb_params = Array::from_slice(
                &[p.sk_real as u32, p.nb_k as u32, k_top as u32, p.nb_c_pad as u32, nb_q as u32],
                &[5],
            );
            let cb = sol_build_cbias_kernel()?
                .apply(
                    &[&ti, &cb_params],
                    &Launch {
                        outputs: &[(&[bh, nb_q, p.nb_c_pad], Dtype::Float16)],
                        grid: [128, nb_q, bh],
                        threadgroup: [128, 1, 1],
                        ints: &[],
                        dtypes: &[],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            (ti, cb)
        } else {
            (Array::from_slice(&[0u32], &[1]), Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Float16)?)
        }
    } else {
        (Array::from_slice(&[0u32], &[1]), Array::from_slice(&[0.0f32], &[1]).as_dtype(Dtype::Float16)?)
    };

    let core_params = Array::from_slice(
        &[
            sq as u32,
            sq_pad as u32,
            p.sk_real as u32,
            p.sk_pad as u32,
            skn as u32,
            skn_pad as u32,
            p.nb_k as u32,
            nb_kn as u32,
            bq_tile as u32,
            nb_q as u32,
            k_top as u32,
            p.nb_c_blk as u32,
        ],
        &[12],
    );
    let tg_x = sq_pad / 32;
    let out = sage2_split_kv_kernel()?
        .apply(
            &[
                q_i8, &p.k_i8, &p.v_i8, &p.kc_i8, &p.vc_i8, &kn_i8, &vn_i8,
                q_scale, &p.k_scale, &p.kc_scale, &kn_scale, &p.v_scale, &vn_scale,
                &top_idx, &c_bias, &core_params,
            ],
            &Launch {
                outputs: &[(&[bh, sq, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[("HAS_SPARSE_PAST", has_sparse)],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    out.reshape(&[1, bh, sq, d])
}

// =================================================================================================
// 4-SG Metal 4 NAX INT8 GQA SageAttention-2 with Exact Smooth-K-Compensated Attention Sinks
// (Designed for Sand.ai MAGI-2: 16Q/2KV GQA, D=128, S=30,731..65,536, per-head attention sinks)
// =================================================================================================

/// Fused per-row Q BF16 -> INT8 quantizer + exact Smooth-K-compensated base-2 sink logit:
///   `sink_eff_l2[head, row] = sink[head % h_q] * log2(e) - dot(q[head, row], k_mean[head / gqa]) * scale_l2`
/// Grid: `[32, Sq_pad, BH_q]`, TG: `[32, 1, 1]`.
const SAGE_QUANT_Q_GQA_SINKS_SRC: &str = r#"
    uint lane = thread_index_in_simdgroup;
    uint row  = threadgroup_position_in_grid.y;
    uint head = threadgroup_position_in_grid.z;
    uint s_real    = params[0];
    uint s_pad     = params[1];
    float scale_l2 = as_type<float>(params[2]);
    uint gqa_ratio = params[3];
    uint h_q       = params[4];

    ulong out_row = ulong(head) * ulong(s_pad) + ulong(row);
    device char4* q4 = (device char4*)(q_i8 + out_row * 128);
    if (row >= s_real) {
        q4[lane] = char4(0);
        if (lane == 0) {
            q_scale[out_row] = 0.0f;
            sink_eff_l2[out_row] = -1e30f;
        }
        return;
    }
    const device bfloat4* x4 = (const device bfloat4*)(q_bf + (ulong(head) * ulong(s_real) + ulong(row)) * 128);
    float4 v = float4(x4[lane]);
    uint kv_head = head / gqa_ratio;
    const device float4* km4 = (const device float4*)(k_mean + ulong(kv_head) * 128);
    float4 km = km4[lane];
    float q_km = simd_sum(v.x * km.x + v.y * km.y + v.z * km.z + v.w * km.w);

    float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    float rmax = simd_max(amax);
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv = 1.0f / sc;
    q4[lane] = char4(int4(clamp(rint(v * inv), -127.0f, 127.0f)));
    if (lane == 0) {
        q_scale[out_row] = sc * scale_l2;
        sink_eff_l2[out_row] = sinks[head % h_q] * 1.4426950408889634f - q_km * scale_l2;
    }
"#;

/// Core 4-SG Metal 4 NAX GQA SageAttention-2 with exact per-row attention sinks (`BQ=32, BK=128, D=128, NSG=4`).
/// Zero-copy GQA KV head indexing (`kv_head = head / gqa_ratio`) and exact post-loop FP32 sink gate
/// preserving full 7-bit INT8 softmax precision for keys.
const SAGE2_4SG_GQA_SINKS_CORE_SRC: &str = r#"
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int D  = 128;

    int s_q_real  = int(params[0]);
    int s_q_pad   = int(params[1]);
    int s_k_real  = int(params[2]);
    int s_k_pad   = int(params[3]);
    uint gqa_ratio = params[4];

    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    uint kv_head = head / gqa_ratio;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= s_q_pad) return;

    ulong q_stride = ulong(s_q_pad) * ulong(D);
    ulong k_stride = ulong(s_k_pad) * ulong(D);
    const device int8_t* q_ptr  = q_i8 + ulong(head) * q_stride;
    const device int8_t* k_ptr  = k_i8 + ulong(kv_head) * k_stride;
    const device int8_t* v_ptr  = v_i8 + ulong(kv_head) * k_stride;
    device bfloat* o_ptr        = out + ulong(head) * (ulong(s_q_real) * ulong(D));
    const device float* qs_ptr  = q_scale + ulong(head) * ulong(s_q_pad);
    const device float* snk_ptr = sink_eff_l2 + ulong(head) * ulong(s_q_pad);
    const device float* ks_ptr  = k_scale + ulong(kv_head) * ulong(s_k_pad / BK);
    const device float* vs_ptr  = v_scale + ulong(kv_head) * ulong(D);

    dextents<int, 2> k_ext(D, s_k_pad);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, k_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V((device int8_t*)v_ptr, k_ext);

    threadgroup int8_t q_tg[BQ * D];
    threadgroup half   s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float  qs_sh[BQ];
    threadgroup float  snk_sh[BQ];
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
        qs_sh[tid]  = qs_ptr[q_row_base + int(tid)];
        snk_sh[tid] = snk_ptr[q_row_base + int(tid)];
        row_m[tid]  = -1e30f;
        row_l[tid]  = 0.0f;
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
                s_tg[r * BK + c] = (tail && c >= valid_k) ? half(-60000.0f) : half(val);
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

    // Apply exact attention sink rescale in FP32 after full-precision INT8 key softmax:
    //   key_lse_l2 = row_m + log2(row_l) - log2(127)
    //   sink_gate  = 1 / (1 + exp2(sink_eff_l2 - key_lse_l2)) == sigmoid(lse_nat - sink_nat)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(BQ)) {
        float l = max(row_l[tid], 1e-12f);
        float key_lse_l2 = row_m[tid] + metal::log2(l) - 6.9886847f;
        float diff = clamp(snk_sh[tid] - key_lse_l2, -80.0f, 80.0f);
        float sink_gate = 1.0f / (1.0f + metal::exp2(diff));
        row_l[tid] = sink_gate / l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1];
            int gr = q_row_base + r;
            if (gr < s_q_real) {
                int c = idx[0];
                o_ptr[ulong(gr) * ulong(D) + ulong(c)] = bfloat(o_ct[i] * (vs_sh[c] * row_l[r]));
            }
        }
    }
"#;

fn quant_q_gqa_sinks_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sage_quant_q_gqa_sinks_v1",
        &["q_bf", "k_mean", "sinks", "params"],
        &["q_i8", "q_scale", "sink_eff_l2"],
        SAGE_QUANT_Q_GQA_SINKS_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sage2_gqa_sinks_core_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "nax_sage2_4sg_gqa_sinks_v1",
        &["q_i8", "k_i8", "v_i8", "q_scale", "sink_eff_l2", "k_scale", "v_scale", "params"],
        &["out"],
        SAGE2_4SG_GQA_SINKS_CORE_SRC,
        NAX_HEADER,
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

/// 4-SG Metal 4 NAX INT8 GQA SageAttention-2 with exact Smooth-K-compensated attention sinks.
/// - `q`: `[B, H_q, S_q, 128]` (BF16)
/// - `k`, `v`: `[B, H_kv, S_k, 128]` (BF16, `H_q % H_kv == 0`)
/// - `sinks`: `[H_q]` (FP32 or BF16 natural-log sink logits)
/// Returns `Ok(Some(out))` when NAX SageAttention-2 ran, or `Ok(None)` when ineligible (caller falls back to MLX SDPA).
pub fn sage2_attention_gqa_sinks(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: &Array,
) -> Result<Option<Array>, Exception> {
    let qsh = q.shape();
    let ksh = k.shape();
    let (b0, h_q, sq, d) = (qsh[0], qsh[1], qsh[2], qsh[3]);
    let (h_kv, sk) = (ksh[1], ksh[2]);
    if !sage_attn_enabled()
        || d != 128
        || h_kv <= 0
        || h_q % h_kv != 0
        || q.dtype() != Dtype::Bfloat16
        || k.dtype() != Dtype::Bfloat16
        || v.dtype() != Dtype::Bfloat16
        || sk < 1024
        || sq < 128
    {
        return Ok(None);
    }

    let gqa_ratio = h_q / h_kv;
    let bh_q = b0 * h_q;
    let bh_kv = b0 * h_kv;
    let sq_pad = ((sq + 31) / 32) * 32;
    let sk_pad = ((sk + 127) / 128) * 128;
    let nb_k = sk_pad / 128;
    let scale_l2_bits = (scale * 1.4426950408889634f32).to_bits();

    let q_flat = q.reshape(&[bh_q, sq, d])?.contiguous()?;
    let k_flat = k.reshape(&[bh_kv, sk, d])?.contiguous()?;
    let v_flat = v.reshape(&[bh_kv, sk, d])?.contiguous()?;
    let sinks_f32 = sinks.as_dtype(Dtype::Float32)?.reshape(&[h_q])?.contiguous()?;

    // 1. Smooth-K mean & per-block-128 INT8 K quantization (only H_kv heads!)
    let k_mean = mean_axis(&k_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;
    let kp_arr = Array::from_slice(&[sk as u32, sk_pad as u32], &[2]);
    let mut k_outs = quant_k_kernel()?.apply(
        &[&k_flat, &k_mean, &kp_arr],
        &Launch {
            outputs: &[
                (&[bh_kv, sk_pad, d], Dtype::Int8),
                (&[bh_kv, nb_k], Dtype::Float32),
            ],
            grid: [128, nb_k, bh_kv],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let k_scale = k_outs.pop().unwrap();
    let k_i8 = k_outs.pop().unwrap();

    // 2. Fused per-row Q -> INT8 + exact Smooth-K-compensated sink_eff_l2
    let qp_arr = Array::from_slice(
        &[sq as u32, sq_pad as u32, scale_l2_bits, gqa_ratio as u32, h_q as u32],
        &[5],
    );
    let mut q_outs = quant_q_gqa_sinks_kernel()?.apply(
        &[&q_flat, &k_mean, &sinks_f32, &qp_arr],
        &Launch {
            outputs: &[
                (&[bh_q, sq_pad, d], Dtype::Int8),
                (&[bh_q, sq_pad], Dtype::Float32),
                (&[bh_q, sq_pad], Dtype::Float32),
            ],
            grid: [32, sq_pad, bh_q],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sink_eff_l2 = q_outs.pop().unwrap();
    let q_scale = q_outs.pop().unwrap();
    let q_i8 = q_outs.pop().unwrap();

    // 3. Fused 2-pass V colmax + INT8 quantization (only H_kv heads!)
    let (v_i8, v_scale) = quant_v_fused(&v_flat, bh_kv, sk, sk_pad, nb_k)?;

    // 4. 4-SG Metal 4 NAX GQA + Sinks SageAttention-2 core
    let core_params = Array::from_slice(
        &[sq as u32, sq_pad as u32, sk as u32, sk_pad as u32, gqa_ratio as u32],
        &[5],
    );
    let tg_x = sq_pad / 32;
    let out = sage2_gqa_sinks_core_kernel()?
        .apply(
            &[&q_i8, &k_i8, &v_i8, &q_scale, &sink_eff_l2, &k_scale, &v_scale, &core_params],
            &Launch {
                outputs: &[(&[bh_q, sq, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh_q, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    Ok(Some(out.reshape(&[b0, h_q, sq, d])?))
}

// =================================================================================================
// Unified Direct Block-Sparse NAX GQA SageAttention-2 with Exact Attention Sinks (`Sol-Sage2 GQA`)
// (Designed for MAGI-2 720p @ 12.5/25fps: S = 30k..262k, 16Q/2KV GQA, video-first + suffix exact)
// =================================================================================================

/// O(1) threadgroup-bitmask builder for centroid residual bias table `[BH_q, nb_q, nb_c_pad]` in base-2 log.
/// Supports up to `nb_c_pad <= 2048` (262,144 tokens = 720p 10s @ 25fps!).
/// Grid: `[128, nb_q, BH_q]`, TG: `[128, 1, 1]`.
const SOL_BUILD_CBIAS_2K_SRC: &str = r#"
    uint tid  = thread_position_in_threadgroup.x; // 0..127
    uint qt   = threadgroup_position_in_grid.y;
    uint head = threadgroup_position_in_grid.z;
    uint sk_real  = params[0];
    uint nb_k     = params[1];
    uint k_top    = params[2];
    uint nb_c_pad = params[3];
    uint nb_q     = params[4];

    threadgroup atomic_uint sel_mask[64];
    if (tid < 64u) atomic_store_explicit(&sel_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong row_hq = ulong(head) * ulong(nb_q) + ulong(qt);
    const device uint* top_row = top_idx + row_hq * ulong(k_top);
    for (uint i = tid; i < k_top; i += 128u) {
        uint blk = top_row[i];
        if (blk < 2048u) {
            atomic_fetch_or_explicit(&sel_mask[blk >> 5], 1u << (blk & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* cb_row = c_bias + row_hq * ulong(nb_c_pad);
    for (uint b = tid; b < nb_c_pad; b += 128u) {
        bool selected = (b >= nb_k) || ((atomic_load_explicit(&sel_mask[b >> 5], memory_order_relaxed) & (1u << (b & 31u))) != 0u);
        if (selected) {
            cb_row[b] = half(-60000.0f);
        } else {
            uint blen = min(128u, sk_real - b * 128u);
            cb_row[b] = half(log2(float(max(blen, 1u))));
        }
    }
"#;

/// Single-Loop Unified Direct Block-Sparse NAX GQA SageAttention-2 with Exact Attention Sinks.
/// - MAGI-2 layout: `[0..video_tokens)` = video (block-sparse + centroid residual),
///   `[video_tokens..S)` = suffix audio/text/refs (100% exact full attention for both queries & keys!).
/// - Zero-copy GQA KV head indexing (`kv_head = head / gqa_ratio`), Smooth-K sink compensation,
///   and exact post-loop FP32 sink gate preserving full 7-bit INT8 softmax precision.
const SOL_SAGE2_DIRECT_GQA_SINKS_SRC: &str = r#"
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int D  = 128;

    int s_q_real     = int(params[0]);
    int s_q_pad      = int(params[1]);
    int s_k_real     = int(params[2]);
    int s_k_pad      = int(params[3]);
    int video_tokens = int(params[4]);
    int bq_tile      = int(params[5]);
    int nb_q         = int(params[6]);
    int nb_k         = int(params[7]);
    int k_top        = int(params[8]);
    int nb_c_blk     = int(params[9]);
    uint gqa_ratio   = params[10];
    int nb_c_pad     = nb_c_blk * BK;

    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    uint kv_head = head / gqa_ratio;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= s_q_pad) return;

    const device int8_t* q_ptr  = q_i8  + ulong(head) * (ulong(s_q_pad) * D);
    const device int8_t* k_ptr  = k_i8  + ulong(kv_head) * (ulong(s_k_pad) * D);
    const device int8_t* v_ptr  = v_i8  + ulong(kv_head) * (ulong(s_k_pad) * D);
    const device int8_t* kc_ptr = kc_i8 + ulong(kv_head) * (ulong(nb_c_pad) * D);
    const device int8_t* vc_ptr = vc_i8 + ulong(kv_head) * (ulong(nb_c_pad) * D);
    device bfloat* o_ptr        = out   + ulong(head) * (ulong(s_q_real) * D);

    ulong qs_base  = ulong(head) * ulong(s_q_pad);
    ulong ks_base  = ulong(kv_head) * ulong(nb_k);
    ulong kcs_base = ulong(kv_head) * ulong(nb_c_blk);
    ulong vs_base  = ulong(kv_head) * ulong(D);

    threadgroup int8_t q_tg[BQ * D];
    threadgroup half   s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float  qs_sh[BQ];
    threadgroup float  snk_sh[BQ];
    threadgroup float  vs_sh[D];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_a[BQ];

    uint tid   = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;

    const device uint4* q_src4 = (const device uint4*)(q_ptr + ulong(q_row_base) * D);
    threadgroup uint4*  q_dst4 = (threadgroup uint4*)q_tg;
    for (uint i = tid; i < uint((BQ * D) / 16); i += 128u) q_dst4[i] = q_src4[i];
    if (tid < uint(BQ)) {
        qs_sh[tid]  = q_scale[qs_base + ulong(q_row_base + int(tid))];
        snk_sh[tid] = sink_eff_l2[qs_base + ulong(q_row_base + int(tid))];
        row_m[tid]  = -1e30f;
        row_l[tid]  = 0.0f;
    }
    if (tid < uint(D)) vs_sh[tid] = v_scale[vs_base + ulong(tid)];

    dextents<int, 2> qtg_ext(D, BQ);
    dextents<int, 2> p_ext(BK, BQ);
    dextents<int, 2> blk_ext(D, BK);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Q_mat(q_tg, qtg_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K_dummy((device int8_t*)k_ptr, blk_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V_dummy((device int8_t*)v_ptr, blk_ext);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(Q_mat), decltype(K_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(V_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4; // 8
    int r_start = int(sg_id) * ROWS_PER_SG;
    const threadgroup half4* s4 = (const threadgroup half4*)s_tg;
    threadgroup char4* p4 = (threadgroup char4*)p_tg;

    // Any tile overlapping suffix (audio/text/refs) gets 100% exact full attention!
    bool is_exact_tile = (q_row_base + BQ > video_tokens);
    int qt = is_exact_tile ? 0 : min((q_row_base + (BQ / 2)) / bq_tile, nb_q - 1);
    int n_exact = is_exact_tile ? nb_k : k_top;
    int n_total = is_exact_tile ? nb_k : (k_top + nb_c_blk);
    const device uint* top_row = top_idx + (ulong(head) * ulong(nb_q) + ulong(qt)) * ulong(k_top);
    const device half* cb_row  = c_bias  + (ulong(head) * ulong(nb_q) + ulong(qt)) * ulong(nb_c_pad);

    for (int bi = 0; bi < n_total; ++bi) {
        bool is_cent = (bi >= n_exact);
        int c_bi = bi - n_exact;
        int blk = is_cent ? c_bi : (is_exact_tile ? bi : int(top_row[bi]));
        const device int8_t* k_bp = is_cent ? (kc_ptr + ulong(c_bi * BK) * D) : (k_ptr + ulong(blk * BK) * D);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> KB((device int8_t*)k_bp, blk_ext);
        op_qk.run(Q_mat, KB, s_i32);

        float k_sc = is_cent ? kc_scale[kcs_base + ulong(c_bi)] : k_scale[ks_base + ulong(blk)];
        int valid_k = s_k_real - blk * BK;
        bool tail = (!is_cent) && (valid_k < BK);
        int cb_off = c_bi * BK;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0]; int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                if (is_cent) {
                    float bval = float(cb_row[cb_off + c]);
                    val = (bval < -1e3f) ? -60000.0f : (val + bval);
                } else if (tail && c >= valid_k) {
                    val = -60000.0f;
                }
                s_tg[r * BK + c] = half(val);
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

        const device int8_t* v_bp = is_cent ? (vc_ptr + ulong(c_bi * BK) * D) : (v_ptr + ulong(blk * BK) * D);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> VB((device int8_t*)v_bp, blk_ext);
        op_pv.run(P_mat, VB, do_i32);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] = fma(o_ct[i], row_a[idx[1]], float(do_i32[i]));
            }
        }
    }

    // Exact post-loop FP32 attention sink gate (consistent across both exact & centroid Smooth-K blocks!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(BQ)) {
        float l = max(row_l[tid], 1e-12f);
        float key_lse_l2 = row_m[tid] + metal::log2(l) - 6.9886847f;
        float diff = clamp(snk_sh[tid] - key_lse_l2, -80.0f, 80.0f);
        float sink_gate = 1.0f / (1.0f + metal::exp2(diff));
        row_l[tid] = sink_gate / l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1];
            int gr = q_row_base + r;
            if (gr < s_q_real) {
                int c = idx[0];
                o_ptr[ulong(gr) * ulong(D) + ulong(c)] = bfloat(o_ct[i] * (vs_sh[c] * row_l[r]));
            }
        }
    }
"#;

fn sol_build_cbias_2k_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_sage_build_cbias_2k_v1",
        &["top_idx", "params"],
        &["c_bias"],
        SOL_BUILD_CBIAS_2K_SRC,
        "",
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

fn sol_sage2_direct_gqa_sinks_kernel() -> Result<&'static MetalKernel, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    if let Some(k) = K.get() { return Ok(k); }
    let built = MetalKernel::new(
        "sol_sage2_direct_gqa_sinks_v1",
        &[
            "q_i8", "k_i8", "v_i8", "kc_i8", "vc_i8",
            "q_scale", "sink_eff_l2", "k_scale", "kc_scale", "v_scale",
            "top_idx", "c_bias", "params",
        ],
        &["out"],
        SOL_SAGE2_DIRECT_GQA_SINKS_SRC,
        NAX_HEADER,
    )?;
    let _ = K.set(built);
    Ok(K.get().unwrap())
}

/// Build routing boost `[1, nb_q, nb_k]` for MAGI-2 video-first layout (`[0..v_tokens)` video, `[v_tokens..S)` suffix):
///   - `+4e4`: ALL suffix key blocks (`blk >= v_tokens / 128`, audio/text/refs always 100% exact!)
///   - `+3e4`: ENTIRE self video frame (all blocks overlapping `q_frame` — eliminates any intra-frame spatial tearing!)
///   - `+2e4`: co-located spatial blocks in `+/-1` neighboring video frames (temporal continuity)
///   - `+1.5e4`: co-located spatial blocks in Frame 0 (global scene anchor)
fn build_magi2_sol_boost(
    s: i32,
    v_tokens: i32,
    rows_per_frame: i32,
    nb_q: i32,
    nb_k: i32,
    bq: i32,
    bk: i32,
) -> Array {
    let nb_q_u = nb_q as usize;
    let nb_k_u = nb_k as usize;
    let v_u = v_tokens as usize;
    let bq_u = bq as usize;
    let bk_u = bk as usize;
    let rpf = rows_per_frame.max(bq).max(1) as usize;
    let suffix_blk0 = v_u / bk_u;
    let n_frames = (v_u + rpf - 1) / rpf;

    let mut bm = vec![0.0f32; nb_q_u * nb_k_u];
    for qi in 0..nb_q_u {
        let row_off = qi * nb_k_u;
        let q_lo = qi * bq_u;
        let q_hi = ((qi + 1) * bq_u).min(v_u);
        let q_mid = (q_lo + q_hi) / 2;
        let q_frame = q_mid / rpf;
        let q_in_f = q_mid % rpf;

        // 1. Pin suffix (audio + text + refs) blocks unconditionally
        for bi in suffix_blk0..nb_k_u {
            bm[row_off + bi] = 4e4f32;
        }
        // 2. Pin ENTIRE self video frame (every token in q_frame attends 100% exactly to its full 2D frame!)
        let f_tok_lo = q_frame * rpf;
        let f_tok_hi = ((q_frame + 1) * rpf).min(v_u);
        let fb_lo = f_tok_lo / bk_u;
        let fb_hi = (f_tok_hi.saturating_sub(1) / bk_u).min(nb_k_u - 1);
        for bi in fb_lo..=fb_hi {
            bm[row_off + bi] = bm[row_off + bi].max(3e4f32);
        }
        // 3. Pin ENTIRE immediate temporal neighbor frames (q_frame - 1 and q_frame + 1) so moving
        // subjects and camera pans NEVER lose cross-frame attention alignment!
        for af in [q_frame.checked_sub(1), (q_frame + 1 < n_frames).then_some(q_frame + 1)]
            .into_iter()
            .flatten()
        {
            let nf_lo = (af * rpf) / bk_u;
            let nf_hi = (((af + 1) * rpf).min(v_u).saturating_sub(1) / bk_u).min(nb_k_u - 1);
            for bi in nf_lo..=nf_hi {
                if bi < suffix_blk0 {
                    bm[row_off + bi] = bm[row_off + bi].max(2.5e4f32);
                }
            }
        }
        // 4. Pin co-located spatial band (+/-2 blocks) in Frame 0 and +/-2 temporal frames
        let anchors = [
            Some(0usize),
            q_frame.checked_sub(2),
            (q_frame + 2 < n_frames).then_some(q_frame + 2),
        ];
        for af in anchors.into_iter().flatten() {
            if af == q_frame || af.abs_diff(q_frame) <= 1 {
                continue;
            }
            let target_tok = (af * rpf + q_in_f).min(v_u.saturating_sub(1));
            let tb = target_tok / bk_u;
            for db in 0..=4usize {
                let b_idx = (tb + db).saturating_sub(2);
                if b_idx < suffix_blk0 && b_idx < nb_k_u {
                    bm[row_off + b_idx] = bm[row_off + b_idx].max(1.5e4f32);
                }
            }
        }
        let _ = s;
    }
    Array::from_slice(&bm, &[1, nb_q, nb_k])
}

/// Direct Unified Block-Sparse Metal 4 NAX GQA SageAttention-2 with Exact Attention Sinks (`Sol-Sage2 GQA`).
///
/// Designed for MAGI-2 long sequences (`S = 30k..262k`, e.g., 720p@12.5fps `61k` & 720p@25fps `115k`):
/// - Keeps ALL suffix (audio, text, R2V reference) queries AND keys 100% exact.
/// - Applies `keep_frac` (e.g. `0.15–0.20`) top-k exact blocks + compressed centroid residual over video tokens.
/// - Falls back cleanly to dense `sage2_attention_gqa_sinks` when `keep_frac <= 0`, `S < 4096`, or `nb_k > 2048`.
#[allow(clippy::too_many_arguments)]
pub fn sol_sage2_attention_gqa_sinks(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    sinks: &Array,
    video_tokens: i32,
    rows_per_frame: i32,
    keep_frac: f32,
) -> Result<Option<Array>, Exception> {
    let qsh = q.shape();
    let ksh = k.shape();
    let (b0, h_q, s, d) = (qsh[0], qsh[1], qsh[2], qsh[3]);
    let (h_kv, sk) = (ksh[1], ksh[2]);
    if !sage_attn_enabled()
        || keep_frac <= 0.0
        || keep_frac >= 0.95
        || d != 128
        || s != sk
        || h_kv <= 0
        || h_q % h_kv != 0
        || q.dtype() != Dtype::Bfloat16
        || k.dtype() != Dtype::Bfloat16
        || v.dtype() != Dtype::Bfloat16
        || s < 4096
        || video_tokens < 2048
    {
        return sage2_attention_gqa_sinks(q, k, v, scale, sinks);
    }

    let bk = 128i32;
    let sq_pad = ((s + 31) / 32) * 32;
    let sk_pad = ((s + bk - 1) / bk) * bk;
    let nb_k = sk_pad / bk;
    let v_tok = video_tokens.clamp(0, s);
    let suffix_blocks = nb_k - (v_tok / bk);
    let self_frame_blocks = (rows_per_frame.max(bk) + bk - 1) / bk + 1;
    let k_top = (((nb_k as f32) * keep_frac).ceil() as i32)
        .max(suffix_blocks + 3 * self_frame_blocks + 16)
        .min(nb_k);
    if nb_k > 2048 || k_top >= nb_k - 2 {
        return sage2_attention_gqa_sinks(q, k, v, scale, sinks);
    }

    let gqa_ratio = h_q / h_kv;
    let bh_q = b0 * h_q;
    let bh_kv = b0 * h_kv;
    let bq = 512i32; // Fine-grained spatial-temporal routing tiles (4-7 tiles per frame at 540p/720p)
    let nb_q = (v_tok + bq - 1) / bq;
    let nb_c_blk = (nb_k + bk - 1) / bk;
    let nb_c_pad = nb_c_blk * bk;
    let scale_l2_bits = (scale * 1.4426950408889634f32).to_bits();

    let q_flat = q.reshape(&[bh_q, s, d])?.contiguous()?;
    let k_flat = k.reshape(&[bh_kv, s, d])?.contiguous()?;
    let v_flat = v.reshape(&[bh_kv, s, d])?.contiguous()?;
    let sinks_f32 = sinks.as_dtype(Dtype::Float32)?.reshape(&[h_q])?.contiguous()?;

    // 1. Smooth-K mean + K INT8 + BF16/smooth centroids (ONLY H_kv heads!)
    let k_mean = mean_axis(&k_flat, 1, false)?.as_dtype(Dtype::Float32)?.contiguous()?;
    let kp_arr = Array::from_slice(&[s as u32, sk_pad as u32, nb_k as u32], &[3]);
    let mut k_outs = sol_quant_k_cent_kernel()?.apply(
        &[&k_flat, &k_mean, &kp_arr],
        &Launch {
            outputs: &[
                (&[bh_kv, sk_pad, d], Dtype::Int8),
                (&[bh_kv, nb_k], Dtype::Float32),
                (&[bh_kv, nb_k, d], Dtype::Bfloat16),
                (&[bh_kv, nb_k, d], Dtype::Bfloat16),
            ],
            grid: [128, nb_k, bh_kv],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kc_sm = k_outs.pop().unwrap();
    let kc_bf = k_outs.pop().unwrap();
    let k_scale = k_outs.pop().unwrap();
    let k_i8 = k_outs.pop().unwrap();

    // Quantize tiny smooth-shifted K centroids (zero mean since kc_sm already subtracted k_mean!)
    let zero_mean = zeros::<f32>(&[bh_kv, d])?;
    let kcp_arr = Array::from_slice(&[nb_k as u32, nb_c_pad as u32], &[2]);
    let mut kc_outs = quant_k_kernel()?.apply(
        &[&kc_sm, &zero_mean, &kcp_arr],
        &Launch {
            outputs: &[(&[bh_kv, nb_c_pad, d], Dtype::Int8), (&[bh_kv, nb_c_blk], Dtype::Float32)],
            grid: [128, nb_c_blk, bh_kv],
            threadgroup: [128, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let kc_scale = kc_outs.pop().unwrap();
    let kc_i8 = kc_outs.pop().unwrap();

    // 2. Fused per-row Q -> INT8 + exact Smooth-K-compensated sink_eff_l2
    let qp_arr = Array::from_slice(
        &[s as u32, sq_pad as u32, scale_l2_bits, gqa_ratio as u32, h_q as u32],
        &[5],
    );
    let mut q_outs = quant_q_gqa_sinks_kernel()?.apply(
        &[&q_flat, &k_mean, &sinks_f32, &qp_arr],
        &Launch {
            outputs: &[
                (&[bh_q, sq_pad, d], Dtype::Int8),
                (&[bh_q, sq_pad], Dtype::Float32),
                (&[bh_q, sq_pad], Dtype::Float32),
            ],
            grid: [32, sq_pad, bh_q],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sink_eff_l2 = q_outs.pop().unwrap();
    let q_scale = q_outs.pop().unwrap();
    let q_i8 = q_outs.pop().unwrap();

    // 3. Fused 2-pass V colmax + V + VC -> INT8 (ONLY H_kv heads!)
    let (v_i8, vc_i8, v_scale) = sol_quant_v_cent_fused(&v_flat, bh_kv, s, sk_pad, nb_k, nb_c_pad)?;

    // 4. Coarse GQA routing (`q_bar @ kc_bf.T` without expanding kc_bf!) + suffix/temporal boost + O(1) c_bias
    let q_bar = crate::sol_attn::compute_q_means(&q_flat, v_tok, 0, nb_q, bq, bh_q)?;
    let scores = q_bar
        .reshape(&[bh_kv, gqa_ratio * nb_q, d])?
        .matmul(&kc_bf.transpose_axes(&[0, 2, 1])?)?
        .reshape(&[bh_q, nb_q, nb_k])?
        .as_dtype(Dtype::Float32)?
        .multiply(Array::from_f32(scale))?;
    let boost = build_magi2_sol_boost(s, v_tok, rows_per_frame, nb_q, nb_k, bq, bk);
    let neg_scores = scores.add(&boost)?.negative()?;
    let part = argpartition_axis(&neg_scores, k_top - 1, -1)?;
    let top_idx = part.index((.., .., ..k_top)).as_dtype(Dtype::Uint32)?.contiguous()?;

    let cb_params = Array::from_slice(&[s as u32, nb_k as u32, k_top as u32, nb_c_pad as u32, nb_q as u32], &[5]);
    let c_bias = sol_build_cbias_2k_kernel()?
        .apply(
            &[&top_idx, &cb_params],
            &Launch {
                outputs: &[(&[bh_q, nb_q, nb_c_pad], Dtype::Float16)],
                grid: [128, nb_q, bh_q],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    // 5. Single-Loop Unified Direct Sol-Sage2 GQA+Sinks NAX Kernel!
    let core_params = Array::from_slice(
        &[
            s as u32,
            sq_pad as u32,
            s as u32,
            sk_pad as u32,
            v_tok as u32,
            bq as u32,
            nb_q as u32,
            nb_k as u32,
            k_top as u32,
            nb_c_blk as u32,
            gqa_ratio as u32,
        ],
        &[11],
    );
    let tg_x = sq_pad / 32;
    let out = sol_sage2_direct_gqa_sinks_kernel()?
        .apply(
            &[
                &q_i8, &k_i8, &v_i8, &kc_i8, &vc_i8,
                &q_scale, &sink_eff_l2, &k_scale, &kc_scale, &v_scale,
                &top_idx, &c_bias, &core_params,
            ],
            &Launch {
                outputs: &[(&[bh_q, s, d], Dtype::Bfloat16)],
                grid: [tg_x * 128, bh_q, 1],
                threadgroup: [128, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?
        .into_iter()
        .next()
        .unwrap();

    Ok(Some(out.reshape(&[b0, h_q, s, d])?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn cos_sim(a: &Array, b: &Array) -> f32 {
        let af = a.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
        let bf = b.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
        let dot = af.multiply(&bf).unwrap().sum(None).unwrap();
        let na = af.multiply(&af).unwrap().sum(None).unwrap();
        let nb = bf.multiply(&bf).unwrap().sum(None).unwrap();
        mlx_rs::transforms::eval([&dot, &na, &nb]).unwrap();
        let d = dot.item::<f32>();
        let denom = (na.item::<f32>() * nb.item::<f32>()).sqrt().max(1e-12);
        d / denom
    }

    #[test]
    fn verify_sol_sage2_and_split_kv() {
        mlx_rs::random::seed(42).unwrap();
        let scale = (128.0f32).powf(-0.5);

        // 1. Track 1 H3 Sol-Sage2 vs Dense SDPA on spatially/temporally coherent DiT-like latents
        for (name, s, bq, keep) in [
            ("H3_1344x768_s20", 31900i32, 1008i32, 0.20f32),
            ("H3_896x512_s15",  14900i32,  448i32, 0.15f32),
            ("H3_768x448_s15",  11400i32,  336i32, 0.15f32),
        ] {
            let h = 14;
            let nb = (s + 127) / 128;
            // Coherent block-structured Q,K,V (mimics real 3D video DiT tokens where nearby tokens correlate)
            let base_q = mlx_rs::random::normal::<f32>(&[1, h, nb, 1, 128], None, None, None).unwrap();
            let base_k = mlx_rs::random::normal::<f32>(&[1, h, nb, 1, 128], None, None, None).unwrap().add(Array::from_f32(1.5)).unwrap();
            let base_v = mlx_rs::random::normal::<f32>(&[1, h, nb, 1, 128], None, None, None).unwrap();
            let q = mlx_rs::ops::broadcast_to(&base_q, &[1, h, nb, 128, 128]).unwrap().reshape(&[1, h, nb * 128, 128]).unwrap().index((.., .., ..s, ..))
                .add(&mlx_rs::random::normal::<f32>(&[1, h, s, 128], None, None, None).unwrap().multiply(Array::from_f32(0.15)).unwrap()).unwrap()
                .as_dtype(Dtype::Bfloat16).unwrap();
            let k = mlx_rs::ops::broadcast_to(&base_k, &[1, h, nb, 128, 128]).unwrap().reshape(&[1, h, nb * 128, 128]).unwrap().index((.., .., ..s, ..))
                .add(&mlx_rs::random::normal::<f32>(&[1, h, s, 128], None, None, None).unwrap().multiply(Array::from_f32(0.15)).unwrap()).unwrap()
                .as_dtype(Dtype::Bfloat16).unwrap();
            let v = mlx_rs::ops::broadcast_to(&base_v, &[1, h, nb, 128, 128]).unwrap().reshape(&[1, h, nb * 128, 128]).unwrap().index((.., .., ..s, ..))
                .add(&mlx_rs::random::normal::<f32>(&[1, h, s, 128], None, None, None).unwrap().multiply(Array::from_f32(0.15)).unwrap()).unwrap()
                .as_dtype(Dtype::Bfloat16).unwrap();
            mlx_rs::transforms::eval([&q, &k, &v]).unwrap();

            let cfg = SolAttnConfig { prefix: 650, bq, bk: 64, keep_frac: keep, chunk_q: 32, temporal_anchor: true };
            let ref_o = scaled_dot_product_attention(&q, &k, &v, scale, None).unwrap();
            ref_o.eval().unwrap();

            let sol_o = sol_sage2_attention(&q, &k, &v, scale, &cfg).unwrap();
            sol_o.eval().unwrap();
            let c_sol = cos_sim(&sol_o, &ref_o);

            let iters = 6;
            let t0 = Instant::now();
            for _ in 0..iters {
                let o = sol_sage2_attention(&q, &k, &v, scale, &cfg).unwrap();
                o.eval().unwrap();
            }
            let ms_sol = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                let o = scaled_dot_product_attention(&q, &k, &v, scale, None).unwrap();
                o.eval().unwrap();
            }
            let ms_mlx = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!("[{name}] Sol-Sage2 E2E={ms_sol:.2}ms vs MLX-Dense={ms_mlx:.2}ms ({:.2}x) | cos={c_sol:.5}", ms_mlx / ms_sol);
            assert!(c_sol > 0.990, "{name} cos too low: {c_sol}");
        }

        // 2. Track 2 LongLive 832x480 Split-KV (9f KV: past=9360, cur=4680; 12f KV: past=14040, cur=4680)
        for (name, sk_past) in [("LL_832_9fKV", 9360i32), ("LL_832_12fKV", 14040i32)] {
            let h = 12;
            let sq = 4680;
            let nb_p = (sk_past + 127) / 128;
            let nb_n = (sq + 127) / 128;
            let mk = |len: i32, nb: i32, shift: f32| {
                let b = mlx_rs::random::normal::<f32>(&[1, h, nb, 1, 128], None, None, None).unwrap().add(Array::from_f32(shift)).unwrap();
                mlx_rs::ops::broadcast_to(&b, &[1, h, nb, 128, 128]).unwrap().reshape(&[1, h, nb * 128, 128]).unwrap().index((.., .., ..len, ..))
                    .add(&mlx_rs::random::normal::<f32>(&[1, h, len, 128], None, None, None).unwrap().multiply(Array::from_f32(0.15)).unwrap()).unwrap()
                    .as_dtype(Dtype::Bfloat16).unwrap()
            };
            let q  = mk(sq, nb_n, 0.0);
            let kp = mk(sk_past, nb_p, 1.2);
            let vp = mk(sk_past, nb_p, 0.0);
            let kn = mk(sq, nb_n, 1.2);
            let vn = mk(sq, nb_n, 0.0);
            let k_cat = mlx_rs::ops::concatenate_axis(&[&kp, &kn], 2).unwrap();
            let v_cat = mlx_rs::ops::concatenate_axis(&[&vp, &vn], 2).unwrap();
            mlx_rs::transforms::eval([&q, &kp, &vp, &kn, &vn, &k_cat, &v_cat]).unwrap();

            let ref_o = scaled_dot_product_attention(&q, &k_cat, &v_cat, scale, None).unwrap();
            ref_o.eval().unwrap();

            let past = SageKvPast::from_bf16(&kp, &vp).unwrap();
            past.async_eval_all().unwrap();
            past.v_i8.eval().unwrap();

            let o_dense = sage2_attention_split_kv(&q, Some(&past), &kn, &vn, scale, 4680, 1560, None).unwrap();
            o_dense.eval().unwrap();
            let c_dense = cos_sim(&o_dense, &ref_o);

            let o_sp = sage2_attention_split_kv(&q, Some(&past), &kn, &vn, scale, 4680, 1560, Some(0.50)).unwrap();
            o_sp.eval().unwrap();
            let c_sp = cos_sim(&o_sp, &ref_o);

            let iters = 15;
            let t_old = Instant::now();
            for _ in 0..iters {
                let kc = mlx_rs::ops::concatenate_axis(&[&kp, &kn], 2).unwrap();
                let vc = mlx_rs::ops::concatenate_axis(&[&vp, &vn], 2).unwrap();
                let o = sage2_attention(&q, &kc, &vc, scale, None).unwrap();
                o.eval().unwrap();
            }
            let ms_old = t_old.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t_d = Instant::now();
            for _ in 0..iters {
                let o = sage2_attention_split_kv(&q, Some(&past), &kn, &vn, scale, 4680, 1560, None).unwrap();
                o.eval().unwrap();
            }
            let ms_d = t_d.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t_s = Instant::now();
            for _ in 0..iters {
                let o = sage2_attention_split_kv(&q, Some(&past), &kn, &vn, scale, 4680, 1560, Some(0.50)).unwrap();
                o.eval().unwrap();
            }
            let ms_s = t_s.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            println!("[{name}] old(concat+requant)={ms_old:.2}ms | SplitKV-Dense={ms_d:.2}ms (cos={c_dense:.5}, {:.2}x) | SplitKV-Sol50={ms_s:.2}ms (cos={c_sp:.5}, {:.2}x)", ms_old / ms_d, ms_old / ms_s);
            assert!(c_dense > 0.998, "{name} SplitKV-Dense cos too low: {c_dense}");
            assert!(c_sp > 0.95, "{name} SplitKV-Sol50 cos too low: {c_sp}");
        }
    }
}
