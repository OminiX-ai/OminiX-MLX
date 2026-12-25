#!/usr/bin/env python3
"""Benchmark custom Metal 4 NAX FlashAttention & SageAttention kernels on Apple M5 Ultra."""

import struct
import time
import mlx.core as mx

HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# ----------------------------------------------------------------------------
# 1. Lossless BF16 / FP16 Metal 4 NAX FlashAttention (execution_simdgroup, ZERO barriers!)
# ----------------------------------------------------------------------------
NAX_FA_SRC = r"""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint head = threadgroup_position_in_grid.y;
    uint q_row_base = (threadgroup_position_in_grid.x * uint(NSG) + sg_id) * uint(BQ);
    if (q_row_base >= uint(S_PAD)) return;

    ulong head_stride = ulong(S_PAD) * ulong(D);
    const device T* q_ptr = q + head * head_stride;
    const device T* k_ptr = k + head * head_stride;
    const device T* v_ptr = v + head * head_stride;
    device T* o_ptr = out + head * head_stride;

    dextents<int, 2> mat_ext(D, S_PAD);
    tensor<device T, dextents<int, 2>, tensor_inline> Q((device T*)q_ptr, mat_ext);
    tensor<device T, dextents<int, 2>, tensor_inline> K((device T*)k_ptr, mat_ext);
    tensor<device T, dextents<int, 2>, tensor_inline> V((device T*)v_ptr, mat_ext);

    auto q_slice = Q.template slice<D, BQ>(0, int(q_row_base));

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    auto q_reg = op_qk.template get_left_input_cooperative_tensor<T, T, float>();
    q_reg.load(q_slice);

    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);
    using PMatT = tensor<device T, extents<int, BK, BQ>, tensor_inline>;

    auto s_ct   = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), float>();
    auto p_t_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), T>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<PMatT, decltype(v_dummy), float>();

    auto m_prev = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), float>();
    auto m_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), float>();
    auto l_sum  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), float>();
    auto l_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < m_prev.get_capacity(); ++i) {
        if (m_prev.is_valid_element(i)) {
            m_prev[i] = -1e30f;
            l_sum[i] = 0.0f;
        }
    }

    float scale_log2e = as_type<float>(SCALE_LOG2E_BITS);

    for (int kv = 0; kv < S_REAL; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(q_reg, k_slice, s_ct);

        if (kv + BK > S_REAL) {
            int valid_k = S_REAL - kv;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
                if (s_ct.is_valid_element(i)) {
                    auto idx = s_ct.get_multidimensional_index(i);
                    if (idx[0] >= valid_k) s_ct[i] = -1e30f;
                }
            }
        }

        reduce_rows(s_ct, m_cur, reduction_operation::max, -1e30f);

        auto alpha = m_cur;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < m_prev.get_capacity(); ++i) {
            if (m_prev.is_valid_element(i)) {
                float mn = max(m_prev[i], m_cur[i]);
                float a = metal::fast::exp2((m_prev[i] - mn) * scale_log2e);
                alpha[i] = a;
                m_prev[i] = mn;
                l_sum[i] *= a;
            }
        }

        #pragma clang loop unroll(full)
        for (auto it = o_ct.begin(); it != o_ct.end(); ++it) {
            auto a_it = alpha.map_iterator(it);
            *it *= (*a_it);
        }

        #pragma clang loop unroll(full)
        for (auto it = s_ct.begin(); it != s_ct.end(); ++it) {
            auto m_it = m_prev.map_iterator(it);
            *it = metal::fast::exp2((*it - *m_it) * scale_log2e);
        }
        reduce_rows(s_ct, l_cur, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < l_sum.get_capacity(); ++i) {
            if (l_sum.is_valid_element(i)) l_sum[i] += l_cur[i];
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_ct.get_capacity(); ++i) {
            if (s_ct.is_valid_element(i)) p_t_ct[i] = T(s_ct[i]);
        }
        auto p_left = op_pv.template get_left_input_cooperative_tensor<T, T, float>(p_t_ct);
        auto v_slice = V.template slice<D, BK>(0, kv);
        op_pv.run(p_left, v_slice, o_ct);
    }

    #pragma clang loop unroll(full)
    for (auto it = o_ct.begin(); it != o_ct.end(); ++it) {
        auto l_it = l_sum.map_iterator(it);
        *it /= (*l_it);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            o_ptr[ulong(int(q_row_base) + idx[1]) * ulong(D) + ulong(idx[0])] = T(o_ct[i]);
        }
    }
"""

# ----------------------------------------------------------------------------
# 2. SageAttention-1 on Metal 4 NAX: INT8 Q@K^T (194 TOP/s!) + T (FP16/BF16) P@V!
#    Uses tiny per-SG threadgroup staging for P_tg (BQ*BK*2 bytes = 4 KB/SG -> 16 KB/TG!)
# ----------------------------------------------------------------------------
NAX_SAGE1_SRC = r"""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint head = threadgroup_position_in_grid.y;
    uint q_row_base = (threadgroup_position_in_grid.x * uint(NSG) + sg_id) * uint(BQ);
    if (q_row_base >= uint(S_PAD)) return;

    ulong head_stride = ulong(S_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * head_stride;
    const device int8_t* k_ptr = k_i8 + head * head_stride;
    const device T* v_ptr = v + head * head_stride;
    device T* o_ptr = out + head * head_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_PAD);

    dextents<int, 2> mat_ext(D, S_PAD);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, mat_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, mat_ext);
    tensor<device T, dextents<int, 2>, tensor_inline> V((device T*)v_ptr, mat_ext);

    threadgroup T P_tg[NSG * BQ * BK];
    threadgroup T* my_p = P_tg + sg_id * (BQ * BK);
    dextents<int, 2> p_ext(BK, BQ);
    tensor<threadgroup T, dextents<int, 2>, tensor_inline> P_mat(my_p, p_ext);

    auto q_slice = Q.template slice<D, BQ>(0, int(q_row_base));
    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    auto q_reg = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    q_reg.load(q_slice);

    auto s_i32 = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), int32_t>();
    auto o_ct  = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), float>();

    // Per-row softmax state in threadgroup (tiny: NSG * BQ * 4 bytes = 512 bytes!)
    threadgroup float row_m[NSG * BQ];
    threadgroup float row_l[NSG * BQ];
    threadgroup float row_a[NSG * BQ];
    threadgroup float s_buf[NSG * BQ * BK];
    threadgroup float* my_m = row_m + sg_id * BQ;
    threadgroup float* my_l = row_l + sg_id * BQ;
    threadgroup float* my_a = row_a + sg_id * BQ;
    threadgroup float* my_s = s_buf + sg_id * (BQ * BK);

    uint lane = thread_index_in_simdgroup;
    for (uint r = lane; r < uint(BQ); r += 32) {
        my_m[r] = -1e30f;
        my_l[r] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }

    for (int kv = 0; kv < S_REAL; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(q_reg, k_slice, s_i32);

        int valid_k = S_REAL - kv;
        float k_blk_sc = PER_BLOCK_K ? ks_ptr[kv / BK] : 1.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0];
                int r = idx[1];
                float v_s = (c < valid_k)
                    ? float(s_i32[i]) * qs_ptr[int(q_row_base) + r] * (PER_BLOCK_K ? k_blk_sc : ks_ptr[kv + c])
                    : -1e30f;
                my_s[r * BK + c] = v_s;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across BQ rows using 32 lanes (ZERO threadgroup barrier!)
        for (int r = 0; r < BQ; ++r) {
            float vmax = -1e30f;
            float vals[BK / 32];
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float sv = my_s[r * BK + k * 32 + int(lane)];
                vals[k] = sv;
                vmax = max(vmax, sv);
            }
            float m_ij = simd_max(vmax);
            float m_old = my_m[r];
            float m_new = max(m_old, m_ij);
            float alpha = metal::fast::exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float pv = metal::fast::exp2(vals[k] - m_new);
                my_p[r * BK + k * 32 + int(lane)] = T(pv);
                psum += pv;
            }
            float l_ij = simd_sum(psum);
            if (lane == 0) {
                my_m[r] = m_new;
                my_a[r] = alpha;
                my_l[r] = my_l[r] * alpha + l_ij;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] *= my_a[idx[1]];
            }
        }
        auto v_slice = V.template slice<D, BK>(0, kv);
        op_pv.run(P_mat, v_slice, o_ct);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1];
            int c = idx[0];
            o_ptr[ulong(int(q_row_base) + r) * ulong(D) + ulong(c)] = T(o_ct[i] / my_l[r]);
        }
    }
"""

# ----------------------------------------------------------------------------
# 3. SageAttention-2 on Metal 4 NAX: INT8 Q@K^T (194 TOP/s!) + INT8 P@V (194 TOP/s!)
#    Note: BQ=16, BK=64, NSG=4 -> each SG has only 16*128/32 = 64 floats for o_acc in registers!
# ----------------------------------------------------------------------------
NAX_SAGE2_SRC = r"""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint head = threadgroup_position_in_grid.y;
    uint q_row_base = (threadgroup_position_in_grid.x * uint(NSG) + sg_id) * uint(BQ);
    if (q_row_base >= uint(S_PAD)) return;

    ulong head_stride = ulong(S_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * head_stride;
    const device int8_t* k_ptr = k_i8 + head * head_stride;
    const device int8_t* v_ptr = v_i8 + head * head_stride;
    device bfloat* o_ptr = out + head * head_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_PAD);
    const device float* vs_ptr = v_scale + ulong(head) * ulong(D);

    dextents<int, 2> mat_ext(D, S_PAD);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, mat_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, mat_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V((device int8_t*)v_ptr, mat_ext);

    threadgroup int8_t P_tg[NSG * BQ * BK];
    threadgroup int8_t* my_p = P_tg + sg_id * (BQ * BK);
    dextents<int, 2> p_ext(BK, BQ);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(my_p, p_ext);

    auto q_slice = Q.template slice<D, BQ>(0, int(q_row_base));
    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    auto q_reg = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    q_reg.load(q_slice);

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), int32_t>();

    metal::array<float, 64> o_acc;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 64; ++i) o_acc[i] = 0.0f;

    threadgroup float row_m[NSG * BQ];
    threadgroup float row_l[NSG * BQ];
    threadgroup float row_a[NSG * BQ];
    threadgroup float s_buf[NSG * BQ * BK];
    threadgroup float* my_m = row_m + sg_id * BQ;
    threadgroup float* my_l = row_l + sg_id * BQ;
    threadgroup float* my_a = row_a + sg_id * BQ;
    threadgroup float* my_s = s_buf + sg_id * (BQ * BK);

    uint lane = thread_index_in_simdgroup;
    for (uint r = lane; r < uint(BQ); r += 32) {
        my_m[r] = -1e30f;
        my_l[r] = 0.0f;
    }

    for (int kv = 0; kv < S_REAL; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(q_reg, k_slice, s_i32);

        int valid_k = S_REAL - kv;
        float k_blk_sc = PER_BLOCK_K ? ks_ptr[kv / BK] : 1.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0];
                int r = idx[1];
                float v_s = (c < valid_k)
                    ? float(s_i32[i]) * qs_ptr[int(q_row_base) + r] * (PER_BLOCK_K ? k_blk_sc : ks_ptr[kv + c])
                    : -1e30f;
                my_s[r * BK + c] = v_s;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < BQ; ++r) {
            float vmax = -1e30f;
            float vals[BK / 32];
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float sv = my_s[r * BK + k * 32 + int(lane)];
                vals[k] = sv;
                vmax = max(vmax, sv);
            }
            float m_ij = simd_max(vmax);
            float m_old = my_m[r];
            float m_new = max(m_old, m_ij);
            float alpha = metal::fast::exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float pv = metal::fast::exp2(vals[k] - m_new);
                my_p[r * BK + k * 32 + int(lane)] = int8_t(rint(pv * 127.0f));
                psum += pv;
            }
            float l_ij = simd_sum(psum);
            if (lane == 0) {
                my_m[r] = m_new;
                my_a[r] = alpha;
                my_l[r] = my_l[r] * alpha + l_ij;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        auto v_slice = V.template slice<D, BK>(0, kv);
        op_pv.run(P_mat, v_slice, do_i32);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < do_i32.get_capacity(); ++i) {
            if (do_i32.is_valid_element(i)) {
                auto idx = do_i32.get_multidimensional_index(i);
                o_acc[i] = o_acc[i] * my_a[idx[1]] + float(do_i32[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < do_i32.get_capacity(); ++i) {
        if (do_i32.is_valid_element(i)) {
            auto idx = do_i32.get_multidimensional_index(i);
            int r = idx[1];
            int c = idx[0];
            o_ptr[ulong(int(q_row_base) + r) * ulong(D) + ulong(c)] =
                bfloat(o_acc[i] * (vs_ptr[c] / (127.0f * my_l[r])));
        }
    }
"""

def f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]

def bench(name, fn, ref=None, warmup=1, iters=3):
    out = fn()
    mx.eval(out)
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    dt = (time.perf_counter() - t0) / iters * 1000.0
    err_str = ""
    if ref is not None:
        a = ref.astype(mx.float32)
        b = out[..., :ref.shape[2], :].astype(mx.float32)
        diff = mx.abs(a - b)
        cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
        mae = float(diff.mean().item())
        mx_e = float(diff.max().item())
        err_str = f"  cos={cos:.6f} mae={mae:.5f} max={mx_e:.4f}"
    tflops = (4.0 * 14 * (37966**2) * 128) / (dt / 1000.0) / 1e12
    print(f"{name:46s}: {dt:7.2f} ms  ({tflops:6.1f} TF/s){err_str}", flush=True)
    return out

def main():
    H, S, D = 14, 37966, 128
    S_PAD = ((S + 127) // 128) * 128
    scale = D ** -0.5
    scale_log2e = scale * 1.4426950408889634

    mx.random.seed(42)
    q = mx.random.normal((H, 1, S, D)).astype(mx.bfloat16)
    k = mx.random.normal((H, 1, S, D)).astype(mx.bfloat16)
    v = mx.random.normal((H, 1, S, D)).astype(mx.bfloat16)
    mx.eval(q, k, v)

    ref = bench("MLX built-in SDPA (BF16, [14,1,S,128])", lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))

    pad = S_PAD - S
    z = mx.zeros((H, pad, D), dtype=mx.bfloat16)
    qp = mx.concatenate([q.reshape(H, S, D), z], axis=1)
    kp = mx.concatenate([k.reshape(H, S, D), z], axis=1)
    vp = mx.concatenate([v.reshape(H, S, D), z], axis=1)
    qpf, kpf, vpf = qp.astype(mx.float16), kp.astype(mx.float16), vp.astype(mx.float16)
    mx.eval(qp, kp, vp, qpf, kpf, vpf)

    # 1. Lossless BF16 / FP16 NAX FlashAttention (zero barriers!)
    k_fa = mx.fast.metal_kernel("nax_fa_v2", ["q", "k", "v"], ["out"], NAX_FA_SRC, HEADER)
    for dt_name, dt, qx, kx, vx in [("BF16", mx.bfloat16, qp, kp, vp), ("FP16", mx.float16, qpf, kpf, vpf)]:
        for bq, bk, nsg in [(32, 64, 4), (32, 128, 4), (64, 64, 4), (32, 64, 2)]:
            def run_fa(qx=qx, kx=kx, vx=vx, dt=dt, bq=bq, bk=bk, nsg=nsg):
                tg_x = (S_PAD + bq * nsg - 1) // (bq * nsg)
                return k_fa(
                    inputs=[qx, kx, vx],
                    template=[("T", dt), ("BQ", bq), ("BK", bk), ("NSG", nsg), ("D", D), ("S_REAL", S), ("S_PAD", S_PAD), ("SCALE_LOG2E_BITS", f32_bits(scale_log2e))],
                    grid=(tg_x * 32 * nsg, H, 1),
                    threadgroup=(32 * nsg, 1, 1),
                    output_shapes=[(H, S_PAD, D)],
                    output_dtypes=[dt],
                )[0].reshape(H, 1, S_PAD, D)
            try:
                bench(f"NAX FA {dt_name} BQ={bq} BK={bk} NSG={nsg}", run_fa, ref=ref)
            except Exception as e:
                print(f"NAX FA {dt_name} BQ={bq} BK={bk} NSG={nsg}: FAILED {str(e)[:220]}", flush=True)

    # Quantize Q, K (smooth-K), V
    k_mean = k.reshape(H, S, D).astype(mx.float32).mean(axis=1, keepdims=True)
    k_sm_pad = mx.concatenate([k.reshape(H, S, D).astype(mx.float32) - k_mean, mx.zeros((H, pad, D), dtype=mx.float32)], axis=1)
    q_f32 = qp.astype(mx.float32)
    v_f32 = vp.astype(mx.float32)

    q_sc = mx.maximum(mx.abs(q_f32).max(axis=-1) / 127.0, 1e-8)
    q_i8 = mx.clip(mx.round(q_f32 / q_sc[..., None]), -127, 127).astype(mx.int8)
    q_sc_scaled = q_sc * scale_log2e

    k_sc = mx.maximum(mx.abs(k_sm_pad).max(axis=-1) / 127.0, 1e-8)
    k_i8 = mx.clip(mx.round(k_sm_pad / k_sc[..., None]), -127, 127).astype(mx.int8)

    v_sc = mx.maximum(mx.abs(v_f32).max(axis=1) / 127.0, 1e-8)
    v_i8 = mx.clip(mx.round(v_f32 / v_sc[:, None, :]), -127, 127).astype(mx.int8)
    mx.eval(q_i8, q_sc_scaled, k_i8, k_sc, v_i8, v_sc)

    # 2. SageAttention-1: INT8 Q@K^T + FP16/BF16 P@V
    k_s1 = mx.fast.metal_kernel("nax_sage1_v2", ["q_i8", "k_i8", "v", "q_scale", "k_scale"], ["out"], NAX_SAGE1_SRC, HEADER)
    for dt_name, dt, vx in [("FP16", mx.float16, vpf), ("BF16", mx.bfloat16, vp)]:
        for bq, bk, nsg in [(16, 64, 4), (32, 64, 2), (16, 128, 2)]:
            k_blk = k_sm_pad.reshape(H, S_PAD // bk, bk, D)
            k_blk_sc = mx.maximum(mx.abs(k_blk).max(axis=(2, 3)) / 127.0, 1e-8)
            k_blk_i8 = mx.clip(mx.round(k_blk / k_blk_sc[:, :, None, None]), -127, 127).astype(mx.int8).reshape(H, S_PAD, D)
            mx.eval(k_blk_i8, k_blk_sc)
            def run_s1(vx=vx, dt=dt, bq=bq, bk=bk, nsg=nsg, ki=k_blk_i8, ks=k_blk_sc):
                tg_x = (S_PAD + bq * nsg - 1) // (bq * nsg)
                return k_s1(
                    inputs=[q_i8, ki, vx, q_sc_scaled, ks],
                    template=[("T", dt), ("BQ", bq), ("BK", bk), ("NSG", nsg), ("D", D), ("S_REAL", S), ("S_PAD", S_PAD), ("PER_BLOCK_K", 1)],
                    grid=(tg_x * 32 * nsg, H, 1),
                    threadgroup=(32 * nsg, 1, 1),
                    output_shapes=[(H, S_PAD, D)],
                    output_dtypes=[dt],
                )[0].reshape(H, 1, S_PAD, D)
            try:
                bench(f"NAX Sage1 I8+{dt_name} BQ={bq} BK={bk} NSG={nsg}", run_s1, ref=ref)
            except Exception as e:
                print(f"NAX Sage1 I8+{dt_name} BQ={bq} BK={bk} NSG={nsg}: FAILED {str(e)[:220]}", flush=True)

    # 3. SageAttention-2: INT8 Q@K^T + INT8 P@V
    k_s2 = mx.fast.metal_kernel("nax_sage2_v2", ["q_i8", "k_i8", "v_i8", "q_scale", "k_scale", "v_scale"], ["out"], NAX_SAGE2_SRC, HEADER)
    for bq, bk, nsg in [(16, 64, 4), (16, 64, 2), (16, 128, 2), (16, 128, 4)]:
        k_blk = k_sm_pad.reshape(H, S_PAD // bk, bk, D)
        k_blk_sc = mx.maximum(mx.abs(k_blk).max(axis=(2, 3)) / 127.0, 1e-8)
        k_blk_i8 = mx.clip(mx.round(k_blk / k_blk_sc[:, :, None, None]), -127, 127).astype(mx.int8).reshape(H, S_PAD, D)
        mx.eval(k_blk_i8, k_blk_sc)
        def run_s2(ki=k_blk_i8, ks=k_blk_sc, bq=bq, bk=bk, nsg=nsg):
            tg_x = (S_PAD + bq * nsg - 1) // (bq * nsg)
            return k_s2(
                inputs=[q_i8, ki, v_i8, q_sc_scaled, ks, v_sc],
                template=[("BQ", bq), ("BK", bk), ("NSG", nsg), ("D", D), ("S_REAL", S), ("S_PAD", S_PAD), ("PER_BLOCK_K", 1)],
                grid=(tg_x * 32 * nsg, H, 1),
                threadgroup=(32 * nsg, 1, 1),
                output_shapes=[(H, S_PAD, D)],
                output_dtypes=[mx.bfloat16],
            )[0].reshape(H, 1, S_PAD, D)
        try:
            bench(f"NAX Sage2 I8+I8 BQ={bq} BK={bk} NSG={nsg}", run_s2, ref=ref)
        except Exception as e:
            print(f"NAX Sage2 I8+I8 BQ={bq} BK={bk} NSG={nsg}: FAILED {str(e)[:220]}", flush=True)

if __name__ == "__main__":
    main()
