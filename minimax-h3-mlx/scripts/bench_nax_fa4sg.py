#!/usr/bin/env python3
"""Benchmark Option A (execution_simdgroups<4> NAX) & Option B (4-SG shared K_tg/V_tg + register-only NAX) on M5 Ultra."""

import struct
import time
import mlx.core as mx

HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# ============================================================================
# OPTION A1: execution_simdgroups<4> Sage-1 (INT8 Q@K^T @ 194 TOP/s + BF16/FP16 P@V @ 101 TF/s)
#   BQ=64, BK=64 or 128, D=128. Direct device Q/K/V (L1-cached), 16 KB union SP_tg.
# ============================================================================
OPT_A_SAGE1_SRC = r"""
    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= S_Q_PAD) return;

    ulong q_stride = ulong(S_Q_PAD) * ulong(D);
    ulong k_stride = ulong(S_K_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * q_stride;
    const device int8_t* k_ptr = k_i8 + head * k_stride;
    const device T* v_ptr = v + head * k_stride;
    device T* o_ptr = out + head * q_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_Q_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_K_PAD / BK);

    dextents<int, 2> q_ext(D, S_Q_PAD);
    dextents<int, 2> k_ext(D, S_K_PAD);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, q_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, k_ext);
    tensor<device T, dextents<int, 2>, tensor_inline> V((device T*)v_ptr, k_ext);

    auto q_slice = Q.template slice<D, BQ>(0, q_row_base);
    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);

    threadgroup float s_tg[BQ * BK];
    threadgroup T p_tg[BQ * BK];
    threadgroup float qs_sh[BQ];
    threadgroup float row_m[BQ];
    threadgroup float row_l[BQ];
    threadgroup float row_a[BQ];

    dextents<int, 2> p_ext(BK, BQ);
    tensor<threadgroup T, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32 = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), int32_t>();
    auto o_ct  = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), float>();

    uint tid = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    if (tid < uint(BQ)) {
        qs_sh[tid] = qs_ptr[q_row_base + int(tid)];
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4;
    int r_start = int(sg_id) * ROWS_PER_SG;

    for (int kv = 0; kv < S_K_REAL; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(q_slice, k_slice, s_i32);

        float k_sc = ks_ptr[kv / BK];
        int valid_k = S_K_REAL - kv;
        bool tail = (valid_k < BK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0];
                int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                s_tg[r * BK + c] = (tail && c >= valid_k) ? -1e30f : val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SG handles ROWS_PER_SG rows independently with 32 lanes!
        for (int dr = 0; dr < ROWS_PER_SG; ++dr) {
            int r = r_start + dr;
            float vmax = -1e30f;
            float vals[BK / 32];
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float sv = s_tg[r * BK + k * 32 + int(lane)];
                vals[k] = sv;
                vmax = max(vmax, sv);
            }
            float m_ij = simd_max(vmax);
            float m_old = row_m[r];
            float m_new = max(m_old, m_ij);
            float alpha = metal::fast::exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float pv = metal::fast::exp2(vals[k] - m_new);
                p_tg[r * BK + k * 32 + int(lane)] = T(pv);
                psum += pv;
            }
            float l_ij = simd_sum(psum);
            if (lane == 0) {
                row_m[r] = m_new;
                row_a[r] = alpha;
                row_l[r] = row_l[r] * alpha + l_ij;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] *= row_a[idx[1]];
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
            o_ptr[ulong(q_row_base + r) * ulong(D) + ulong(c)] = T(o_ct[i] / row_l[r]);
        }
    }
"""

# ============================================================================
# OPTION A2: execution_simdgroups<4> Sage-2 (INT8 Q@K^T @ 194 TOP/s + INT8 P@V @ 194 TOP/s!)
#   Reuses 16 KB threadgroup buffer (S_tg -> P_i8_tg) for 2 TGs/CU high occupancy!
# ============================================================================
OPT_A_SAGE2_SRC = r"""
    uint tg_x = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = int(tg_x) * BQ;
    if (q_row_base >= S_Q_PAD) return;

    ulong q_stride = ulong(S_Q_PAD) * ulong(D);
    ulong k_stride = ulong(S_K_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * q_stride;
    const device int8_t* k_ptr = k_i8 + head * k_stride;
    const device int8_t* v_ptr = v_i8 + head * k_stride;
    device bfloat* o_ptr = out + head * q_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_Q_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_K_PAD / BK);
    const device float* vs_ptr = v_scale + ulong(head) * ulong(D);

    dextents<int, 2> q_ext(D, S_Q_PAD);
    dextents<int, 2> k_ext(D, S_K_PAD);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, q_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> K((device int8_t*)k_ptr, k_ext);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> V((device int8_t*)v_ptr, k_ext);

    auto q_slice = Q.template slice<D, BQ>(0, q_row_base);
    auto k_dummy = K.template slice<D, BK>(0, 0);
    auto v_dummy = V.template slice<D, BK>(0, 0);

    threadgroup float s_tg[BQ * BK];
    threadgroup int8_t p_tg[BQ * BK];
    threadgroup float qs_sh[BQ];
    threadgroup float vs_sh[D];
    threadgroup float row_m[BQ];
    threadgroup float row_l[BQ];
    threadgroup float row_a[BQ];

    dextents<int, 2> p_ext(BK, BQ);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> P_mat(p_tg, p_ext);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(k_dummy), int32_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<decltype(P_mat), decltype(v_dummy), float>();

    uint tid = thread_position_in_threadgroup.x;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    if (tid < uint(BQ)) {
        qs_sh[tid] = qs_ptr[q_row_base + int(tid)];
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
    }
    if (tid < uint(D)) {
        vs_sh[tid] = vs_ptr[tid] / 127.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int ROWS_PER_SG = BQ / 4;
    int r_start = int(sg_id) * ROWS_PER_SG;

    for (int kv = 0; kv < S_K_REAL; kv += BK) {
        auto k_slice = K.template slice<D, BK>(0, kv);
        op_qk.run(q_slice, k_slice, s_i32);

        float k_sc = ks_ptr[kv / BK];
        int valid_k = S_K_REAL - kv;
        bool tail = (valid_k < BK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                int c = idx[0];
                int r = idx[1];
                float val = float(s_i32[i]) * (qs_sh[r] * k_sc);
                s_tg[r * BK + c] = (tail && c >= valid_k) ? -1e30f : val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int dr = 0; dr < ROWS_PER_SG; ++dr) {
            int r = r_start + dr;
            float vmax = -1e30f;
            float vals[BK / 32];
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float sv = s_tg[r * BK + k * 32 + int(lane)];
                vals[k] = sv;
                vmax = max(vmax, sv);
            }
            float m_ij = simd_max(vmax);
            float m_old = row_m[r];
            float m_new = max(m_old, m_ij);
            float alpha = metal::fast::exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < BK / 32; ++k) {
                float pv = metal::fast::exp2(vals[k] - m_new);
                p_tg[r * BK + k * 32 + int(lane)] = int8_t(rint(pv * 127.0f));
                psum += pv;
            }
            float l_ij = simd_sum(psum);
            if (lane == 0) {
                row_m[r] = m_new;
                row_a[r] = alpha;
                row_l[r] = row_l[r] * alpha + l_ij;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto v_slice = V.template slice<D, BK>(0, kv);
        op_pv.run(P_mat, v_slice, do_i32);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] = o_ct[i] * row_a[idx[1]] + float(do_i32[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            auto idx = o_ct.get_multidimensional_index(i);
            int r = idx[1];
            int c = idx[0];
            o_ptr[ulong(q_row_base + r) * ulong(D) + ulong(c)] = bfloat(o_ct[i] * (vs_sh[c] / row_l[r]));
        }
    }
"""

# ============================================================================
# OPTION B: 4-SG Shared K_tg/V_tg + Single-SG Register-Only Softmax & P handoff!
#   NSG=4 SGs cooperatively load K_tg[BK, D] & V_tg[BK, D] ONCE per KV iter (4x less DRAM!),
#   each SG owns BQ=32 rows (total 128 Q rows/TG!) and does ZERO-TG-buffer register softmax!
# ============================================================================
OPT_B_SAGE1_SRC = r"""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = (int(threadgroup_position_in_grid.x) * NSG + int(sg_id)) * BQ;

    ulong q_stride = ulong(S_Q_PAD) * ulong(D);
    ulong k_stride = ulong(S_K_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * q_stride;
    const device int8_t* k_ptr = k_i8 + head * k_stride;
    const device T* v_ptr = v + head * k_stride;
    device T* o_ptr = out + head * q_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_Q_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_K_PAD / BK);

    // Shared K_tg [BK, 128] int8 (8 KB for BK=64) + V_tg [BK, 128] T (16 KB for BK=64)
    threadgroup int8_t K_tg[BK * D];
    threadgroup T      V_tg[BK * D];
    threadgroup float  qs_sh[NSG * BQ];

    if (tid < uint(NSG * BQ)) {
        int qr = int(threadgroup_position_in_grid.x) * (NSG * BQ) + int(tid);
        qs_sh[tid] = (qr < S_Q_PAD) ? qs_ptr[qr] : 0.0f;
    }

    dextents<int, 2> q_ext(D, S_Q_PAD);
    dextents<int, 2> kv_ext(D, BK);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, q_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> K_mat(K_tg, kv_ext);
    tensor<threadgroup T, dextents<int, 2>, tensor_inline> V_mat(V_tg, kv_ext);

    bool valid_sg = (q_row_base < S_Q_PAD);
    int safe_q_row = valid_sg ? q_row_base : 0;
    auto q_slice = Q.template slice<D, BQ>(0, safe_q_row);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    auto q_reg = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    q_reg.load(q_slice);

    using PMatT = tensor<device T, extents<int, BK, BQ>, tensor_inline>;
    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), int32_t>();
    auto s_f32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto p_t_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), T>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<PMatT, decltype(V_mat), float>();

    auto m_prev = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto m_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto l_sum  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto l_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();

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

    constexpr uint NTHREADS = NSG * 32;
    constexpr uint K_U4 = (BK * D) / 16; // 16 int8s per uint4
    constexpr uint V_U4 = (BK * D) / 8;  // 8 bfloat/halfs per uint4

    for (int kv = 0; kv < S_K_REAL; kv += BK) {
        // Cooperative 128-bit vectorized load of K_tg and V_tg across all 4 SGs
        const device uint4* k_src4 = (const device uint4*)(k_ptr + ulong(kv) * ulong(D));
        threadgroup uint4*  k_dst4 = (threadgroup uint4*)K_tg;
        for (uint i = tid; i < K_U4; i += NTHREADS) k_dst4[i] = k_src4[i];

        const device uint4* v_src4 = (const device uint4*)(v_ptr + ulong(kv) * ulong(D));
        threadgroup uint4*  v_dst4 = (threadgroup uint4*)V_tg;
        for (uint i = tid; i < V_U4; i += NTHREADS) v_dst4[i] = v_src4[i];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(q_reg, K_mat, s_i32);

        float k_sc = ks_ptr[kv / BK];
        int valid_k = S_K_REAL - kv;
        bool tail = (valid_k < BK);
        int sg_q_off = int(sg_id) * BQ;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                float val = float(s_i32[i]) * (qs_sh[sg_q_off + idx[1]] * k_sc);
                s_f32[i] = (tail && idx[0] >= valid_k) ? -1e30f : val;
            }
        }

        reduce_rows(s_f32, m_cur, reduction_operation::max, -1e30f);

        auto alpha = m_cur;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < m_prev.get_capacity(); ++i) {
            if (m_prev.is_valid_element(i)) {
                float mn = max(m_prev[i], m_cur[i]);
                float a = metal::fast::exp2(m_prev[i] - mn);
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
        for (auto it = s_f32.begin(); it != s_f32.end(); ++it) {
            auto m_it = m_prev.map_iterator(it);
            *it = metal::fast::exp2(*it - *m_it);
        }
        reduce_rows(s_f32, l_cur, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < l_sum.get_capacity(); ++i) {
            if (l_sum.is_valid_element(i)) l_sum[i] += l_cur[i];
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_f32.get_capacity(); ++i) {
            if (s_f32.is_valid_element(i)) p_t_ct[i] = T(s_f32[i]);
        }
        auto p_left = op_pv.template get_left_input_cooperative_tensor<T, T, float>(p_t_ct);
        op_pv.run(p_left, V_mat, o_ct);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        #pragma clang loop unroll(full)
        for (auto it = o_ct.begin(); it != o_ct.end(); ++it) {
            auto l_it = l_sum.map_iterator(it);
            *it /= (*l_it);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ptr[ulong(q_row_base + idx[1]) * ulong(D) + ulong(idx[0])] = T(o_ct[i]);
            }
        }
    }
"""

# ============================================================================
# OPTION B2: 4-SG Shared K_tg (8KB) + V_i8_tg (8KB) = ONLY 16 KB TG RAM!!
#            Register-only Sage-2 (INT8 Q@K^T + INT8 P@V, 2 TGs/CU!)
# ============================================================================
OPT_B_SAGE2_SRC = r"""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint head = threadgroup_position_in_grid.y;
    int q_row_base = (int(threadgroup_position_in_grid.x) * NSG + int(sg_id)) * BQ;

    ulong q_stride = ulong(S_Q_PAD) * ulong(D);
    ulong k_stride = ulong(S_K_PAD) * ulong(D);
    const device int8_t* q_ptr = q_i8 + head * q_stride;
    const device int8_t* k_ptr = k_i8 + head * k_stride;
    const device int8_t* v_ptr = v_i8 + head * k_stride;
    device bfloat* o_ptr = out + head * q_stride;
    const device float* qs_ptr = q_scale + ulong(head) * ulong(S_Q_PAD);
    const device float* ks_ptr = k_scale + ulong(head) * ulong(S_K_PAD / BK);
    const device float* vs_ptr = v_scale + ulong(head) * ulong(D);

    // ONLY 16 KB total TG RAM for BK=64!
    threadgroup int8_t K_tg[BK * D];
    threadgroup int8_t V_tg[BK * D];
    threadgroup float  qs_sh[NSG * BQ];
    threadgroup float  vs_sh[D];

    if (tid < uint(NSG * BQ)) {
        int qr = int(threadgroup_position_in_grid.x) * (NSG * BQ) + int(tid);
        qs_sh[tid] = (qr < S_Q_PAD) ? qs_ptr[qr] : 0.0f;
    }
    if (tid < uint(D)) {
        vs_sh[tid] = vs_ptr[tid] / 127.0f;
    }

    dextents<int, 2> q_ext(D, S_Q_PAD);
    dextents<int, 2> kv_ext(D, BK);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Q((device int8_t*)q_ptr, q_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> K_mat(K_tg, kv_ext);
    tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> V_mat(V_tg, kv_ext);

    bool valid_sg = (q_row_base < S_Q_PAD);
    int safe_q_row = valid_sg ? q_row_base : 0;
    auto q_slice = Q.template slice<D, BQ>(0, safe_q_row);

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> op_qk;
    matmul2d<pv_desc, execution_simdgroup> op_pv;

    auto q_reg = op_qk.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    q_reg.load(q_slice);

    using PMatT = tensor<device int8_t, extents<int, BK, BQ>, tensor_inline>;
    auto s_i32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), int32_t>();
    auto s_f32  = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto p_i8   = op_qk.template get_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), int8_t>();
    auto do_i32 = op_pv.template get_destination_cooperative_tensor<PMatT, decltype(V_mat), int32_t>();
    auto o_ct   = op_pv.template get_destination_cooperative_tensor<PMatT, decltype(V_mat), float>();

    auto m_prev = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto m_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto l_sum  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();
    auto l_cur  = op_qk.template get_row_reduction_destination_cooperative_tensor<decltype(q_slice), decltype(K_mat), float>();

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

    constexpr uint NTHREADS = NSG * 32;
    constexpr uint KV_U4 = (BK * D) / 16;

    for (int kv = 0; kv < S_K_REAL; kv += BK) {
        const device uint4* k_src4 = (const device uint4*)(k_ptr + ulong(kv) * ulong(D));
        threadgroup uint4*  k_dst4 = (threadgroup uint4*)K_tg;
        const device uint4* v_src4 = (const device uint4*)(v_ptr + ulong(kv) * ulong(D));
        threadgroup uint4*  v_dst4 = (threadgroup uint4*)V_tg;
        for (uint i = tid; i < KV_U4; i += NTHREADS) {
            k_dst4[i] = k_src4[i];
            v_dst4[i] = v_src4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(q_reg, K_mat, s_i32);

        float k_sc = ks_ptr[kv / BK];
        int valid_k = S_K_REAL - kv;
        bool tail = (valid_k < BK);
        int sg_q_off = int(sg_id) * BQ;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_i32.get_capacity(); ++i) {
            if (s_i32.is_valid_element(i)) {
                auto idx = s_i32.get_multidimensional_index(i);
                float val = float(s_i32[i]) * (qs_sh[sg_q_off + idx[1]] * k_sc);
                s_f32[i] = (tail && idx[0] >= valid_k) ? -1e30f : val;
            }
        }

        reduce_rows(s_f32, m_cur, reduction_operation::max, -1e30f);

        auto alpha = m_cur;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < m_prev.get_capacity(); ++i) {
            if (m_prev.is_valid_element(i)) {
                float mn = max(m_prev[i], m_cur[i]);
                float a = metal::fast::exp2(m_prev[i] - mn);
                alpha[i] = a;
                m_prev[i] = mn;
                l_sum[i] *= a;
            }
        }

        #pragma clang loop unroll(full)
        for (auto it = s_f32.begin(); it != s_f32.end(); ++it) {
            auto m_it = m_prev.map_iterator(it);
            *it = metal::fast::exp2(*it - *m_it);
        }
        reduce_rows(s_f32, l_cur, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < l_sum.get_capacity(); ++i) {
            if (l_sum.is_valid_element(i)) l_sum[i] += l_cur[i];
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_f32.get_capacity(); ++i) {
            if (s_f32.is_valid_element(i)) p_i8[i] = int8_t(rint(s_f32[i] * 127.0f));
        }
        auto p_left = op_pv.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>(p_i8);
        op_pv.run(p_left, V_mat, do_i32);

        #pragma clang loop unroll(full)
        for (auto it = o_ct.begin(); it != o_ct.end(); ++it) {
            auto a_it = alpha.map_iterator(it);
            *it *= (*a_it);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) o_ct[i] += float(do_i32[i]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
        #pragma clang loop unroll(full)
        for (auto it = o_ct.begin(); it != o_ct.end(); ++it) {
            auto l_it = l_sum.map_iterator(it);
            *it /= (*l_it);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_ct.get_capacity(); ++i) {
            if (o_ct.is_valid_element(i)) {
                auto idx = o_ct.get_multidimensional_index(i);
                o_ptr[ulong(q_row_base + idx[1]) * ulong(D) + ulong(idx[0])] = bfloat(o_ct[i] * vs_sh[idx[0]]);
            }
        }
    }
"""


def run_suite(label: str, H: int, Sq: int, Sk: int, D: int = 128):
    print(f"\n================ {label}: H={H} Sq={Sq} Sk={Sk} D={D} ================", flush=True)
    Sq_pad = ((Sq + 127) // 128) * 128
    Sk_pad = ((Sk + 127) // 128) * 128
    scale = D ** -0.5
    scale_log2e = scale * 1.4426950408889634
    flops = 4.0 * H * Sq * Sk * D

    mx.random.seed(42)
    q = mx.random.normal((H, 1, Sq, D)).astype(mx.bfloat16)
    k = mx.random.normal((H, 1, Sk, D)).astype(mx.bfloat16)
    v = mx.random.normal((H, 1, Sk, D)).astype(mx.bfloat16)
    mx.eval(q, k, v)

    def bench(name, fn, ref=None, warmup=2, iters=5):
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
            b = out[..., :Sq, :].astype(mx.float32)
            diff = mx.abs(a - b)
            cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
            mae = float(diff.mean().item())
            err_str = f"  cos={cos:.6f} mae={mae:.5f}"
        tf = flops / (dt / 1000.0) / 1e12
        print(f"  {name:50s}: {dt:7.2f} ms ({tf:6.1f} TF/s){err_str}", flush=True)
        return out

    ref = bench("MLX built-in SDPA (BF16)", lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))

    zq = mx.zeros((H, Sq_pad - Sq, D), dtype=mx.bfloat16)
    zk = mx.zeros((H, Sk_pad - Sk, D), dtype=mx.bfloat16)
    qp = mx.concatenate([q.reshape(H, Sq, D), zq], axis=1)
    vp = mx.concatenate([v.reshape(H, Sk, D), zk], axis=1)
    vpf = vp.astype(mx.float16)

    k_real_f = k.reshape(H, Sk, D).astype(mx.float32)
    k_mean = k_real_f.mean(axis=1, keepdims=True)
    k_sm_pad = mx.concatenate([k_real_f - k_mean, mx.zeros((H, Sk_pad - Sk, D), dtype=mx.float32)], axis=1)
    q_f32 = qp.astype(mx.float32)
    v_f32 = vp.astype(mx.float32)

    q_sc = mx.maximum(mx.abs(q_f32).max(axis=-1) / 127.0, 1e-8)
    q_i8 = mx.clip(mx.round(q_f32 / q_sc[..., None]), -127, 127).astype(mx.int8)
    q_sc_l2 = q_sc * scale_log2e

    v_sc = mx.maximum(mx.abs(v_f32).max(axis=1) / 127.0, 1e-8)
    v_i8 = mx.clip(mx.round(v_f32 / v_sc[:, None, :]), -127, 127).astype(mx.int8)
    mx.eval(vp, vpf, q_i8, q_sc_l2, v_i8, v_sc)

    def make_k(bk):
        kb = k_sm_pad.reshape(H, Sk_pad // bk, bk, D)
        ks = mx.maximum(mx.abs(kb).max(axis=(2, 3)) / 127.0, 1e-8)
        ki = mx.clip(mx.round(kb / ks[:, :, None, None]), -127, 127).astype(mx.int8).reshape(H, Sk_pad, D)
        mx.eval(ki, ks)
        return ki, ks

    k64, ks64 = make_k(64)
    k128, ks128 = make_k(128)

    # Option A1: execution_simdgroups<4> Sage-1
    ka1 = mx.fast.metal_kernel("opt_a_sage1", ["q_i8", "k_i8", "v", "q_scale", "k_scale"], ["out"], OPT_A_SAGE1_SRC, HEADER)
    for dt_name, dt, vx in [("BF16", mx.bfloat16, vp), ("FP16", mx.float16, vpf)]:
        for bq, bk, ki, ks in [(64, 64, k64, ks64), (64, 128, k128, ks128)]:
            def run_fn(vx=vx, dt=dt, bq=bq, bk=bk, ki=ki, ks=ks):
                tg_x = (Sq_pad + bq - 1) // bq
                return ka1(
                    inputs=[q_i8, ki, vx, q_sc_l2, ks],
                    template=[("T", dt), ("BQ", bq), ("BK", bk), ("D", D), ("S_Q_PAD", Sq_pad), ("S_K_REAL", Sk), ("S_K_PAD", Sk_pad)],
                    grid=(tg_x * 128, H, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(H, Sq_pad, D)],
                    output_dtypes=[dt],
                )[0].reshape(H, 1, Sq_pad, D)
            try:
                bench(f"OptA-4SG Sage1 I8+{dt_name} BQ={bq} BK={bk}", run_fn, ref=ref)
            except Exception as e:
                print(f"  OptA-4SG Sage1 I8+{dt_name} BQ={bq} BK={bk}: FAILED {str(e)[:220]}", flush=True)

    # Option A2: execution_simdgroups<4> Sage-2
    ka2 = mx.fast.metal_kernel("opt_a_sage2", ["q_i8", "k_i8", "v_i8", "q_scale", "k_scale", "v_scale"], ["out"], OPT_A_SAGE2_SRC, HEADER)
    for bq, bk, ki, ks in [(64, 64, k64, ks64), (64, 128, k128, ks128)]:
        def run_fn(bq=bq, bk=bk, ki=ki, ks=ks):
            tg_x = (Sq_pad + bq - 1) // bq
            return ka2(
                inputs=[q_i8, ki, v_i8, q_sc_l2, ks, v_sc],
                template=[("BQ", bq), ("BK", bk), ("D", D), ("S_Q_PAD", Sq_pad), ("S_K_REAL", Sk), ("S_K_PAD", Sk_pad)],
                grid=(tg_x * 128, H, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(H, Sq_pad, D)],
                output_dtypes=[mx.bfloat16],
            )[0].reshape(H, 1, Sq_pad, D)
        try:
            bench(f"OptA-4SG Sage2 I8+I8 BQ={bq} BK={bk}", run_fn, ref=ref)
        except Exception as e:
            print(f"  OptA-4SG Sage2 I8+I8 BQ={bq} BK={bk}: FAILED {str(e)[:220]}", flush=True)

    # Option B1: 4-SG shared K_tg/V_tg + single-SG register softmax Sage-1
    kb1 = mx.fast.metal_kernel("opt_b_sage1", ["q_i8", "k_i8", "v", "q_scale", "k_scale"], ["out"], OPT_B_SAGE1_SRC, HEADER)
    for dt_name, dt, vx in [("BF16", mx.bfloat16, vp), ("FP16", mx.float16, vpf)]:
        for bq, bk, nsg, ki, ks in [(32, 64, 4, k64, ks64), (16, 64, 4, k64, ks64), (32, 64, 2, k64, ks64)]:
            def run_fn(vx=vx, dt=dt, bq=bq, bk=bk, nsg=nsg, ki=ki, ks=ks):
                tg_x = (Sq_pad + bq * nsg - 1) // (bq * nsg)
                return kb1(
                    inputs=[q_i8, ki, vx, q_sc_l2, ks],
                    template=[("T", dt), ("BQ", bq), ("BK", bk), ("NSG", nsg), ("D", D), ("S_Q_PAD", Sq_pad), ("S_K_REAL", Sk), ("S_K_PAD", Sk_pad)],
                    grid=(tg_x * 32 * nsg, H, 1),
                    threadgroup=(32 * nsg, 1, 1),
                    output_shapes=[(H, Sq_pad, D)],
                    output_dtypes=[dt],
                )[0].reshape(H, 1, Sq_pad, D)
            try:
                bench(f"OptB-TG Sage1 I8+{dt_name} BQ={bq} BK={bk} NSG={nsg}", run_fn, ref=ref)
            except Exception as e:
                print(f"  OptB-TG Sage1 I8+{dt_name} BQ={bq} BK={bk} NSG={nsg}: FAILED {str(e)[:220]}", flush=True)

    # Option B2: 4-SG shared K_tg/V_i8_tg + single-SG register softmax Sage-2
    kb2 = mx.fast.metal_kernel("opt_b_sage2", ["q_i8", "k_i8", "v_i8", "q_scale", "k_scale", "v_scale"], ["out"], OPT_B_SAGE2_SRC, HEADER)
    for bq, bk, nsg, ki, ks in [(32, 64, 4, k64, ks64), (16, 64, 4, k64, ks64), (32, 128, 4, k128, ks128), (32, 64, 2, k64, ks64)]:
        def run_fn(bq=bq, bk=bk, nsg=nsg, ki=ki, ks=ks):
            tg_x = (Sq_pad + bq * nsg - 1) // (bq * nsg)
            return kb2(
                inputs=[q_i8, ki, v_i8, q_sc_l2, ks, v_sc],
                template=[("BQ", bq), ("BK", bk), ("NSG", nsg), ("D", D), ("S_Q_PAD", Sq_pad), ("S_K_REAL", Sk), ("S_K_PAD", Sk_pad)],
                grid=(tg_x * 32 * nsg, H, 1),
                threadgroup=(32 * nsg, 1, 1),
                output_shapes=[(H, Sq_pad, D)],
                output_dtypes=[mx.bfloat16],
            )[0].reshape(H, 1, Sq_pad, D)
        try:
            bench(f"OptB-TG Sage2 I8+I8 BQ={bq} BK={bk} NSG={nsg}", run_fn, ref=ref)
        except Exception as e:
            print(f"  OptB-TG Sage2 I8+I8 BQ={bq} BK={bk} NSG={nsg}: FAILED {str(e)[:220]}", flush=True)


if __name__ == "__main__":
    run_suite("Track 1 Dense 1344x768", H=14, Sq=31900, Sk=31900)
    run_suite("Track 1 Dense 896x512", H=14, Sq=14900, Sk=14900)
    run_suite("Track 2 LongLive 832x480 PP=4", H=12, Sq=4680, Sk=18720)
