//! Custom fused Metal kernels for MiniMax-H3 DiT and ViT Video VAE.
//!
//! Includes both lossless BF16 kernels AND fused-INT8-quantizing variants for
//! zero-overhead Metal 4 NAX W8A8 + half-bandwidth INT8 RDMA `all_gather`.

use std::sync::OnceLock;

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

// ============================================================================
// 1. Fused RMSNorm + indexed AdaLN modulate (BF16)
// ============================================================================
const RMSNORM_ADALN_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    ulong base4 = ulong(row) * ulong(dim4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device vec<T, 4>* nw4 = (const device vec<T, 4>*)norm_w;
    const device vec<T, 4>* sh4 = (const device vec<T, 4>*)shift;
    const device vec<T, 4>* sc4 = (const device vec<T, 4>*)scale;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;

    float4 xv[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 v = float4(x4[base4 + i]);
        xv[k++] = v;
        local_sq += dot(v, v);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_sq[NUM_SG];
    if (lane == 0) shared_sq[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + shared_sq[3]
                   + shared_sq[4] + shared_sq[5] + shared_sq[6] + shared_sq[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = xv[k++] * inv_rms * float4(nw4[i]);
        float4 sc = float4(sc4[mod_base4 + i]);
        float4 sh = float4(sh4[mod_base4 + i]);
        out4[base4 + i] = vec<T, 4>(normed * (1.0f + sc) + sh);
    }
"#;

// ============================================================================
// 1b. Fused RMSNorm + indexed AdaLN modulate + per-row symmetric INT8 quantize!
//     Outputs `q_out [ROWS, DIM]` (int8) and `s_out [ROWS]` (bf16) directly in ONE pass!
// ============================================================================
const RMSNORM_ADALN_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    ulong base4 = ulong(row) * ulong(dim4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* nw4 = (const device bfloat4*)norm_w;
    const device bfloat4* sh4 = (const device bfloat4*)shift;
    const device bfloat4* sc4 = (const device bfloat4*)scale;
    device char4* q4 = (device char4*)q_out;

    float4 xv[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 v = float4(x4[base4 + i]);
        xv[k++] = v;
        local_sq += dot(v, v);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_v[NUM_SG];
    if (lane == 0) shared_v[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_v[0] + shared_v[1] + shared_v[2] + shared_v[3]
                   + shared_v[4] + shared_v[5] + shared_v[6] + shared_v[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    // Modulate in registers and compute row absmax
    float local_max = 0.0f;
    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = xv[k] * inv_rms * float4(nw4[i]);
        float4 mv = normed * (1.0f + float4(sc4[mod_base4 + i])) + float4(sh4[mod_base4 + i]);
        xv[k++] = mv;
        float4 av = abs(mv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared_v[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(shared_v[0], shared_v[1]), max(shared_v[2], shared_v[3])),
                     max(max(shared_v[4], shared_v[5]), max(shared_v[6], shared_v[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 qv = clamp(rint(xv[k++] * inv_sc), -127.0f, 127.0f);
        q4[base4 + i] = char4(int4(qv));
    }
"#;

// Packed-scale variant (`[M, DIM + 16]` int8, BF16 scale stored at byte offset `DIM`) for 1-call RDMA!
const RMSNORM_ADALN_Q8_PACKED_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    uint stride4 = dim4 + 4; // +16 bytes (16-byte aligned!)
    ulong in_base4 = ulong(row) * ulong(dim4);
    ulong out_base4 = ulong(row) * ulong(stride4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* nw4 = (const device bfloat4*)norm_w;
    const device bfloat4* sh4 = (const device bfloat4*)shift;
    const device bfloat4* sc4 = (const device bfloat4*)scale;
    device char4* q4 = (device char4*)q_out;

    float4 xv[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 v = float4(x4[in_base4 + i]);
        xv[k++] = v;
        local_sq += dot(v, v);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_v[NUM_SG];
    if (lane == 0) shared_v[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_v[0] + shared_v[1] + shared_v[2] + shared_v[3]
                   + shared_v[4] + shared_v[5] + shared_v[6] + shared_v[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    float local_max = 0.0f;
    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = xv[k] * inv_rms * float4(nw4[i]);
        float4 mv = normed * (1.0f + float4(sc4[mod_base4 + i])) + float4(sh4[mod_base4 + i]);
        xv[k++] = mv;
        float4 av = abs(mv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared_v[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(shared_v[0], shared_v[1]), max(shared_v[2], shared_v[3])),
                     max(max(shared_v[4], shared_v[5]), max(shared_v[6], shared_v[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) {
        *(device bfloat*)(q_out + ulong(row) * ulong(DIM + 16) + ulong(DIM)) = sc_bf;
    }

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 qv = clamp(rint(xv[k++] * inv_sc), -127.0f, 127.0f);
        q4[out_base4 + i] = char4(int4(qv));
    }
"#;

// ============================================================================
// 2. Fused Gate-Residual + RMSNorm + indexed AdaLN modulate (BF16)
// ============================================================================
const GATE_RES_RMSNORM_ADALN_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    ulong base4 = ulong(row) * ulong(dim4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device vec<T, 4>* d4 = (const device vec<T, 4>*)delta;
    const device vec<T, 4>* g4 = (const device vec<T, 4>*)gate;
    const device vec<T, 4>* nw4 = (const device vec<T, 4>*)norm_w;
    const device vec<T, 4>* sh4 = (const device vec<T, 4>*)shift;
    const device vec<T, 4>* sc4 = (const device vec<T, 4>*)scale;
    device vec<T, 4>* xnew4 = (device vec<T, 4>*)x_new;
    device vec<T, 4>* hout4 = (device vec<T, 4>*)h_out;

    float4 vals[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 xv = float4(x4[base4 + i]) + float4(g4[mod_base4 + i]) * float4(d4[base4 + i]);
        vec<T, 4> xv_t = vec<T, 4>(xv);
        xnew4[base4 + i] = xv_t;
        float4 xvf = float4(xv_t);
        vals[k++] = xvf;
        local_sq += dot(xvf, xvf);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_sq[NUM_SG];
    if (lane == 0) shared_sq[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + shared_sq[3]
                   + shared_sq[4] + shared_sq[5] + shared_sq[6] + shared_sq[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = vals[k++] * inv_rms * float4(nw4[i]);
        float4 sc = float4(sc4[mod_base4 + i]);
        float4 sh = float4(sh4[mod_base4 + i]);
        hout4[base4 + i] = vec<T, 4>(normed * (1.0f + sc) + sh);
    }
"#;

// ============================================================================
// 2b. Fused Gate-Residual + RMSNorm + indexed AdaLN modulate + INT8 quantize!
//     Outputs `x_new [ROWS, DIM]` (bf16), `q_out [ROWS, DIM]` (int8), `s_out [ROWS]` (bf16)!
// ============================================================================
const GATE_RES_RMSNORM_ADALN_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    ulong base4 = ulong(row) * ulong(dim4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* d4 = (const device bfloat4*)delta;
    const device bfloat4* g4 = (const device bfloat4*)gate;
    const device bfloat4* nw4 = (const device bfloat4*)norm_w;
    const device bfloat4* sh4 = (const device bfloat4*)shift;
    const device bfloat4* sc4 = (const device bfloat4*)scale;
    device bfloat4* xnew4 = (device bfloat4*)x_new;
    device char4* q4 = (device char4*)q_out;

    float4 vals[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 xv = float4(x4[base4 + i]) + float4(g4[mod_base4 + i]) * float4(d4[base4 + i]);
        bfloat4 xv_t = bfloat4(xv);
        xnew4[base4 + i] = xv_t;
        float4 xvf = float4(xv_t);
        vals[k++] = xvf;
        local_sq += dot(xvf, xvf);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_v[NUM_SG];
    if (lane == 0) shared_v[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_v[0] + shared_v[1] + shared_v[2] + shared_v[3]
                   + shared_v[4] + shared_v[5] + shared_v[6] + shared_v[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    float local_max = 0.0f;
    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = vals[k] * inv_rms * float4(nw4[i]);
        float4 mv = normed * (1.0f + float4(sc4[mod_base4 + i])) + float4(sh4[mod_base4 + i]);
        vals[k++] = mv;
        float4 av = abs(mv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared_v[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(shared_v[0], shared_v[1]), max(shared_v[2], shared_v[3])),
                     max(max(shared_v[4], shared_v[5]), max(shared_v[6], shared_v[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 qv = clamp(rint(vals[k++] * inv_sc), -127.0f, 127.0f);
        q4[base4 + i] = char4(int4(qv));
    }
"#;

// Packed-scale variant of Gate-Residual + RMSNorm + AdaLN + INT8 (`[M, DIM + 16]` int8) for 1-call RDMA!
const GATE_RES_RMSNORM_ADALN_Q8_PACKED_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    uint stride4 = dim4 + 4;
    ulong base4 = ulong(row) * ulong(dim4);
    ulong out_base4 = ulong(row) * ulong(stride4);
    int mod_row = adaln_idx[row];
    ulong mod_base4 = ulong(mod_row) * ulong(dim4);

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* d4 = (const device bfloat4*)delta;
    const device bfloat4* g4 = (const device bfloat4*)gate;
    const device bfloat4* nw4 = (const device bfloat4*)norm_w;
    const device bfloat4* sh4 = (const device bfloat4*)shift;
    const device bfloat4* sc4 = (const device bfloat4*)scale;
    device bfloat4* xnew4 = (device bfloat4*)x_new;
    device char4* q4 = (device char4*)q_out;

    float4 vals[8];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 xv = float4(x4[base4 + i]) + float4(g4[mod_base4 + i]) * float4(d4[base4 + i]);
        bfloat4 xv_t = bfloat4(xv);
        xnew4[base4 + i] = xv_t;
        float4 xvf = float4(xv_t);
        vals[k++] = xvf;
        local_sq += dot(xvf, xvf);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float shared_v[NUM_SG];
    if (lane == 0) shared_v[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared_v[0] + shared_v[1] + shared_v[2] + shared_v[3]
                   + shared_v[4] + shared_v[5] + shared_v[6] + shared_v[7];
    float inv_rms = rsqrt(total_sq / float(DIM) + eps);

    float local_max = 0.0f;
    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 normed = vals[k] * inv_rms * float4(nw4[i]);
        float4 mv = normed * (1.0f + float4(sc4[mod_base4 + i])) + float4(sh4[mod_base4 + i]);
        vals[k++] = mv;
        float4 av = abs(mv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared_v[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(shared_v[0], shared_v[1]), max(shared_v[2], shared_v[3])),
                     max(max(shared_v[4], shared_v[5]), max(shared_v[6], shared_v[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) {
        *(device bfloat*)(q_out + ulong(row) * ulong(DIM + 16) + ulong(DIM)) = sc_bf;
    }

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 qv = clamp(rint(vals[k++] * inv_sc), -127.0f, 127.0f);
        q4[out_base4 + i] = char4(int4(qv));
    }
"#;

// ============================================================================
// 3. Fused Gate-Residual
// ============================================================================
const GATE_RES_SRC: &str = r#"
    uint c4 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint dim4 = uint(DIM) / 4;
    if (c4 >= dim4) return;
    int mod_row = adaln_idx[row];
    ulong off4 = ulong(row) * ulong(dim4) + ulong(c4);
    ulong mod_off4 = ulong(mod_row) * ulong(dim4) + ulong(c4);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device vec<T, 4>* d4 = (const device vec<T, 4>*)delta;
    const device vec<T, 4>* g4 = (const device vec<T, 4>*)gate;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    out4[off4] = vec<T, 4>(float4(x4[off4]) + float4(g4[mod_off4]) * float4(d4[off4]));
"#;

// ============================================================================
// 4. Fused QKV deinterleave + QK-RMSNorm + 3D partial RoPE + [H, 1, S_REAL, 128] transpose!
//    Reads only `row < SEQ_REAL` even if `qkv` has padded rows (`seq_pad`), outputting
//    exact unpadded `[HEADS, 1, SEQ_REAL, 128]` ready for SDPA with ZERO slicing!
// ============================================================================
const QKV_QKNORM_ROPE_TRANSPOSE_SRC: &str = r#"
    uint head = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x; // 0..127
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup; // 0..3

    float eps = as_type<float>(EPS_BITS);
    ulong in_base = (ulong(row) * ulong(HEADS) + ulong(head)) * ulong(3 * HEAD_DIM);
    ulong out_off = (ulong(head) * ulong(SEQ_OUT) + ulong(row)) * ulong(HEAD_DIM) + ulong(d);

    float qv = float(qkv[in_base + d]);
    float kv = float(qkv[in_base + uint(HEAD_DIM) + d]);
    v_out[out_off] = qkv[in_base + uint(2 * HEAD_DIM) + d];

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sg_qsq[4];
    threadgroup float sg_ksq[4];

    float qsq = simd_sum(qv * qv);
    float ksq = simd_sum(kv * kv);
    if (lane == 0) {
        sg_qsq[sg_id] = qsq;
        sg_ksq[sg_id] = ksq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = sg_qsq[0] + sg_qsq[1] + sg_qsq[2] + sg_qsq[3];
    float k_tot = sg_ksq[0] + sg_ksq[1] + sg_ksq[2] + sg_ksq[3];
    float q_normed = qv * rsqrt(q_tot / float(HEAD_DIM) + eps) * float(q_norm_w[d]);
    float k_normed = kv * rsqrt(k_tot / float(HEAD_DIM) + eps) * float(k_norm_w[d]);

    if (APPLY_ROPE) {
        sh_q[d] = float(T(q_normed));
        sh_k[d] = float(T(k_normed));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d < uint(ROTARY_DIM)) {
            uint half_rot = uint(ROTARY_DIM) / 2;
            ulong cs_off = ulong(row) * ulong(ROTARY_DIM) + ulong(d);
            float c = float(T(cos_buf[cs_off]));
            float s = float(T(sin_buf[cs_off]));
            float q_rot = (d < half_rot) ? -sh_q[d + half_rot] : sh_q[d - half_rot];
            float k_rot = (d < half_rot) ? -sh_k[d + half_rot] : sh_k[d - half_rot];
            q_out[out_off] = T(sh_q[d] * c + q_rot * s);
            k_out[out_off] = T(sh_k[d] * c + k_rot * s);
        } else {
            q_out[out_off] = T(sh_q[d]);
            k_out[out_off] = T(sh_k[d]);
        }
    } else {
        q_out[out_off] = T(q_normed);
        k_out[out_off] = T(k_normed);
    }
"#;

// ============================================================================
// 5. Fused QKV + QK-Norm + RoPE + Ulysses pack `[WORLD, 3, H_LOCAL, SEQ, 128]`
// ============================================================================
const QKV_QKNORM_ROPE_PACK_ULYSSES_SRC: &str = r#"
    uint head = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint d = thread_position_in_threadgroup.x; // 0..127
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup; // 0..3

    uint peer = head / uint(H_LOCAL);
    uint lh = head - peer * uint(H_LOCAL);

    float eps = as_type<float>(EPS_BITS);
    ulong in_base = (ulong(row) * ulong(HEADS) + ulong(head)) * ulong(3 * HEAD_DIM);

    ulong peer_stride = ulong(3) * ulong(H_LOCAL) * ulong(SEQ) * ulong(HEAD_DIM);
    ulong qkv_stride = ulong(H_LOCAL) * ulong(SEQ) * ulong(HEAD_DIM);
    ulong base_out = ulong(peer) * peer_stride + (ulong(lh) * ulong(SEQ) + ulong(row)) * ulong(HEAD_DIM) + ulong(d);

    float qv = float(qkv[in_base + d]);
    float kv = float(qkv[in_base + uint(HEAD_DIM) + d]);
    packed[base_out + 2 * qkv_stride] = qkv[in_base + uint(2 * HEAD_DIM) + d];

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sg_qsq[4];
    threadgroup float sg_ksq[4];

    float qsq = simd_sum(qv * qv);
    float ksq = simd_sum(kv * kv);
    if (lane == 0) {
        sg_qsq[sg_id] = qsq;
        sg_ksq[sg_id] = ksq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = sg_qsq[0] + sg_qsq[1] + sg_qsq[2] + sg_qsq[3];
    float k_tot = sg_ksq[0] + sg_ksq[1] + sg_ksq[2] + sg_ksq[3];
    float q_normed = qv * rsqrt(q_tot / float(HEAD_DIM) + eps) * float(q_norm_w[d]);
    float k_normed = kv * rsqrt(k_tot / float(HEAD_DIM) + eps) * float(k_norm_w[d]);

    sh_q[d] = float(T(q_normed));
    sh_k[d] = float(T(k_normed));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < uint(ROTARY_DIM)) {
        uint half_rot = uint(ROTARY_DIM) / 2;
        ulong cs_off = ulong(row) * ulong(ROTARY_DIM) + ulong(d);
        float c = float(T(cos_buf[cs_off]));
        float s = float(T(sin_buf[cs_off]));
        float q_rot = (d < half_rot) ? -sh_q[d + half_rot] : sh_q[d - half_rot];
        float k_rot = (d < half_rot) ? -sh_k[d + half_rot] : sh_k[d - half_rot];
        packed[base_out] = T(sh_q[d] * c + q_rot * s);
        packed[base_out + qkv_stride] = T(sh_k[d] * c + k_rot * s);
    } else {
        packed[base_out] = T(sh_q[d]);
        packed[base_out + qkv_stride] = T(sh_k[d]);
    }
"#;

// ============================================================================
// 6. Fused SDPA output transpose + zero-pad `[H, 1, SEQ_IN, D]` -> `[SEQ_OUT, H * D]`
//    Eliminates 408 MB concatenate_axis padding copies!
// ============================================================================
const ATTN_OUT_TRANSPOSE_PAD_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint hd4 = uint(HEAD_DIM) / 4;
    uint tot_col4 = uint(HEADS) * hd4;
    if (col4 >= tot_col4) return;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    ulong out_off4 = ulong(row) * ulong(tot_col4) + ulong(col4);
    if (row >= uint(SEQ_IN)) {
        out4[out_off4] = vec<T, 4>(T(0));
        return;
    }
    uint h = col4 / hd4;
    uint d4 = col4 - h * hd4;
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    ulong in_off4 = (ulong(h) * ulong(SEQ_IN) + ulong(row)) * ulong(hd4) + ulong(d4);
    out4[out_off4] = x4[in_off4];
"#;

// ============================================================================
// 6b. Fused SDPA output transpose + zero-pad + per-row INT8 quantize!
//     `[H, 1, SEQ_IN, 128]` -> `q_out [SEQ_OUT, H*128]` (int8) + `s_out [SEQ_OUT]` (bf16)
//     Grid: (256, SEQ_OUT, 1), threadgroup: (256, 1, 1)
// ============================================================================
const ATTN_OUT_TRANSPOSE_PAD_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    uint hd4 = uint(HEAD_DIM) / 4;
    uint tot_col4 = uint(HEADS) * hd4;
    device char4* q4 = (device char4*)q_out;

    if (row >= uint(SEQ_IN)) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        ulong base4 = ulong(row) * ulong(tot_col4);
        for (uint c4 = tid; c4 < tot_col4; c4 += THREADS) {
            q4[base4 + c4] = char4(0);
        }
        return;
    }

    const device bfloat4* x4 = (const device bfloat4*)x;
    // HEADS<=56, hd4=32 -> tot_col4<=1792 -> at most 7 vec4s per thread! (for TP4: 14*32=448 -> 2 vec4s!)
    float4 vals[8];
    float local_max = 0.0f;
    uint k = 0;
    for (uint c4 = tid; c4 < tot_col4; c4 += THREADS) {
        uint h = c4 / hd4;
        uint d4 = c4 - h * hd4;
        ulong in_off4 = (ulong(h) * ulong(SEQ_IN) + ulong(row)) * ulong(hd4) + ulong(d4);
        float4 v = float4(x4[in_off4]);
        vals[k++] = v;
        float4 av = abs(v);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup float sh[NUM_SG];
    if (lane == 0) sh[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(sh[0], sh[1]), max(sh[2], sh[3])),
                     max(max(sh[4], sh[5]), max(sh[6], sh[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    ulong base4 = ulong(row) * ulong(tot_col4);
    k = 0;
    for (uint c4 = tid; c4 < tot_col4; c4 += THREADS) {
        q4[base4 + c4] = char4(int4(clamp(rint(vals[k++] * inv_sc), -127.0f, 127.0f)));
    }
"#;

// ============================================================================
// 7. Fused SwiGLU packed `[ROWS, 2 * FFN]` -> `[ROWS, FFN]` (BF16)
// ============================================================================
const SWIGLU_PACKED_SRC: &str = r#"
    uint col4 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint ffn4 = uint(FFN) / 4;
    if (col4 >= ffn4) return;
    const device vec<T, 4>* fc4 = (const device vec<T, 4>*)fc1;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    ulong in_base4 = ulong(row) * ulong(2 * ffn4);
    float4 g = float4(fc4[in_base4 + col4]);
    float4 u = float4(fc4[in_base4 + ffn4 + col4]);
    float4 sg = g / (1.0f + metal::exp(-g));
    out4[ulong(row) * ulong(ffn4) + col4] = vec<T, 4>(sg * u);
"#;

// ============================================================================
// 7b. Fused SwiGLU packed + per-row INT8 quantize!
//     `[ROWS, 2 * FFN]` -> `q_out [ROWS, FFN]` (int8) + `s_out [ROWS]` (bf16)
//     Grid: (256, ROWS, 1), threadgroup: (256, 1, 1)
// ============================================================================
const SWIGLU_PACKED_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    uint ffn4 = uint(FFN) / 4;
    ulong in_base4 = ulong(row) * ulong(2 * ffn4);
    ulong out_base4 = ulong(row) * ulong(ffn4);
    const device bfloat4* fc4 = (const device bfloat4*)fc1;
    device char4* q4 = (device char4*)q_out;

    // For TP4: FFN=3584 -> ffn4=896 -> only 4 vec4s per thread! (Full 14336 -> 14 vec4s)
    float4 vals[16];
    float local_max = 0.0f;
    uint k = 0;
    for (uint c4 = tid; c4 < ffn4; c4 += THREADS) {
        float4 g = float4(fc4[in_base4 + c4]);
        float4 u = float4(fc4[in_base4 + ffn4 + c4]);
        float4 v = (g / (1.0f + metal::exp(-g))) * u;
        vals[k++] = v;
        float4 av = abs(v);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float sg_max = simd_max(local_max);
    threadgroup float sh[NUM_SG];
    if (lane == 0) sh[sg_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = max(max(max(sh[0], sh[1]), max(sh[2], sh[3])),
                     max(max(sh[4], sh[5]), max(sh[6], sh[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    k = 0;
    for (uint c4 = tid; c4 < ffn4; c4 += THREADS) {
        q4[out_base4 + c4] = char4(int4(clamp(rint(vals[k++] * inv_sc), -127.0f, 127.0f)));
    }
"#;

// ============================================================================
// 8. Fused ViT Video VAE QKV + unaffine FP32 QK-RMSNorm + 3D partial RoPE + transpose
// ============================================================================
const VIT_QKV_QKNORM_ROPE_SRC: &str = r#"
    uint h = threadgroup_position_in_grid.x;
    uint n = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint d = thread_position_in_threadgroup.x; // 0..63
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup; // 0..1

    float eps = as_type<float>(EPS_BITS);
    ulong in_base = ((ulong(b) * ulong(SEQ) + ulong(n)) * ulong(HEADS) + ulong(h)) * ulong(3 * HEAD_DIM);
    ulong out_off = ((ulong(b) * ulong(HEADS) + ulong(h)) * ulong(SEQ) + ulong(n)) * ulong(HEAD_DIM) + ulong(d);

    float qv = float(qkv[in_base + d]);
    float kv = float(qkv[in_base + uint(HEAD_DIM) + d]);
    v_out[out_off] = qkv[in_base + uint(2 * HEAD_DIM) + d];

    threadgroup float sh_q[64];
    threadgroup float sh_k[64];
    threadgroup float sg_qsq[2];
    threadgroup float sg_ksq[2];

    float qsq = simd_sum(qv * qv);
    float ksq = simd_sum(kv * kv);
    if (lane == 0) {
        sg_qsq[sg_id] = qsq;
        sg_ksq[sg_id] = ksq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_tot = sg_qsq[0] + sg_qsq[1];
    float k_tot = sg_ksq[0] + sg_ksq[1];
    sh_q[d] = float(T(qv * rsqrt(q_tot / float(HEAD_DIM) + eps)));
    sh_k[d] = float(T(kv * rsqrt(k_tot / float(HEAD_DIM) + eps)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < uint(ROTARY_DIM)) {
        uint half_rot = uint(ROTARY_DIM) / 2;
        ulong cs_off = (ulong(b) * ulong(SEQ) + ulong(n)) * ulong(ROTARY_DIM) + ulong(d);
        float c = float(T(cos_buf[cs_off]));
        float s = float(T(sin_buf[cs_off]));
        float q_rot = (d < half_rot) ? -sh_q[d + half_rot] : sh_q[d - half_rot];
        float k_rot = (d < half_rot) ? -sh_k[d + half_rot] : sh_k[d - half_rot];
        q_out[out_off] = T(sh_q[d] * c + q_rot * s);
        k_out[out_off] = T(sh_k[d] * c + k_rot * s);
    } else {
        q_out[out_off] = T(sh_q[d]);
        k_out[out_off] = T(sh_k[d]);
    }
"#;

// ============================================================================
// 9. Fused ViT Video VAE FP32-accumulated RMSNorm + Scale-Residual kernels
// ============================================================================
const VIT_RMSNORM_F32_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4; // 2048/4 = 512 -> 2 vec4s per thread!
    ulong base4 = ulong(row) * ulong(dim4);

    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device float4* nw4 = (const device float4*)norm_w;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;

    float4 xv[4];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        float4 v = float4(x4[base4 + i]);
        xv[k++] = v;
        local_sq += dot(v, v);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float sh[NUM_SG];
    if (lane == 0) sh[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float inv_rms = rsqrt(tot / float(DIM) + eps);

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        out4[base4 + i] = vec<T, 4>(xv[k++] * inv_rms * nw4[i]);
    }
"#;

const VIT_SCALE_RES_RMSNORM_F32_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint THREADS = 256;
    constexpr uint NUM_SG = 8;

    float eps = as_type<float>(EPS_BITS);
    uint dim4 = uint(DIM) / 4;
    ulong base4 = ulong(row) * ulong(dim4);

    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device vec<T, 4>* d4 = (const device vec<T, 4>*)delta;
    const device vec<T, 4>* sc4 = (const device vec<T, 4>*)scale;
    const device float4* nw4 = (const device float4*)norm_w;
    device vec<T, 4>* xnew4 = (device vec<T, 4>*)x_new;
    device vec<T, 4>* hout4 = (device vec<T, 4>*)h_out;

    float4 vals[4];
    float local_sq = 0.0f;
    uint k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        vec<T, 4> xn = x4[base4 + i] + d4[base4 + i] * sc4[i];
        xnew4[base4 + i] = xn;
        float4 v = float4(xn);
        vals[k++] = v;
        local_sq += dot(v, v);
    }

    float sg_sq = simd_sum(local_sq);
    threadgroup float sh[NUM_SG];
    if (lane == 0) sh[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float inv_rms = rsqrt(tot / float(DIM) + eps);

    k = 0;
    for (uint i = tid; i < dim4; i += THREADS) {
        hout4[base4 + i] = vec<T, 4>(vals[k++] * inv_rms * nw4[i]);
    }
"#;

const VIT_SCALE_RES_SRC: &str = r#"
    uint c4 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint dim4 = uint(DIM) / 4;
    if (c4 >= dim4) return;
    ulong off4 = ulong(row) * ulong(dim4) + ulong(c4);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;
    const device vec<T, 4>* d4 = (const device vec<T, 4>*)delta;
    const device vec<T, 4>* sc4 = (const device vec<T, 4>*)scale;
    device vec<T, 4>* out4 = (device vec<T, 4>*)out;
    out4[off4] = x4[off4] + d4[off4] * sc4[c4];
"#;

static K_RMSNORM_ADALN: OnceLock<MetalKernel> = OnceLock::new();
static K_RMSNORM_ADALN_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_GATE_RMSNORM_ADALN: OnceLock<MetalKernel> = OnceLock::new();
static K_GATE_RMSNORM_ADALN_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_GATE_RES: OnceLock<MetalKernel> = OnceLock::new();
static K_QKV_ROPE: OnceLock<MetalKernel> = OnceLock::new();
static K_QKV_ULYSSES: OnceLock<MetalKernel> = OnceLock::new();
static K_ATTN_TRANSPOSE_PAD: OnceLock<MetalKernel> = OnceLock::new();
static K_ATTN_TRANSPOSE_PAD_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_SWIGLU_PACKED: OnceLock<MetalKernel> = OnceLock::new();
static K_SWIGLU_PACKED_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_VIT_QKV_ROPE: OnceLock<MetalKernel> = OnceLock::new();
static K_VIT_RMSNORM: OnceLock<MetalKernel> = OnceLock::new();
static K_VIT_SCALE_RES_RMSNORM: OnceLock<MetalKernel> = OnceLock::new();
static K_VIT_SCALE_RES: OnceLock<MetalKernel> = OnceLock::new();

pub fn fused_rmsnorm_adaln_modulate(
    x: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<Array, Exception> {
    let k = K_RMSNORM_ADALN.get_or_init(|| {
        MetalKernel::new(
            "h3_rmsnorm_adaln_v2",
            &["x", "norm_w", "shift", "scale", "adaln_idx"],
            &["out"],
            RMSNORM_ADALN_SRC,
            "",
        )
        .expect("create h3_rmsnorm_adaln_v2")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let dtype = x.dtype();
    let out_shape = [rows, dim];
    let outs = k.apply(
        &[x, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&out_shape, dtype)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_rmsnorm_adaln_modulate_q8(
    x: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<(Array, Array), Exception> {
    let k = K_RMSNORM_ADALN_Q8.get_or_init(|| {
        MetalKernel::new(
            "h3_rmsnorm_adaln_q8",
            &["x", "norm_w", "shift", "scale", "adaln_idx"],
            &["q_out", "s_out"],
            RMSNORM_ADALN_Q8_SRC,
            "",
        )
        .expect("create h3_rmsnorm_adaln_q8")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let q_sh = [rows, dim];
    let s_sh = [rows];
    let mut outs = k.apply(
        &[x, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&q_sh, Dtype::Int8), (&s_sh, Dtype::Bfloat16)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, s))
}

pub fn fused_rmsnorm_adaln_modulate_q8_packed(
    x: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "h3_rmsnorm_adaln_q8_packed",
            &["x", "norm_w", "shift", "scale", "adaln_idx"],
            &["q_out"],
            RMSNORM_ADALN_Q8_PACKED_SRC,
            "",
        )
        .expect("create h3_rmsnorm_adaln_q8_packed")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let q_sh = [rows, dim + 16];
    let outs = k.apply(
        &[x, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&q_sh, Dtype::Int8)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_gate_residual_rmsnorm_modulate_q8_packed(
    x: &Array,
    delta: &Array,
    gate: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let k = K.get_or_init(|| {
        MetalKernel::new(
            "h3_gate_res_rmsnorm_adaln_q8_packed",
            &["x", "delta", "gate", "norm_w", "shift", "scale", "adaln_idx"],
            &["x_new", "q_out"],
            GATE_RES_RMSNORM_ADALN_Q8_PACKED_SRC,
            "",
        )
        .expect("create h3_gate_res_rmsnorm_adaln_q8_packed")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let x_sh = [rows, dim];
    let q_sh = [rows, dim + 16];
    let mut outs = k.apply(
        &[x, delta, gate, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&x_sh, Dtype::Bfloat16), (&q_sh, Dtype::Int8)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let q = outs.pop().unwrap();
    let x_new = outs.pop().unwrap();
    Ok((x_new, q))
}

pub fn fused_gate_residual_rmsnorm_modulate(
    x: &Array,
    delta: &Array,
    gate: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<(Array, Array), Exception> {
    let k = K_GATE_RMSNORM_ADALN.get_or_init(|| {
        MetalKernel::new(
            "h3_gate_res_rmsnorm_adaln_v2",
            &["x", "delta", "gate", "norm_w", "shift", "scale", "adaln_idx"],
            &["x_new", "h_out"],
            GATE_RES_RMSNORM_ADALN_SRC,
            "",
        )
        .expect("create h3_gate_res_rmsnorm_adaln_v2")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let dtype = x.dtype();
    let out_shape = [rows, dim];
    let mut outs = k.apply(
        &[x, delta, gate, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&out_shape, dtype), (&out_shape, dtype)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    let h_out = outs.pop().unwrap();
    let x_new = outs.pop().unwrap();
    Ok((x_new, h_out))
}

pub fn fused_gate_residual_rmsnorm_modulate_q8(
    x: &Array,
    delta: &Array,
    gate: &Array,
    norm_w: &Array,
    shift: &Array,
    scale: &Array,
    adaln_idx: &Array,
    eps: f32,
) -> Result<(Array, Array, Array), Exception> {
    let k = K_GATE_RMSNORM_ADALN_Q8.get_or_init(|| {
        MetalKernel::new(
            "h3_gate_res_rmsnorm_adaln_q8",
            &["x", "delta", "gate", "norm_w", "shift", "scale", "adaln_idx"],
            &["x_new", "q_out", "s_out"],
            GATE_RES_RMSNORM_ADALN_Q8_SRC,
            "",
        )
        .expect("create h3_gate_res_rmsnorm_adaln_q8")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let x_sh = [rows, dim];
    let q_sh = [rows, dim];
    let s_sh = [rows];
    let mut outs = k.apply(
        &[x, delta, gate, norm_w, shift, scale, adaln_idx],
        &Launch {
            outputs: &[(&x_sh, Dtype::Bfloat16), (&q_sh, Dtype::Int8), (&s_sh, Dtype::Bfloat16)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    let x_new = outs.pop().unwrap();
    Ok((x_new, q, s))
}

pub fn fused_gate_residual(
    x: &Array,
    delta: &Array,
    gate: &Array,
    adaln_idx: &Array,
) -> Result<Array, Exception> {
    let k = K_GATE_RES.get_or_init(|| {
        MetalKernel::new(
            "h3_gate_res_v2",
            &["x", "delta", "gate", "adaln_idx"],
            &["out"],
            GATE_RES_SRC,
            "",
        )
        .expect("create h3_gate_res_v2")
    });
    let sh = x.shape();
    let [rows, dim] = [sh[0], sh[1]];
    let dim4 = dim / 4;
    let grid_x = ((dim4 + 255) / 256) * 256;
    let dtype = x.dtype();
    let out_shape = [rows, dim];
    let outs = k.apply(
        &[x, delta, gate, adaln_idx],
        &Launch {
            outputs: &[(&out_shape, dtype)],
            grid: [grid_x, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// Fused QKV deinterleave + QK-RMSNorm + RoPE + transpose directly to `[HEADS, 1, seq_out, 128]`.
/// `seq_out` may be `<= qkv.shape()[0]` (trims padded tail rows with zero extra slice copy!).
pub fn fused_qkv_qknorm_rope_transpose_seq(
    qkv: &Array,
    q_norm_w: &Array,
    k_norm_w: &Array,
    cos: &Array,
    sin: &Array,
    seq_out: i32,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    apply_rope: bool,
    eps: f32,
) -> Result<(Array, Array, Array), Exception> {
    assert_eq!(head_dim, 128);
    let k = K_QKV_ROPE.get_or_init(|| {
        MetalKernel::new(
            "h3_qkv_qknorm_rope_t_v3",
            &["qkv", "q_norm_w", "k_norm_w", "cos_buf", "sin_buf"],
            &["q_out", "k_out", "v_out"],
            QKV_QKNORM_ROPE_TRANSPOSE_SRC,
            "",
        )
        .expect("create h3_qkv_qknorm_rope_t_v3")
    });
    let dtype = qkv.dtype();
    let out_shape = [heads, 1, seq_out, head_dim];
    let mut outs = k.apply(
        &[qkv, q_norm_w, k_norm_w, cos, sin],
        &Launch {
            outputs: &[(&out_shape, dtype), (&out_shape, dtype), (&out_shape, dtype)],
            grid: [heads * 128, seq_out, 1],
            threadgroup: [128, 1, 1],
            ints: &[
                ("SEQ_OUT", seq_out),
                ("HEADS", heads),
                ("HEAD_DIM", head_dim),
                ("ROTARY_DIM", rotary_dim),
                ("EPS_BITS", eps.to_bits() as i32),
            ],
            dtypes: &[("T", dtype)],
            bools: &[("APPLY_ROPE", apply_rope)],
        },
    )?;
    let v = outs.pop().unwrap();
    let k_arr = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, k_arr, v))
}

pub fn fused_qkv_qknorm_rope_transpose(
    qkv: &Array,
    q_norm_w: &Array,
    k_norm_w: &Array,
    cos: &Array,
    sin: &Array,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    apply_rope: bool,
    eps: f32,
) -> Result<(Array, Array, Array), Exception> {
    let seq = qkv.shape()[0];
    fused_qkv_qknorm_rope_transpose_seq(
        qkv, q_norm_w, k_norm_w, cos, sin, seq, heads, head_dim, rotary_dim, apply_rope, eps,
    )
}

pub fn fused_qkv_qknorm_rope_pack_ulysses(
    qkv: &Array,
    q_norm_w: &Array,
    k_norm_w: &Array,
    cos: &Array,
    sin: &Array,
    world: i32,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
) -> Result<Array, Exception> {
    assert_eq!(head_dim, 128);
    assert_eq!(heads % world, 0);
    let h_local = heads / world;
    let k = K_QKV_ULYSSES.get_or_init(|| {
        MetalKernel::new(
            "h3_qkv_ulysses_pack_v2",
            &["qkv", "q_norm_w", "k_norm_w", "cos_buf", "sin_buf"],
            &["packed"],
            QKV_QKNORM_ROPE_PACK_ULYSSES_SRC,
            "",
        )
        .expect("create h3_qkv_ulysses_pack_v2")
    });
    let seq = qkv.shape()[0];
    let dtype = qkv.dtype();
    let out_shape = [world, 3, h_local, seq, head_dim];
    let outs = k.apply(
        &[qkv, q_norm_w, k_norm_w, cos, sin],
        &Launch {
            outputs: &[(&out_shape, dtype)],
            grid: [heads * 128, seq, 1],
            threadgroup: [128, 1, 1],
            ints: &[
                ("SEQ", seq),
                ("HEADS", heads),
                ("H_LOCAL", h_local),
                ("HEAD_DIM", head_dim),
                ("ROTARY_DIM", rotary_dim),
                ("EPS_BITS", eps.to_bits() as i32),
            ],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

/// Transpose `[H, 1, seq_in, D]` (or `[1, H, seq_in, D]`) -> `[seq_out, H * D]` with zero-padded tail!
pub fn fused_attn_out_transpose_pad(x: &Array, seq_out: i32) -> Result<Array, Exception> {
    let k = K_ATTN_TRANSPOSE_PAD.get_or_init(|| {
        MetalKernel::new(
            "h3_attn_out_t_pad",
            &["x"],
            &["out"],
            ATTN_OUT_TRANSPOSE_PAD_SRC,
            "",
        )
        .expect("create h3_attn_out_t_pad")
    });
    let sh = x.shape();
    let heads = sh[0].max(sh[1]);
    let seq_in = sh[2];
    let head_dim = sh[3];
    let tot_col4 = heads * (head_dim / 4);
    let grid_x = ((tot_col4 + 255) / 256) * 256;
    let dtype = x.dtype();
    let out_shape = [seq_out, heads * head_dim];
    let outs = k.apply(
        &[x],
        &Launch {
            outputs: &[(&out_shape, dtype)],
            grid: [grid_x, seq_out, 1],
            threadgroup: [256, 1, 1],
            ints: &[("SEQ_IN", seq_in), ("HEADS", heads), ("HEAD_DIM", head_dim)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_attn_out_transpose(x: &Array) -> Result<Array, Exception> {
    let seq_in = x.shape()[2];
    fused_attn_out_transpose_pad(x, seq_in)
}

pub fn fused_attn_out_transpose_pad_q8(x: &Array, seq_out: i32) -> Result<(Array, Array), Exception> {
    let k = K_ATTN_TRANSPOSE_PAD_Q8.get_or_init(|| {
        MetalKernel::new(
            "h3_attn_out_t_pad_q8",
            &["x"],
            &["q_out", "s_out"],
            ATTN_OUT_TRANSPOSE_PAD_Q8_SRC,
            "",
        )
        .expect("create h3_attn_out_t_pad_q8")
    });
    let sh = x.shape();
    let heads = sh[0].max(sh[1]);
    let seq_in = sh[2];
    let head_dim = sh[3];
    let q_sh = [seq_out, heads * head_dim];
    let s_sh = [seq_out];
    let mut outs = k.apply(
        &[x],
        &Launch {
            outputs: &[(&q_sh, Dtype::Int8), (&s_sh, Dtype::Bfloat16)],
            grid: [256, seq_out, 1],
            threadgroup: [256, 1, 1],
            ints: &[("SEQ_IN", seq_in), ("HEADS", heads), ("HEAD_DIM", head_dim)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, s))
}

pub fn fused_swiglu_packed(fc1: &Array) -> Result<Array, Exception> {
    let k = K_SWIGLU_PACKED.get_or_init(|| {
        MetalKernel::new(
            "h3_swiglu_packed_v2",
            &["fc1"],
            &["out"],
            SWIGLU_PACKED_SRC,
            "",
        )
        .expect("create h3_swiglu_packed_v2")
    });
    let sh = fc1.shape();
    let rows = sh[0];
    let ffn = sh[1] / 2;
    let ffn4 = ffn / 4;
    let grid_x = ((ffn4 + 255) / 256) * 256;
    let dtype = fc1.dtype();
    let out_shape = [rows, ffn];
    let outs = k.apply(
        &[fc1],
        &Launch {
            outputs: &[(&out_shape, dtype)],
            grid: [grid_x, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("FFN", ffn)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

pub fn fused_swiglu_packed_q8(fc1: &Array) -> Result<(Array, Array), Exception> {
    let k = K_SWIGLU_PACKED_Q8.get_or_init(|| {
        MetalKernel::new(
            "h3_swiglu_packed_q8",
            &["fc1"],
            &["q_out", "s_out"],
            SWIGLU_PACKED_Q8_SRC,
            "",
        )
        .expect("create h3_swiglu_packed_q8")
    });
    let sh = fc1.shape();
    let rows = sh[0];
    let ffn = sh[1] / 2;
    let q_sh = [rows, ffn];
    let s_sh = [rows];
    let mut outs = k.apply(
        &[fc1],
        &Launch {
            outputs: &[(&q_sh, Dtype::Int8), (&s_sh, Dtype::Bfloat16)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("FFN", ffn)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, s))
}

pub fn fused_vit_qkv_qknorm_rope(
    qkv: &Array,
    cos: &Array,
    sin: &Array,
    batch: i32,
    seq: i32,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
) -> Result<(Array, Array, Array), Exception> {
    assert_eq!(head_dim, 64);
    let k = K_VIT_QKV_ROPE.get_or_init(|| {
        MetalKernel::new(
            "h3_vit_qkv_rope_v2",
            &["qkv", "cos_buf", "sin_buf"],
            &["q_out", "k_out", "v_out"],
            VIT_QKV_QKNORM_ROPE_SRC,
            "",
        )
        .expect("create h3_vit_qkv_rope_v2")
    });
    let dtype = qkv.dtype();
    let out_shape = [batch, heads, seq, head_dim];
    let mut outs = k.apply(
        &[qkv, cos, sin],
        &Launch {
            outputs: &[(&out_shape, dtype), (&out_shape, dtype), (&out_shape, dtype)],
            grid: [heads * 64, seq, batch],
            threadgroup: [64, 1, 1],
            ints: &[
                ("SEQ", seq),
                ("HEADS", heads),
                ("HEAD_DIM", head_dim),
                ("ROTARY_DIM", rotary_dim),
                ("EPS_BITS", eps.to_bits() as i32),
            ],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    let v = outs.pop().unwrap();
    let k_arr = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, k_arr, v))
}

pub fn fused_vit_rmsnorm_f32(x: &Array, norm_w: &Array, eps: f32) -> Result<Array, Exception> {
    let k = K_VIT_RMSNORM.get_or_init(|| {
        MetalKernel::new("h3_vit_rmsnorm_f32", &["x", "norm_w"], &["out"], VIT_RMSNORM_F32_SRC, "")
            .expect("create h3_vit_rmsnorm_f32")
    });
    let sh = x.shape();
    let dim = sh[sh.len() - 1];
    let rows: i32 = sh[..sh.len() - 1].iter().product();
    let dtype = x.dtype();
    let x2d = x.reshape(&[rows, dim])?;
    let out_sh = [rows, dim];
    let outs = k.apply(
        &[&x2d, norm_w],
        &Launch {
            outputs: &[(&out_sh, dtype)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    outs.into_iter().next().unwrap().reshape(sh)
}

pub fn fused_vit_scale_res_rmsnorm_f32(
    x: &Array,
    delta: &Array,
    scale: &Array,
    norm_w: &Array,
    eps: f32,
) -> Result<(Array, Array), Exception> {
    let k = K_VIT_SCALE_RES_RMSNORM.get_or_init(|| {
        MetalKernel::new(
            "h3_vit_scale_res_rmsnorm_f32",
            &["x", "delta", "scale", "norm_w"],
            &["x_new", "h_out"],
            VIT_SCALE_RES_RMSNORM_F32_SRC,
            "",
        )
        .expect("create h3_vit_scale_res_rmsnorm_f32")
    });
    let sh = x.shape();
    let dim = sh[sh.len() - 1];
    let rows: i32 = sh[..sh.len() - 1].iter().product();
    let dtype = x.dtype();
    let x2d = x.reshape(&[rows, dim])?;
    let d2d = delta.reshape(&[rows, dim])?;
    let out_sh = [rows, dim];
    let mut outs = k.apply(
        &[&x2d, &d2d, scale, norm_w],
        &Launch {
            outputs: &[(&out_sh, dtype), (&out_sh, dtype)],
            grid: [256, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim), ("EPS_BITS", eps.to_bits() as i32)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    let h = outs.pop().unwrap().reshape(sh)?;
    let xn = outs.pop().unwrap().reshape(sh)?;
    Ok((xn, h))
}

pub fn fused_vit_scale_res(x: &Array, delta: &Array, scale: &Array) -> Result<Array, Exception> {
    let k = K_VIT_SCALE_RES.get_or_init(|| {
        MetalKernel::new("h3_vit_scale_res", &["x", "delta", "scale"], &["out"], VIT_SCALE_RES_SRC, "")
            .expect("create h3_vit_scale_res")
    });
    let sh = x.shape();
    let dim = sh[sh.len() - 1];
    let rows: i32 = sh[..sh.len() - 1].iter().product();
    let dim4 = dim / 4;
    let grid_x = ((dim4 + 255) / 256) * 256;
    let dtype = x.dtype();
    let x2d = x.reshape(&[rows, dim])?;
    let d2d = delta.reshape(&[rows, dim])?;
    let out_sh = [rows, dim];
    let outs = k.apply(
        &[&x2d, &d2d, scale],
        &Launch {
            outputs: &[(&out_sh, dtype)],
            grid: [grid_x, rows, 1],
            threadgroup: [256, 1, 1],
            ints: &[("DIM", dim)],
            dtypes: &[("T", dtype)],
            bools: &[],
        },
    )?;
    outs.into_iter().next().unwrap().reshape(sh)
}
