// Fast simdgroup_half8x8 Chunkwise WY preparation kernel for Mistral 5 GDP (C_tok=16, N=48, K=128, V=64).
// Uses Metal simdgroup_half8x8 hardware matrix units for K@K^T, Q@K^T, L^{-1}@RHS_W, and L^{-1}@RHS_U
// with FP32 triangular inversion and ZERO local-array stack spill!
// Outputs W/U/K_end_T/Q_dec/M in F16; gtot in F32.
// Grid: [32 * nC, 4 * H, 1] -> threadgroups = [nC, H, 1], threadgroup = [32, 4, 1] (4 simdgroups = 128 threads)

uint lane = thread_position_in_threadgroup.x; // 0..31
uint sg   = thread_position_in_threadgroup.y; // 0..3
uint tid  = sg * 32u + lane;                  // 0..127
uint c    = threadgroup_position_in_grid.x;   // 0..nC-1
uint h    = threadgroup_position_in_grid.y;   // 0..H-1

uint seq_len     = conv_qkv_shape[0];
uint H           = a_log_shape[0];
uint conv_stride = conv_qkv_shape[1];    // 704 * H
uint proj_stride = qkv_gate_db_shape[1]; // 772 * H
uint k_off_base  = 128u * H;
uint v_off_base  = 512u * H;
uint dec_off     = 768u * H;
uint beta_off    = 769u * H;

uint t_start = c * 16u;
uint t_valid = (t_start < seq_len) ? min(16u, seq_len - t_start) : 0u;
uint n_valid = t_valid * 3u;

// Total threadgroup memory: 12288 + 4096 + 9216 + 4608 + 192 + 192 = 30,592 B (< 32 KiB)
threadgroup half  s_k[48][128];   // 12,288 B  (reused later for RHS_W / RHS_U!)
threadgroup half  s_q[16][128];   //  4,096 B
threadgroup float s_A[48][48];    //  9,216 B  (holds A, then L_inv = (I + A)^{-1})
threadgroup half  s_Li[48][48];   //  4,608 B  (L_inv cast to half for simdgroup_half8x8 GEMM)
threadgroup float s_cum[48];      //    192 B
threadgroup float s_beta[48];     //    192 B

float lower_bound = params[0];
float q_scale     = params[1];
float neg_exp_a   = -exp(a_log[h]);
float dtb         = dt_bias[h];

// 1. Thread 0 computes cumulative log-decay and sigmoid betas
if (tid == 0u) {
    float running_cum = 0.0f;
    for (uint lt = 0u; lt < 16u; ++lt) {
        if (lt < t_valid) {
            uint proj_row = (t_start + lt) * proj_stride;
            float x_dec = float(qkv_gate_db[proj_row + dec_off + h]) + dtb;
            float sp = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
            float g = max(neg_exp_a * sp, lower_bound);
            running_cum += g;
            uint b_th = proj_row + beta_off + h * 3u;
            for (uint m = 0u; m < 3u; ++m) {
                s_cum[lt * 3u + m] = running_cum;
                s_beta[lt * 3u + m] = 1.0f / (1.0f + exp(-float(qkv_gate_db[b_th + m])));
            }
        } else {
            for (uint m = 0u; m < 3u; ++m) {
                s_cum[lt * 3u + m] = running_cum;
                s_beta[lt * 3u + m] = 0.0f;
            }
        }
    }
    gtot_out[c * H + h] = exp(running_cum);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float c_end = s_cum[47];
uint k_base = lane * 4u;
uint ch = c * H + h;
uint ke_base = ch * (128u * 48u);
uint qd_base = ch * (16u * 128u);

// 2. Load + L2-normalize k[0..47] into s_k and write pre-transposed K_end_out[c, h, 128, 48]
for (uint i = sg; i < 48u; i += 4u) {
    uint lt = i / 3u;
    uint m  = i - lt * 3u;
    float4 k4 = float4(0.0f);
    if (lt < t_valid) {
        uint ko = (t_start + lt) * conv_stride + k_off_base + h * 384u + m * 128u + k_base;
        k4 = float4(float(conv_qkv[ko]), float(conv_qkv[ko + 1u]), float(conv_qkv[ko + 2u]), float(conv_qkv[ko + 3u]));
        float k_ss = simd_sum(dot(k4, k4));
        k4 *= rsqrt(k_ss + 1e-6f);
    }
    s_k[i][k_base + 0u] = half(k4.x);
    s_k[i][k_base + 1u] = half(k4.y);
    s_k[i][k_base + 2u] = half(k4.z);
    s_k[i][k_base + 3u] = half(k4.w);

    float decay_to_end = (lt < t_valid) ? exp(c_end - s_cum[i]) : 0.0f;
    float4 ke = k4 * decay_to_end;
    K_end_out[ke_base + (k_base + 0u) * 48u + i] = half(ke.x);
    K_end_out[ke_base + (k_base + 1u) * 48u + i] = half(ke.y);
    K_end_out[ke_base + (k_base + 2u) * 48u + i] = half(ke.z);
    K_end_out[ke_base + (k_base + 3u) * 48u + i] = half(ke.w);
}

// 3. Load + L2-normalize + scale q[0..15] into s_q and write Q_dec_out[c, h, 16, 128]
for (uint lt = sg; lt < 16u; lt += 4u) {
    float4 q4 = float4(0.0f);
    if (lt < t_valid) {
        uint qo = (t_start + lt) * conv_stride + h * 128u + k_base;
        q4 = float4(float(conv_qkv[qo]), float(conv_qkv[qo + 1u]), float(conv_qkv[qo + 2u]), float(conv_qkv[qo + 3u]));
        float q_ss = simd_sum(dot(q4, q4));
        q4 *= rsqrt(q_ss + 1e-6f) * q_scale;
    }
    s_q[lt][k_base + 0u] = half(q4.x);
    s_q[lt][k_base + 1u] = half(q4.y);
    s_q[lt][k_base + 2u] = half(q4.z);
    s_q[lt][k_base + 3u] = half(q4.w);

    float decay_from_start = (lt < t_valid) ? exp(s_cum[lt * 3u + 2u]) : 0.0f;
    float4 qd = q4 * decay_from_start;
    uint qdo = qd_base + lt * 128u + k_base;
    Q_dec_out[qdo + 0u] = half(qd.x);
    Q_dec_out[qdo + 1u] = half(qd.y);
    Q_dec_out[qdo + 2u] = half(qd.z);
    Q_dec_out[qdo + 3u] = half(qd.w);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4. Compute K @ K^T [48, 48] using simdgroup_half8x8 -> float8x8! (21 lower-tri 8x8 tiles across 4 simdgroups)
uint tile_idx = 0u;
for (uint bi = 0u; bi < 6u; ++bi) {
    for (uint bj = 0u; bj <= bi; ++bj) {
        if ((tile_idx & 3u) == sg) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint k8 = 0u; k8 < 16u; ++k8) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, &s_k[bi * 8u][k8 * 8u], 128u);
                simdgroup_load(b, &s_k[bj * 8u][k8 * 8u], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, &s_A[bi * 8u][bj * 8u], 48u);
        }
        tile_idx++;
    }
}

// 5. Compute M_out = causal(exp(cum[3*lt+2] - cum[j]) * (Q @ K^T)) using simdgroup_half8x8!
//    16x48 = 2x6 = 12 tiles of 8x8 across 4 simdgroups (3 tiles per sg), storing half into s_Li[0..15][0..47]
for (uint t_id = sg; t_id < 12u; t_id += 4u) {
    uint bi = t_id / 6u; // 0..1
    uint bj = t_id % 6u; // 0..5
    simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
    #pragma unroll
    for (uint k8 = 0u; k8 < 16u; ++k8) {
        simdgroup_half8x8 a, b;
        simdgroup_load(a, &s_q[bi * 8u][k8 * 8u], 128u);
        simdgroup_load(b, &s_k[bj * 8u][k8 * 8u], 128u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, &s_Li[bi * 8u][bj * 8u], 48u);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Apply causal mask + exp decay to M_out and scale lower-tri s_A in parallel (all 128 threads)
uint m_base = ch * (16u * 48u);
for (uint idx = tid; idx < 768u; idx += 128u) {
    uint lt = idx / 48u;
    uint j  = idx - lt * 48u;
    uint max_j = lt * 3u + 2u;
    float val = (lt < t_valid && j <= max_j) ? (exp(s_cum[max_j] - s_cum[j]) * float(s_Li[lt][j])) : 0.0f;
    M_out[m_base + idx] = half(val);
}

for (uint idx = tid; idx < 2304u; idx += 128u) {
    uint i = idx / 48u;
    uint j = idx - i * 48u;
    if (i > j) {
        s_A[i][j] = s_beta[i] * exp(s_cum[i] - s_cum[j]) * s_A[i][j];
    } else {
        s_A[i][j] = (i == j) ? 1.0f : 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 6. Invert unit lower-triangular L = (I + A) directly into s_Li[48][48] (47 barriers instead of 94!)
//    s_A stays read-only (holds A), while s_Li[k][j] holds finalized L_inv for all k < i!
if (tid < 48u) {
    s_Li[tid][tid] = half(1.0f);
    for (uint j = tid + 1u; j < 48u; ++j) {
        s_Li[tid][j] = half(0.0f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = 1u; i < 48u; ++i) {
    if (tid < i) {
        float acc = -s_A[i][tid];
        for (uint k = tid + 1u; k < i; ++k) {
            acc = fma(-s_A[i][k], float(s_Li[k][tid]), acc);
        }
        s_Li[i][tid] = half(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Scale s_k -> RHS_W = diag(beta * exp(cum)) * s_k in parallel!
for (uint i = sg; i < 48u; i += 4u) {
    float scale_w = (i < n_valid) ? (s_beta[i] * exp(s_cum[i])) : 0.0f;
    s_k[i][k_base + 0u] = half(float(s_k[i][k_base + 0u]) * scale_w);
    s_k[i][k_base + 1u] = half(float(s_k[i][k_base + 1u]) * scale_w);
    s_k[i][k_base + 2u] = half(float(s_k[i][k_base + 2u]) * scale_w);
    s_k[i][k_base + 3u] = half(float(s_k[i][k_base + 3u]) * scale_w);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 7. Compute W_out = L_inv[48, 48] @ RHS_W[48, 128] using simdgroup_half8x8! (6x16 = 96 tiles across 4 sgs)
uint w_base = ch * (48u * 128u);
for (uint t_id = sg; t_id < 96u; t_id += 4u) {
    uint bi = t_id >> 4;  // 0..5 (row block of 8)
    uint bj = t_id & 15u; // 0..15 (col block of 8)
    simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
    // Lower-triangular L_inv: only k8 <= bi is non-zero!
    for (uint k8 = 0u; k8 <= bi; ++k8) {
        simdgroup_half8x8 a, b;
        simdgroup_load(a, &s_Li[bi * 8u][k8 * 8u], 48u);
        simdgroup_load(b, &s_k[k8 * 8u][bj * 8u], 128u);
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, W_out + w_base + (bi * 8u) * 128u + bj * 8u, 128u);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 8. Load RHS_U = diag(beta) * V_raw into s_k[0..47][0..63] (reusing s_k!)
for (uint i = sg; i < 48u; i += 4u) {
    uint lt = i / 3u;
    uint m  = i - lt * 3u;
    uint v_base = lane * 2u;
    float v0 = 0.0f, v1 = 0.0f;
    if (lt < t_valid) {
        uint vo = (t_start + lt) * conv_stride + v_off_base + h * 192u + m * 64u + v_base;
        float bi = s_beta[i];
        v0 = bi * float(conv_qkv[vo + 0u]);
        v1 = bi * float(conv_qkv[vo + 1u]);
    }
    s_k[i][v_base + 0u] = half(v0);
    s_k[i][v_base + 1u] = half(v1);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 9. Compute U_out = L_inv[48, 48] @ RHS_U[48, 64] using simdgroup_half8x8! (6x8 = 48 tiles across 4 sgs)
uint u_base = ch * (48u * 64u);
for (uint t_id = sg; t_id < 48u; t_id += 4u) {
    uint bi = t_id >> 3; // 0..5
    uint bj = t_id & 7u; // 0..7
    simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
    for (uint k8 = 0u; k8 <= bi; ++k8) {
        simdgroup_half8x8 a, b;
        simdgroup_load(a, &s_Li[bi * 8u][k8 * 8u], 48u);
        simdgroup_load(b, &s_k[k8 * 8u][bj * 8u], 128u);
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, U_out + u_base + (bi * 8u) * 64u + bj * 8u, 64u);
}
