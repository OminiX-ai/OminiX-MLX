// Fast simdgroup_half8x8 Chunkwise WY preparation kernel for Qwen4 Gated DeltaNet (C=32, K=128, V=128).
// Computes per-chunk WY factors (W, U, K_end^T, Q_dec, M, gtot) using Metal simdgroup_half8x8 matrix units
// and exact FP32 triangular inversion.
//
// Inputs:
//   qkv_conv: [B, L, CONV_DIM]  (T)   where CONV_DIM = 2*H_K*128 + H_V*128
//   ab_src:   [B, L, AB_STRIDE] (T)   a at A_OFF..+H_V, b at B_OFF..+H_V
//   a_log:    [H_V]             (P_T)
//   dt_bias:  [H_V]             (P_T)
// Outputs:
//   W_out:     [B, nC, H_V, 32, 128] (half)
//   U_out:     [B, nC, H_V, 32, 128] (half)
//   K_end_out: [B, nC, H_V, 128, 32] (half)
//   Q_dec_out: [B, nC, H_V, 32, 128] (half)
//   M_out:     [B, nC, H_V, 32, 32]  (half)
//   gtot_out:  [B, nC, H_V]          (float)
//
// Template params: T (dtype), P_T (dtype), H_K (int), H_V (int), AB_STRIDE (int), A_OFF (int), B_OFF (int)
// Grid: [32 * nC, 4 * B * H_V, 1], threadgroup: [32, 4, 1] (4 simdgroups = 128 threads)

uint lane = thread_position_in_threadgroup.x; // 0..31
uint sg   = thread_position_in_threadgroup.y; // 0..3
uint tid  = sg * 32u + lane;                  // 0..127
uint c    = threadgroup_position_in_grid.x;   // 0..nC-1
uint bh   = threadgroup_position_in_grid.y;   // 0..B*H_V-1

uint B       = qkv_conv_shape[0];
uint seq_len = qkv_conv_shape[1];
uint nC      = (seq_len + 31u) / 32u;
uint b       = bh / uint(H_V);
uint h       = bh - b * uint(H_V);
uint ratio   = uint(H_V) / uint(H_K);
uint hk      = h / ratio;

uint key_dim  = uint(H_K) * 128u;
uint conv_dim = key_dim * 2u + uint(H_V) * 128u;

uint t_start = c * 32u;
uint t_valid = (t_start < seq_len) ? min(32u, seq_len - t_start) : 0u;

// Total threadgroup memory: 8192 + 8192 + 4096 + 2048 + 128 + 128 = 22,784 B (22.25 KiB < 32 KiB)
threadgroup half  s_k[32][128];  //  8,192 B (reused for RHS_W / RHS_U)
threadgroup half  s_q[32][128];  //  8,192 B
threadgroup float s_A[32][32];   //  4,096 B
threadgroup half  s_Li[32][32];  //  2,048 B (also reused as temp for M)
threadgroup float s_cum[32];     //    128 B
threadgroup float s_beta[32];    //    128 B

float neg_exp_a = -exp(float(a_log[h]));
float dtb       = float(dt_bias[h]);
float q_scale   = rsqrt(128.0f);

uint bch = (b * nC + c) * uint(H_V) + h;

// 1. Thread 0 computes cumulative log-decay and sigmoid betas across 32 tokens
if (tid == 0u) {
    float running_cum = 0.0f;
    for (uint lt = 0u; lt < 32u; ++lt) {
        if (lt < t_valid) {
            uint ab_row = (b * seq_len + t_start + lt) * uint(AB_STRIDE);
            float x_dec = float(ab_src[ab_row + uint(A_OFF) + h]) + dtb;
            float sp    = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
            running_cum += neg_exp_a * sp;
            float b_val = float(ab_src[ab_row + uint(B_OFF) + h]);
            s_cum[lt]  = running_cum;
            s_beta[lt] = 1.0f / (1.0f + exp(-b_val));
        } else {
            s_cum[lt]  = running_cum;
            s_beta[lt] = 0.0f;
        }
    }
    gtot_out[bch] = exp(running_cum);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float c_end  = s_cum[31];
uint  k_base = lane * 4u;
uint  ke_base = bch * (128u * 32u);
uint  qd_base = bch * (32u * 128u);

// 2. Load + L2-normalize k[0..31] into s_k and write pre-transposed K_end_out[b, c, h, 128, 32]
for (uint i = sg; i < 32u; i += 4u) {
    float4 k4 = float4(0.0f);
    if (i < t_valid) {
        uint ko = (b * seq_len + t_start + i) * conv_dim + key_dim + hk * 128u + k_base;
        k4 = float4(
            float(qkv_conv[ko + 0u]),
            float(qkv_conv[ko + 1u]),
            float(qkv_conv[ko + 2u]),
            float(qkv_conv[ko + 3u])
        );
        float k_ss = simd_sum(dot(k4, k4));
        k4 *= rsqrt(k_ss + 1e-6f);
    }
    s_k[i][k_base + 0u] = half(k4.x);
    s_k[i][k_base + 1u] = half(k4.y);
    s_k[i][k_base + 2u] = half(k4.z);
    s_k[i][k_base + 3u] = half(k4.w);

    float decay_to_end = (i < t_valid) ? exp(c_end - s_cum[i]) : 0.0f;
    float4 ke = k4 * decay_to_end;
    K_end_out[ke_base + (k_base + 0u) * 32u + i] = half(ke.x);
    K_end_out[ke_base + (k_base + 1u) * 32u + i] = half(ke.y);
    K_end_out[ke_base + (k_base + 2u) * 32u + i] = half(ke.z);
    K_end_out[ke_base + (k_base + 3u) * 32u + i] = half(ke.w);
}

// 3. Load + L2-normalize + scale q[0..31] into s_q and write Q_dec_out[b, c, h, 32, 128]
for (uint i = sg; i < 32u; i += 4u) {
    float4 q4 = float4(0.0f);
    if (i < t_valid) {
        uint qo = (b * seq_len + t_start + i) * conv_dim + hk * 128u + k_base;
        q4 = float4(
            float(qkv_conv[qo + 0u]),
            float(qkv_conv[qo + 1u]),
            float(qkv_conv[qo + 2u]),
            float(qkv_conv[qo + 3u])
        );
        float q_ss = simd_sum(dot(q4, q4));
        q4 *= rsqrt(q_ss + 1e-6f) * q_scale;
    }
    s_q[i][k_base + 0u] = half(q4.x);
    s_q[i][k_base + 1u] = half(q4.y);
    s_q[i][k_base + 2u] = half(q4.z);
    s_q[i][k_base + 3u] = half(q4.w);

    float decay_from_start = (i < t_valid) ? exp(s_cum[i]) : 0.0f;
    float4 qd = q4 * decay_from_start;
    uint qdo = qd_base + i * 128u + k_base;
    Q_dec_out[qdo + 0u] = half(qd.x);
    Q_dec_out[qdo + 1u] = half(qd.y);
    Q_dec_out[qdo + 2u] = half(qd.z);
    Q_dec_out[qdo + 3u] = half(qd.w);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4. Compute K @ K^T [32, 32] (10 lower-triangular 8x8 tiles across 4 simdgroups) -> s_A
uint tile_idx = 0u;
for (uint bi = 0u; bi < 4u; ++bi) {
    for (uint bj = 0u; bj <= bi; ++bj) {
        if ((tile_idx & 3u) == sg) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint k8 = 0u; k8 < 16u; ++k8) {
                simdgroup_half8x8 a, b_m;
                simdgroup_load(a, &s_k[bi * 8u][k8 * 8u], 128u);
                simdgroup_load(b_m, &s_k[bj * 8u][k8 * 8u], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b_m, acc);
            }
            simdgroup_store(acc, &s_A[bi * 8u][bj * 8u], 32u);
        }
        tile_idx++;
    }
}

// 5. Compute Q @ K^T [32, 32] lower-triangular tiles -> s_Li (reused temporarily for M)
tile_idx = 0u;
for (uint bi = 0u; bi < 4u; ++bi) {
    for (uint bj = 0u; bj <= bi; ++bj) {
        if ((tile_idx & 3u) == sg) {
            simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
            #pragma unroll
            for (uint k8 = 0u; k8 < 16u; ++k8) {
                simdgroup_half8x8 a, b_m;
                simdgroup_load(a, &s_q[bi * 8u][k8 * 8u], 128u);
                simdgroup_load(b_m, &s_k[bj * 8u][k8 * 8u], 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b_m, acc);
            }
            simdgroup_store(acc, &s_Li[bi * 8u][bj * 8u], 32u);
        }
        tile_idx++;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Apply causal mask + exp decay to M_out and scale strictly lower-tri s_A
uint m_base = bch * (32u * 32u);
for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint i = idx >> 5;
    uint j = idx & 31u;
    float m_val = (i < t_valid && j <= i) ? (exp(s_cum[i] - s_cum[j]) * float(s_Li[i][j])) : 0.0f;
    M_out[m_base + idx] = half(m_val);
    if (i > j) {
        s_A[i][j] = s_beta[i] * exp(s_cum[i] - s_cum[j]) * s_A[i][j];
    } else {
        s_A[i][j] = (i == j) ? 1.0f : 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 6. Invert unit lower-triangular L = (I + A) in sg == 0 (32 lanes lockstep -> zero threadgroup barriers!)
if (sg == 0u) {
    for (uint i = 0u; i < 32u; ++i) {
        s_Li[i][lane] = (lane == i) ? half(1.0f) : half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 1u; i < 32u; ++i) {
        if (lane < i) {
            float acc = -s_A[i][lane];
            for (uint k = lane + 1u; k < i; ++k) {
                acc = fma(-s_A[i][k], float(s_Li[k][lane]), acc);
            }
            s_Li[i][lane] = half(acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// In parallel, scale s_k -> RHS_W = diag(beta * exp(cum)) * s_k!
for (uint i = sg; i < 32u; i += 4u) {
    float scale_w = (i < t_valid) ? (s_beta[i] * exp(s_cum[i])) : 0.0f;
    s_k[i][k_base + 0u] = half(float(s_k[i][k_base + 0u]) * scale_w);
    s_k[i][k_base + 1u] = half(float(s_k[i][k_base + 1u]) * scale_w);
    s_k[i][k_base + 2u] = half(float(s_k[i][k_base + 2u]) * scale_w);
    s_k[i][k_base + 3u] = half(float(s_k[i][k_base + 3u]) * scale_w);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 7. Compute W_out = L_inv[32, 32] @ RHS_W[32, 128] (4x16 = 64 tiles across 4 sgs)
uint w_base = bch * (32u * 128u);
for (uint t_id = sg; t_id < 64u; t_id += 4u) {
    uint bi = t_id >> 4;  // 0..3
    uint bj = t_id & 15u; // 0..15
    simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
    for (uint k8 = 0u; k8 <= bi; ++k8) {
        simdgroup_half8x8 a, b_m;
        simdgroup_load(a, &s_Li[bi * 8u][k8 * 8u], 32u);
        simdgroup_load(b_m, &s_k[k8 * 8u][bj * 8u], 128u);
        simdgroup_multiply_accumulate(acc, a, b_m, acc);
    }
    simdgroup_store(acc, W_out + w_base + (bi * 8u) * 128u + bj * 8u, 128u);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 8. Load RHS_U = diag(beta) * V_raw into s_k[0..31][0..127] (reusing s_k!)
for (uint i = sg; i < 32u; i += 4u) {
    float4 v4 = float4(0.0f);
    if (i < t_valid) {
        uint vo = (b * seq_len + t_start + i) * conv_dim + key_dim * 2u + h * 128u + k_base;
        float bi_val = s_beta[i];
        v4 = float4(
            bi_val * float(qkv_conv[vo + 0u]),
            bi_val * float(qkv_conv[vo + 1u]),
            bi_val * float(qkv_conv[vo + 2u]),
            bi_val * float(qkv_conv[vo + 3u])
        );
    }
    s_k[i][k_base + 0u] = half(v4.x);
    s_k[i][k_base + 1u] = half(v4.y);
    s_k[i][k_base + 2u] = half(v4.z);
    s_k[i][k_base + 3u] = half(v4.w);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 9. Compute U_out = L_inv[32, 32] @ RHS_U[32, 128] (4x16 = 64 tiles across 4 sgs)
uint u_base = bch * (32u * 128u);
for (uint t_id = sg; t_id < 64u; t_id += 4u) {
    uint bi = t_id >> 4;  // 0..3
    uint bj = t_id & 15u; // 0..15
    simdgroup_half8x8 acc = simdgroup_half8x8(half(0.0f));
    for (uint k8 = 0u; k8 <= bi; ++k8) {
        simdgroup_half8x8 a, b_m;
        simdgroup_load(a, &s_Li[bi * 8u][k8 * 8u], 32u);
        simdgroup_load(b_m, &s_k[k8 * 8u][bj * 8u], 128u);
        simdgroup_multiply_accumulate(acc, a, b_m, acc);
    }
    simdgroup_store(acc, U_out + u_base + (bi * 8u) * 128u + bj * 8u, 128u);
}
