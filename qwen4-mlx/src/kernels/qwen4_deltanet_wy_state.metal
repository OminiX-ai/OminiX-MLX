// High-occupancy single-launch Chunkwise WY state-carry kernel for Qwen4 Gated DeltaNet (C=32, K=128, V=128).
// Uses v_tile=8 (16 threadgroups/head = 512 threadgroups across H_V=32!) + pure simdgroup_half8x8 -> float8x8
// hardware matrix pipe with FP32 cross-chunk state accumulation (only 14.5 KiB shared memory!).
//
// Inputs:
//   W_all:      [B, nC, H_V, 32, 128] (half)
//   U_all:      [B, nC, H_V, 32, 128] (half)
//   K_end_all:  [B, nC, H_V, 128, 32] (half)
//   Q_dec_all:  [B, nC, H_V, 32, 128] (half)
//   M_all:      [B, nC, H_V, 32, 32]  (half)
//   gtot_all:   [B, nC, H_V]          (float)
//   init_state: [B, H_V, 128, 128]    (float)  layout [B, H_V, K, V]
//   meta:       [1]                   (int32)  seq_len
// Outputs:
//   out:       [B, seq_len, H_V, 128] (T)
//   out_state: [B, H_V, 128, 128]     (float)
//
// Template params: T (dtype)
// Grid: [32 * B * H_V, 16 * 4, 1] -> threadgroups = [B * H_V, 16, 1], threadgroup = [32, 4, 1]

uint lane   = thread_position_in_threadgroup.x; // 0..31
uint sg     = thread_position_in_threadgroup.y; // 0..3
uint tid    = sg * 32u + lane;                  // 0..127
uint bh     = threadgroup_position_in_grid.x;   // 0..B*H_V-1
uint v_tile = threadgroup_position_in_grid.y;   // 0..15 (owns 8 V cols: v_tile*8 .. +7)

uint nC      = W_all_shape[1];
uint H_V     = W_all_shape[2];
uint seq_len = uint(meta[0]);
uint b       = bh / H_V;
uint h       = bh - b * H_V;
uint v_off   = v_tile * 8u;

// Total threadgroup memory: 4096 + 2048 + 4096 + 4096 + 512 = 14,848 B (14.5 KiB -> high occupancy!)
threadgroup float sm_s[128][8];          // 4,096 B: FP32 state S[K=128, V_tile=8]
threadgroup half  sm_sh[128][8];         // 2,048 B: FP16 shadow of S
threadgroup float sm_part[4][32][8];     // 4,096 B: per-sg partial W @ S
threadgroup float sm_opart[4][32][8];    // 4,096 B: per-sg partial Q_dec @ S
threadgroup half  sm_vnew[32][8];        //   512 B: U_new in FP16

// 1. Coalesced load init_state[b, h, k=tid, v_off..+7] -> sm_s & sm_sh
uint st_head = bh * (128u * 128u);
uint row_st  = st_head + tid * 128u + v_off;
#pragma unroll
for (uint v = 0u; v < 8u; ++v) {
    float sv = init_state[row_st + v];
    sm_s[tid][v]  = sv;
    sm_sh[tid][v] = half(sv);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint k_sg = sg * 32u;

for (uint c = 0u; c < nC; ++c) {
    uint bch = (b * nC + c) * H_V + h;
    const device half* W_c  = W_all     + bch * (32u * 128u);
    const device half* U_c  = U_all     + bch * (32u * 128u);
    const device half* Ke_c = K_end_all + bch * (128u * 32u);
    const device half* Qd_c = Q_dec_all + bch * (32u * 128u);
    const device half* M_c  = M_all     + bch * (32u * 32u);
    float gtot = gtot_all[bch];

    // 2. Partial W_c[32, 32] @ S[32, 8] (4 tiles per sg)
    #pragma unroll
    for (uint n8 = 0u; n8 < 4u; ++n8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; ++k8) {
            uint k_pos = k_sg + k8 * 8u;
            simdgroup_half8x8 a_h, b_h;
            simdgroup_load(a_h, W_c + (n8 * 8u) * 128u + k_pos, 128u);
            simdgroup_load(b_h, &sm_sh[k_pos][0], 8u);
            simdgroup_multiply_accumulate(acc, a_h, b_h, acc);
        }
        simdgroup_store(acc, &sm_part[sg][n8 * 8u][0], 8u);
    }

    // 3. Partial Q_dec_c[32, 32] @ S[32, 8] (4 tiles per sg)
    #pragma unroll
    for (uint r8 = 0u; r8 < 4u; ++r8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; ++k8) {
            uint k_pos = k_sg + k8 * 8u;
            simdgroup_half8x8 a_h, b_h;
            simdgroup_load(a_h, Qd_c + (r8 * 8u) * 128u + k_pos, 128u);
            simdgroup_load(b_h, &sm_sh[k_pos][0], 8u);
            simdgroup_multiply_accumulate(acc, a_h, b_h, acc);
        }
        simdgroup_store(acc, &sm_opart[sg][r8 * 8u][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Reduce W@S -> sm_vnew = half(U - sum_sg) AND Q_dec@S -> sm_opart[0] (256 elems / 128 threads = 2/thread)
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint row = idx >> 3;
        uint col = idx & 7u;
        float ws = sm_part[0][row][col] + sm_part[1][row][col] + sm_part[2][row][col] + sm_part[3][row][col];
        sm_vnew[row][col] = half(float(U_c[row * 128u + v_off + col]) - ws);

        sm_opart[0][row][col] = sm_opart[0][row][col] + sm_opart[1][row][col]
                              + sm_opart[2][row][col] + sm_opart[3][row][col];
    }

    // Scale FP32 sm_s *= gtot in-place
    #pragma unroll
    for (uint v = 0u; v < 8u; ++v) {
        sm_s[tid][v] *= gtot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Output O_c = sm_opart[0] + M_c[32, 32] @ sm_vnew[32, 8] (1 tile of 8x8 per sg!)
    {
        uint r_base = sg * 8u;
        simdgroup_float8x8 o;
        simdgroup_load(o, &sm_opart[0][r_base][0], 8u);
        #pragma unroll
        for (uint n8 = 0u; n8 <= sg; ++n8) {
            simdgroup_half8x8 m_h, vn_h;
            simdgroup_load(m_h, M_c + r_base * 32u + n8 * 8u, 32u);
            simdgroup_load(vn_h, &sm_vnew[n8 * 8u][0], 8u);
            simdgroup_multiply_accumulate(o, m_h, vn_h, o);
        }
        simdgroup_store(o, &sm_opart[1][r_base][0], 8u);
    }

    // 6. State update sm_s[k_sg..+31, 0..7] += Ke_c[k_sg..+31, 0..31] @ sm_vnew[0..31, 0..7]
    #pragma unroll
    for (uint k8 = 0u; k8 < 4u; ++k8) {
        uint k_pos = k_sg + k8 * 8u;
        simdgroup_float8x8 s_mat;
        simdgroup_load(s_mat, &sm_s[k_pos][0], 8u);
        #pragma unroll
        for (uint n8 = 0u; n8 < 4u; ++n8) {
            simdgroup_half8x8 ke_h, vn_h;
            simdgroup_load(ke_h, Ke_c + k_pos * 32u + n8 * 8u, 32u);
            simdgroup_load(vn_h, &sm_vnew[n8 * 8u][0], 8u);
            simdgroup_multiply_accumulate(s_mat, ke_h, vn_h, s_mat);
        }
        simdgroup_store(s_mat, &sm_s[k_pos][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Refresh FP16 shadow sm_sh and write valid O_c -> out[b, t_g, h, v_off..+7]
    #pragma unroll
    for (uint v = 0u; v < 8u; ++v) {
        sm_sh[tid][v] = half(sm_s[tid][v]);
    }
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint lt  = idx >> 3;
        uint col = idx & 7u;
        uint t_g = c * 32u + lt;
        if (t_g < seq_len) {
            out[((b * seq_len + t_g) * H_V + h) * 128u + v_off + col] = T(sm_opart[1][lt][col]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 7. Coalesced store final FP32 state -> out_state[b, h, k=tid, v_off..+7]
#pragma unroll
for (uint v = 0u; v < 8u; ++v) {
    out_state[row_st + v] = sm_s[tid][v];
}
