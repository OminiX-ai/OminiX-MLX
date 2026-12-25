// High-occupancy single-launch Chunkwise WY state-carry kernel for Mistral 5 GDP (C_tok=16, N=48, K=128, V=64).
// Uses v_tile=8 (8 threadgroups/head = 80 threadgroups across H=10!) + pure simdgroup_half8x8 -> float8x8
// hardware matrix pipe with FP32 cross-chunk state accumulation (only 13.5 KiB shared memory!).
//
// Inputs W_all/U_all/K_end_all/Q_dec_all/M_all are F16 (half); gtot/init_state/out_state are F32; out is BF16.
// Grid: [32 * H, 8 * 4, 1] -> threadgroups = [H, 8, 1], threadgroup = [32, 4, 1] (4 simdgroups = 128 threads)

uint lane   = thread_position_in_threadgroup.x; // 0..31
uint sg     = thread_position_in_threadgroup.y; // 0..3
uint tid    = sg * 32u + lane;                  // 0..127
uint h      = threadgroup_position_in_grid.x;   // 0..H-1
uint v_tile = threadgroup_position_in_grid.y;   // 0..7 (owns 8 V cols: v_tile*8 .. v_tile*8+7)

uint nC      = W_all_shape[0];
uint H       = W_all_shape[1];
uint seq_len = uint(meta[0]);
uint v_off   = v_tile * 8u;

// Total threadgroup memory: 4096 + 2048 + 6144 + 2048 + 768 = 15,104 B (14.7 KiB -> 2x occupancy!)
threadgroup float sm_s[128][8];          // 4,096 B: exact FP32 S^T[K=128, V_tile=8]
threadgroup half  sm_sh[128][8];         // 2,048 B: FP16 shadow of S^T for fast half8x8 GEMM
threadgroup float sm_part[4][48][8];     // 6,144 B: per-sg partial W @ S
threadgroup float sm_opart[4][16][8];    // 2,048 B: per-sg partial Q_dec @ S
threadgroup half  sm_vnew[48][8];        //   768 B: V_new in FP16 for fast half8x8 GEMM

// 1. Load init_state[h, v_off..+7, 0..127] -> sm_s[tid][0..7] & sm_sh[tid][0..7]
uint st_head = h * (64u * 128u);
#pragma unroll
for (uint v = 0u; v < 8u; ++v) {
    float sv = init_state[st_head + (v_off + v) * 128u + tid];
    sm_s[tid][v]  = sv;
    sm_sh[tid][v] = half(sv);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint k_sg = sg * 32u;

for (uint c = 0u; c < nC; ++c) {
    uint ch = c * H + h;
    const device half* W_c  = W_all     + ch * (48u * 128u);
    const device half* U_c  = U_all     + ch * (48u * 64u);
    const device half* Ke_c = K_end_all + ch * (128u * 48u);
    const device half* Qd_c = Q_dec_all + ch * (16u * 128u);
    const device half* M_c  = M_all     + ch * (16u * 48u);
    float gtot = gtot_all[ch];

    // 2. Partial W_c[48, 32] @ S[32, 8] using pure half8x8 -> float8x8 (6 tiles per sg)
    #pragma unroll
    for (uint n8 = 0u; n8 < 6u; ++n8) {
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

    // 3. Partial Q_dec_c[16, 32] @ S[32, 8] (2 tiles per sg)
    #pragma unroll
    for (uint r8 = 0u; r8 < 2u; ++r8) {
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

    // 4. Reduce W@S -> sm_vnew = half(U - sum_sg) (384 elems / 128 threads = 3 elems/thread)
    for (uint idx = tid; idx < 384u; idx += 128u) {
        uint row = idx >> 3;
        uint col = idx & 7u;
        float ws = sm_part[0][row][col] + sm_part[1][row][col] + sm_part[2][row][col] + sm_part[3][row][col];
        sm_vnew[row][col] = half(float(U_c[row * 64u + v_off + col]) - ws);
    }

    // Reduce Q_dec@S -> sm_opart[0] (128 elems / 128 threads = 1 elem/thread)
    {
        uint row = tid >> 3;
        uint col = tid & 7u;
        sm_opart[0][row][col] = sm_opart[0][row][col] + sm_opart[1][row][col]
                              + sm_opart[2][row][col] + sm_opart[3][row][col];
    }

    // Scale FP32 sm_s *= gtot in-place (8 elems/thread)
    #pragma unroll
    for (uint v = 0u; v < 8u; ++v) {
        sm_s[tid][v] *= gtot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Output O_c = sm_opart[0] + M_c[16, 48] @ sm_vnew[48, 8] (sg 0 & 1 do 8x8 each)
    if (sg < 2u) {
        uint r_base = sg * 8u;
        simdgroup_float8x8 o;
        simdgroup_load(o, &sm_opart[0][r_base][0], 8u);
        #pragma unroll
        for (uint n8 = 0u; n8 < 6u; ++n8) {
            simdgroup_half8x8 m_h, vn_h;
            simdgroup_load(m_h, M_c + r_base * 48u + n8 * 8u, 48u);
            simdgroup_load(vn_h, &sm_vnew[n8 * 8u][0], 8u);
            simdgroup_multiply_accumulate(o, m_h, vn_h, o);
        }
        simdgroup_store(o, &sm_opart[1][r_base][0], 8u);
    }

    // 6. State update sm_s[k_sg..+31, 0..7] += Ke_c[k_sg..+31, 0..47] @ sm_vnew[0..47, 0..7]
    #pragma unroll
    for (uint k8 = 0u; k8 < 4u; ++k8) {
        uint k_pos = k_sg + k8 * 8u;
        simdgroup_float8x8 s_mat;
        simdgroup_load(s_mat, &sm_s[k_pos][0], 8u);
        #pragma unroll
        for (uint n8 = 0u; n8 < 6u; ++n8) {
            simdgroup_half8x8 ke_h, vn_h;
            simdgroup_load(ke_h, Ke_c + k_pos * 48u + n8 * 8u, 48u);
            simdgroup_load(vn_h, &sm_vnew[n8 * 8u][0], 8u);
            simdgroup_multiply_accumulate(s_mat, ke_h, vn_h, s_mat);
        }
        simdgroup_store(s_mat, &sm_s[k_pos][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Refresh FP16 shadow sm_sh and write valid O_c -> out[t, h, v_off..+7] BF16
    #pragma unroll
    for (uint v = 0u; v < 8u; ++v) {
        sm_sh[tid][v] = half(sm_s[tid][v]);
    }
    {
        uint lt  = tid >> 3;
        uint col = tid & 7u;
        uint t_g = c * 16u + lt;
        if (t_g < seq_len) {
            out[(t_g * H + h) * 64u + v_off + col] = bfloat(sm_opart[1][lt][col]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 7. Store final FP32 state -> out_state[h, v_off..+7, 0..127]
#pragma unroll
for (uint v = 0u; v < 8u; ++v) {
    out_state[st_head + (v_off + v) * 128u + tid] = sm_s[tid][v];
}
