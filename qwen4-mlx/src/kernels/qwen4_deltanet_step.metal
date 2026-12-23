// Single-kernel fused Qwen4 Gated DeltaNet recurrent step (L=1 decode and L=2..63 short prefill).
// Fuses L2-norm(Q, K) + scale(Q) + repeat-interleave(H_K->H_V) + softplus decay + sigmoid beta +
// register-resident S[K, V] delta-rule recurrence with 100% coalesced DRAM load/store of [B, H_V, K, V].
//
// Inputs:
//   qkv_conv:   [B, L, CONV_DIM]    (T)   where CONV_DIM = 2*H_K*K_DIM + H_V*V_DIM
//   ab_src:     [B, L, AB_STRIDE]   (T)   a at A_OFF..+H_V, b at B_OFF..+H_V
//   a_log:      [H_V]               (P_T)
//   dt_bias:    [H_V]               (P_T)
//   init_state: [B, H_V, K_DIM, V_DIM] (float)
// Outputs:
//   out:         [B, L, H_V, V_DIM]    (T)
//   final_state: [B, H_V, K_DIM, V_DIM] (float)
//
// Template params:
//   T (dtype), P_T (dtype), H_K (int), H_V (int), K_DIM (int), V_DIM (int),
//   AB_STRIDE (int), A_OFF (int), B_OFF (int)
//
// Grid: [32 * B * H_V, 4 * ceil(V_DIM / 16), 1] -> threadgroups = [B * H_V, ceil(V_DIM / 16), 1]
// Threadgroup: [32, 4, 1] (4 simdgroups = 128 threads; each TG owns V_TILE = 16 columns of V).

uint lane   = thread_position_in_threadgroup.x; // 0..31
uint sg     = thread_position_in_threadgroup.y; // 0..3
uint tid    = sg * 32u + lane;                  // 0..127
uint bh     = threadgroup_position_in_grid.x;   // 0..B*H_V-1
uint v_tile = threadgroup_position_in_grid.y;   // 0..ceil(V_DIM/16)-1

uint B = qkv_conv_shape[0];
uint L = qkv_conv_shape[1];
uint b = bh / uint(H_V);
uint h = bh - b * uint(H_V);
uint ratio = uint(H_V) / uint(H_K);
uint hk = h / ratio;

uint v_base = v_tile * 16u;
uint v_sg   = v_base + sg * 4u;

uint key_dim  = uint(H_K) * uint(K_DIM);
uint conv_dim = key_dim * 2u + uint(H_V) * uint(V_DIM);
uint st_head  = (b * uint(H_V) + h) * uint(K_DIM) * uint(V_DIM);

// Coalesced staging tile for S[K_DIM, 16] (8 KiB for K_DIM=128 -> 4x occupancy!)
// Supports K_DIM <= 128 (4 elems/lane).
threadgroup float sm_s[128][16];

// 1. Coalesced load init_state[b, h, k, v_base..+15] -> sm_s
for (uint k = tid; k < uint(K_DIM); k += 128u) {
    uint row_off = st_head + k * uint(V_DIM) + v_base;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        uint vc = v_base + j;
        sm_s[k][j] = (vc < uint(V_DIM)) ? init_state[row_off + j] : 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Load register-resident S slice: 4 k-indices x 4 v-cols = 16 registers per thread
uint k0 = lane * 4u;
float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
for (uint j = 0u; j < 4u; ++j) {
    uint col = sg * 4u + j;
    s0[j] = (k0 + 0u < uint(K_DIM)) ? sm_s[k0 + 0u][col] : 0.0f;
    s1[j] = (k0 + 1u < uint(K_DIM)) ? sm_s[k0 + 1u][col] : 0.0f;
    s2[j] = (k0 + 2u < uint(K_DIM)) ? sm_s[k0 + 2u][col] : 0.0f;
    s3[j] = (k0 + 3u < uint(K_DIM)) ? sm_s[k0 + 3u][col] : 0.0f;
}

float neg_exp_a = -exp(float(a_log[h]));
float dtb       = float(dt_bias[h]);
float q_scale   = rsqrt(float(K_DIM));

// 2. Register-resident recurrence across t = 0..L-1 (ZERO threadgroup barriers!)
for (uint t = 0u; t < L; ++t) {
    uint conv_row = (b * L + t) * conv_dim;
    uint ab_row   = (b * L + t) * uint(AB_STRIDE);

    // Load & L2-normalize Q and K (head hk)
    uint q_off = conv_row + hk * uint(K_DIM) + k0;
    uint k_off = conv_row + key_dim + hk * uint(K_DIM) + k0;

    float4 q4 = float4(
        (k0 + 0u < uint(K_DIM)) ? float(qkv_conv[q_off + 0u]) : 0.0f,
        (k0 + 1u < uint(K_DIM)) ? float(qkv_conv[q_off + 1u]) : 0.0f,
        (k0 + 2u < uint(K_DIM)) ? float(qkv_conv[q_off + 2u]) : 0.0f,
        (k0 + 3u < uint(K_DIM)) ? float(qkv_conv[q_off + 3u]) : 0.0f
    );
    float4 k4 = float4(
        (k0 + 0u < uint(K_DIM)) ? float(qkv_conv[k_off + 0u]) : 0.0f,
        (k0 + 1u < uint(K_DIM)) ? float(qkv_conv[k_off + 1u]) : 0.0f,
        (k0 + 2u < uint(K_DIM)) ? float(qkv_conv[k_off + 2u]) : 0.0f,
        (k0 + 3u < uint(K_DIM)) ? float(qkv_conv[k_off + 3u]) : 0.0f
    );

    float q_ss = simd_sum(dot(q4, q4));
    float k_ss = simd_sum(dot(k4, k4));
    q4 *= rsqrt(q_ss + 1e-6f) * q_scale;
    k4 *= rsqrt(k_ss + 1e-6f);

    // Decay & beta scalars for head h
    float x_dec = float(ab_src[ab_row + uint(A_OFF) + h]) + dtb;
    float sp    = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
    float decay = exp(neg_exp_a * sp);
    float b_val = float(ab_src[ab_row + uint(B_OFF) + h]);
    float beta  = 1.0f / (1.0f + exp(-b_val));

    uint v_row   = conv_row + key_dim * 2u + h * uint(V_DIM);
    uint out_row = ((b * L + t) * uint(H_V) + h) * uint(V_DIM);

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint vc = v_sg + j;
        if (vc < uint(V_DIM)) {
            s0[j] *= decay;
            s1[j] *= decay;
            s2[j] *= decay;
            s3[j] *= decay;

            float kv_part = s0[j] * k4.x + s1[j] * k4.y + s2[j] * k4.z + s3[j] * k4.w;
            float kv_mem  = simd_sum(kv_part);
            float v_val   = float(qkv_conv[v_row + vc]);
            float delta   = (v_val - kv_mem) * beta;

            s0[j] += k4.x * delta;
            s1[j] += k4.y * delta;
            s2[j] += k4.z * delta;
            s3[j] += k4.w * delta;

            float o_part = s0[j] * q4.x + s1[j] * q4.y + s2[j] * q4.z + s3[j] * q4.w;
            float o_val  = simd_sum(o_part);
            if (lane == 0u) {
                out[out_row + vc] = T(o_val);
            }
        }
    }
}

// 3. Coalesced store final_state[b, h, k, v_base..+15]
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint j = 0u; j < 4u; ++j) {
    uint col = sg * 4u + j;
    if (k0 + 0u < uint(K_DIM)) sm_s[k0 + 0u][col] = s0[j];
    if (k0 + 1u < uint(K_DIM)) sm_s[k0 + 1u][col] = s1[j];
    if (k0 + 2u < uint(K_DIM)) sm_s[k0 + 2u][col] = s2[j];
    if (k0 + 3u < uint(K_DIM)) sm_s[k0 + 3u][col] = s3[j];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint k = tid; k < uint(K_DIM); k += 128u) {
    uint row_off = st_head + k * uint(V_DIM) + v_base;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        uint vc = v_base + j;
        if (vc < uint(V_DIM)) {
            final_state[row_off + j] = sm_s[k][j];
        }
    }
}
