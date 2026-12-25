// Fused Gated Delta Product (GDP) kernel: num_householder = 3, K = 128, V = 64.
// Register-resident FP32 state S[H, 64, 128]; zero shared memory, zero barriers.
// Fuses bounded_log_decay + beta sigmoid + Q/K L2-norm + 3x Householder updates + output read.
// Template bool: SAVE_SNAPS (true for MTP verify T<=4 -> saves state after every token t).
// Inputs:
//   q:           [T, H, 128] BF16
//   k:           [T, H, 3, 128] BF16
//   v:           [T, H, 3, 64] BF16
//   decay:       [T, H] BF16
//   beta_logits: [T, H, 3] BF16
//   a_log:       [H] F32
//   dt_bias:     [H] F32
//   init_state:  [H, 64, 128] F32
//   params:      [2] F32 = [decay_lower_bound (-20.0), q_scale (1/sqrt(128))]
// Outputs:
//   out:         [T, H, 64] BF16
//   out_state:   [H, 64, 128] F32 (if !SAVE_SNAPS) OR [T, H, 64, 128] F32 (if SAVE_SNAPS)
// Grid: [32 * H, 16, 1], Threadgroup: [32, 4, 1]
//   - threadgroup_position_in_grid.x = head h (0..H-1)
//   - threadgroup_position_in_grid.y = v_tile (0..3, each tile covers 16 V-rows via 4 simdgroups x 4 rows)

uint lane = thread_position_in_threadgroup.x; // 0..31 -> owns K cols [lane*4 .. lane*4+3]
uint sg   = thread_position_in_threadgroup.y; // 0..3  -> owns 4 V-rows
uint h    = threadgroup_position_in_grid.x;
uint vt   = threadgroup_position_in_grid.y;

uint T = q_shape[0];
uint H = q_shape[1];
uint v_base = vt * 16u + sg * 4u;
uint k_base = lane * 4u;

float lower_bound = params[0];
float q_scale = params[1];
float neg_exp_a = -exp(a_log[h]);
float dtb = dt_bias[h];

// Load 4 rows of S[h, v_base + 0..3, k_base..+3] into registers
uint s_head_off = h * (64u * 128u);
uint s_r0 = s_head_off + (v_base + 0u) * 128u + k_base;
uint s_r1 = s_head_off + (v_base + 1u) * 128u + k_base;
uint s_r2 = s_head_off + (v_base + 2u) * 128u + k_base;
uint s_r3 = s_head_off + (v_base + 3u) * 128u + k_base;

float4 s0 = float4(init_state[s_r0], init_state[s_r0 + 1u], init_state[s_r0 + 2u], init_state[s_r0 + 3u]);
float4 s1 = float4(init_state[s_r1], init_state[s_r1 + 1u], init_state[s_r1 + 2u], init_state[s_r1 + 3u]);
float4 s2 = float4(init_state[s_r2], init_state[s_r2 + 1u], init_state[s_r2 + 2u], init_state[s_r2 + 3u]);
float4 s3 = float4(init_state[s_r3], init_state[s_r3 + 1u], init_state[s_r3 + 2u], init_state[s_r3 + 3u]);

for (uint t = 0u; t < T; ++t) {
    // 1. Decay gate (once per token, before the 3 Householder updates)
    uint th = t * H + h;
    float x_dec = float(decay[th]) + dtb;
    float sp = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
    float g = max(neg_exp_a * sp, lower_bound);
    float eg = exp(g);
    s0 *= eg;
    s1 *= eg;
    s2 *= eg;
    s3 *= eg;

    // 2. Three Householder delta-rule updates (m = 0, 1, 2)
    uint k_th = th * 384u; // 3 * 128
    uint v_th = th * 192u; // 3 * 64
    uint b_th = th * 3u;
    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        uint ko = k_th + m * 128u + k_base;
        float4 k4 = float4(float(k[ko]), float(k[ko + 1u]), float(k[ko + 2u]), float(k[ko + 3u]));
        float k_ss = simd_sum(dot(k4, k4));
        k4 *= rsqrt(k_ss + 1e-6f);

        float beta = 1.0f / (1.0f + exp(-float(beta_logits[b_th + m])));

        uint vo = v_th + m * 64u + v_base;
        float vp0 = simd_sum(dot(s0, k4));
        float vp1 = simd_sum(dot(s1, k4));
        float vp2 = simd_sum(dot(s2, k4));
        float vp3 = simd_sum(dot(s3, k4));

        float d0 = beta * (float(v[vo + 0u]) - vp0);
        float d1 = beta * (float(v[vo + 1u]) - vp1);
        float d2 = beta * (float(v[vo + 2u]) - vp2);
        float d3 = beta * (float(v[vo + 3u]) - vp3);

        s0 = fma(d0, k4, s0);
        s1 = fma(d1, k4, s1);
        s2 = fma(d2, k4, s2);
        s3 = fma(d3, k4, s3);
    }

    // 3. Query read after all 3 updates
    uint qo = th * 128u + k_base;
    float4 q4 = float4(float(q[qo]), float(q[qo + 1u]), float(q[qo + 2u]), float(q[qo + 3u]));
    float q_ss = simd_sum(dot(q4, q4));
    q4 *= rsqrt(q_ss + 1e-6f) * q_scale;

    float o0 = simd_sum(dot(s0, q4));
    float o1 = simd_sum(dot(s1, q4));
    float o2 = simd_sum(dot(s2, q4));
    float o3 = simd_sum(dot(s3, q4));

    if (lane == 0u) {
        uint oo = th * 64u + v_base;
        out[oo + 0u] = bfloat(o0);
        out[oo + 1u] = bfloat(o1);
        out[oo + 2u] = bfloat(o2);
        out[oo + 3u] = bfloat(o3);
    }

    if (SAVE_SNAPS) {
        uint snap_base = t * H * (64u * 128u);
        uint o_r0 = snap_base + s_r0;
        uint o_r1 = snap_base + s_r1;
        uint o_r2 = snap_base + s_r2;
        uint o_r3 = snap_base + s_r3;
        out_state[o_r0] = s0.x; out_state[o_r0 + 1u] = s0.y; out_state[o_r0 + 2u] = s0.z; out_state[o_r0 + 3u] = s0.w;
        out_state[o_r1] = s1.x; out_state[o_r1 + 1u] = s1.y; out_state[o_r1 + 2u] = s1.z; out_state[o_r1 + 3u] = s1.w;
        out_state[o_r2] = s2.x; out_state[o_r2 + 1u] = s2.y; out_state[o_r2 + 2u] = s2.z; out_state[o_r2 + 3u] = s2.w;
        out_state[o_r3] = s3.x; out_state[o_r3 + 1u] = s3.y; out_state[o_r3 + 2u] = s3.z; out_state[o_r3 + 3u] = s3.w;
    }
}

if (!SAVE_SNAPS) {
    out_state[s_r0] = s0.x; out_state[s_r0 + 1u] = s0.y; out_state[s_r0 + 2u] = s0.z; out_state[s_r0 + 3u] = s0.w;
    out_state[s_r1] = s1.x; out_state[s_r1 + 1u] = s1.y; out_state[s_r1 + 2u] = s1.z; out_state[s_r1 + 3u] = s1.w;
    out_state[s_r2] = s2.x; out_state[s_r2 + 1u] = s2.y; out_state[s_r2 + 2u] = s2.z; out_state[s_r2 + 3u] = s2.w;
    out_state[s_r3] = s3.x; out_state[s_r3 + 1u] = s3.y; out_state[s_r3 + 2u] = s3.z; out_state[s_r3 + 3u] = s3.w;
}
