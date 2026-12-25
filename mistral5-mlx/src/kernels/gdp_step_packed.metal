// Fused Gated Delta Product (GDP) kernel with ZERO-COPY packed inputs:
// Reads q/k/v directly from `conv_qkv: [T, 704*H]` and decay/beta directly from `qkv_gate_db: [T, 772*H]`.
// Layout per token row:
//   conv_qkv[t]:     [q: 128*H | k: 384*H | v: 192*H]  (stride = 704*H)
//   qkv_gate_db[t]:  [raw_qkv: 704*H | gate: 64*H | decay: H | beta: 3*H]  (stride = 772*H)
// Template bool: SAVE_SNAPS (true for MTP verify T<=4 -> saves state after every token t).
// Inputs:
//   conv_qkv:    [T, 704*H] BF16
//   qkv_gate_db: [T, 772*H] BF16
//   a_log:       [H] F32
//   dt_bias:     [H] F32
//   init_state:  [H, 64, 128] F32
//   params:      [2] F32 = [decay_lower_bound (-20.0), q_scale (1/sqrt(128))]
// Outputs:
//   out:         [T, H, 64] BF16
//   out_state:   [H, 64, 128] F32 (if !SAVE_SNAPS) OR [T, H, 64, 128] F32 (if SAVE_SNAPS)
// Grid: [32 * H, 16, 1], Threadgroup: [32, 4, 1]

uint lane = thread_position_in_threadgroup.x; // 0..31 -> owns K cols [lane*4 .. lane*4+3]
uint sg   = thread_position_in_threadgroup.y; // 0..3  -> owns 4 V-rows
uint h    = threadgroup_position_in_grid.x;
uint vt   = threadgroup_position_in_grid.y;

uint T = conv_qkv_shape[0];
uint H = a_log_shape[0];
uint conv_stride = conv_qkv_shape[1];    // 704 * H
uint proj_stride = qkv_gate_db_shape[1]; // 772 * H
uint q_off_base  = 0u;
uint k_off_base  = 128u * H;
uint v_off_base  = 512u * H;
uint dec_off     = 768u * H;
uint beta_off    = 769u * H;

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
    uint conv_row = t * conv_stride;
    uint proj_row = t * proj_stride;

    // 1. Decay gate (once per token, before the 3 Householder updates)
    float x_dec = float(qkv_gate_db[proj_row + dec_off + h]) + dtb;
    float sp = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
    float g = max(neg_exp_a * sp, lower_bound);
    float eg = exp(g);
    s0 *= eg;
    s1 *= eg;
    s2 *= eg;
    s3 *= eg;

    // 2. Three Householder delta-rule updates (m = 0, 1, 2)
    uint k_th = conv_row + k_off_base + h * 384u;
    uint v_th = conv_row + v_off_base + h * 192u;
    uint b_th = proj_row + beta_off + h * 3u;
    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        uint ko = k_th + m * 128u + k_base;
        float4 k4 = float4(float(conv_qkv[ko]), float(conv_qkv[ko + 1u]), float(conv_qkv[ko + 2u]), float(conv_qkv[ko + 3u]));
        float k_ss = simd_sum(dot(k4, k4));
        k4 *= rsqrt(k_ss + 1e-6f);

        float beta = 1.0f / (1.0f + exp(-float(qkv_gate_db[b_th + m])));

        uint vo = v_th + m * 64u + v_base;
        float vp0 = simd_sum(dot(s0, k4));
        float vp1 = simd_sum(dot(s1, k4));
        float vp2 = simd_sum(dot(s2, k4));
        float vp3 = simd_sum(dot(s3, k4));

        float d0 = beta * (float(conv_qkv[vo + 0u]) - vp0);
        float d1 = beta * (float(conv_qkv[vo + 1u]) - vp1);
        float d2 = beta * (float(conv_qkv[vo + 2u]) - vp2);
        float d3 = beta * (float(conv_qkv[vo + 3u]) - vp3);

        s0 = fma(d0, k4, s0);
        s1 = fma(d1, k4, s1);
        s2 = fma(d2, k4, s2);
        s3 = fma(d3, k4, s3);
    }

    // 3. Query read after all 3 updates
    uint qo = conv_row + q_off_base + h * 128u + k_base;
    float4 q4 = float4(float(conv_qkv[qo]), float(conv_qkv[qo + 1u]), float(conv_qkv[qo + 2u]), float(conv_qkv[qo + 3u]));
    float q_ss = simd_sum(dot(q4, q4));
    q4 *= rsqrt(q_ss + 1e-6f) * q_scale;

    float o0 = simd_sum(dot(s0, q4));
    float o1 = simd_sum(dot(s1, q4));
    float o2 = simd_sum(dot(s2, q4));
    float o3 = simd_sum(dot(s3, q4));

    if (lane == 0u) {
        uint oo = (t * H + h) * 64u + v_base;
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
