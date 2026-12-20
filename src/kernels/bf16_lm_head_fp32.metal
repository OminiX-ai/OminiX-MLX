// Exact FP32 matvec/small-batch GEMM from BF16 weight [V, D] (D div by 128, T <= 8).
// Reads the BF16 weight matrix ONCE for all T tokens (`acc[0..T]` in registers!) -> 3-4x faster for T=4 MTP verify!
// Also used for 100%-exact FP32 MoE router logits from BF16 gate weights (cuts router bandwidth in half!).
// Inputs:
//   x: [T, D] BF16  (1 <= T <= 8)
//   w: [V, D] BF16
// Output:
//   logits: [T, V] F32
// Grid: [32, V_grid, 1], Threadgroup: [32, 4, 1] (4 simdgroups = 4 rows per threadgroup)

uint lane = thread_position_in_threadgroup.x; // 0..31
uint sg   = thread_position_in_threadgroup.y; // 0..3
uint v    = threadgroup_position_in_grid.y * 4u + sg;

uint T = x_shape[0];
uint V = w_shape[0];
uint D = w_shape[1];
if (v >= V) return;

uint w_base = v * D;

if (T == 1u) {
    float acc = 0.0f;
    for (uint d = lane * 4u; d < D; d += 128u) {
        float4 xv = float4(float(x[d]), float(x[d + 1u]), float(x[d + 2u]), float(x[d + 3u]));
        float4 wv = float4(float(w[w_base + d]), float(w[w_base + d + 1u]), float(w[w_base + d + 2u]), float(w[w_base + d + 3u]));
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (lane == 0u) logits[v] = acc;
} else if (T == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint x1 = D, x2 = 2u * D, x3 = 3u * D;
    for (uint d = lane * 4u; d < D; d += 128u) {
        float4 wv = float4(float(w[w_base + d]), float(w[w_base + d + 1u]), float(w[w_base + d + 2u]), float(w[w_base + d + 3u]));
        float4 xv0 = float4(float(x[d]),      float(x[d + 1u]),      float(x[d + 2u]),      float(x[d + 3u]));
        float4 xv1 = float4(float(x[x1 + d]), float(x[x1 + d + 1u]), float(x[x1 + d + 2u]), float(x[x1 + d + 3u]));
        float4 xv2 = float4(float(x[x2 + d]), float(x[x2 + d + 1u]), float(x[x2 + d + 2u]), float(x[x2 + d + 3u]));
        float4 xv3 = float4(float(x[x3 + d]), float(x[x3 + d + 1u]), float(x[x3 + d + 2u]), float(x[x3 + d + 3u]));
        a0 += dot(xv0, wv);
        a1 += dot(xv1, wv);
        a2 += dot(xv2, wv);
        a3 += dot(xv3, wv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0u) {
        logits[0u * V + v] = a0;
        logits[1u * V + v] = a1;
        logits[2u * V + v] = a2;
        logits[3u * V + v] = a3;
    }
} else if (T == 5u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    uint x1 = D, x2 = 2u * D, x3 = 3u * D, x4 = 4u * D;
    for (uint d = lane * 4u; d < D; d += 128u) {
        float4 wv = float4(float(w[w_base + d]), float(w[w_base + d + 1u]), float(w[w_base + d + 2u]), float(w[w_base + d + 3u]));
        float4 xv0 = float4(float(x[d]),      float(x[d + 1u]),      float(x[d + 2u]),      float(x[d + 3u]));
        float4 xv1 = float4(float(x[x1 + d]), float(x[x1 + d + 1u]), float(x[x1 + d + 2u]), float(x[x1 + d + 3u]));
        float4 xv2 = float4(float(x[x2 + d]), float(x[x2 + d + 1u]), float(x[x2 + d + 2u]), float(x[x2 + d + 3u]));
        float4 xv3 = float4(float(x[x3 + d]), float(x[x3 + d + 1u]), float(x[x3 + d + 2u]), float(x[x3 + d + 3u]));
        float4 xv4 = float4(float(x[x4 + d]), float(x[x4 + d + 1u]), float(x[x4 + d + 2u]), float(x[x4 + d + 3u]));
        a0 += dot(xv0, wv); a1 += dot(xv1, wv); a2 += dot(xv2, wv); a3 += dot(xv3, wv); a4 += dot(xv4, wv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4);
    if (lane == 0u) {
        logits[0u * V + v] = a0; logits[1u * V + v] = a1; logits[2u * V + v] = a2;
        logits[3u * V + v] = a3; logits[4u * V + v] = a4;
    }
} else if (T == 6u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    uint x1 = D, x2 = 2u * D, x3 = 3u * D, x4 = 4u * D, x5 = 5u * D;
    for (uint d = lane * 4u; d < D; d += 128u) {
        float4 wv = float4(float(w[w_base + d]), float(w[w_base + d + 1u]), float(w[w_base + d + 2u]), float(w[w_base + d + 3u]));
        float4 xv0 = float4(float(x[d]),      float(x[d + 1u]),      float(x[d + 2u]),      float(x[d + 3u]));
        float4 xv1 = float4(float(x[x1 + d]), float(x[x1 + d + 1u]), float(x[x1 + d + 2u]), float(x[x1 + d + 3u]));
        float4 xv2 = float4(float(x[x2 + d]), float(x[x2 + d + 1u]), float(x[x2 + d + 2u]), float(x[x2 + d + 3u]));
        float4 xv3 = float4(float(x[x3 + d]), float(x[x3 + d + 1u]), float(x[x3 + d + 2u]), float(x[x3 + d + 3u]));
        float4 xv4 = float4(float(x[x4 + d]), float(x[x4 + d + 1u]), float(x[x4 + d + 2u]), float(x[x4 + d + 3u]));
        float4 xv5 = float4(float(x[x5 + d]), float(x[x5 + d + 1u]), float(x[x5 + d + 2u]), float(x[x5 + d + 3u]));
        a0 += dot(xv0, wv); a1 += dot(xv1, wv); a2 += dot(xv2, wv); a3 += dot(xv3, wv); a4 += dot(xv4, wv); a5 += dot(xv5, wv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4); a5 = simd_sum(a5);
    if (lane == 0u) {
        logits[0u * V + v] = a0; logits[1u * V + v] = a1; logits[2u * V + v] = a2;
        logits[3u * V + v] = a3; logits[4u * V + v] = a4; logits[5u * V + v] = a5;
    }
} else {
    float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = lane * 4u; d < D; d += 128u) {
        float4 wv = float4(float(w[w_base + d]), float(w[w_base + d + 1u]), float(w[w_base + d + 2u]), float(w[w_base + d + 3u]));
        for (uint t = 0u; t < T; ++t) {
            uint xb = t * D + d;
            float4 xv = float4(float(x[xb]), float(x[xb + 1u]), float(x[xb + 2u]), float(x[xb + 3u]));
            acc[t] += dot(xv, wv);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) logits[t * V + v] = s;
    }
}
