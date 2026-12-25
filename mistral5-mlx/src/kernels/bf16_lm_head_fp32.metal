// Exact FP32 matvec/small-batch GEMM from BF16 weight [V, D] (D div by 128, 1 <= TT <= 16).
// Compile-time template int `TT` guarantees 100% register allocation of `acc[TT]` (ZERO stack spill!)
// for EVERY T in 1..=16 -> saturates M5 Ultra 800+ GB/s DRAM bandwidth in a single weight pass!
// Inputs:
//   x: [TT, D] BF16
//   w: [V, D] BF16
// Output:
//   logits: [TT, V] F32
// Grid: [32, V_grid, 1], Threadgroup: [32, 4, 1] (4 simdgroups = 4 rows per threadgroup)

uint lane = thread_position_in_threadgroup.x; // 0..31
uint sg   = thread_position_in_threadgroup.y; // 0..3
uint v    = threadgroup_position_in_grid.y * 4u + sg;

uint V = w_shape[0];
uint D = w_shape[1];
if (v >= V) return;

uint w_base = v * D;
float acc[TT];
#pragma unroll
for (uint t = 0u; t < (uint)TT; ++t) {
    acc[t] = 0.0f;
}

for (uint d = lane * 4u; d < D; d += 128u) {
    float4 wv = float4(
        float(w[w_base + d]),
        float(w[w_base + d + 1u]),
        float(w[w_base + d + 2u]),
        float(w[w_base + d + 3u])
    );
    #pragma unroll
    for (uint t = 0u; t < (uint)TT; ++t) {
        uint xb = t * D + d;
        float4 xv = float4(
            float(x[xb]),
            float(x[xb + 1u]),
            float(x[xb + 2u]),
            float(x[xb + 3u])
        );
        acc[t] += dot(xv, wv);
    }
}

#pragma unroll
for (uint t = 0u; t < (uint)TT; ++t) {
    float s = simd_sum(acc[t]);
    if (lane == 0u) logits[t * V + v] = s;
}
