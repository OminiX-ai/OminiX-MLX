// Fused exact BF16->FP32 lm_head + block-16 argmax reduction (compile-time template int `TT` in 1..=16).
// Compile-time `TT` guarantees 100% register allocation (ZERO stack spill!) and 4096 threadgroups for
// V=65536 (high DRAM MLP), while writing 16x less DRAM than full `[TT, V]` F32 logits!
// Inputs:
//   x: [TT, D] BF16
//   w: [V, D] BF16
// Outputs:
//   out_val: [TT, G] F32
//   out_idx: [TT, G] U32
// Grid: [32, 4 * G, 1], Threadgroup: [32, 4, 1] (4 simdgroups x 4 rows = 16 vocab rows / threadgroup)

uint lane  = thread_position_in_threadgroup.x; // 0..31
uint sg    = thread_position_in_threadgroup.y; // 0..3
uint tg_id = threadgroup_position_in_grid.y;   // 0..G-1

uint V = w_shape[0];
uint D = w_shape[1];
uint G = (V + 15u) / 16u;

threadgroup float tg_v[4][TT];
threadgroup uint  tg_i[4][TT];

float best_v[TT];
uint  best_i[TT];
#pragma unroll
for (uint t = 0u; t < (uint)TT; ++t) {
    best_v[t] = -INFINITY;
    best_i[t] = 0xFFFFFFFFu;
}

for (uint step = 0u; step < 4u; ++step) {
    uint v = tg_id * 16u + step * 4u + sg;
    if (v < V) {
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
            if (lane == 0u && (s > best_v[t] || (s == best_v[t] && v < best_i[t]))) {
                best_v[t] = s;
                best_i[t] = v;
            }
        }
    }
}

if (lane == 0u) {
    #pragma unroll
    for (uint t = 0u; t < (uint)TT; ++t) {
        tg_v[sg][t] = best_v[t];
        tg_i[sg][t] = best_i[t];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u && lane < (uint)TT) {
    float bv = tg_v[0][lane];
    uint  bi = tg_i[0][lane];
    #pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
        float cv = tg_v[s][lane];
        uint  ci = tg_i[s][lane];
        if (cv > bv || (cv == bv && ci < bi)) {
            bv = cv;
            bi = ci;
        }
    }
    out_val[lane * G + tg_id] = bv;
    out_idx[lane * G + tg_id] = bi;
}
