// Fused per-group RMSNorm for Qwen4 4-stream Hyper-Connections (`hc_norm`, group_size = D = 2048).
// Computes per-stream RMSNorm in FP32 across each stream of width D and scales by per-element weight[g*D + d].
//
// Inputs:
//   x:      [B, L, HC * D] (T)
//   weight: [HC * D]       (W_T)
// Output:
//   y:      [B, L, HC * D] (T)
//
// Template params: T (dtype), W_T (dtype), HC (int), D (int)
// Grid: [256 * HC, B * L, 1], threadgroup: [256, 1, 1] (8 simdgroups per (b, l, stream))

uint tid  = thread_position_in_threadgroup.x; // 0..255
uint lane = tid & 31u;
uint sg   = tid >> 5;                         // 0..7
uint g    = threadgroup_position_in_grid.x;   // 0..HC-1
uint bl   = threadgroup_position_in_grid.y;   // 0..B*L-1

uint B = x_shape[0];
uint L = x_shape[1];
if (g >= uint(HC) || bl >= B * L) return;

uint hc_dim = uint(HC) * uint(D);
uint x_base = bl * hc_dim + g * uint(D);
uint w_base = g * uint(D);

float ss = 0.0f;
for (uint d = tid; d < uint(D); d += 256u) {
    float xv = float(x[x_base + d]);
    ss += xv * xv;
}
float sg_ss = simd_sum(ss);

threadgroup float shared_ss[8];
if (lane == 0u) {
    shared_ss[sg] = sg_ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total_ss = 0.0f;
if (sg == 0u) {
    float v = (lane < 8u) ? shared_ss[lane] : 0.0f;
    total_ss = simd_sum(v);
    if (lane == 0u) {
        shared_ss[0] = rsqrt(total_ss / float(D) + 1e-6f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv_rms = shared_ss[0];
for (uint d = tid; d < uint(D); d += 256u) {
    float xv = float(x[x_base + d]);
    float wv = float(weight[w_base + d]);
    y[x_base + d] = T(xv * inv_rms * wv);
}
