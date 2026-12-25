// Fused GLM-5.4 Loop Damp Gate beta computation:
//   beta[r, 0] = bf16(sigmoid(dot(bf16(rms_norm(cycle_input[r], eps)), gate_w[0]) + gate_b[0]))
//
// Inputs:
//   x      [M, D]  (bfloat16, contiguous)
//   gate_w [1, D]  (bfloat16, contiguous)
//   gate_b [1]     (bfloat16, contiguous)
//   eps    [1]     (float32)
// Output:
//   beta   [M, 1]  (bfloat16)
// Grid: [M * 256, 1, 1], TG: [256, 1, 1] (8 simdgroups per row)
const int row = int(threadgroup_position_in_grid.x);
const int M   = x_shape[0];
const int D   = x_shape[1];
if (row >= M) return;

const uint tid  = thread_index_in_threadgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const device bfloat* src = x + size_t(row) * size_t(D);
threadgroup float part[8];

float ss = 0.0f;
for (int d = int(tid); d < D; d += 256) {
    const float v = float(src[d]);
    ss = fma(v, v, ss);
}
ss = simd_sum(ss);
if (lane == 0u) part[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float tot = (part[0] + part[1] + part[2] + part[3])
                + (part[4] + part[5] + part[6] + part[7]);
const float rstd = precise::rsqrt(tot / float(D) + eps[0]);

float acc = 0.0f;
for (int d = int(tid); d < D; d += 256) {
    const float normed = float(bfloat(float(src[d]) * rstd));
    acc = fma(normed, float(gate_w[d]), acc);
}
acc = simd_sum(acc);
if (lane == 0u) part[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    const float dot_sum = (part[0] + part[1] + part[2] + part[3])
                        + (part[4] + part[5] + part[6] + part[7]);
    const float z = dot_sum + float(gate_b[0]);
    const float sig = 1.0f / (1.0f + metal::exp(-z));
    beta[row] = bfloat(sig);
}
