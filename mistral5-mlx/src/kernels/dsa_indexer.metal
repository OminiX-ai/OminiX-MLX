// Fused Mistral 5 DSA Lightning Indexer scoring: 8 heads x 128 dim, exact FP32 + causal mask.
// Formula: score[t, j] = sum_{h=0..7} (w[t, h] * (1/32)) * relu(dot(q[t, h], keys[j]))
//          for j <= p0 + t, else -INFINITY.
// Inputs:
//   q:    [T, 8, 128] BF16
//   keys: [N, 128] BF16
//   w:    [T, 8] BF16
//   meta: [1] I32 = [p0]
// Output:
//   scores: [T, N] F32
// Grid: [32 * N_BLOCKS, T, 1], Threadgroup: [32, 4, 1] (4 simdgroups; each simdgroup scores 1 key j)
// Actual grid: [32, ((N + 3) / 4) * 4, T], Threadgroup: [32, 4, 1]

uint lane = thread_position_in_threadgroup.x; // 0..31 -> 4 dims of 128
uint sg   = thread_position_in_threadgroup.y; // 0..3
uint j    = threadgroup_position_in_grid.y * 4u + sg;
uint t    = threadgroup_position_in_grid.z;

uint N = keys_shape[0];
if (j >= N) return;

int p0 = meta[0];
int max_key = p0 + int(t);
if (int(j) > max_key) {
    if (lane == 0u) {
        scores[t * N + j] = -INFINITY;
    }
    return;
}

uint k_off = j * 128u + lane * 4u;
float4 k4 = float4(float(keys[k_off]), float(keys[k_off + 1u]), float(keys[k_off + 2u]), float(keys[k_off + 3u]));

uint q_base = t * 1024u + lane * 4u; // 8 * 128
uint w_base = t * 8u;
float acc = 0.0f;
const float w_scale = 0.03125f; // 1 / sqrt(8 * 128) = 1 / 32

#pragma unroll
for (uint h = 0u; h < 8u; ++h) {
    uint qo = q_base + h * 128u;
    float4 q4 = float4(float(q[qo]), float(q[qo + 1u]), float(q[qo + 2u]), float(q[qo + 3u]));
    float d = simd_sum(dot(q4, k4));
    float wh = float(w[w_base + h]) * w_scale;
    acc = fma(wh, max(0.0f, d), acc);
}

if (lane == 0u) {
    scores[t * N + j] = acc;
}
