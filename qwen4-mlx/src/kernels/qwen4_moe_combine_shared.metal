// Fused MoE weighted expert reduction + sigmoid-gated shared expert addition.
// Computes:
//   out[bl, d] = sum_{k=0..K-1}(expert_out[bl, k, d] * weights[bl, k])
//              + shared_raw[bl, d] * sigmoid(shared_gate[bl, 0])
//
// Inputs:
//   expert_out:  [B, L, K, D] (T)
//   weights:     [B, L, K]    (float32)
//   shared_raw:  [B, L, D]    (T)
//   shared_gate: [B, L, 1]    (T)
// Output:
//   out:         [B, L, D]    (T)
//
// Template params: T (dtype), K (int), D (int)
// Grid: [D, B * L, 1], threadgroup: [min(256, D), 1, 1]

uint d  = thread_position_in_grid.x;
uint bl = thread_position_in_grid.y;

uint B = shared_raw_shape[0];
uint L = shared_raw_shape[1];
if (d >= uint(D) || bl >= B * L) return;

float acc = 0.0f;
uint e_base = bl * uint(K) * uint(D) + d;
uint w_base = bl * uint(K);

#pragma unroll
for (uint k = 0u; k < uint(K); ++k) {
    acc += float(expert_out[e_base + k * uint(D)]) * weights[w_base + k];
}

float sg_raw = float(shared_gate[bl]);
float sg     = 1.0f / (1.0f + exp(-sg_raw));
acc += float(shared_raw[bl * uint(D) + d]) * sg;

out[bl * uint(D) + d] = T(acc);
