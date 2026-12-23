// Single-kernel fused Top-K (K <= 8, E <= 256, norm_topk_prob = true) MoE softmax router.
// Eliminates neg + argpartition + slice + take_along_axis + softmax across all 40 Qwen4 layers.
//
// Input:
//   logits:  [B, L, E] (T)
// Outputs:
//   indices: [B, L, K] (int32)
//   weights: [B, L, K] (float32)
//
// Template params: T (dtype), E (int), K (int)
// Grid: [32, B * L, 1], threadgroup: [32, 1, 1] (1 simdgroup per token)

uint lane = thread_position_in_threadgroup.x; // 0..31
uint bl   = threadgroup_position_in_grid.y;   // 0..B*L-1

uint B = logits_shape[0];
uint L = logits_shape[1];
if (bl >= B * L) return;

uint row_base = bl * uint(E);

// Each lane holds up to 8 candidate logits (covers E <= 256)
float vals[8];
int   idxs[8];
#pragma unroll
for (uint i = 0u; i < 8u; ++i) {
    uint e = i * 32u + lane;
    if (e < uint(E)) {
        vals[i] = float(logits[row_base + e]);
        idxs[i] = int(e);
    } else {
        vals[i] = -INFINITY;
        idxs[i] = 0x7FFFFFFF;
    }
}

int   top_idx[8];
float top_val[8];

// Extract top K experts via K simd_max + deterministic lowest-index tie-break passes
for (uint k = 0u; k < uint(K); ++k) {
    float best_v = -INFINITY;
    int   best_i = 0x7FFFFFFF;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        if (vals[i] > best_v || (vals[i] == best_v && idxs[i] < best_i)) {
            best_v = vals[i];
            best_i = idxs[i];
        }
    }
    float g_max = simd_max(best_v);
    int cand_i = (best_v == g_max) ? best_i : 0x7FFFFFFF;
    int g_idx  = simd_min(cand_i);

    top_idx[k] = g_idx;
    top_val[k] = g_max;

    // Mask out selected expert
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        if (idxs[i] == g_idx) {
            vals[i] = -INFINITY;
        }
    }
}

// Lane 0 computes exact normalized top-K softmax and writes outputs
if (lane == 0u) {
    float m = top_val[0];
    float exps[8];
    float sum = 0.0f;
    for (uint k = 0u; k < uint(K); ++k) {
        float ev = exp(top_val[k] - m);
        exps[k] = ev;
        sum += ev;
    }
    float inv_sum = 1.0f / sum;
    uint out_base = bl * uint(K);
    for (uint k = 0u; k < uint(K); ++k) {
        indices[out_base + k] = top_idx[k];
        weights[out_base + k] = exps[k] * inv_sum;
    }
}
