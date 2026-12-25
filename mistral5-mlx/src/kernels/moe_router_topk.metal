// Fused Mistral 5 LatentMoE Router Top-K (E = 512, K = 10, sigmoid_bias_routing + renormalization + routed_scale).
// Replaces 10 separate MLX kernels per MoE layer (-324 Metal kernel dispatches per forward pass!).
// Template bool: BIAS_ON_LOGITS (true for Mistral 5 `router_bias_space == "logit"`).
// Inputs:
//   logits: [T, 512] F32
//   biases: [512] F32
//   params: [1] F32 = [routed_scale]
// Outputs:
//   topk_ids:     [T, 10] U32
//   topk_weights: [T, 10, 1] BF16
// Grid: [256, T, 1], Threadgroup: [256, 1, 1] (8 simdgroups x 32 lanes; each thread owns e0=tid, e1=tid+256)

uint tid  = thread_position_in_threadgroup.x; // 0..255
uint lane = tid & 31u;
uint sg   = tid >> 5;                         // 0..7
uint t    = threadgroup_position_in_grid.y;

uint base = t * 512u;
uint e0 = tid;
uint e1 = tid + 256u;

float l0 = logits[base + e0];
float l1 = logits[base + e1];
float s0 = 1.0f / (1.0f + exp(-l0));
float s1 = 1.0f / (1.0f + exp(-l1));
float k0 = (BIAS_ON_LOGITS ? l0 : s0) + biases[e0];
float k1 = (BIAS_ON_LOGITS ? l1 : s1) + biases[e1];

threadgroup float sg_val[8];
threadgroup uint  sg_idx[8];
threadgroup uint  cur_win_e;
threadgroup uint  win_e[10];
threadgroup float win_s[10];

for (uint step = 0u; step < 10u; ++step) {
    float my_v = (k0 >= k1) ? k0 : k1;
    uint  my_e = (k0 >= k1) ? e0 : e1;

    float smax = simd_max(my_v);
    uint cand_e = (my_v == smax) ? my_e : 0xFFFFFFFFu;
    uint best_sg_e = simd_min(cand_e);

    if (lane == 0u) {
        sg_val[sg] = smax;
        sg_idx[sg] = best_sg_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint  e = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float gmax = simd_max(v);
        uint g_cand = (v == gmax) ? e : 0xFFFFFFFFu;
        uint winner = simd_min(g_cand);
        if (lane == 0u) {
            cur_win_e = winner;
            win_e[step] = winner;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint w = cur_win_e;
    if (e0 == w) {
        win_s[step] = s0;
        k0 = -INFINITY;
    } else if (e1 == w) {
        win_s[step] = s1;
        k1 = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid < 10u) {
    float denom = 0.0f;
    for (uint i = 0u; i < 10u; ++i) {
        denom += win_s[i];
    }
    float routed_scale = params[0];
    uint out_idx = t * 10u + tid;
    topk_ids[out_idx] = win_e[tid];
    topk_weights[out_idx] = bfloat((win_s[tid] / denom) * routed_scale);
}
