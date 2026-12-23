// Fused causal depthwise Conv1d (K=4) + SiLU reading qkv directly from super-fused [B, L, STRIDE].
// Inputs:
//   qkv_src:    [B, L, PROJ_STRIDE] (T) - qkv sits at offset 0..CONV_DIM
//   conv_state: [B, CONV_DIM, 3]    (T) - trailing 3 pre-conv samples
//   weight:     [CONV_DIM, 4]       (W_T)
// Outputs:
//   out:        [B, L, CONV_DIM]    (T) - silu(conv1d(qkv))
//   new_state:  [B, CONV_DIM, 3]    (T) - updated trailing 3 samples
// Template params: T (dtype), W_T (dtype), CONV_DIM (int), PROJ_STRIDE (int)
// Grid: [CONV_DIM, B * L, 1], threadgroup: [min(256, CONV_DIM), 1, 1]

uint c = thread_position_in_grid.x;
uint bl = thread_position_in_grid.y;
if (c >= uint(CONV_DIM)) return;

uint B = qkv_src_shape[0];
uint L = qkv_src_shape[1];
if (bl >= B * L) return;

uint b = bl / L;
uint l = bl - b * L;

uint st_base = (b * uint(CONV_DIM) + c) * 3u;
uint w_base = c * 4u;
uint src_b_base = b * L * uint(PROJ_STRIDE) + c;

// Fetch 4 causal taps for position l: indices [l-3, l-2, l-1, l]
float s0 = (l >= 3u) ? float(qkv_src[src_b_base + (l - 3u) * uint(PROJ_STRIDE)])
                     : float(conv_state[st_base + l]);
float s1 = (l >= 2u) ? float(qkv_src[src_b_base + (l - 2u) * uint(PROJ_STRIDE)])
                     : float(conv_state[st_base + l + 1u]);
float s2 = (l >= 1u) ? float(qkv_src[src_b_base + (l - 1u) * uint(PROJ_STRIDE)])
                     : float(conv_state[st_base + l + 2u]);
float s3 = float(qkv_src[src_b_base + l * uint(PROJ_STRIDE)]);

float acc = s0 * float(weight[w_base + 0u])
          + s1 * float(weight[w_base + 1u])
          + s2 * float(weight[w_base + 2u])
          + s3 * float(weight[w_base + 3u]);

float silu_val = acc / (1.0f + exp(-acc));
out[bl * uint(CONV_DIM) + c] = T(silu_val);

// Thread handling the last token l == L - 1 writes the updated 3-element sliding conv state
if (l == L - 1u) {
    new_state[st_base + 0u] = T(s1);
    new_state[st_base + 1u] = T(s2);
    new_state[st_base + 2u] = T(s3);
}
