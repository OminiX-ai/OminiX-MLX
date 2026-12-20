// Fused causal depthwise conv1d (kernel_size = 4, zero bias) + SiLU activation + state update.
// Inputs:
//   state:  [3, C] BF16  (last 3 pre-conv inputs: state[0]=t-3, state[1]=t-2, state[2]=t-1)
//   x:      [T, C] BF16
//   weight: [C, 4] BF16
// Outputs:
//   out:       [T, C] BF16  (silu(conv1d([state, x], weight)))
//   new_state: [3, C] BF16  (last 3 rows of [state, x])
// Grid: [C, 1, 1], Threadgroup: [256, 1, 1]

uint c = thread_position_in_grid.x;
uint C = state_shape[1];
if (c >= C) return;
uint T = x_shape[0];
uint X_STRIDE = x_shape[1];

uint wbase = c * 4u;
float w0 = float(weight[wbase + 0u]);
float w1 = float(weight[wbase + 1u]);
float w2 = float(weight[wbase + 2u]);
float w3 = float(weight[wbase + 3u]);

float s0 = float(state[0u * C + c]);
float s1 = float(state[1u * C + c]);
float s2 = float(state[2u * C + c]);

for (uint t = 0u; t < T; ++t) {
    float xt = float(x[t * X_STRIDE + c]);
    float y = fma(w3, xt, fma(w2, s2, fma(w1, s1, w0 * s0)));
    float silu_y = y / (1.0f + exp(-y));
    out[t * C + c] = bfloat(silu_y);
    s0 = s1;
    s1 = s2;
    s2 = xt;
}

new_state[0u * C + c] = bfloat(s0);
new_state[1u * C + c] = bfloat(s1);
new_state[2u * C + c] = bfloat(s2);
