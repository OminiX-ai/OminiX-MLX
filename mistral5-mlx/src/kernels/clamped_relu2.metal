// Fused clamped squared-ReLU: relu(clamp_scale * tanh(x / clamp_scale))^2
// Inputs: x [N] BF16, scale_buf [1] F32
// Output: out [N] BF16
uint idx = thread_position_in_grid.x;
uint n = x_shape[0];
if (idx >= n) return;
float s = scale_buf[0];
float v = float(x[idx]);
float c = s * tanh(clamp(v / s, -20.0f, 20.0f));
float r = max(0.0f, c);
out[idx] = bfloat(r * r);
