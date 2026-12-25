// hc_in: `hc_pre_norm.metal` (the copies x [rows, N, D] collapsed with pre [rows, N], rounded to T, then RMSNorm with
// gain w [D]: out [rows, D]) and, from the same read of the stream, what the sublayer's mixing weights need of it:
// inv [rows] = rsqrt(mean of the row's N * D stream values squared + eps[1]), as `HyperConnection::mixes` computes its
// `inv_rms` (float32; the squares are summed here PER columns of each copy a thread, then pairwise over the row's
// 1024 threads, where MLX reduces in its own order: the last float32 bit can differ).
// eps[0]: the RMSNorm's; eps[1]: the hyper-connection's. One threadgroup (1024 threads) a row.
const uint t = thread_position_in_threadgroup.x;
const uint r = thread_position_in_grid.y;
threadgroup float part[1024];
threadgroup float part2[1024];
float c[8];
float ss = 0.0f;
float s2 = 0.0f;
for (int j = 0; j < PER; ++j) {
  const uint d = t * uint(PER) + uint(j);
  float acc = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float f = float(x[(size_t(r) * N + i) * D + d]);
    const float p = f * pre[r * N + i];
    acc = acc + p;
    const float g = f * f;
    s2 = s2 + g;
  }
  const float v = float(T(acc));
  c[j] = v;
  const float q = v * v;
  ss = ss + q;
}
part[t] = ss;
part2[t] = s2;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = 512; s > 0; s >>= 1) {
  if (t < s) {
    const float a = part[t];
    const float b = part[t + s];
    part[t] = a + b;
    const float a2 = part2[t];
    const float b2 = part2[t + s];
    part2[t] = a2 + b2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float mean = part[0] * (1.0f / float(D));
const float scale = metal::precise::rsqrt(mean + eps[0]);
if (t == 0) {
  const float mean2 = part2[0] * (1.0f / float(N * D));
  inv[r] = metal::precise::rsqrt(mean2 + eps[1]);
}
for (int j = 0; j < PER; ++j) {
  const uint d = t * uint(PER) + uint(j);
  const float a = c[j] * scale;
  out[size_t(r) * D + d] = T(a * w[d]);
}
