// hc_pre_norm: the mHC input stage of a sublayer in one launch: the stream copies x [rows, N, D] collapsed with pre
// [rows, N] (`hc_pre.metal`'s arithmetic: float32, in the copies' order, rounded to T), then RMSNorm of that row
// with gain w [D] as `hc::rms_norm` computes it: the row's values read back from T as float32, their squares summed
// in float32, mean = sum * (1 / D), scale = rsqrt(mean + eps), out = T((v * scale) * w). Both casts to T of the
// reference chain are kept; the one thing that differs is the order the squares are summed in (here: PER columns a
// thread, then a pairwise tree over the row's 1024 threads), so the scale can differ in its last float32 bit.
// One threadgroup (1024 threads) a row; thread t holds columns t * PER .. t * PER + PER - 1, PER = D / 1024 <= 8.
const uint t = thread_position_in_threadgroup.x;
const uint r = thread_position_in_grid.y;
threadgroup float part[1024];
float c[8];
float ss = 0.0f;
for (int j = 0; j < PER; ++j) {
  const uint d = t * uint(PER) + uint(j);
  float acc = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float p = float(x[(size_t(r) * N + i) * D + d]) * pre[r * N + i];
    acc = acc + p;
  }
  const float v = float(T(acc));
  c[j] = v;
  const float q = v * v;
  ss = ss + q;
}
part[t] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = 512; s > 0; s >>= 1) {
  if (t < s) {
    const float a = part[t];
    const float b = part[t + s];
    part[t] = a + b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float mean = part[0] * (1.0f / float(D));
const float scale = metal::precise::rsqrt(mean + eps[0]);
for (int j = 0; j < PER; ++j) {
  const uint d = t * uint(PER) + uint(j);
  const float a = c[j] * scale;
  out[size_t(r) * D + d] = T(a * w[d]);
}
