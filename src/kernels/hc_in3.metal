// hc_in3: a sublayer's mHC input stage from one launch over the stream x [rows, N, D], on 1 + G threadgroups (1024
// threads each) a row, so a row's work spreads over 1 + G GPU cores instead of one:
//   threadgroup 0 of a row: out [rows, D] = the copies collapsed with the incoming mix pre [rows, N] (float32, in the
//     copies' order, rounded to T), then RMSNorm with gain w [D] (`hc_pre_norm.metal`'s arithmetic), and
//     inv [rows] = rsqrt(mean(x^2) + eps[1]) over the row's N * D stream values;
//   threadgroup g = 1..G: z0 [rows, MIX] for the mix logits k = (g - 1) * KP .. + KP - 1: the stream's projection
//     sum_j float(x[j]) * fnr[k][j] over the row's N * D values (fnr [MIX, N * D] float32: the projection in its
//     checkpoint orientation, so a logit's weights are contiguous).
// `hc_split2.metal` then makes the mixing weights from z0 and inv. Float32 throughout, the reference's casts kept; the
// row sums are taken in this order: a thread's PER columns of each copy, then `simd_sum` over a simdgroup's 32 lanes,
// then the row's 32 simdgroups in turn; MLX's reductions and its matrix product use their own orders, so the norm
// scale, inv and the logits can differ from the op chain's in their last bits.
// eps: {RMSNorm's, the hyper-connection's norm eps}. KP = MIX / G logits a projection threadgroup.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = sg * 32 + lane;
const uint tgy = threadgroup_position_in_grid.y;
const uint r = tgy / uint(1 + G);
const uint g = tgy % uint(1 + G);
threadgroup float ps[32 * 4];
threadgroup float tot[4];
if (g == 0) {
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
      const float q2 = f * f;
      s2 = s2 + q2;
    }
    const float v = float(T(acc));
    c[j] = v;
    const float q = v * v;
    ss = ss + q;
  }
  const float a1 = metal::simd_sum(ss);
  const float a2 = metal::simd_sum(s2);
  if (lane == 0) {
    ps[sg * 4] = a1;
    ps[sg * 4 + 1] = a2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 2) {
    float z = 0.0f;
    for (int k = 0; k < 32; ++k) z = z + ps[k * 4 + t];
    tot[t] = z;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = tot[0] * (1.0f / float(D));
  const float scale_n = metal::precise::rsqrt(mean + eps[0]);
  if (t == 0) {
    const float mean2 = tot[1] * (1.0f / float(N * D));
    inv[r] = metal::precise::rsqrt(mean2 + eps[1]);
  }
  for (int j = 0; j < PER; ++j) {
    const uint d = t * uint(PER) + uint(j);
    const float a = c[j] * scale_n;
    out[size_t(r) * D + d] = T(a * w[d]);
  }
} else {
  const uint k0 = (g - 1) * uint(KP);
  float za[4];
  for (int k = 0; k < KP; ++k) za[k] = 0.0f;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < PER; ++j) {
      const uint d = t * uint(PER) + uint(j);
      const size_t col = size_t(i) * D + d;
      const float f = float(x[size_t(r) * N * D + col]);
      for (int k = 0; k < KP; ++k) {
        const float q = f * fnr[size_t(k0 + k) * (N * D) + col];
        za[k] = za[k] + q;
      }
    }
  }
  for (int k = 0; k < KP; ++k) {
    const float s = metal::simd_sum(za[k]);
    if (lane == 0) ps[sg * 4 + k] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < uint(KP)) {
    float z = 0.0f;
    for (int k = 0; k < 32; ++k) z = z + ps[k * 4 + t];
    z0[size_t(r) * (G * KP) + k0 + t] = z;
  }
}
