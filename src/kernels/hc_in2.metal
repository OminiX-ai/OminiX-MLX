// hc_in2: a sublayer's whole mHC input stage in one launch, from one read of the stream x [rows, N, D]:
//   out [rows, D]      the copies collapsed with the incoming mix pre [rows, N] (float32, in the copies' order, rounded
//                      to T), then RMSNorm with gain w [D]: `hc_pre_norm.metal`'s arithmetic;
//   pre_o, post_o [rows, HC], comb_o [rows, HC, HC]
//                      the sublayer's own mixing weights: the stream's projection z0 = flat(x) . fn_t ([N * D, MIX]
//                      float32), then ((z0 * inv) * scale) + base with inv = rsqrt(mean(x^2) + eps[1]), then mlx-serve's
//                      `hc_split` (MIT License, Copyright (c) 2026 David Dalcu): the three activations and Sinkhorn.
// Float32 throughout, the reference's casts kept. What differs from the op chain is the ORDER of three sums over the
// row: the collapsed values' squares, the stream's squares, and the projection's N * D products a mix logit, which are
// summed here over a thread's PER columns of each copy, then over a simdgroup's lanes, then over the row's 32
// simdgroups, where MLX reduces and multiplies in its own orders. So a mix logit differs in its last bits.
// eps: {RMSNorm's, the hyper-connection's norm eps, its mixing eps}. One threadgroup (1024 threads) a row.
constexpr int MIX = (2 + HC) * HC;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint t = sg * 32 + lane;
const uint r = threadgroup_position_in_grid.y;
threadgroup float part[1024];
threadgroup float part2[1024];
threadgroup float zs[32 * MIX];
threadgroup float zf[MIX];
float c[8];
float za[MIX];
for (int k = 0; k < MIX; ++k) za[k] = 0.0f;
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
    const device float* wr = fn_t + (size_t(i) * D + d) * MIX;
    for (int k = 0; k < MIX; ++k) {
      const float q = f * wr[k];
      za[k] = za[k] + q;
    }
  }
  const float v = float(T(acc));
  c[j] = v;
  const float q = v * v;
  ss = ss + q;
}
part[t] = ss;
part2[t] = s2;
for (int k = 0; k < MIX; ++k) {
  const float s = metal::simd_sum(za[k]);
  if (lane == 0) zs[sg * MIX + k] = s;
}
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
const float scale_n = metal::precise::rsqrt(mean + eps[0]);
const float mean2 = part2[0] * (1.0f / float(N * D));
const float iv = metal::precise::rsqrt(mean2 + eps[1]);
if (sg == 0 && lane < uint(MIX)) {
  float z = 0.0f;
  for (int g = 0; g < 32; ++g) z = z + zs[g * MIX + lane];
  const float a = z * iv;
  const float b = a * scale[lane];
  zf[lane] = b + base[lane];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int j = 0; j < PER; ++j) {
  const uint d = t * uint(PER) + uint(j);
  const float a = c[j] * scale_n;
  out[size_t(r) * D + d] = T(a * w[d]);
}
if (sg == 0) {
  const float e = eps[2];
  if (lane < uint(HC)) {
    pre_o[r * HC + lane] = 1.0f / (1.0f + metal::exp(-zf[lane])) + e;
    post_o[r * HC + lane] = 2.0f / (1.0f + metal::exp(-zf[HC + lane]));
  }
  // Lane a * HC + b holds comb[a][b]; each sum gathers its HC terms in the serial order.
  const bool act = lane < uint(HC * HC);
  const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
  float v = zf[2 * HC + a * HC + b];
  float mx = metal::simd_shuffle(v, a * HC);
  for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
  v = metal::exp(v - mx);
  float sm = 0.0f;
  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
  v = v / sm + e;
  for (int it = 0; it < 2 * ITERS - 1; ++it) {
    const bool rows = it % 2 == 1;
    sm = 0.0f;
    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
    v = v / (sm + e);
  }
  if (act) comb_o[r * HC * HC + lane] = v;
}
