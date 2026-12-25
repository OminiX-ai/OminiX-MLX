// Prep kernel for 16-row NAX wq_b:
//   tg == 0        : hc_split(z) -> pre, post, comb
//   1 <= tg <= R   : kv_row[r] = fp8_round(rope(rms_norm(kv[r], kvn), pos[r]))
//   R < tg <= 2*R  : qr[r]     = rms_norm(qa[r], qn)  (bf16 [R, 1280])
// Exact same arithmetic as dec_wq_b.metal lines 12-109, separated so the main NAX GEMM uses 0 B threadgroup memory.
constexpr int K = 1280, D = 512, SGS = 4, NT = SGS * 32;
const uint tg = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;

if (tg == 0u) {
  constexpr int MIX = (2 + HC) * HC;
  const float e = eps[1];
  for (int l = int(sg); l < R; l += SGS) {
    const device float* zr = z + l * MIX;
    if (lane < HC) {
      pre[l * HC + lane] = 1.0f / (1.0f + metal::exp(-zr[lane])) + e;
      post[l * HC + lane] = 2.0f / (1.0f + metal::exp(-zr[HC + lane]));
    }
    const bool act = lane < HC * HC;
    const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
    float v = zr[2 * HC + a * HC + b];
    float mx = metal::simd_shuffle(v, a * HC);
    for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    v = metal::exp(v - mx);
    float sm = 0.0f;
    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    v = v / sm + e;
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      const bool rows = t % 2 == 1;
      sm = 0.0f;
      for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
      v = v / (sm + e);
    }
    if (act) comb[l * HC * HC + lane] = v;
  }
  return;
}

if (int(tg) <= R) {
  const int kv_l = int(tg) - 1;
  threadgroup float t_s[16];
  constexpr int NB = 16 / SGS;
  const device T* xr = kv + kv_l * D;
  float xv[NB];
  for (int i = 0; i < NB; ++i) {
    const int b = int(sg) + i * SGS;
    xv[i] = float(xr[32 * b + lane]);
    const float ss = metal::simd_sum(xv[i] * xv[i]);
    if (lane == 0) t_s[b] = ss;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < 16; ++g) tot += t_s[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  for (int i = 0; i < NB; ++i) {
    const int d = 32 * (int(sg) + i * SGS) + int(lane);
    float r = float(kvn[d] * T(xv[i] * inv));
    if (d >= D - RD) {
      const float o = metal::simd_shuffle_xor(r, 1);
      const bool even = (d & 1) == 0;
      const float x1 = even ? r : o, x2 = even ? o : r;
      const float theta = float(pos[kv_l]) * (1.0f / periods[(d - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      r = float(T(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    const float scale = dsv41_pow2ceil(metal::max(metal::simd_max(metal::abs(r)), 1e-4f) * (1.0f / 448.0f));
    r = dsv41_fp8_roundtrip(metal::clamp(r / scale, -448.0f, 448.0f)) * scale;
    kv_row[kv_l * D + d] = T(r);
  }
  return;
}

const int r = int(tg) - 1 - R;
if (r >= R) return;
threadgroup float ps[SGS];
float ss = 0.0f;
for (int v = int(tid); v < K / 8; v += NT) {
  const uint4 b = ((const device uint4*)(qa + r * K))[v];
  const uint bw[4] = {b.x, b.y, b.z, b.w};
  for (int i = 0; i < 4; ++i) {
    const float lo = as_type<float>(bw[i] << 16), hi = as_type<float>(bw[i] & 0xFFFF0000u);
    ss += lo * lo;
    ss += hi * hi;
  }
}
ss = metal::simd_sum(ss);
if (lane == 0) ps[sg] = ss;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float tot = 0.0f;
for (int g = 0; g < SGS; ++g) tot += ps[g];
const float inv = metal::precise::rsqrt(tot / float(K) + eps[0]);
for (int v = int(tid); v < K / 8; v += NT) {
  const uint4 nb = ((const device uint4*)qn)[v];
  const uint4 b = ((const device uint4*)(qa + r * K))[v];
  const uint nw[4] = {nb.x, nb.y, nb.z, nb.w};
  const uint bw[4] = {b.x, b.y, b.z, b.w};
  uint o[4];
  for (int i = 0; i < 4; ++i) {
    const float y0 = float(T(as_type<float>(nw[i] << 16) * float(T(as_type<float>(bw[i] << 16) * inv))));
    const float y1 = float(T(as_type<float>(nw[i] & 0xFFFF0000u) * float(T(as_type<float>(bw[i] & 0xFFFF0000u) * inv))));
    o[i] = (as_type<uint>(y0) >> 16) | (as_type<uint>(y1) & 0xFFFF0000u);
  }
  ((device uint4*)(qr + r * K))[v] = uint4(o[0], o[1], o[2], o[3]);
}
