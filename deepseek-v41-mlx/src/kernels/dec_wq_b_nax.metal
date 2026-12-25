// Zero-TG-memory 16-row single-pass NAX wq_b + indexer q_idx kernel.
// Each simdgroup computes 32 consecutive output channels across up to 16 rows in ONE pass over MXFP8 weights,
// applies exact in-register RoPE (pairs (0,1) & (2,3) sit in the same lane's ct_c!), and for q_idx applies
// block-of-32 FP4 activation quantization via 2 XOR shuffles across the 4 f4 lanes.
constexpr int K = 1280, D = 512, IHD = 128;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const int row0 = int((tile * uint(NSG) + sg) * 32u);
if (row0 >= NQ + NI) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;

const bool is_q = row0 < NQ;
const int base_row = is_q ? row0 : (row0 - NQ);
const device uint* ww = is_q ? w_q : w_i;
const device uchar* ws = is_q ? s_q : s_i;

dsv41_nax_rows rows;
for (int j = 0; j < 4; ++j) {
  const uint r_w = uint(base_row) + uint(fm) + 8u * uint(j);
  rows.w[j] = (const device uint4*)ww + r_w * (K / 16) + f4;
  rows.s[j] = ws + r_w * (K / 32) + (f4 >> 1);
}
const dsv41_nax_first first = dsv41_nax_head(rows);

const device uint4* x0 = (const device uint4*)(qr + size_t(live0 ? int(fm) : 0) * K) + f4 * 2;
const device uint4* x1 = (const device uint4*)(qr + size_t(live1 ? int(fm) + 8 : 0) * K) + f4 * 2;

float acc[16];
for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
if constexpr (R > 8) {
  dsv41_nax_mxfp8_16<K / 64, 4, 2, 8>(acc, rows, first, x0, x1, live0, live1);
} else {
  dsv41_nax_mxfp8<K / 64, 4, 2, 8>(acc, rows, first, x0, live0);
}

const int col0 = base_row + int(f4) * 4;
const int col1 = col0 + 16;

#define ROPE_PAIR(V0, V1, PVAL, PER, PIDX) { \
  const float th_ = (PVAL) * (1.0f / (PER)[PIDX]); \
  const float cs_ = metal::fast::cos(th_), sn_ = metal::fast::sin(th_); \
  const float n0_ = float(T((V0) * cs_ - (V1) * sn_)); \
  const float n1_ = float(T((V0) * sn_ + (V1) * cs_)); \
  (V0) = n0_; (V1) = n1_; \
}

if (is_q) {
  const int c0 = col0 % D, c1 = col1 % D;
#define EMIT_Q(RR, A0, A1, A2, A3, B0, B1, B2, B3) { \
  float a0 = float(T(A0)), a1 = float(T(A1)), a2 = float(T(A2)), a3 = float(T(A3)); \
  float b0 = float(T(B0)), b1 = float(T(B1)), b2 = float(T(B2)), b3 = float(T(B3)); \
  const float p_ = float(pos[RR]); \
  if (c0 >= D - RD) { \
    const int idx0 = (c0 - (D - RD)) / 2; \
    ROPE_PAIR(a0, a1, p_, periods, idx0); \
    ROPE_PAIR(a2, a3, p_, periods, idx0 + 1); \
  } \
  if (c1 >= D - RD) { \
    const int idx1 = (c1 - (D - RD)) / 2; \
    ROPE_PAIR(b0, b1, p_, periods, idx1); \
    ROPE_PAIR(b2, b3, p_, periods, idx1 + 1); \
  } \
  device T* out = q + size_t(RR) * size_t(NQ); \
  out[col0 + 0] = T(a0); out[col0 + 1] = T(a1); out[col0 + 2] = T(a2); out[col0 + 3] = T(a3); \
  out[col1 + 0] = T(b0); out[col1 + 1] = T(b1); out[col1 + 2] = T(b2); out[col1 + 3] = T(b3); \
}
  if (live0) EMIT_Q(int(fm), acc[0], acc[1], acc[2], acc[3], acc[8], acc[9], acc[10], acc[11]);
  if constexpr (R > 8) {
    if (live1) EMIT_Q(int(fm) + 8, acc[4], acc[5], acc[6], acc[7], acc[12], acc[13], acc[14], acc[15]);
  }
#undef EMIT_Q
} else if constexpr (NI > 0) {
  const int c0 = col0 % IHD, c1 = col1 % IHD;
#define EMIT_IDX(RR, LIVE, A0, A1, A2, A3, B0, B1, B2, B3) { \
  float a0 = float(T(A0)), a1 = float(T(A1)), a2 = float(T(A2)), a3 = float(T(A3)); \
  float b0 = float(T(B0)), b1 = float(T(B1)), b2 = float(T(B2)), b3 = float(T(B3)); \
  const float p_ = (LIVE) ? float(pos[RR]) : 0.0f; \
  if (c0 >= IHD - RD) { \
    const int idx0 = (c0 - (IHD - RD)) / 2; \
    ROPE_PAIR(a0, a1, p_, periods_i, idx0); \
    ROPE_PAIR(a2, a3, p_, periods_i, idx0 + 1); \
  } \
  if (c1 >= IHD - RD) { \
    const int idx1 = (c1 - (IHD - RD)) / 2; \
    ROPE_PAIR(b0, b1, p_, periods_i, idx1); \
    ROPE_PAIR(b2, b3, p_, periods_i, idx1 + 1); \
  } \
  float amax = metal::max(metal::max(metal::max(metal::abs(a0), metal::abs(a1)), metal::max(metal::abs(a2), metal::abs(a3))), \
                          metal::max(metal::max(metal::abs(b0), metal::abs(b1)), metal::max(metal::abs(b2), metal::abs(b3)))); \
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, 1)); \
  amax = metal::max(amax, metal::simd_shuffle_xor(amax, 8)); \
  if (LIVE) { \
    const float sc = dsv41_pow2ceil(metal::max(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f)); \
    const float inv_sc = 1.0f / sc; \
    device float* out = q_idx + size_t(RR) * size_t(NI); \
    out[col0 + 0] = float(T(dsv41_e2m1(metal::clamp(a0 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col0 + 1] = float(T(dsv41_e2m1(metal::clamp(a1 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col0 + 2] = float(T(dsv41_e2m1(metal::clamp(a2 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col0 + 3] = float(T(dsv41_e2m1(metal::clamp(a3 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col1 + 0] = float(T(dsv41_e2m1(metal::clamp(b0 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col1 + 1] = float(T(dsv41_e2m1(metal::clamp(b1 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col1 + 2] = float(T(dsv41_e2m1(metal::clamp(b2 * inv_sc, -6.0f, 6.0f)) * sc)); \
    out[col1 + 3] = float(T(dsv41_e2m1(metal::clamp(b3 * inv_sc, -6.0f, 6.0f)) * sc)); \
  } \
}
  EMIT_IDX(int(fm), live0, acc[0], acc[1], acc[2], acc[3], acc[8], acc[9], acc[10], acc[11]);
  if constexpr (R > 8) {
    EMIT_IDX(int(fm) + 8, live1, acc[4], acc[5], acc[6], acc[7], acc[12], acc[13], acc[14], acc[15]);
  }
#undef EMIT_IDX
}
#undef ROPE_PAIR
