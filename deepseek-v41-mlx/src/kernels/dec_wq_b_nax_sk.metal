// High-occupancy Split-K (SK=4, NSG=1) RM-bucketed NAX wq_b + indexer q_idx kernel:
// Launches (NQ+NI)/32 threadgroups (256 TGs non-index / 384 TGs index = 1,024 / 1,536 SGs across 80 M5 Ultra cores,
// eliminating the 20% idle-core gap of NSG=4 SK=1) using 4 KB two-half TG reduction, RM in {8, 16},
// coalesced in-simdgroup RoPE via simd_shuffle_xor(1), and 1-instruction hardware simd_max FP4 quantization.
constexpr int K = 1280, D = 512, IHD = 128;
constexpr int NCH_SG = (K / 64) / SK; // 20 / 4 = 5 chunks/SG
const int R = qr_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const int row0 = int(tile * 32u);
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
const int c0 = int(sg) * NCH_SG;

dsv41_nax_rows rows;
for (int j = 0; j < 4; ++j) {
  const uint r_w = uint(base_row) + uint(fm) + 8u * uint(j);
  rows.w[j] = (const device uint4*)ww + r_w * (K / 16) + c0 * 4 + f4;
  rows.s[j] = ws + r_w * (K / 32) + c0 * 2 + (f4 >> 1);
}
const dsv41_nax_first first = dsv41_nax_head(rows);
const device uint4* x0 = (const device uint4*)(qr + size_t(live0 ? int(fm) : 0) * K) + c0 * 8 + f4 * 2;
const device uint4* x1 = (const device uint4*)(qr + size_t(live1 ? int(fm) + 8 : 0) * K) + c0 * 8 + f4 * 2;

float acc[16];
for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
if constexpr (RM > 8) {
  dsv41_nax_mxfp8_16<NCH_SG, 4, 2, 8>(acc, rows, first, x0, x1, live0, live1);
} else {
  dsv41_nax_mxfp8<NCH_SG, 4, 2, 8>(acc, rows, first, x0, live0);
}

threadgroup float part[SK * 8 * 32]; // 4 KB for SK=4
const int c4 = int(f4) * 4;
const int ch_q = (base_row + int(lane)) % D;
const int ch_i = (base_row + int(lane)) % IHD;

#define EMIT_HALF(R_BASE, R_CNT) { \
  for (int rr = int(sg); rr < (R_CNT); rr += SK) { \
    const int r_abs = (R_BASE) + rr; \
    float s = 0.0f; \
    for (int k = 0; k < SK; ++k) s += part[(k * 8 + rr) * 32 + int(lane)]; \
    float v = float(T(s)); \
    const float partner = metal::simd_shuffle_xor(v, 1); \
    const float p_ = float(pos[r_abs]); \
    if (is_q) { \
      if (ch_q >= D - RD) { \
        const int pidx = (ch_q - (D - RD)) >> 1; \
        const float th = p_ * (1.0f / periods[pidx]); \
        const float cs = metal::fast::cos(th), sn = metal::fast::sin(th); \
        const float v0 = (lane & 1u) ? partner : v; \
        const float v1 = (lane & 1u) ? v : partner; \
        v = float(T((lane & 1u) ? (v0 * sn + v1 * cs) : (v0 * cs - v1 * sn))); \
      } \
      q[size_t(r_abs) * size_t(NQ) + uint(base_row) + lane] = T(v); \
    } else if constexpr (NI > 0) { \
      if (ch_i >= IHD - RD) { \
        const int pidx = (ch_i - (IHD - RD)) >> 1; \
        const float th = p_ * (1.0f / periods_i[pidx]); \
        const float cs = metal::fast::cos(th), sn = metal::fast::sin(th); \
        const float v0 = (lane & 1u) ? partner : v; \
        const float v1 = (lane & 1u) ? v : partner; \
        v = float(T((lane & 1u) ? (v0 * sn + v1 * cs) : (v0 * cs - v1 * sn))); \
      } \
      const float amax = metal::simd_max(metal::abs(v)); \
      const float sc = dsv41_pow2ceil(metal::max(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f)); \
      q_idx[size_t(r_abs) * size_t(NI) + uint(base_row) + lane] = float(T(dsv41_e2m1(metal::clamp(v * (1.0f / sc), -6.0f, 6.0f)) * sc)); \
    } \
  } \
}

// Half 0: rows 0..min(R, 8)-1
if (live0) {
  const int b0 = (int(sg) * 8 + int(fm)) * 32 + c4;
  for (int i = 0; i < 4; ++i) { part[b0 + i] = acc[i]; part[b0 + 16 + i] = acc[8 + i]; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int r0_n = R < 8 ? R : 8;
EMIT_HALF(0, r0_n)

if constexpr (RM > 8) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (live1) {
    const int b1 = (int(sg) * 8 + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) { part[b1 + i] = acc[4 + i]; part[b1 + 16 + i] = acc[12 + i]; }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int r1_n = R - 8;
  EMIT_HALF(8, r1_n)
}
#undef EMIT_HALF
