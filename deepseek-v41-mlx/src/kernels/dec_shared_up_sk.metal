// High-occupancy Split-K MXFP8 NAX shared-expert gate+up projection:
// Computes [R, K] bf16 x [N2, K]^T MXFP8 -> [SK_OUT, R, N2] f32 partials (where N2 = 2*N = 1152).
// Launches (N2/32) * SK_OUT threadgroups (36 * 4 = 144 TGs on 80 M5 Ultra cores) x SK_IN simdgroups,
// reading the 6.08 MB shared_gu matrix ONCE for all R <= 16 rows with RM-bucketed compilation (RM in {8, 16}).
const int R = x_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint sk_out = threadgroup_position_in_grid.y;
const uint row0 = tile * 32u;
if (int(row0) >= N2) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;

constexpr int NCH_SG = (K / 64) / (SK_IN * SK_OUT);
const int c0 = (int(sk_out) * SK_IN + int(sg)) * NCH_SG;

dsv41_nax_rows rows;
for (int j = 0; j < 4; ++j) {
  const uint rw = row0 + uint(fm) + 8u * uint(j);
  rows.w[j] = (const device uint4*)w + size_t(rw) * (K / 16) + c0 * 4 + f4;
  rows.s[j] = scales + size_t(rw) * (K / 32) + c0 * 2 + (f4 >> 1);
}
const dsv41_nax_first first = dsv41_nax_head(rows);
const device uint4* x0 = (const device uint4*)(x + size_t(live0 ? int(fm) : 0) * K) + c0 * 8 + f4 * 2;
const device uint4* x1 = (const device uint4*)(x + size_t(live1 ? int(fm) + 8 : 0) * K) + c0 * 8 + f4 * 2;

float acc[16];
for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
if constexpr (RM > 8) {
  dsv41_nax_mxfp8_16<NCH_SG, 4, 2, 8>(acc, rows, first, x0, x1, live0, live1);
} else {
  dsv41_nax_mxfp8<NCH_SG, 4, 2, 8>(acc, rows, first, x0, live0);
}

const size_t sk_base = size_t(sk_out) * size_t(R) * size_t(N2);
if constexpr (SK_IN == 1) {
  const int col = int(row0) + int(f4) * 4;
  if (live0) {
    device float* o = out + sk_base + size_t(fm) * size_t(N2) + col;
    for (int i = 0; i < 4; ++i) { o[i] = acc[i]; o[16 + i] = acc[8 + i]; }
  }
  if constexpr (RM > 8) {
    if (live1) {
      device float* o = out + sk_base + size_t(int(fm) + 8) * size_t(N2) + col;
      for (int i = 0; i < 4; ++i) { o[i] = acc[4 + i]; o[16 + i] = acc[12 + i]; }
    }
  }
} else {
  threadgroup float part[SK_IN * 8 * 32];
  const int c4 = int(f4) * 4;
  if (live0) {
    const int base0 = (int(sg) * 8 + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) { part[base0 + i] = acc[i]; part[base0 + 16 + i] = acc[8 + i]; }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int r0_n = R < 8 ? R : 8;
  for (int it = int(tid); it < r0_n * 32; it += SK_IN * 32) {
    const int r = it >> 5, c = it & 31;
    float s = 0.0f;
    for (int k = 0; k < SK_IN; ++k) s += part[(k * 8 + r) * 32 + c];
    out[sk_base + size_t(r) * size_t(N2) + row0 + uint(c)] = s;
  }
  if constexpr (RM > 8) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (live1) {
      const int base1 = (int(sg) * 8 + int(fm)) * 32 + c4;
      for (int i = 0; i < 4; ++i) { part[base1 + i] = acc[4 + i]; part[base1 + 16 + i] = acc[12 + i]; }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const int r1_n = R - 8;
    for (int it = int(tid); it < r1_n * 32; it += SK_IN * 32) {
      const int r = it >> 5, c = it & 31;
      float s = 0.0f;
      for (int k = 0; k < SK_IN; ++k) s += part[(k * 8 + r) * 32 + c];
      out[sk_base + size_t(r + 8) * size_t(N2) + row0 + uint(c)] = s;
    }
  }
}
