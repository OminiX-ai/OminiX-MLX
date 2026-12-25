// dsv41_index_nax2: `idx_nax.metal` with less data moved: a simdgroup takes one query row over a range of 128 keys
// (four tiles of 32), its 32 heads' query fragments loaded once and kept in registers for the four tiles, and a
// threadgroup's 4 simdgroups take 4 consecutive rows over the same range (the key tiles shared through the cache).
// Same arithmetic per (row, key) as `idx_nax.metal`: bf16 operands, float32 sums, relu * weight summed over heads.
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int t_rows = int(w_shape[0]);
const int l = int(threadgroup_position_in_grid.y) * 4 + int(sg);
if (l >= t_rows) return;
const int nb = int(keys_shape[0]);
const int seen = (meta[0] + l + 1) / meta[1];
const int r0 = int(threadgroup_position_in_grid.x) * 128;
if (r0 >= nb) return;
const size_t row = size_t(l) * size_t(nb);
if (r0 >= seen) {
  const int r1 = metal::min(nb, r0 + 128);
  for (int n = r0 + int(lane); n < r1; n += 32) scores[row + size_t(n)] = -INFINITY;
  return;
}
const short2 xy = BaseNAXFrag::get_coord();
NAXTile<T, 2, 8> a;
a.load(q + size_t(l) * 4096, 128);
const float ws = wsc[0];
float wv[2][2];
STEEL_PRAGMA_UNROLL
for (short m = 0; m < 2; m++) {
  STEEL_PRAGMA_UNROLL
  for (short h2 = 0; h2 < 2; h2++) wv[m][h2] = float(w[size_t(l) * 32 + size_t(m * 16 + xy.y + h2 * 8)]) * ws;
}
for (int tile = 0; tile < 4; tile++) {
  const int n0 = r0 + tile * 32;
  if (n0 >= nb) break;
  if (n0 >= seen) {
    const int n = n0 + int(lane);
    if (n < nb) scores[row + size_t(n)] = -INFINITY;
    continue;
  }
  const device T* kr = keys + size_t(n0) * 128;
  const short kv = short(metal::min(32, nb - n0));
  NAXTile<float, 2, 2> acc;
  acc.clear();
  STEEL_PRAGMA_UNROLL
  for (short k = 0; k < 8; k++) {
    NAXTile<T, 2, 1> b;
    b.load_safe(kr + k * 16, 128, short2(16, kv));
    STEEL_PRAGMA_UNROLL
    for (short m = 0; m < 2; m++) {
      BaseNAXFrag::mma(acc.frag_at(m, 0), acc.frag_at(m, 1), a.frag_at(m, k), metal::bool_constant<false>{}, b.frag_at(0, 0), b.frag_at(1, 0), metal::bool_constant<true>{});
    }
  }
  float s[2][4];
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < 2; n++) {
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; c++) s[n][c] = 0.0f;
  }
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < 2; m++) {
    STEEL_PRAGMA_UNROLL
    for (short h2 = 0; h2 < 2; h2++) {
      STEEL_PRAGMA_UNROLL
      for (short n = 0; n < 2; n++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) s[n][c] += metal::max(acc.frag_at(m, n)[h2 * 4 + c], 0.0f) * wv[m][h2];
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < 2; n++) {
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; c++) {
      s[n][c] += metal::simd_shuffle_xor(s[n][c], ushort(2));
      s[n][c] += metal::simd_shuffle_xor(s[n][c], ushort(4));
      s[n][c] += metal::simd_shuffle_xor(s[n][c], ushort(16));
    }
  }
  if ((lane & 22u) == 0u) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < 2; n++) {
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; c++) {
        const int key = n0 + n * 16 + xy.x + c;
        if (key < nb) scores[row + size_t(key)] = key < seen ? s[n][c] : -INFINITY;
      }
    }
  }
}
