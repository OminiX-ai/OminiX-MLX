// dsv41_index_nax: a prompt block's index scores on the M5 matrix units (the engine's own, 2026-12-01; the fragment
// helpers are oMLX's NAX ones in gather_qmm_nax_header.metal). One simdgroup takes one query row and 32 keys: the 32
// heads' dots with the keys (bf16 operands: the query and the keys are FP4-rounded, so exact in bf16; float32
// accumulation) as two 16x32 tiles over the 128 dims, then relu, the head weight and the sum over heads in registers
// (three lane shuffles), keys not complete yet at the row's position -inf. A threadgroup: 4 simdgroups, 128 keys.
const int l = int(threadgroup_position_in_grid.y);
const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int nb = int(keys_shape[0]);
const int seen = (meta[0] + l + 1) / meta[1];
const int n0 = int(threadgroup_position_in_grid.x) * 128 + int(sg) * 32;
if (n0 >= nb) return;
const size_t row = size_t(l) * size_t(nb);
if (n0 >= seen) {
  const int n = n0 + int(lane);
  if (n < nb) scores[row + size_t(n)] = -INFINITY;
  return;
}
const device T* qr = q + size_t(l) * 4096;
const device T* kr = keys + size_t(n0) * 128;
const short kv = short(metal::min(32, nb - n0));
NAXTile<float, 2, 2> acc;
acc.clear();
STEEL_PRAGMA_UNROLL
for (int k = 0; k < 128; k += 16) {
  NAXTile<T, 2, 1> a;
  a.load(qr + k, 128);
  NAXTile<T, 2, 1> b;
  b.load_safe(kr + k, 128, short2(16, kv));
  tile_matmad_nax(acc, a, metal::bool_constant<false>{}, b, metal::bool_constant<true>{});
}
// a lane holds heads m * 16 + y (+ 8) and keys n * 16 + x .. x + 3 of each tile
const short2 xy = BaseNAXFrag::get_coord();
const float ws = wsc[0];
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
    const float wv = float(w[size_t(l) * 32 + size_t(m * 16 + xy.y + h2 * 8)]) * ws;
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < 2; n++) {
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; c++) s[n][c] += metal::max(acc.frag_at(m, n)[h2 * 4 + c], 0.0f) * wv;
    }
  }
}
// the lanes that share a key column differ in lane bits 1, 2 and 4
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
