// MCF query-centric global top-K merge: reduces [WORLD * R, total, 2] int32 gathered (dec_key_bits, global_id)
// pairs across all ranks in one threadgroup per row, preserving ascending global ID order and lower-ID tie-breaking.
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const int R = int(all_shape[0]) / WORLD;
const int total = int(all_shape[1]);
const int cand_n = WORLD * SLICE_LEN;
device int* dst = out + size_t(row) * size_t(K_OUT);

threadgroup atomic_uint hist[2 * 256 + 2];
threadgroup uint part[TG / 32];
uint kk[EPT];
int gid[EPT];

#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const int idx = (int(sg) * EPT + e) * 32 + int(lane);
  if (idx < cand_n) {
    const int rk = idx / SLICE_LEN;
    const int s = idx - rk * SLICE_LEN;
    const device int* pair = all + ((size_t(rk) * size_t(R) + size_t(row)) * size_t(total) + size_t(OFFSET + s)) * 2;
    const int id = pair[1];
    gid[e] = id;
    kk[e] = id >= 0 ? as_type<uint>(pair[0]) : 0u;
  } else {
    gid[e] = -1;
    kk[e] = 0u;
  }
}

uint thr, rem, kept;
dec_radix<TG, EPT>(kk, uint(K_OUT), hist, tid, lane, thr, rem);
const uint above = metal::max(thr, DEC_KEY_NINF);
const bool ties = thr > DEC_KEY_NINF;
uint bef[EPT];
dec_scan<TG, EPT>(kk, above, thr, ties, rem, part, sg, lane, bef, kept);

#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const bool gt = kk[e] > above, eq = ties && kk[e] == thr;
  const uint g = bef[e] >> 16, q = bef[e] & 0xFFFFu;
  if (gt || (eq && q < rem)) {
    dst[g + (gt ? metal::min(q, rem) : q)] = gid[e];
  }
}
for (uint p = kept + tid; p < uint(K_OUT); p += TG) dst[p] = -1;
