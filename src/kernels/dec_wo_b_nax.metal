// Single-pass 16-row MXFP8 NAX projection for attention output `wo_b` ([R, K] bf16 x [N, K]^T MXFP8 -> [R, N] bf16):
// Launches N/32 threadgroups (160 TGs for N=5120 = 2 full waves on 80 GPU cores) x SK simdgroups (4 SGs/TG = 640 SGs)
// splitting K across simdgroups and reducing in 4-8 KB TG memory (zero extra RAM, ~680-720 GB/s vs MLX qmm ~308 GB/s).
const int R = x_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint row0 = tile * 32u;
if (int(row0) >= N) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;

constexpr int NCH_SG = (K / 64) / SK;
const int c0 = int(sg) * NCH_SG;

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

if constexpr (SK == 1) {
  const int col = int(row0) + int(f4) * 4;
  if (live0) {
    device bfloat16_t* o = out + size_t(fm) * N + col;
    for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[i]); o[16 + i] = bfloat16_t(acc[8 + i]); }
  }
  if constexpr (RM > 8) {
    if (live1) {
      device bfloat16_t* o = out + size_t(int(fm) + 8) * N + col;
      for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[4 + i]); o[16 + i] = bfloat16_t(acc[12 + i]); }
    }
  }
} else {
  constexpr int HROWS = RM;
  threadgroup float part[SK * HROWS * 32];
  const int c4 = int(f4) * 4;
  if (live0) {
    const int base = (int(sg) * HROWS + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) {
      part[base + i] = acc[i];
      part[base + 16 + i] = acc[8 + i];
    }
  }
  if constexpr (RM > 8) {
    if (live1) {
      const int base = (int(sg) * HROWS + int(fm) + 8) * 32 + c4;
      for (int i = 0; i < 4; ++i) {
        part[base + i] = acc[4 + i];
        part[base + 16 + i] = acc[12 + i];
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int it = int(tid); it < R * 32; it += SK * 32) {
    const int r = it >> 5;
    const int c = it & 31;
    float s = 0.0f;
    for (int k = 0; k < SK; ++k) s += part[(k * HROWS + r) * 32 + c];
    out[size_t(r) * N + row0 + uint(c)] = bfloat16_t(s);
  }
}
