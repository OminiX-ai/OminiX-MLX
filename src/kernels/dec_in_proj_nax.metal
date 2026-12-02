// High-occupancy Split-K 16-row single-pass NAX attention input projection (`in_proj` v2):
// Runs SK simdgroups/TG (SK = 8 -> 256 threads/TG, 640-904 active SGs across 80 M5 Ultra GPU cores!)
// using ONLY 8 KB TG mem (two-half reduction for R > 8) and precomputed inv_rms_x[r] from stage_rms:
//   [0, NQ/32)             : MXFP8 wq_a + wkv -> qa, kv (56 TGs x 8 SGs = 448 SGs)
//   [NQ/32, +NW/32)        : bf16 weights_proj -> iw (0 or 1 TG x 8 SGs)
//   [..., +NC/32)          : bf16 comp_wkv -> comp (0 or 32 TGs x 8 SGs = 256 SGs)
//   [last 24 TGs]          : float32 fn_w -> z (24 TGs x 8 SGs = 192 SGs, 10 iters/thread, no sq[R])
constexpr int HC = 4, NMIX = (2 + HC) * HC;
constexpr int NGQ = NQ / 32, NGW = NW / 32, NGC = NC / 32;
constexpr int NCH_SG = (D / 64) / SK;
const int R = x_shape[0];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int tg = int(threadgroup_position_in_grid.x);

threadgroup float part[SK * 256]; // 8 KB for SK=8

if (tg >= NGQ + NGW + NGC) {
  const int m = tg - (NGQ + NGW + NGC);
  if (m >= NMIX) return;
  const device float* fr = fn_w + size_t(m) * size_t(HC * D);
  float dd[RM];
  for (int r = 0; r < RM; ++r) dd[r] = 0.0f;
  for (int k = int(tid) * 8; k < HC * D; k += SK * 256) {
    const float4 f0 = *(const device float4*)(fr + k);
    const float4 f1 = *(const device float4*)(fr + k + 4);
    for (int r = 0; r < RM; ++r) {
      if (r < R) {
        const uint4 xv = *(const device uint4*)(x + size_t(r) * size_t(HC * D) + k);
        const float2 u0 = dsv41_bf2(xv.x), u1 = dsv41_bf2(xv.y), u2 = dsv41_bf2(xv.z), u3 = dsv41_bf2(xv.w);
        dd[r] += u0.x * f0.x + u0.y * f0.y + u1.x * f0.z + u1.y * f0.w
               + u2.x * f1.x + u2.y * f1.y + u3.x * f1.z + u3.y * f1.w;
      }
    }
  }
  for (int r = 0; r < RM; ++r) {
    if (r < R) {
      const float a = metal::simd_sum(dd[r]);
      if (lane == 0u) part[int(sg) * RM + r] = a;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (int(tid) < R) {
    const int r = int(tid);
    float tot = 0.0f;
    for (int s = 0; s < SK; ++s) tot += part[s * RM + r];
    z[r * NMIX + m] = tot * inv_rms_x[r] * scale[m] + base[m];
  }
  return;
}

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;
const int c0 = int(sg) * NCH_SG;

const device uint4* x0 = (const device uint4*)(hin + size_t(live0 ? int(fm) : 0) * D) + c0 * 8 + f4 * 2;
const device uint4* x1 = (const device uint4*)(hin + size_t(live1 ? int(fm) + 8 : 0) * D) + c0 * 8 + f4 * 2;

float acc[16];
for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

if (tg < NGQ) {
  const uint row0 = uint(tg) * 32u;
  dsv41_nax_rows rows;
  for (int j = 0; j < 4; ++j) {
    const uint rw = row0 + uint(fm) + 8u * uint(j);
    rows.w[j] = (const device uint4*)wq + size_t(rw) * (D / 16) + c0 * 4 + f4;
    rows.s[j] = wsc + size_t(rw) * (D / 32) + c0 * 2 + (f4 >> 1);
  }
  const dsv41_nax_first first = dsv41_nax_head(rows);
  if constexpr (RM > 8) {
    dsv41_nax_mxfp8_16<NCH_SG, 4, 2, 8>(acc, rows, first, x0, x1, live0, live1);
  } else {
    dsv41_nax_mxfp8<NCH_SG, 4, 2, 8>(acc, rows, first, x0, live0);
  }

  // Half 0: rows 0..min(R, 8)-1
  const int c4 = int(f4) * 4;
  if (live0) {
    const int base0 = (int(sg) * 8 + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) { part[base0 + i] = acc[i]; part[base0 + 16 + i] = acc[8 + i]; }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int r0_n = R < 8 ? R : 8;
  const bool is_qa = int(row0) < QA;
  for (int it = int(tid); it < r0_n * 32; it += SK * 32) {
    const int r = it >> 5, c = it & 31;
    float s = 0.0f;
    for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
    if (is_qa) qa[size_t(r) * QA + row0 + uint(c)] = bfloat16_t(s);
    else kv[size_t(r) * (NQ - QA) + (row0 - uint(QA)) + uint(c)] = bfloat16_t(s);
  }
  if constexpr (RM > 8) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (live1) {
      const int base1 = (int(sg) * 8 + int(fm)) * 32 + c4;
      for (int i = 0; i < 4; ++i) { part[base1 + i] = acc[4 + i]; part[base1 + 16 + i] = acc[12 + i]; }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const int r1_n = R - 8;
    for (int it = int(tid); it < r1_n * 32; it += SK * 32) {
      const int r = it >> 5, c = it & 31;
      float s = 0.0f;
      for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
      if (is_qa) qa[size_t(r + 8) * QA + row0 + uint(c)] = bfloat16_t(s);
      else kv[size_t(r + 8) * (NQ - QA) + (row0 - uint(QA)) + uint(c)] = bfloat16_t(s);
    }
  }
  return;
}

// bf16 NAX for weights_proj (wp) and comp_wkv (cw)
const bool is_w = tg < NGQ + NGW;
const uint row0 = uint(is_w ? (tg - NGQ) : (tg - NGQ - NGW)) * 32u;
const device bfloat16_t* wr = is_w ? wp : cw;
const device uint4* wpt[4];
for (int j = 0; j < 4; ++j) {
  wpt[j] = (const device uint4*)(wr + size_t(row0 + uint(fm) + 8u * uint(j)) * D) + c0 * 8 + f4 * 2;
}

constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;
for (short i = 0; i < 8; ++i) ct_a[i] = bfloat(0.0f);

uint4 w0[4], w1[4], xv0[2], xv1[2];
for (int j = 0; j < 4; ++j) { w0[j] = wpt[j][0]; w1[j] = wpt[j][1]; }
xv0[0] = x0[0]; xv0[1] = x0[1];
xv1[0] = x1[0]; xv1[1] = x1[1];
for (int c = 0; c < NCH_SG; ++c) {
  uint4 wn0[4], wn1[4], xn0[2], xn1[2];
  if (c + 1 < NCH_SG) {
    const int off = (c + 1) * 8;
    for (int j = 0; j < 4; ++j) { wn0[j] = wpt[j][off]; wn1[j] = wpt[j][off + 1]; }
    xn0[0] = x0[off]; xn0[1] = x0[off + 1];
    xn1[0] = x1[off]; xn1[1] = x1[off + 1];
  }
  for (int t = 0; t < 4; ++t) {
    if (live0) {
      const uint4 xx = xv0[t >> 1];
      const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
      ct_a[0] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
      ct_a[1] = as_type<bfloat>(ushort(xw.x >> 16));
      ct_a[2] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
      ct_a[3] = as_type<bfloat>(ushort(xw.y >> 16));
    }
    if (live1) {
      const uint4 xx = xv1[t >> 1];
      const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
      ct_a[4] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
      ct_a[5] = as_type<bfloat>(ushort(xw.x >> 16));
      ct_a[6] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
      ct_a[7] = as_type<bfloat>(ushort(xw.y >> 16));
    }
    for (int j = 0; j < 4; ++j) {
      const uint4 ww = (t >> 1) ? w1[j] : w0[j];
      const uint2 kw = (t & 1) ? uint2(ww.z, ww.w) : uint2(ww.x, ww.y);
      ct_b[4 * j + 0] = as_type<bfloat>(ushort(kw.x & 0xFFFFu));
      ct_b[4 * j + 1] = as_type<bfloat>(ushort(kw.x >> 16));
      ct_b[4 * j + 2] = as_type<bfloat>(ushort(kw.y & 0xFFFFu));
      ct_b[4 * j + 3] = as_type<bfloat>(ushort(kw.y >> 16));
    }
    op.run(ct_a, ct_b, ct_c);
  }
  if (c + 1 < NCH_SG) {
    for (int j = 0; j < 4; ++j) { w0[j] = wn0[j]; w1[j] = wn1[j]; }
    xv0[0] = xn0[0]; xv0[1] = xn0[1];
    xv1[0] = xn1[0]; xv1[1] = xn1[1];
  }
}

const int c4 = int(f4) * 4;
if (live0) {
  const int base0 = (int(sg) * 8 + int(fm)) * 32 + c4;
  for (int i = 0; i < 4; ++i) { part[base0 + i] = ct_c[i]; part[base0 + 16 + i] = ct_c[8 + i]; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const int r0_n = R < 8 ? R : 8;
for (int it = int(tid); it < r0_n * 32; it += SK * 32) {
  const int r = it >> 5, c = it & 31;
  float s = 0.0f;
  for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
  if (is_w) iw[size_t(r) * NW + row0 + uint(c)] = bfloat16_t(s);
  else comp[size_t(r) * NC + row0 + uint(c)] = CT(s);
}
if constexpr (RM > 8) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (live1) {
    const int base1 = (int(sg) * 8 + int(fm)) * 32 + c4;
    for (int i = 0; i < 4; ++i) { part[base1 + i] = ct_c[4 + i]; part[base1 + 16 + i] = ct_c[12 + i]; }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int r1_n = R - 8;
  for (int it = int(tid); it < r1_n * 32; it += SK * 32) {
    const int r = it >> 5, c = it & 31;
    float s = 0.0f;
    for (int k = 0; k < SK; ++k) s += part[(k * 8 + r) * 32 + c];
    if (is_w) iw[size_t(r + 8) * NW + row0 + uint(c)] = bfloat16_t(s);
    else comp[size_t(r + 8) * NC + row0 + uint(c)] = CT(s);
  }
}
