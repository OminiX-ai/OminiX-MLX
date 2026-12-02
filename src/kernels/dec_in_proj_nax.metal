// Zero-TG-memory 16-row single-pass NAX attention input projection (`in_proj`):
// 1 simdgroup (32 threads) per threadgroup; TGs in order:
//   [0, NQ/32)                 : MXFP8 wq_a + wkv -> qa, kv (56 TGs)
//   [NQ/32, NQ/32 + NW/32)     : bf16 weights_proj -> iw (0 or 1 TG)
//   [..., + NC/32)             : bf16 comp_wkv -> comp (0 or 32 TGs)
//   [last 24 TGs]              : float32 fn_w -> z (reads fn_w ONCE across all R rows!)
// Total 80-113 TGs across 80 M5 Ultra GPU cores, 0 B threadgroup memory, 1 pass over all weights for R <= 16.
constexpr int HC = 4, NMIX = (2 + HC) * HC;
constexpr int NGQ = NQ / 32, NGW = NW / 32, NGC = NC / 32;
const uint lane = thread_index_in_simdgroup;
const int tg = int(threadgroup_position_in_grid.x);

if (tg >= NGQ + NGW + NGC) {
  const int m = tg - (NGQ + NGW + NGC);
  if (m >= NMIX) return;
  const device float* fr = fn_w + size_t(m) * size_t(HC * D);
  float dd[R], sq[R];
  for (int r = 0; r < R; ++r) { dd[r] = 0.0f; sq[r] = 0.0f; }
  // Each lane handles 8 consecutive elements per step of 256 (80 iterations over 20,480)
  for (int k = int(lane) * 8; k < HC * D; k += 256) {
    const float4 f0 = *(const device float4*)(fr + k);
    const float4 f1 = *(const device float4*)(fr + k + 4);
    for (int r = 0; r < R; ++r) {
      const uint4 xv = *(const device uint4*)(x + size_t(r) * size_t(HC * D) + k);
      const float2 u0 = dsv41_bf2(xv.x), u1 = dsv41_bf2(xv.y), u2 = dsv41_bf2(xv.z), u3 = dsv41_bf2(xv.w);
      dd[r] += u0.x * f0.x + u0.y * f0.y + u1.x * f0.z + u1.y * f0.w
             + u2.x * f1.x + u2.y * f1.y + u3.x * f1.z + u3.y * f1.w;
      sq[r] += u0.x * u0.x + u0.y * u0.y + u1.x * u1.x + u1.y * u1.y
             + u2.x * u2.x + u2.y * u2.y + u3.x * u3.x + u3.y * u3.y;
    }
  }
  for (int r = 0; r < R; ++r) {
    const float a = metal::simd_sum(dd[r]);
    const float b = metal::simd_sum(sq[r]);
    if (lane == 0u) z[r * NMIX + m] = a * metal::precise::rsqrt(b / float(HC * D) + eps[0]) * scale[m] + base[m];
  }
  return;
}

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short f4 = (qid & 2) | short(lane & 1);
const bool live0 = int(fm) < R;
const bool live1 = int(fm) + 8 < R;

const device uint4* x0 = (const device uint4*)(hin + size_t(live0 ? int(fm) : 0) * D) + f4 * 2;
const device uint4* x1 = (const device uint4*)(hin + size_t(live1 ? int(fm) + 8 : 0) * D) + f4 * 2;

if (tg < NGQ) {
  const uint row0 = uint(tg) * 32u;
  dsv41_nax_rows rows;
  for (int j = 0; j < 4; ++j) {
    const uint rw = row0 + uint(fm) + 8u * uint(j);
    rows.w[j] = (const device uint4*)wq + rw * (D / 16) + f4;
    rows.s[j] = wsc + rw * (D / 32) + (f4 >> 1);
  }
  const dsv41_nax_first first = dsv41_nax_head(rows);
  float acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
  if constexpr (R > 8) {
    dsv41_nax_mxfp8_16<D / 64, 4, 2, 8>(acc, rows, first, x0, x1, live0, live1);
  } else {
    dsv41_nax_mxfp8<D / 64, 4, 2, 8>(acc, rows, first, x0, live0);
  }
  const int col = int(row0) + int(f4) * 4;
  if (int(row0) < QA) {
    if (live0) {
      device bfloat16_t* o = qa + size_t(fm) * QA + col;
      for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[i]); o[16 + i] = bfloat16_t(acc[8 + i]); }
    }
    if constexpr (R > 8) {
      if (live1) {
        device bfloat16_t* o = qa + size_t(int(fm) + 8) * QA + col;
        for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[4 + i]); o[16 + i] = bfloat16_t(acc[12 + i]); }
      }
    }
  } else {
    const int kcol = col - QA;
    if (live0) {
      device bfloat16_t* o = kv + size_t(fm) * (NQ - QA) + kcol;
      for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[i]); o[16 + i] = bfloat16_t(acc[8 + i]); }
    }
    if constexpr (R > 8) {
      if (live1) {
        device bfloat16_t* o = kv + size_t(int(fm) + 8) * (NQ - QA) + kcol;
        for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(acc[4 + i]); o[16 + i] = bfloat16_t(acc[12 + i]); }
      }
    }
  }
  return;
}

// bf16 NAX for weights_proj (wp) and comp_wkv (cw)
const bool is_w = tg < NGQ + NGW;
const uint row0 = uint(is_w ? (tg - NGQ) : (tg - NGQ - NGW)) * 32u;
const device bfloat16_t* wr = is_w ? wp : cw;
const int nch = D / 64;
const device uint4* wpt[4];
for (int j = 0; j < 4; ++j) {
  wpt[j] = (const device uint4*)(wr + size_t(row0 + uint(fm) + 8u * uint(j)) * D) + f4 * 2;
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
for (int c = 0; c < nch; ++c) {
  uint4 wn0[4], wn1[4], xn0[2], xn1[2];
  if (c + 1 < nch) {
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
  if (c + 1 < nch) {
    for (int j = 0; j < 4; ++j) { w0[j] = wn0[j]; w1[j] = wn1[j]; }
    xv0[0] = xn0[0]; xv0[1] = xn0[1];
    xv1[0] = xn1[0]; xv1[1] = xn1[1];
  }
}

const int col = int(row0) + int(f4) * 4;
if (is_w) {
  if (live0) {
    device bfloat16_t* o = iw + size_t(fm) * NW + col;
    for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(ct_c[i]); o[16 + i] = bfloat16_t(ct_c[8 + i]); }
  }
  if constexpr (R > 8) {
    if (live1) {
      device bfloat16_t* o = iw + size_t(int(fm) + 8) * NW + col;
      for (int i = 0; i < 4; ++i) { o[i] = bfloat16_t(ct_c[4 + i]); o[16 + i] = bfloat16_t(ct_c[12 + i]); }
    }
  }
} else {
  if (live0) {
    device CT* o = comp + size_t(fm) * NC + col;
    for (int i = 0; i < 4; ++i) { o[i] = CT(ct_c[i]); o[16 + i] = CT(ct_c[8 + i]); }
  }
  if constexpr (R > 8) {
    if (live1) {
      device CT* o = comp + size_t(int(fm) + 8) * NC + col;
      for (int i = 0; i < 4; ++i) { o[i] = CT(ct_c[4 + i]); o[16 + i] = CT(ct_c[12 + i]); }
    }
  }
}
