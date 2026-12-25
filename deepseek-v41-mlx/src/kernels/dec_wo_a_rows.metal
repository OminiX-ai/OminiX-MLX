// From mlx-serve 26.11.3 (MIT License, Copyright (c) 2026 David Dalcu), src/plugins/deepseek_v41/kernels/dec_wo_a.metal; this copy reads each row's own position (meta[m], not meta[0] + m) for a batch of sessions.
// dec_wo_a: the split merge, the inverse rope and the grouped mxfp8 wo_a in one dispatch. A threadgroup owns NT
// outputs of one wo_a group and ONE head of its HPG: it merges that head's splits (the sink, the inverse rope) into
// threadgroup memory, contracts its rows' 512 weights against every row's head and publishes the partial sums; the last
// of a tile's HPG threadgroups to arrive adds them in head order. NAX: a simdgroup takes 32 rows on the matrix units
// against the head rounded to bf16 (as the chain hands it to wo_a); else NR rows on the vector units against the f32 head,
// each row's split weights and total computed once into threadgroup memory and a thread's split loads issued first.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tid = int(thread_position_in_threadgroup.x);
const int h = int(threadgroup_position_in_grid.y), g = h / HPG, hh = h % HPG;
const int tile = int(threadgroup_position_in_grid.x);
constexpr int NT = NSG * NR, NTHR = NSG * 32, TILES = OL / NT, KW = HPG * D / 4, KG = HPG * D / 32, D4 = D / 4;
// A merged row of the matrix units' tile, padded apart in the banks.
constexpr int PITCH = D + 8;
const uint row0 = uint(g) * OL + uint(tile * NT) + sg * NR;

threadgroup float4 xs[NAX == 2 ? R * PITCH / 4 : (NAX == 1 && R > 8 ? R * 8 : (NAX == 1 ? R * PITCH / 8 : R * D4))];
threadgroup float coef[R * (S + 1)];

if constexpr (NAX > 0) {
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | short((lane >> 1) & 3);
  const short f4 = (qid & 2) | short(lane & 1);
  dsv41_nax_rows rows;
  for (int j = 0; j < 4; ++j) {
    const uint row = row0 + uint(fm) + 8u * uint(j);
    rows.w[j] = (const device uint4*)w + row * (KW / 4) + hh * (D / 16) + f4;
    rows.s[j] = scales + row * KG + hh * (D / 32) + (f4 >> 1);
  }
  const dsv41_nax_first first = dsv41_nax_head(rows);

  // Each row's split weights and 1 / total.
  if (tid < R) {
    const uint base = (uint(tid) * H + h) * S;
    float mx = sink[h];
    for (int j = 0; j < S; ++j) mx = metal::max(mx, pm[base + j]);
    float total = metal::exp(sink[h] - mx);
    for (int j = 0; j < S; ++j) {
      const float wj = pl[base + j] > 0.0f ? metal::exp(pm[base + j] - mx) : 0.0f;
      total += pl[base + j] * wj;
      coef[tid * (S + 1) + j] = wj;
    }
    coef[tid * (S + 1) + S] = 1.0f / total;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  threadgroup uint* xw = (threadgroup uint*)xs;

  const bool live = int(fm) < R;
  const bool live1 = int(fm) + 8 < R;
  float acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  if constexpr (NAX == 1 && R > 8) {
    // Streaming 64-dim K-chunk path: uses only 2.0 KB TG mem for xw (vs 16.6 KB), preserving 4+ TGs/core occupancy.
    constexpr int NCH = D / 64;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;
    for (short i = 0; i < 8; ++i) ct_a[i] = bfloat(0.0f);
    uint4 q[4];
    uint e[4];
    for (int j = 0; j < 4; ++j) { q[j] = first.q[j]; e[j] = first.e[j]; }
    const threadgroup uint4* x0 = (const threadgroup uint4*)(xw + (live ? int(fm) : 0) * 32) + f4 * 2;
    const threadgroup uint4* x1 = (const threadgroup uint4*)(xw + (live1 ? int(fm) + 8 : 0) * 32) + f4 * 2;
    for (int c = 0; c < NCH; ++c) {
      const int p0 = c * 32;
      const bool has_rope = (p0 + 32 > (D - RD) / 2);
      for (int it = tid; it < R * 32; it += NTHR) {
        const int m = it >> 5, lp = it & 31;
        const int p = p0 + lp;
        const uint base = (uint(m) * H + h) * S;
        float2 o = float2(0.0f);
        for (int j = 0; j < S; ++j) o += ((const device float2*)(pacc + (base + j) * D))[p] * coef[m * (S + 1) + j];
        o *= coef[m * (S + 1) + S];
        if (has_rope && p >= (D - RD) / 2) {
          const float pos = float(meta[m]);
          const float t0 = pos * (1.0f / periods[p - (D - RD) / 2]);
          const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0);
          o = float2(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0);
        }
        xw[m * 32 + lp] = uint(as_type<ushort>(bfloat(o.x))) | (uint(as_type<ushort>(bfloat(o.y))) << 16);
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const uint4 xv0[2] = {x0[0], x0[1]};
      const uint4 xv1[2] = {x1[0], x1[1]};
      uint4 qn[4];
      uint en[4];
      if (c + 1 < NCH) {
        for (int j = 0; j < 4; ++j) { qn[j] = rows.w[j][4 * (c + 1)]; en[j] = uint(rows.s[j][2 * (c + 1)]); }
      }
      for (int t = 0; t < 4; ++t) {
        if (live) {
          const uint4 xx = xv0[t >> 1];
          const uint2 vw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
          ct_a[0] = as_type<bfloat>(ushort(vw.x & 0xFFFFu));
          ct_a[1] = as_type<bfloat>(ushort(vw.x >> 16));
          ct_a[2] = as_type<bfloat>(ushort(vw.y & 0xFFFFu));
          ct_a[3] = as_type<bfloat>(ushort(vw.y >> 16));
        }
        if (live1) {
          const uint4 xx = xv1[t >> 1];
          const uint2 vw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
          ct_a[4] = as_type<bfloat>(ushort(vw.x & 0xFFFFu));
          ct_a[5] = as_type<bfloat>(ushort(vw.x >> 16));
          ct_a[6] = as_type<bfloat>(ushort(vw.y & 0xFFFFu));
          ct_a[7] = as_type<bfloat>(ushort(vw.y >> 16));
        }
        for (int j = 0; j < 4; ++j) {
          const uint ww = t == 0 ? q[j].x : t == 1 ? q[j].y : t == 2 ? q[j].z : q[j].w;
          const float sc = as_type<float>(e[j] == 0u ? 0x400000u : (e[j] << 23)) * 256.0f;
          const float2 lo = float2(as_type<half2>(((ww << 7) & 0x3F803F80u) | ((ww << 8) & 0x80008000u))) * sc;
          const float2 hi = float2(as_type<half2>(((ww >> 1) & 0x3F803F80u) | (ww & 0x80008000u))) * sc;
          const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u);
          const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u);
          ct_b[4 * j + 0] = as_type<bfloat>(ushort(p01 & 0xFFFFu));
          ct_b[4 * j + 1] = as_type<bfloat>(ushort(p01 >> 16));
          ct_b[4 * j + 2] = as_type<bfloat>(ushort(p23 & 0xFFFFu));
          ct_b[4 * j + 3] = as_type<bfloat>(ushort(p23 >> 16));
        }
        op.run(ct_a, ct_b, ct_c);
      }
      if (c + 1 < NCH) {
        for (int j = 0; j < 4; ++j) { q[j] = qn[j]; e[j] = en[j]; }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
    for (short i = 0; i < 16; ++i) acc[i] = ct_c[i];
  } else {
    constexpr int HALF = R * (PITCH / 2);
    for (int it = tid; it < R * (D / 2); it += NTHR) {
      const int m = it / (D / 2), p = it % (D / 2);
      const uint base = (uint(m) * H + h) * S;
      float2 o = float2(0.0f);
      for (int j = 0; j < S; ++j) o += ((const device float2*)(pacc + (base + j) * D))[p] * coef[m * (S + 1) + j];
      o *= coef[m * (S + 1) + S];
      if (p >= (D - RD) / 2) {
        const float pos = float(meta[m]);
        const float t0 = pos * (1.0f / periods[p - (D - RD) / 2]);
        const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0);
        o = float2(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0);
      }
      if constexpr (NAX == 2) {
        const bfloat hx = bfloat(o.x), hy = bfloat(o.y);
        const bfloat lx = bfloat(o.x - float(hx)), ly = bfloat(o.y - float(hy));
        xw[m * (PITCH / 2) + p] = uint(as_type<ushort>(hx)) | (uint(as_type<ushort>(hy)) << 16);
        xw[HALF + m * (PITCH / 2) + p] = uint(as_type<ushort>(lx)) | (uint(as_type<ushort>(ly)) << 16);
      } else {
        xw[m * (PITCH / 2) + p] = uint(as_type<ushort>(bfloat(o.x))) | (uint(as_type<ushort>(bfloat(o.y))) << 16);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if constexpr (NAX == 2) {
      dsv41_nax_mxfp8_hilo<D / 64, 4, 2, 8>(
        acc, rows, first,
        (const threadgroup uint4*)(xw + (live ? int(fm) : 0) * (PITCH / 2)) + f4 * 2,
        (const threadgroup uint4*)(xw + HALF + (live ? int(fm) : 0) * (PITCH / 2)) + f4 * 2,
        live);
    } else {
      dsv41_nax_mxfp8<D / 64, 4, 2, 8>(acc, rows, first, (const threadgroup uint4*)(xw + (live ? int(fm) : 0) * (PITCH / 2)) + f4 * 2, live);
    }
  }
  const uint col = row0 + uint(f4) * 4u;
  if (live) {
    for (int i = 0; i < 4; ++i) {
      metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + int(fm)) * OW + col + i, acc[i], metal::memory_order_relaxed);
      metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + int(fm)) * OW + col + 16 + i, acc[8 + i], metal::memory_order_relaxed);
    }
  }
  if constexpr (NAX == 1 && R > 8) {
    if (live1) {
      for (int i = 0; i < 4; ++i) {
        metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + int(fm) + 8) * OW + col + i, acc[4 + i], metal::memory_order_relaxed);
        metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + int(fm) + 8) * OW + col + 16 + i, acc[12 + i], metal::memory_order_relaxed);
      }
    }
  }
} else {
  const device uint4* w4 = (const device uint4*)w + row0 * (KW / 4) + hh * (D / 16) + lane;
  const device uint8_t* s0 = scales + row0 * KG + hh * (D / 32) + lane / 2;

  uint4 cq[NR];
  uint ce[NR];
  for (int r = 0; r < NR; ++r) { cq[r] = w4[r * (KW / 4)]; ce[r] = uint(s0[r * KG]); }

  if (tid < R) {
    const uint base = (uint(tid) * H + h) * S;
    float mx = sink[h];
    for (int j = 0; j < S; ++j) mx = metal::max(mx, pm[base + j]);
    float total = metal::exp(sink[h] - mx);
    for (int j = 0; j < S; ++j) {
      const float wj = pl[base + j] > 0.0f ? metal::exp(pm[base + j] - mx) : 0.0f;
      total += pl[base + j] * wj;
      coef[tid * (S + 1) + j] = wj;
    }
    coef[tid * (S + 1) + S] = total;
  }
  float4 pv[(R * D4 + NTHR - 1) / NTHR][S];
  for (int it = tid, n = 0; it < R * D4; it += NTHR, ++n) {
    const int m = it / D4, q = it % D4;
    const uint base = (uint(m) * H + h) * S;
    for (int j = 0; j < S; ++j) pv[n][j] = ((const device float4*)(pacc + (base + j) * D))[q];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int it = tid, n = 0; it < R * D4; it += NTHR, ++n) {
    const int m = it / D4, q = it % D4;
    float4 o = float4(0.0f);
    for (int j = 0; j < S; ++j) o += pv[n][j] * coef[m * (S + 1) + j];
    o /= coef[m * (S + 1) + S];
    if (q >= (D - RD) / 4) {
      const int p = 2 * q - (D - RD) / 2;
      const float pos = float(meta[m]);
      const float t0 = pos * (1.0f / periods[p]), t1 = pos * (1.0f / periods[p + 1]);
      const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0), c1 = metal::fast::cos(t1), n1 = metal::fast::sin(t1);
      o = float4(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0, o.z * c1 - o.w * n1, o.z * n1 + o.w * c1);
    }
    xs[m * D4 + (q & 3) * 32 + (q >> 2)] = o;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  // Past three rows the heads go through registers two rows at a time and the weights decode again per pass: four rows
  // at once leave a pipeline M1/M2 cap below this threadgroup.
  constexpr int MB = R <= 3 ? R : 2;
  for (int m0 = 0; m0 < R; m0 += MB) {
    float4 xr[MB][4];
    #pragma clang loop unroll(full)
    for (int mm = 0; mm < MB; ++mm)
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) xr[mm][j] = (m0 + mm < R) ? xs[(m0 + mm) * D4 + j * 32 + lane] : float4(0.0f);
    #pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
      // e8m0 as 2^(e - 127), times the 2^8 the e4m3 bit placement leaves out.
      const float sc = as_type<float>(ce[r] == 0u ? 0x400000u : (ce[r] << 23)) * 256.0f;
      const float4 w0 = dsv41_wo_a_e4m3x4(cq[r].x), w1 = dsv41_wo_a_e4m3x4(cq[r].y), w2 = dsv41_wo_a_e4m3x4(cq[r].z), w3 = dsv41_wo_a_e4m3x4(cq[r].w);
      #pragma clang loop unroll(full)
      for (int mm = 0; mm < MB; ++mm) {
        if (m0 + mm < R) {
          const int m = m0 + mm;
          const float v = metal::simd_sum(sc * (metal::dot(xr[mm][0], w0) + metal::dot(xr[mm][1], w1) + metal::dot(xr[mm][2], w2) + metal::dot(xr[mm][3], w3)));
          if (lane == uint(r * R + m) % 32u) metal::atomic_store_explicit((device metal::atomic_float*)parts + (hh * R + m) * OW + row0 + r, v, metal::memory_order_relaxed);
        }
      }
    }
  }
}

// Partials cross threadgroups through L2: plain loads can hit another core's stale L1.
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(metal::mem_flags::mem_device);
threadgroup bool last;
if (tid == 0) {
  const uint old = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)counter + g * TILES + tile, 1u, metal::memory_order_relaxed);
  last = ((old + 1u) % uint(HPG)) == 0u;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!last) return;
metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
for (int it = tid; it < R * NT; it += NTHR) {
  const int m = it / NT;
  const uint o = uint(m) * OW + uint(g) * OL + uint(tile * NT + it % NT);
  float s = 0.0f;
  for (int k = 0; k < HPG; ++k) s += metal::atomic_load_explicit((device metal::atomic_float*)parts + k * R * OW + o, metal::memory_order_relaxed);
  out[o] = OT(s);
}
