// Zero-spill register-specialized expert-deduplicated MXFP4 gate+up + clamped SwiGLU + fused FP8 act_quant
// (DO_SHARED=false, compatible with shared_nax, N % 32 == 0, 100% bit-exact to dec_moe_fp4_up + act_quant).
// 16 simdgroups (512 threads) cover one 32-column quant group of one unique expert bucket (1..4 rows).
// Specializing cnt==1|2|3|4 eliminates dynamic array indexing & local-memory register spilling while reading
// each active expert's MXFP4 gate+up weights ONCE across all duplicate rows in the bucket.
const uint tg = threadgroup_position_in_grid.x;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_rows = uint(x_shape[0]);
const uint total_u = uint(TOPK) * n_rows;
const uint u = tg % total_u;
if (u >= uniq_cnt[0]) return;
const uint grp = tg / total_u;

const uint exp_id = uniq_exp[u];
const uint cnt = uniq_len[u];
const uint col0 = grp * 32u + sgi * 2u;
constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
const size_t base = size_t(exp_id) * size_t(2 * N);
const float l = lim[0];
threadgroup float smem[128];

if (cnt == 1u) {
  const uint pk0 = uniq_slots[u * 4u];
  const uint r0 = pk0 >> 4u;
  const uint p0 = pk0 & 15u;
  const size_t row0 = base + size_t(col0);
  const size_t row1 = base + size_t(col0 + 1u);
  const device uint4* w00 = (const device uint4*)(w + row0 * KW) + lane;
  const device uint4* w01 = (const device uint4*)(w + (row0 + N) * KW) + lane;
  const device uint4* w10 = (const device uint4*)(w + row1 * KW) + lane;
  const device uint4* w11 = (const device uint4*)(w + (row1 + N) * KW) + lane;
  const device uint8_t* s00 = scales + row0 * KG + lane;
  const device uint8_t* s01 = scales + (row0 + N) * KG + lane;
  const device uint8_t* s10 = scales + row1 * KG + lane;
  const device uint8_t* s11 = scales + (row1 + N) * KG + lane;
  const device uint4* xr = (const device uint4*)(x + size_t(r0) * size_t(K));

  float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
#pragma unroll
  for (uint k = 0u; k < UPL; ++k) {
    const uint4 q00 = w00[32u * k];
    const uint4 q01 = w01[32u * k];
    const uint4 q10 = w10[32u * k];
    const uint4 q11 = w11[32u * k];
    const float f00 = dec_fp4_scale(uint(s00[32u * k]));
    const float f01 = dec_fp4_scale(uint(s01[32u * k]));
    const float f10 = dec_fp4_scale(uint(s10[32u * k]));
    const float f11 = dec_fp4_scale(uint(s11[32u * k]));
    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    const size_t xbase = size_t(32u * k + lane) * 4u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 xq = xr[xbase + size_t(c)];
      const float xf[8] = {
        dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
        dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
      };
      float wv[8];
      dec_fp4_word(q00[c], wv);
#pragma unroll
      for (int e = 0; e < 8; ++e) d00 = fma(xf[e], wv[e], d00);
      dec_fp4_word(q01[c], wv);
#pragma unroll
      for (int e = 0; e < 8; ++e) d01 = fma(xf[e], wv[e], d01);
      dec_fp4_word(q10[c], wv);
#pragma unroll
      for (int e = 0; e < 8; ++e) d10 = fma(xf[e], wv[e], d10);
      dec_fp4_word(q11[c], wv);
#pragma unroll
      for (int e = 0; e < 8; ++e) d11 = fma(xf[e], wv[e], d11);
    }
    g0 = fma(f00, d00, g0);
    u0 = fma(f01, d01, u0);
    g1 = fma(f10, d10, g1);
    u1 = fma(f11, d11, u1);
  }
  g0 = simd_sum(g0);
  u0 = simd_sum(u0);
  g1 = simd_sum(g1);
  u1 = simd_sum(u1);
  if (lane == 0u) {
    const float wt = wts[r0 * uint(TOPK) + p0];
    smem[sgi * 2u] = float(dec_up_act<T>(g0, u0, l, wt));
    smem[sgi * 2u + 1u] = float(dec_up_act<T>(g1, u1, l, wt));
  }
} else if (cnt == 2u) {
  const uint pk0 = uniq_slots[u * 4u];
  const uint pk1 = uniq_slots[u * 4u + 1u];
  const uint r0 = pk0 >> 4u, p0 = pk0 & 15u;
  const uint r1 = pk1 >> 4u, p1 = pk1 & 15u;
  const device uint4* xr0 = (const device uint4*)(x + size_t(r0) * size_t(K));
  const device uint4* xr1 = (const device uint4*)(x + size_t(r1) * size_t(K));
  const float wt0 = wts[r0 * uint(TOPK) + p0];
  const float wt1 = wts[r1 * uint(TOPK) + p1];

  for (uint ci = 0u; ci < 2u; ++ci) {
    const size_t row = base + size_t(col0 + ci);
    const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
    const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
    const device uint8_t* s0 = scales + row * KG + lane;
    const device uint8_t* s1 = scales + (row + N) * KG + lane;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
#pragma unroll
    for (uint k = 0u; k < UPL; ++k) {
      const uint4 q0 = w0[32u * k];
      const uint4 q1 = w1[32u * k];
      const float f0 = dec_fp4_scale(uint(s0[32u * k]));
      const float f1 = dec_fp4_scale(uint(s1[32u * k]));
      float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
      const size_t xbase = size_t(32u * k + lane) * 4u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float wv0[8], wv1[8];
        dec_fp4_word(q0[c], wv0);
        dec_fp4_word(q1[c], wv1);
        {
          const uint4 xq = xr0[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d00 = fma(xf[e], wv0[e], d00); d01 = fma(xf[e], wv1[e], d01); }
        }
        {
          const uint4 xq = xr1[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d10 = fma(xf[e], wv0[e], d10); d11 = fma(xf[e], wv1[e], d11); }
        }
      }
      a00 = fma(f0, d00, a00); a01 = fma(f1, d01, a01);
      a10 = fma(f0, d10, a10); a11 = fma(f1, d11, a11);
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    if (lane == 0u) {
      smem[sgi * 2u + ci] = float(dec_up_act<T>(a00, a01, l, wt0));
      smem[32u + sgi * 2u + ci] = float(dec_up_act<T>(a10, a11, l, wt1));
    }
  }
} else if (cnt == 3u) {
  const uint pk0 = uniq_slots[u * 4u];
  const uint pk1 = uniq_slots[u * 4u + 1u];
  const uint pk2 = uniq_slots[u * 4u + 2u];
  const uint r0 = pk0 >> 4u, p0 = pk0 & 15u;
  const uint r1 = pk1 >> 4u, p1 = pk1 & 15u;
  const uint r2 = pk2 >> 4u, p2 = pk2 & 15u;
  const device uint4* xr0 = (const device uint4*)(x + size_t(r0) * size_t(K));
  const device uint4* xr1 = (const device uint4*)(x + size_t(r1) * size_t(K));
  const device uint4* xr2 = (const device uint4*)(x + size_t(r2) * size_t(K));
  const float wt0 = wts[r0 * uint(TOPK) + p0];
  const float wt1 = wts[r1 * uint(TOPK) + p1];
  const float wt2 = wts[r2 * uint(TOPK) + p2];

  for (uint ci = 0u; ci < 2u; ++ci) {
    const size_t row = base + size_t(col0 + ci);
    const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
    const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
    const device uint8_t* s0 = scales + row * KG + lane;
    const device uint8_t* s1 = scales + (row + N) * KG + lane;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f;
#pragma unroll
    for (uint k = 0u; k < UPL; ++k) {
      const uint4 q0 = w0[32u * k];
      const uint4 q1 = w1[32u * k];
      const float f0 = dec_fp4_scale(uint(s0[32u * k]));
      const float f1 = dec_fp4_scale(uint(s1[32u * k]));
      float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f, d20 = 0.0f, d21 = 0.0f;
      const size_t xbase = size_t(32u * k + lane) * 4u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float wv0[8], wv1[8];
        dec_fp4_word(q0[c], wv0);
        dec_fp4_word(q1[c], wv1);
        {
          const uint4 xq = xr0[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d00 = fma(xf[e], wv0[e], d00); d01 = fma(xf[e], wv1[e], d01); }
        }
        {
          const uint4 xq = xr1[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d10 = fma(xf[e], wv0[e], d10); d11 = fma(xf[e], wv1[e], d11); }
        }
        {
          const uint4 xq = xr2[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d20 = fma(xf[e], wv0[e], d20); d21 = fma(xf[e], wv1[e], d21); }
        }
      }
      a00 = fma(f0, d00, a00); a01 = fma(f1, d01, a01);
      a10 = fma(f0, d10, a10); a11 = fma(f1, d11, a11);
      a20 = fma(f0, d20, a20); a21 = fma(f1, d21, a21);
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    a20 = simd_sum(a20); a21 = simd_sum(a21);
    if (lane == 0u) {
      smem[sgi * 2u + ci] = float(dec_up_act<T>(a00, a01, l, wt0));
      smem[32u + sgi * 2u + ci] = float(dec_up_act<T>(a10, a11, l, wt1));
      smem[64u + sgi * 2u + ci] = float(dec_up_act<T>(a20, a21, l, wt2));
    }
  }
} else {
  const uint pk0 = uniq_slots[u * 4u];
  const uint pk1 = uniq_slots[u * 4u + 1u];
  const uint pk2 = uniq_slots[u * 4u + 2u];
  const uint pk3 = uniq_slots[u * 4u + 3u];
  const uint r0 = pk0 >> 4u, p0 = pk0 & 15u;
  const uint r1 = pk1 >> 4u, p1 = pk1 & 15u;
  const uint r2 = pk2 >> 4u, p2 = pk2 & 15u;
  const uint r3 = pk3 >> 4u, p3 = pk3 & 15u;
  const device uint4* xr0 = (const device uint4*)(x + size_t(r0) * size_t(K));
  const device uint4* xr1 = (const device uint4*)(x + size_t(r1) * size_t(K));
  const device uint4* xr2 = (const device uint4*)(x + size_t(r2) * size_t(K));
  const device uint4* xr3 = (const device uint4*)(x + size_t(r3) * size_t(K));
  const float wt0 = wts[r0 * uint(TOPK) + p0];
  const float wt1 = wts[r1 * uint(TOPK) + p1];
  const float wt2 = wts[r2 * uint(TOPK) + p2];
  const float wt3 = wts[r3 * uint(TOPK) + p3];

  for (uint ci = 0u; ci < 2u; ++ci) {
    const size_t row = base + size_t(col0 + ci);
    const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
    const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
    const device uint8_t* s0 = scales + row * KG + lane;
    const device uint8_t* s1 = scales + (row + N) * KG + lane;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
#pragma unroll
    for (uint k = 0u; k < UPL; ++k) {
      const uint4 q0 = w0[32u * k];
      const uint4 q1 = w1[32u * k];
      const float f0 = dec_fp4_scale(uint(s0[32u * k]));
      const float f1 = dec_fp4_scale(uint(s1[32u * k]));
      float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f, d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
      const size_t xbase = size_t(32u * k + lane) * 4u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float wv0[8], wv1[8];
        dec_fp4_word(q0[c], wv0);
        dec_fp4_word(q1[c], wv1);
        {
          const uint4 xq = xr0[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d00 = fma(xf[e], wv0[e], d00); d01 = fma(xf[e], wv1[e], d01); }
        }
        {
          const uint4 xq = xr1[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d10 = fma(xf[e], wv0[e], d10); d11 = fma(xf[e], wv1[e], d11); }
        }
        {
          const uint4 xq = xr2[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d20 = fma(xf[e], wv0[e], d20); d21 = fma(xf[e], wv1[e], d21); }
        }
        {
          const uint4 xq = xr3[xbase + size_t(c)];
          const float xf[8] = {
            dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1),
            dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)
          };
#pragma unroll
          for (int e = 0; e < 8; ++e) { d30 = fma(xf[e], wv0[e], d30); d31 = fma(xf[e], wv1[e], d31); }
        }
      }
      a00 = fma(f0, d00, a00); a01 = fma(f1, d01, a01);
      a10 = fma(f0, d10, a10); a11 = fma(f1, d11, a11);
      a20 = fma(f0, d20, a20); a21 = fma(f1, d21, a21);
      a30 = fma(f0, d30, a30); a31 = fma(f1, d31, a31);
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    a20 = simd_sum(a20); a21 = simd_sum(a21);
    a30 = simd_sum(a30); a31 = simd_sum(a31);
    if (lane == 0u) {
      smem[sgi * 2u + ci] = float(dec_up_act<T>(a00, a01, l, wt0));
      smem[32u + sgi * 2u + ci] = float(dec_up_act<T>(a10, a11, l, wt1));
      smem[64u + sgi * 2u + ci] = float(dec_up_act<T>(a20, a21, l, wt2));
      smem[96u + sgi * 2u + ci] = float(dec_up_act<T>(a30, a31, l, wt3));
    }
  }
}

threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (sgi < cnt) {
  const uint pk = uniq_slots[u * 4u + sgi];
  const uint r = pk >> 4u;
  const uint p = pk & 15u;
  float v = smem[sgi * 32u + lane];
  if constexpr (DO_QUANT) {
    const float amax = metal::max(metal::simd_max(metal::abs(v)), 1e-4f);
    const float sc = dsv41_pow2ceil(amax * (1.0f / 448.0f));
    const float q = metal::clamp(v / sc, -448.0f, 448.0f);
    v = dsv41_fp8_roundtrip(q) * sc;
  }
  out[(size_t(r) * uint(TOPK) + p) * size_t(N) + grp * 32u + lane] = T(v);
}
