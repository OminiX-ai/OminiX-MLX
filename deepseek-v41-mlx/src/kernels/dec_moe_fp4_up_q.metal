// Fused routed-only MXFP4 gate+up + clamped SwiGLU + FP8 act_quant (DO_SHARED=false, N % 32 == 0).
// 16 simdgroups (512 threads) cover one 32-column quantization group of a single (row, pick) slot:
// each simdgroup computes 2 adjacent columns sharing one load/unpack of x[r], then SG 0 applies
// exact bit-for-bit act_quant over the 32 columns in threadgroup memory — eliminating 39 separate
// dsv41_act_quant launches and intermediate DRAM round-trips per decode step.
const uint tg = threadgroup_position_in_grid.x;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_rows = uint(x_shape[0]);
const uint total_u = uint(TOPK) * n_rows;
const uint u = tg % total_u;
const uint grp = tg / total_u;
const uint col0 = grp * 32u + sgi * 2u;
const uint col1 = col0 + 1u;

const uint r = u / uint(TOPK);
const uint exp_id = inds[u];
constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
const size_t base = size_t(exp_id) * size_t(2 * N);
const size_t r0 = base + size_t(col0);
const size_t r1 = base + size_t(col1);

const device uint4* w00 = (const device uint4*)(w + r0 * KW) + lane;
const device uint4* w01 = (const device uint4*)(w + (r0 + N) * KW) + lane;
const device uint4* w10 = (const device uint4*)(w + r1 * KW) + lane;
const device uint4* w11 = (const device uint4*)(w + (r1 + N) * KW) + lane;
const device uint8_t* s00 = scales + r0 * KG + lane;
const device uint8_t* s01 = scales + (r0 + N) * KG + lane;
const device uint8_t* s10 = scales + r1 * KG + lane;
const device uint8_t* s11 = scales + (r1 + N) * KG + lane;
const device uint4* xr = (const device uint4*)(x + size_t(r) * size_t(K));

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

threadgroup float smem[32];
if (lane == 0u) {
  const float l = lim[0];
  const float wt = wts[u];
  smem[sgi * 2u] = float(dec_up_act<T>(g0, u0, l, wt));
  smem[sgi * 2u + 1u] = float(dec_up_act<T>(g1, u1, l, wt));
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (sgi == 0u) {
  float v = smem[lane];
  if constexpr (DO_QUANT) {
    const float amax = metal::max(metal::simd_max(metal::abs(v)), 1e-4f);
    const float sc = dsv41_pow2ceil(amax * (1.0f / 448.0f));
    const float q = metal::clamp(v / sc, -448.0f, 448.0f);
    v = dsv41_fp8_roundtrip(q) * sc;
  }
  out[size_t(u) * size_t(N) + grp * 32u + lane] = T(v);
}
