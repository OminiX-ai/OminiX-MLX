// v3 Metal 4 NAX FP8 E4M3 [128,128] GEMM for Prefill (M >= 9): BK=32 (9 KB SRAM = 2x occupancy!) + uint4 loads!
// Inputs: x [M, K] (T), w [N, K] (uchar), s [N_blk, K_blk] (float)
// Output: y [M, N] (T)
// Threadgroup: [32, 4, 1], Grid: [ceil(N/64) * 32, ceil(M/64) * 4, 1]

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int LD = 36;

const int M = x_shape[0];
const int K = x_shape[1];
const int N = w_shape[0];
const int K_blk = K >> 7;

const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int m0 = int(threadgroup_position_in_grid.y) * BM;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32u + lane;

const int sg_m = int(sg >> 1) * 32;
const int sg_n = int(sg & 1u) * 32;
const short2 xy = glm53_nax::Frag::coord();

threadgroup bfloat As[BM * LD]; // 4.6 KB
threadgroup bfloat Bs[BN * LD]; // 4.6 KB -> 9.2 KB total (max occupancy!)

vec<float, 8> acc[2][2];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 2; ++i)
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 2; ++j)
    acc[i][j] = vec<float, 8>(0.0f);

const int rb = n0 >> 7;
const size_t s_base = size_t(rb) * size_t(K_blk);
const device uint4* w_v4 = (const device uint4*)w;
const size_t k_v4 = size_t(K) >> 4;

for (int k0 = 0; k0 < K; k0 += BK) {
  const float sc = s[s_base + size_t(k0 >> 7)] * 256.0f;

  // Cooperatively load As[64, 32]: 256 vec<T, 8> = ONLY 2 loads/thread!
  _Pragma("clang loop unroll(full)")
  for (int it = 0; it < 2; ++it) {
    const int idx8 = int(tid) + it * 128; // 0..255
    const int rm = idx8 >> 2;             // 0..63
    const int ck = (idx8 & 3) << 3;       // 0, 8, 16, 24
    const int gm = m0 + rm;
    threadgroup bfloat* dst = As + rm * LD + ck;
    if (gm < M) {
      const vec<T, 8> xv = *(const device vec<T, 8>*)(x + size_t(gm) * size_t(K) + size_t(k0 + ck));
      _Pragma("clang loop unroll(full)")
      for (int q = 0; q < 8; ++q) dst[q] = bfloat(xv[q]);
    } else {
      _Pragma("clang loop unroll(full)")
      for (int q = 0; q < 8; ++q) dst[q] = bfloat(0.0f);
    }
  }

  // Cooperatively unpack Bs[64, 32] via 128 uint4 loads = ONLY 1 SINGLE LOAD PER THREAD!!
  {
    const int rn = int(tid) >> 1;       // 0..63
    const int ck = (int(tid) & 1) << 4; // 0 or 16
    const int gn = n0 + rn;
    threadgroup bfloat* dst = Bs + rn * LD + ck;
    if (gn < N) {
      const uint4 w16 = w_v4[size_t(gn) * k_v4 + size_t((k0 + ck) >> 4)];
      const float2 a0 = glm53_e4m3x2(w16.x) * sc, a1 = glm53_e4m3x2(w16.x >> 8) * sc;
      const float2 b0 = glm53_e4m3x2(w16.y) * sc, b1 = glm53_e4m3x2(w16.y >> 8) * sc;
      const float2 c0 = glm53_e4m3x2(w16.z) * sc, c1 = glm53_e4m3x2(w16.z >> 8) * sc;
      const float2 d0 = glm53_e4m3x2(w16.w) * sc, d1 = glm53_e4m3x2(w16.w >> 8) * sc;
      dst[0]  = bfloat(a0.x); dst[1]  = bfloat(a1.x); dst[2]  = bfloat(a0.y); dst[3]  = bfloat(a1.y);
      dst[4]  = bfloat(b0.x); dst[5]  = bfloat(b1.x); dst[6]  = bfloat(b0.y); dst[7]  = bfloat(b1.y);
      dst[8]  = bfloat(c0.x); dst[9]  = bfloat(c1.x); dst[10] = bfloat(c0.y); dst[11] = bfloat(c1.y);
      dst[12] = bfloat(d0.x); dst[13] = bfloat(d1.x); dst[14] = bfloat(d0.y); dst[15] = bfloat(d1.y);
    } else {
      _Pragma("clang loop unroll(full)")
      for (int q = 0; q < 16; ++q) dst[q] = bfloat(0.0f);
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  _Pragma("clang loop unroll(full)")
  for (int ks = 0; ks < 2; ++ks) {
    const int kc = ks * 16;
    const vec<bfloat, 8> b0 = glm53_nax::load_tg_16x16<bfloat, LD>(Bs, sg_n, kc, xy);
    const vec<bfloat, 8> b1 = glm53_nax::load_tg_16x16<bfloat, LD>(Bs, sg_n + 16, kc, xy);
    _Pragma("clang loop unroll(full)")
    for (int mi = 0; mi < 2; ++mi) {
      const vec<bfloat, 8> a = glm53_nax::load_tg_16x16<bfloat, LD>(As, sg_m + mi * 16, kc, xy);
      glm53_nax::Frag::mma_bf16(acc[mi][0], acc[mi][1], a, b0, b1);
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

_Pragma("clang loop unroll(full)")
for (int mi = 0; mi < 2; ++mi) {
  const int r_top = m0 + sg_m + mi * 16 + int(xy.y);
  const int r_bot = r_top + 8;
  _Pragma("clang loop unroll(full)")
  for (int ni = 0; ni < 2; ++ni) {
    const int c_base = n0 + sg_n + ni * 16 + int(xy.x);
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
      const int c = c_base + j;
      if (c < N) {
        if (r_top < M) y[size_t(r_top) * size_t(N) + size_t(c)] = T(acc[mi][ni][j]);
        if (r_bot < M) y[size_t(r_bot) * size_t(N) + size_t(c)] = T(acc[mi][ni][4 + j]);
      }
    }
  }
}
