// v2 Expert-Grouped Metal 4 NAX FP8 E4M3 [128,128] MoE GEMM for Prefill (BK=64 + uint4 loads!).
// Inputs:  x [M_in, K] (T), w [E, N, K] (uchar), s [E, N_blk, K_blk] (float),
//          tiles [NT, 3] (int32), tok_ids [M_sorted] (int32)
// Output:  y [M_sorted, N] (T)
// Templates: T, GATHER_X (bool)
// Threadgroup: [32, 4, 1], Grid: [ceil(N/64) * 32, NT * 4, 1]

constexpr int BM = 32;
constexpr int BN = 64;
constexpr int BK = 64;
constexpr int LD = 68;

const int N = w_shape[1];
const int K = w_shape[2];
const int N_blk = s_shape[1];
const int K_blk = K >> 7;

const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int tile_id = int(threadgroup_position_in_grid.y);
const int e = tiles[tile_id * 3 + 0];
const int r_start = tiles[tile_id * 3 + 1];
const int r_cnt = tiles[tile_id * 3 + 2];

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32u + lane;

const int sg_m = int(sg >> 1) * 16;
const int sg_n = int(sg & 1u) * 32;
const short2 xy = glm53_nax::Frag::coord();

threadgroup bfloat As[BM * LD];
threadgroup bfloat Bs[BN * LD];
threadgroup int src_rows[BM];

if (int(tid) < BM) {
  if (int(tid) < r_cnt) {
    src_rows[tid] = GATHER_X ? tok_ids[r_start + int(tid)] : (r_start + int(tid));
  } else {
    src_rows[tid] = -1;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

vec<float, 8> acc0 = vec<float, 8>(0.0f);
vec<float, 8> acc1 = vec<float, 8>(0.0f);

const int rb = n0 >> 7;
const size_t k_v4 = size_t(K) >> 4;
const device uint4* w_v4 = ((const device uint4*)w) + size_t(e) * size_t(N) * k_v4;
const size_t s_base = (size_t(e) * size_t(N_blk) + size_t(rb)) * size_t(K_blk);

for (int k0 = 0; k0 < K; k0 += BK) {
  const float sc = s[s_base + size_t(k0 >> 7)] * 256.0f;

  // Cooperatively load As[32, 64]: 256 vec<T, 8> = 2 loads/thread
  _Pragma("clang loop unroll(full)")
  for (int it = 0; it < 2; ++it) {
    const int idx8 = int(tid) + it * 128; // 0..255
    const int rm = idx8 >> 3;             // 0..31
    const int ck = (idx8 & 7) << 3;       // 0..56
    const int sr = src_rows[rm];
    threadgroup bfloat* dst = As + rm * LD + ck;
    if (sr >= 0) {
      const vec<T, 8> xv = *(const device vec<T, 8>*)(x + size_t(sr) * size_t(K) + size_t(k0 + ck));
      _Pragma("clang loop unroll(full)")
      for (int q = 0; q < 8; ++q) dst[q] = bfloat(xv[q]);
    } else {
      _Pragma("clang loop unroll(full)")
      for (int q = 0; q < 8; ++q) dst[q] = bfloat(0.0f);
    }
  }

  // Cooperatively unpack Bs[64, 64] via 256 uint4 loads = 2 loads/thread
  _Pragma("clang loop unroll(full)")
  for (int it = 0; it < 2; ++it) {
    const int idx16 = int(tid) + it * 128;
    const int rn = idx16 >> 2;
    const int ck = (idx16 & 3) << 4;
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
  for (int ks = 0; ks < 4; ++ks) {
    const int kc = ks * 16;
    const vec<bfloat, 8> a = glm53_nax::load_tg_16x16<bfloat, LD>(As, sg_m, kc, xy);
    const vec<bfloat, 8> b0 = glm53_nax::load_tg_16x16<bfloat, LD>(Bs, sg_n, kc, xy);
    const vec<bfloat, 8> b1 = glm53_nax::load_tg_16x16<bfloat, LD>(Bs, sg_n + 16, kc, xy);
    glm53_nax::Frag::mma_bf16(acc0, acc1, a, b0, b1);
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

const int lr_top = sg_m + int(xy.y);
const int lr_bot = lr_top + 8;
const int c0 = n0 + sg_n + int(xy.x);
const int c1 = c0 + 16;

_Pragma("clang loop unroll(full)")
for (int j = 0; j < 4; ++j) {
  if (c0 + j < N) {
    if (lr_top < r_cnt) y[size_t(r_start + lr_top) * size_t(N) + size_t(c0 + j)] = T(acc0[j]);
    if (lr_bot < r_cnt) y[size_t(r_start + lr_bot) * size_t(N) + size_t(c0 + j)] = T(acc0[4 + j]);
  }
  if (c1 + j < N) {
    if (lr_top < r_cnt) y[size_t(r_start + lr_top) * size_t(N) + size_t(c1 + j)] = T(acc1[j]);
    if (lr_bot < r_cnt) y[size_t(r_start + lr_bot) * size_t(N) + size_t(c1 + j)] = T(acc1[4 + j]);
  }
}
