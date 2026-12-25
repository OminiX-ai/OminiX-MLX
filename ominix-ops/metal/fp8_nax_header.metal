// Metal 4 NAX tensor-core header for FP8 E4M3 [128, 128] block-scaled GEMM & Grouped MoE GEMM.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline float2 glm53_e4m3x2(uint w) {
  const uint v = w & 0x00FF00FFu;
  return float2(as_type<half2>(((v & 0x007F007Fu) << 7) | ((v & 0x00800080u) << 8)));
}

namespace glm53_nax {
struct Frag {
  static inline short2 coord() {
    const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = short(lane >> 2);
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
  }

  // Computes C[16, 32] += A[16, 16] @ B[32, 16]^T in hardware M5 NAX tensor units.
  static inline void mma_bf16(
      thread vec<float, 8>& Cn0,
      thread vec<float, 8>& Cn1,
      const thread vec<bfloat, 8>& A,
      const thread vec<bfloat, 8>& Bn0,
      const thread vec<bfloat, 8>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
      a[i] = A[i];
      b[i] = Bn0[i];
      b[8 + i] = Bn1[i];
      c[i] = Cn0[i];
      c[8 + i] = Cn1[i];
    }
    op.run(a, b, c);
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 8; ++i) {
      Cn0[i] = c[i];
      Cn1[i] = c[8 + i];
    }
  }
};

template <typename T, int LD>
static inline vec<T, 8> load_tg_16x16(const threadgroup T* base, int r0, int c0, short2 xy) {
  vec<T, 8> out;
  const int row0 = r0 + xy.y;
  const int row1 = row0 + 8;
  const int col = c0 + xy.x;
  _Pragma("clang loop unroll(full)")
  for (short j = 0; j < 4; ++j) {
    out[j] = base[row0 * LD + col + j];
    out[4 + j] = base[row1 * LD + col + j];
  }
  return out;
}
} // namespace glm53_nax
