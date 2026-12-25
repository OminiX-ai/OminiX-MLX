//! Canonical Metal 4 / NAX / SIMD / FP8 header fragments shared across OminiX-MLX crates.

/// Standard Metal SIMD header (`metal_stdlib` + `metal_simdgroup`).
pub const METAL_SIMD_HDR: &str =
    "#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n";

/// Standard Metal SIMD matrix header (`metal_stdlib` + `metal_simdgroup` + `metal_simdgroup_matrix`).
pub const METAL_SIMD_MAT_HDR: &str =
    "#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";

/// Metal 4 NAX (`mpp::tensor_ops::matmul2d`) minimal header.
pub const NAX_HEADER: &str = r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"#;

/// Shared `mpp_tensor_ops.metal` header (Metal 4 NAX tensor ops, used by DS4F & GLM5.3).
pub const MPP_TENSOR_OPS: &str = include_str!("../metal/mpp_tensor_ops.metal");

/// Shared FP8 E4M3 dequantization & math utilities (used by GLM5.3 and FP8 MoE kernels).
pub const FP8_COMMON_HDR: &str = include_str!("../metal/fp8_common.metal");

/// Shared FP8 NAX matmul header.
pub const FP8_NAX_HDR: &str = include_str!("../metal/fp8_nax_header.metal");
