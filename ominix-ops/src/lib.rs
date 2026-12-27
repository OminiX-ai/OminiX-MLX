//! Shared Metal 4 / NAX fused operators, kernel dispatcher, and distributed collectives
//! for all `OminiX-MLX` model crates.
//!
//! # Modules
//! - [`fastk`]: Zero-overhead `MetalKernel` + `Launch` wrapper for `mlx_fast_metal_kernel`.
//! - [`metal_headers`]: Single source of truth for Metal 4 NAX, SIMD, and FP8 `.metal` headers.
//! - [`dist`]: Unified JACCL/Ring `Group` collectives (`all_sum`, `all_gather`), `SpDist` dual-wire
//!   concurrent `all_to_all` / `broadcast` (via `jaccl-a2a`), and zero-CPU-idle `CtrlChan`.
//! - [`metal_kernels`]: Fused Transformer kernels (`fused_residual_rmsnorm`, `fused_swiglu`,
//!   `fused_swiglu_split`, `fused_qkv_qknorm_rope`, `fused_qkv_split_transpose`, `fused_modulate`,
//!   `flash_attention`).
//! - [`nax_w8a8`]: Metal 4 NAX W8A8 (194 TOP/s) and BF16 (101.6 TF/s) GEMMs + per-row INT8 quant.
//! - [`sol_attn`]: Block-sparse 3D video attention with omitted-block centroid residual.
//! - [`nax_sage`]: Metal 4 NAX 4-Simdgroup INT8 SageAttention-2 (123 TF/s) + Split-KV decode.
//! - [`idx_score`]: 32-head Sparse Indexer NAX scorer (single-row, multi-row TG-shared, gathered).

//! - [`fp8`]: Native FP8 E4M3 `[128, 128]` block-scaled QMV, NAX GEMM, router, & fused MoE kernels.
//! - [`glm_loop_ops`]: Loop Transformer SIMD kernels (128-dim WHT, interleaved MRoPE, fused MRoPE+WHT, damp gate).
//! - [`active_kv`]: ADR 0007 Active Sparse-Gather Tiered KV Cache (Tier A NVFP4 RAM + Tier B Paged NVMe + Hot-Page Cache).
//! - [`kv_store`]: Shared Cold L2 NVMe Prefix KV Store with NVFP4 compression & startup header hydration.

pub mod active_kv;
pub mod dist;
pub mod fastk;
pub mod fp8;
pub mod glm_loop_ops;
pub mod idx_score;
pub mod kv_store;
pub mod metal_headers;
pub mod metal_kernels;
pub mod nax_sage;
pub mod nax_w8a8;
pub mod oasp_ws;
pub mod sol_attn;

pub use fastk::{Launch, MetalKernel};
pub use metal_kernels::{
    flash_attention, fused_modulate, fused_qkv_qknorm_rope, fused_qkv_split_transpose,
    fused_residual_rmsnorm, fused_swiglu, fused_swiglu_split,
};
