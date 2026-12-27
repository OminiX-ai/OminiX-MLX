//! DeepSeek-V4.1-Flash building blocks for OminiX-MLX.
//!
//! The released checkpoint stores routed experts in MXFP4, most projections in MXFP8 and a few
//! tensors in BF16. Nothing here re-quantizes weights: the packed tensors are multiplied as shipped
//! with MLX's `quantized_matmul` / `gather_qmm` in their microscaling modes.

pub mod chat;
pub mod attn;
pub mod attn_fused;
pub mod block;
pub mod dec_topk;
pub mod dist;
pub mod ends;
pub mod engram;
pub mod engram_store;
pub use ominix_ops::fastk;
pub mod ffi;
pub mod gather_nax;
pub mod gather_tops;
pub mod hc;
pub mod idx_score;
pub mod in_proj;
pub mod kdn_bridge;
pub mod keyed;
pub mod kv_disk;
pub mod kv_peer;
pub mod model;
pub mod moe;
pub mod moe_fused;
pub mod noise;
pub mod policy;
pub mod quant;
pub mod serve;
pub mod tiered_kdn;
pub mod topk;
pub mod vision;
pub mod weights;
pub mod wo_a;
pub mod wq_b;
