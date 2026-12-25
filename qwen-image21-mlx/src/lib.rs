//! 4-Mac Apple Silicon Qwen-Image-2.1 inference engine.
//!
//! Combines:
//! - Metal 4 NAX W8A8 (`64x128 sg=4`, 194 TOP/s) 32-layer DiT
//! - Prefix KV Cache (Step 0 caches text K/V; Steps 1..N-1 run IMG-only unmasked SDPA)
//! - Native C++ dual-wire TB5 RDMA concurrent All-to-All (`jaccl-a2a`, 90.5 GB/s) for Ulysses SP=4 INT8 A2A
//! - Rank-0 concurrent dual-wire TB5 RDMA fast weight broadcast
//! - 4-Mac Parallel Spatial-Strip `AutoencoderKLQwenImage21` VAE decoder (`halo=4|6`)
//! - Native 36-layer `Qwen3-VL-8B` text encoder

pub mod dist;
pub mod dit;
pub mod fastk;
pub mod kernels;
pub mod nax_w8a8;
pub mod text_encoder;
pub mod vae;
