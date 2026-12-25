//! 4-Mac Apple Silicon Qwen-Image-2.1 inference engine.
//!
//! Combines:
//! - Shared `ominix-ops` Metal 4 NAX W8A8 (`64x128 sg=4`, 194 TOP/s) 32-layer DiT
//! - Optional `ominix-ops` Metal 4 NAX INT8 SageAttention-2 (`QIMG21_SAGE=1`)
//! - Prefix KV Cache (Step 0 caches text K/V; Steps 1..N-1 run IMG-only unmasked SDPA)
//! - Shared `ominix-ops::dist::SpDist` dual-wire TB5 RDMA concurrent All-to-All (`jaccl-a2a`, 90.5 GB/s)
//! - Rank-0 concurrent dual-wire TB5 RDMA fast weight broadcast
//! - 4-Mac Parallel Spatial-Strip `AutoencoderKLQwenImage21` VAE decoder (`halo=4|6`)
//! - Native 36-layer 8-bit `Qwen3-VL-8B` text encoder

pub mod dist {
    pub use ominix_ops::dist::SpDist as Dist;
}
pub mod dit;
pub use ominix_ops::fastk;
pub mod kernels;
pub use ominix_ops::nax_w8a8;
pub mod text_encoder;
pub mod vae;
