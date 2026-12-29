//! Native OminiX-MLX inference engine for Sand.ai MAGI-2 (482B / ~27B active Multi-Head MoE
//! + 4-stream mHC unified video + 44.1 kHz stereo audio diffusion transformer).

pub mod config;
pub mod dist;
pub mod dit;
pub mod ear_vae;
pub mod kernels;
pub mod nvfp4;
pub mod pipeline;
pub mod safetensors_io;
pub mod sequence;
pub mod turbo_vaed;
pub mod wan_vae_enc;
