//! Error types for the `qwen4-ple-mtp` subsystems.

use thiserror::Error;

/// Unified error type across PLE, MTP, tokenizer, and chat subsystems.
#[derive(Debug, Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("mlx: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    #[error("mlx io: {0}")]
    MlxIo(#[from] mlx_rs::error::IoError),

    #[error("safetensors: {0}")]
    Safetensors(String),

    #[error("weight not found: {0}")]
    WeightNotFound(String),

    #[error("config: {0}")]
    Config(String),

    #[error("ple: {0}")]
    Ple(String),

    #[error("mtp: {0}")]
    Mtp(String),

    #[error("tokenizer: {0}")]
    Tokenizer(String),

    #[error("chat: {0}")]
    Chat(String),
}

/// Crate-wide Result alias.
pub type Result<T> = std::result::Result<T, Error>;
