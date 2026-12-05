//! Error types for `qwen4-vision`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("MLX error: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    #[error("MLX I/O error: {0}")]
    MlxIo(#[from] mlx_rs::error::IoError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Image decoding error: {0}")]
    Image(#[from] image::ImageError),

    #[error("Missing vision weight tensor: {0}")]
    WeightNotFound(String),

    #[error("Shape mismatch for tensor '{key}': expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        key: String,
        expected: Vec<i32>,
        actual: Vec<i32>,
    },

    #[error("Invalid input or configuration: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, Error>;
