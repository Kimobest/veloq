use thiserror::Error;

/// Unified error type for all Veloq search engine operations.
#[derive(Debug, Error)]
pub enum VeloqError {
    #[error("vector dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("document not found: {0}")]
    DocumentNotFound(String),

    #[error("invalid query: {0}")]
    InvalidQuery(String),

    #[error("invalid index format: {0}")]
    InvalidIndexFormat(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, VeloqError>;
