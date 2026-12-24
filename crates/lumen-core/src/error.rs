use std::path::PathBuf;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, LumenError>;

#[derive(Debug, Error)]
pub enum LumenError {
    #[error("I/O error at {path}: {source}")]
    IoPath {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Database error: {0}")]
    Database(String),

    #[error("Media decode error for {path}: {message}")]
    MediaDecode { path: PathBuf, message: String },

    #[error("Unsupported media format: {0}")]
    UnsupportedFormat(String),

    #[error("External tool error ({tool}): {message}")]
    ExternalTool { tool: &'static str, message: String },

    #[error("Trash operation failed for {path}: {message}")]
    Trash { path: PathBuf, message: String },

    #[error("Invalid file name or destination: {0}")]
    InvalidPath(String),

    #[error("Destination already exists: {0}")]
    AlreadyExists(PathBuf),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Watch error: {0}")]
    Watch(String),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Not found: {0}")]
    NotFound(String),
}

impl LumenError {
    pub fn io_path(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::IoPath {
            path: path.into(),
            source,
        }
    }
}
