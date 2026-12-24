use lumen_core::{LumenError, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const HASH_BUF_SIZE: usize = 64 * 1024;

/// Computes lowercase hex SHA-256 of a file using streaming reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path).map_err(|e| LumenError::io_path(path, e))?;
    let mut reader = BufReader::with_capacity(HASH_BUF_SIZE, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; HASH_BUF_SIZE];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| LumenError::io_path(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}
