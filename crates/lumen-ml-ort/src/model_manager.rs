use crate::gguf_strip::{gguf_is_vision_only_mmproj, strip_gguf_audio_encoder_in_place};
use hex;
use lumen_ml_api::{MlError, ModelGroupSpec, ModelManifest};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_MANIFEST_JSON: &str = include_str!("../models-manifest.json");

pub fn default_manifest() -> Result<ModelManifest, MlError> {
    serde_json::from_str(DEFAULT_MANIFEST_JSON)
        .map_err(|e| MlError::Manifest(format!("invalid embedded models-manifest.json: {e}")))
}

/// Manages local model storage, atomic SHA-256-verified downloads, and offline imports.
pub struct ModelManager {
    root: PathBuf,
    manifest: ModelManifest,
}

impl ModelManager {
    pub fn new(models_root: PathBuf) -> Result<Self, MlError> {
        fs::create_dir_all(&models_root)?;
        Ok(Self {
            root: models_root,
            manifest: default_manifest()?,
        })
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn group_dir(&self, group_id: &str) -> PathBuf {
        self.root.join(group_id)
    }

    pub fn file_path(&self, group_id: &str, file_name: &str) -> PathBuf {
        self.group_dir(group_id).join(file_name)
    }

    pub fn is_group_ready(&self, group_id: &str) -> bool {
        let Some(group) = self.manifest.find_group(group_id) else {
            return false;
        };
        group
            .artifacts
            .iter()
            .filter(|a| !a.optional)
            .all(|a| self.file_path(group_id, &a.file_name).exists())
    }

    pub fn remove_group(&self, group_id: &str) -> Result<bool, MlError> {
        let dir = self.group_dir(group_id);
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir)?;
        Ok(true)
    }

    /// Imports model artifacts from a local folder (verifying SHA-256 when specified in manifest).
    /// Writes atomically to `.tmp` and renames into place so interrupted copies never leave junk.
    pub fn import_local_group(&self, group_id: &str, src_dir: &Path) -> Result<Vec<PathBuf>, MlError> {
        let group = self.require_group(group_id)?;
        let dst_dir = self.group_dir(group_id);
        fs::create_dir_all(&dst_dir)?;

        let mut installed = Vec::new();
        for art in &group.artifacts {
            let direct = src_dir.join(&art.file_name);
            let nested_onnx = src_dir.join("onnx").join(&art.file_name);
            let src = if direct.exists() {
                direct
            } else if nested_onnx.exists() {
                nested_onnx
            } else {
                if art.optional {
                    continue;
                }
                return Err(MlError::Download(format!(
                    "missing required artifact '{}' in {} (or onnx/ subdir)",
                    art.file_name,
                    src_dir.display()
                )));
            };
            let dst = dst_dir.join(&art.file_name);
            let tmp = dst_dir.join(format!("{}.tmp", art.file_name));
            fs::copy(&src, &tmp)?;
            if let Some(expected) = &art.sha256 {
                let actual = sha256_file(&tmp)?;
                if !actual.eq_ignore_ascii_case(expected) {
                    let _ = fs::remove_file(&tmp);
                    return Err(MlError::ChecksumMismatch {
                        file: art.file_name.clone(),
                        expected: expected.clone(),
                        actual,
                    });
                }
            }
            fs::rename(&tmp, &dst)?;
            if group.backend == "llama" && is_mmproj_gguf(&art.file_name) {
                let _ = strip_gguf_audio_encoder_in_place(&dst)?;
            }
            installed.push(dst);
        }
        prune_stale_group_files(&dst_dir, group);
        Ok(installed)
    }

    /// Downloads all artifacts of `group_id` from manifest URLs atomically with SHA-256 verification.
    pub fn download_group(
        &self,
        group_id: &str,
        mut on_progress: impl FnMut(&str, u64, Option<u64>),
    ) -> Result<Vec<PathBuf>, MlError> {
        let group = self.require_group(group_id)?;
        let dst_dir = self.group_dir(group_id);
        fs::create_dir_all(&dst_dir)?;

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let roots: Vec<reqwest::Certificate> = webpki_root_certs::TLS_SERVER_ROOT_CERTS
            .iter()
            .filter_map(|c| reqwest::Certificate::from_der(c.as_ref()).ok())
            .collect();
        let client = reqwest::blocking::Client::builder()
            .user_agent(concat!("lumen/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .timeout(None)
            .tls_certs_only(roots)
            .build()
            .map_err(|e| MlError::Download(e.to_string()))?;

        let mut installed = Vec::new();
        for art in &group.artifacts {
            let dst = dst_dir.join(&art.file_name);
            if dst.exists() {
                if group.backend == "llama"
                    && is_mmproj_gguf(&art.file_name)
                    && gguf_is_vision_only_mmproj(&dst)
                {
                    installed.push(dst);
                    continue;
                }
                if let Some(expected) = &art.sha256 {
                    let actual = sha256_file(&dst)?;
                    if actual.eq_ignore_ascii_case(expected) {
                        if group.backend == "llama" && is_mmproj_gguf(&art.file_name) {
                            let _ = strip_gguf_audio_encoder_in_place(&dst)?;
                        }
                        installed.push(dst);
                        continue;
                    }
                } else {
                    installed.push(dst);
                    continue;
                }
            }

            let Some(url) = &art.url else {
                if art.optional {
                    continue;
                }
                return Err(MlError::Download(format!(
                    "artifact '{}' has no download URL; import '{group_id}' from a folder in Settings",
                    art.file_name
                )));
            };

            let tmp = dst_dir.join(format!("{}.tmp", art.file_name));
            let mut last_err: Option<MlError> = None;
            let retry_delays = [Duration::from_secs(1), Duration::from_secs(3)];
            let mut skipped_optional = false;
            let mut actual_hash = String::new();

            for attempt in 0..=retry_delays.len() {
                if attempt > 0 {
                    std::thread::sleep(retry_delays[attempt - 1]);
                }
                let existing_len = fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
                let mut req = client.get(url);
                if existing_len > 0 {
                    req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
                }
                let mut resp = match req.send() {
                    Ok(r) => r,
                    Err(e) => {
                        last_err = Some(MlError::Download(format!("{url}: {e}")));
                        continue;
                    }
                };

                if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
                    actual_hash = sha256_file(&tmp)?;
                    last_err = None;
                    break;
                }
                if !resp.status().is_success() {
                    if art.optional && resp.status() == reqwest::StatusCode::NOT_FOUND {
                        let _ = fs::remove_file(&tmp);
                        skipped_optional = true;
                        last_err = None;
                        break;
                    }
                    let status = resp.status();
                    if status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                        last_err = Some(MlError::Download(format!("HTTP {status} downloading {url}")));
                        continue;
                    }
                    let _ = fs::remove_file(&tmp);
                    return Err(MlError::Download(format!("HTTP {status} downloading {url}")));
                }

                let resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
                let total = if resumed {
                    resp.content_length()
                        .map(|rem| rem + existing_len)
                        .or(art.size_bytes)
                } else {
                    resp.content_length().or(art.size_bytes)
                };

                let mut hasher = Sha256::new();
                let mut downloaded = 0u64;
                let mut out = if resumed {
                    let existing_file = File::open(&tmp)?;
                    let mut reader = BufReader::with_capacity(64 * 1024, existing_file);
                    let mut hbuf = [0u8; 64 * 1024];
                    loop {
                        let n = reader.read(&mut hbuf)?;
                        if n == 0 {
                            break;
                        }
                        hasher.update(&hbuf[..n]);
                    }
                    downloaded = existing_len;
                    OpenOptions::new().append(true).open(&tmp)?
                } else {
                    File::create(&tmp)?
                };

                let mut buf = [0u8; 64 * 1024];
                let mut stream_err = None;
                loop {
                    match resp.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if let Err(e) = out.write_all(&buf[..n]) {
                                let _ = fs::remove_file(&tmp);
                                return Err(e.into());
                            }
                            hasher.update(&buf[..n]);
                            downloaded += n as u64;
                            on_progress(&art.file_name, downloaded, total);
                        }
                        Err(e) => {
                            stream_err = Some(MlError::Download(format!("stream error for {url}: {e}")));
                            break;
                        }
                    }
                }
                if let Err(e) = out.flush() {
                    let _ = fs::remove_file(&tmp);
                    return Err(e.into());
                }
                drop(out);

                if let Some(err) = stream_err {
                    last_err = Some(err);
                    continue;
                }
                actual_hash = hex::encode(hasher.finalize());
                last_err = None;
                break;
            }

            if let Some(err) = last_err {
                let _ = fs::remove_file(&tmp);
                return Err(err);
            }
            if skipped_optional {
                continue;
            }

            if let Some(expected) = &art.sha256 {
                if !actual_hash.eq_ignore_ascii_case(expected) {
                    let _ = fs::remove_file(&tmp);
                    return Err(MlError::ChecksumMismatch {
                        file: art.file_name.clone(),
                        expected: expected.clone(),
                        actual: actual_hash,
                    });
                }
            }
            fs::rename(&tmp, &dst)?;
            if group.backend == "llama" && is_mmproj_gguf(&art.file_name) {
                let _ = strip_gguf_audio_encoder_in_place(&dst)?;
            }
            installed.push(dst);
        }
        prune_stale_group_files(&dst_dir, group);
        Ok(installed)
    }

    fn require_group(&self, group_id: &str) -> Result<&ModelGroupSpec, MlError> {
        self.manifest
            .find_group(group_id)
            .ok_or_else(|| MlError::Manifest(format!("unknown model group '{group_id}'")))
    }
}

fn is_mmproj_gguf(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower.starts_with("mmproj") && lower.ends_with(".gguf")
}

/// Removes regular files in `group_dir` that are no longer part of the group's manifest
/// (e.g., an older quant left behind after a manifest default upgrade).
fn prune_stale_group_files(group_dir: &Path, group: &ModelGroupSpec) {
    let Ok(entries) = fs::read_dir(group_dir) else {
        return;
    };
    let expected: std::collections::HashSet<&str> = group
        .artifacts
        .iter()
        .map(|a| a.file_name.as_str())
        .collect();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !expected.contains(name) && !name.ends_with(".tmp") {
            if fs::remove_file(&path).is_ok() {
                tracing::info!(file = %path.display(), "removed stale model artifact");
            }
        }
    }
}

pub fn sha256_file(path: &Path) -> Result<String, MlError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_download_atomicity_and_checksum_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let models = dir.path().join("models");
        fs::create_dir_all(&src).unwrap();

        // Write bogus files matching CLIP artifact names.
        for name in [
            "vision_model_quantized.onnx",
            "text_model_quantized.onnx",
            "vocab.json",
            "merges.txt",
        ] {
            fs::write(src.join(name), b"corrupt-bytes").unwrap();
        }

        let mgr = ModelManager::new(models.clone()).unwrap();
        let err = mgr.import_local_group("clip-vit-b32", &src).unwrap_err();
        assert!(matches!(err, MlError::ChecksumMismatch { .. }));
        // No partial .tmp or final files may remain after checksum failure.
        assert!(!mgr.is_group_ready("clip-vit-b32"));
        assert!(!mgr
            .file_path("clip-vit-b32", "vision_model_quantized.onnx")
            .exists());
        assert!(!mgr
            .file_path("clip-vit-b32", "vision_model_quantized.onnx.tmp")
            .exists());
    }

    #[test]
    fn import_local_group_finds_nested_onnx_subdir() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("hf-d1");
        let onnx = src.join("onnx");
        let models = dir.path().join("models");
        fs::create_dir_all(&onnx).unwrap();

        for name in [
            "vision_encoder_fp16.onnx",
            "vision_encoder_fp16.onnx_data",
            "decoder_q4.onnx",
            "decoder_q4.onnx_data",
        ] {
            fs::write(onnx.join(name), b"bogus").unwrap();
        }
        fs::write(src.join("tokenizer.json"), b"bogus").unwrap();
        fs::write(src.join("calibration.json"), b"bogus").unwrap();

        let mgr = ModelManager::new(models).unwrap();
        // Should locate vision_encoder_fp16.onnx under onnx/ and fail on checksum, NOT missing file.
        let err = mgr.import_local_group("d1-2b-verifier", &src).unwrap_err();
        assert!(
            matches!(err, MlError::ChecksumMismatch { ref file, .. } if file == "vision_encoder_fp16.onnx"),
            "expected checksum mismatch for nested onnx/ file, got: {err}"
        );
    }

    #[test]
    fn desktop_onnx_models_are_soft_deprecated() {
        let manifest = default_manifest().unwrap();
        assert!(manifest.find_group("colqwen3.5-4.5b-v3").unwrap().deprecated);
        assert!(manifest.find_group("d1-2b-verifier").unwrap().deprecated);
        for kept in [
            "embeddinggemma-2",
            "embeddinggemma-2-gguf",
            "siglip2-naflex-base-int8",
            "siglip2-patch32-256-w8a8",
            "clip-vit-b32",
            "colqwen3.5-4.5b-v3-gguf",
            "pplx-embed-v2-late-0.6b-gguf",
            "d1-omni-2b-gguf",
        ] {
            assert!(
                !manifest.find_group(kept).unwrap().deprecated,
                "{kept} should remain non-deprecated"
            );
        }
    }
}
