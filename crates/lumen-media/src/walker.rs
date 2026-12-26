use crate::formats::{classify_path, MediaFormat};
use globset::{Glob, GlobSet, GlobSetBuilder};
use lumen_core::{LumenError, Result};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;

#[derive(Debug, Clone)]
pub struct DiscoveredFile {
    pub path: PathBuf,
    pub format: MediaFormat,
    pub size_bytes: u64,
    pub mtime_ms: i64,
}

pub fn build_ignore_set(patterns: &[String]) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let glob = Glob::new(pat)
            .map_err(|e| LumenError::Config(format!("invalid ignore glob '{pat}': {e}")))?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|e| LumenError::Config(format!("failed to compile ignore globs: {e}")))
}

pub fn is_ignored(path: &Path, ignore: &GlobSet) -> bool {
    if ignore.is_match(path) {
        return true;
    }
    if let Some(name) = path.file_name() {
        if ignore.is_match(name) {
            return true;
        }
    }
    false
}

/// Checks ignore globs against the path relative to `root` (and its basename) so dotfiles
/// in ancestor directories above the watched root (e.g. `~/.local/...` or `/tmp/.tmpXXX`)
/// never suppress media inside the watched library.
pub fn is_ignored_under(root: &Path, path: &Path, ignore: &GlobSet) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    is_ignored(rel, ignore)
}

/// Walks one or more directories, skipping ignored entries and returning supported media files.
pub fn walk_media_dirs(dirs: &[PathBuf], ignore_globs: &[String]) -> Result<Vec<DiscoveredFile>> {
    let ignore = build_ignore_set(ignore_globs)?;
    let mut out = Vec::new();

    for root in dirs {
        if !root.exists() {
            tracing::warn!(path = %root.display(), "watched directory does not exist, skipping");
            continue;
        }

        let root_clone = root.clone();
        let ignore_clone = ignore.clone();
        let walker = WalkDir::new(root).follow_links(false).into_iter().filter_entry(move |entry| {
            // Never ignore the root directory itself.
            if entry.depth() == 0 {
                return true;
            }
            !is_ignored_under(&root_clone, entry.path(), &ignore_clone)
        });

        for entry_res in walker {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::warn!(error = %err, "error walking directory entry");
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let Some(format) = classify_path(path) else {
                continue;
            };
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "failed to stat file");
                    continue;
                }
            };
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);

            out.push(DiscoveredFile {
                path: path.to_path_buf(),
                format,
                size_bytes: meta.len(),
                mtime_ms,
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_ignored_under_ignores_hidden_children_not_hidden_ancestors() {
        let ignore = build_ignore_set(&[".*".into(), "**/.*".into()]).unwrap();
        let root = Path::new("/tmp/.hidden_root");
        assert!(!is_ignored_under(root, Path::new("/tmp/.hidden_root/photo.jpg"), &ignore));
        assert!(is_ignored_under(root, Path::new("/tmp/.hidden_root/.trash/photo.jpg"), &ignore));
        assert!(is_ignored_under(root, Path::new("/tmp/.hidden_root/.secret.jpg"), &ignore));
    }
}
