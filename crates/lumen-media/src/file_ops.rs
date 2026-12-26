use lumen_core::{LumenError, Result};
use std::fs::{self, File, FileTimes};
use std::path::{Path, PathBuf};

/// Copies `src` into `dest_dir`, preserving the exact filename and modification/access timestamps.
/// Fails loudly if the destination already exists or if any permission/I/O error occurs.
pub fn copy_preserving(src: &Path, dest_dir: &Path) -> Result<PathBuf> {
    let file_name = src
        .file_name()
        .ok_or_else(|| LumenError::InvalidPath(format!("missing file name: {}", src.display())))?;
    fs::create_dir_all(dest_dir).map_err(|e| LumenError::io_path(dest_dir, e))?;

    let dest = dest_dir.join(file_name);
    if dest.exists() {
        return Err(LumenError::AlreadyExists(dest));
    }

    let src_meta = fs::metadata(src).map_err(|e| LumenError::io_path(src, e))?;
    let tmp = dest_dir.join(format!(
        ".{}.{}.lumen.tmp",
        file_name.to_string_lossy(),
        std::process::id()
    ));

    if let Err(err) = fs::copy(src, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(LumenError::io_path(&tmp, err));
    }

    preserve_times(&tmp, &src_meta)?;
    if let Err(err) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(LumenError::io_path(&dest, err));
    }
    Ok(dest)
}

/// Moves `src` into `dest_dir`, preserving exact filename and timestamps across filesystems.
pub fn move_preserving(src: &Path, dest_dir: &Path) -> Result<PathBuf> {
    let file_name = src
        .file_name()
        .ok_or_else(|| LumenError::InvalidPath(format!("missing file name: {}", src.display())))?;
    fs::create_dir_all(dest_dir).map_err(|e| LumenError::io_path(dest_dir, e))?;

    let dest = dest_dir.join(file_name);
    if dest.exists() {
        return Err(LumenError::AlreadyExists(dest));
    }

    let src_meta = fs::metadata(src).map_err(|e| LumenError::io_path(src, e))?;
    match fs::rename(src, &dest) {
        Ok(()) => {
            // Best-effort re-assert timestamps after rename.
            let _ = preserve_times(&dest, &src_meta);
            Ok(dest)
        }
        Err(rename_err) => {
            // Cross-device fallback (EXDEV): atomic copy + verify size + remove original.
            if rename_err.raw_os_error() == Some(18) {
                let copied = copy_preserving(src, dest_dir)?;
                let dst_meta = fs::metadata(&copied).map_err(|e| LumenError::io_path(&copied, e))?;
                if dst_meta.len() != src_meta.len() {
                    let _ = fs::remove_file(&copied);
                    return Err(LumenError::InvalidPath(format!(
                        "size mismatch after cross-device move of {}",
                        src.display()
                    )));
                }
                fs::remove_file(src).map_err(|e| LumenError::io_path(src, e))?;
                Ok(copied)
            } else {
                Err(LumenError::io_path(&dest, rename_err))
            }
        }
    }
}

/// Renames `src` inside its parent directory, preserving timestamps and rejecting path separators.
pub fn rename_preserving(src: &Path, new_name: &str) -> Result<PathBuf> {
    if new_name.is_empty()
        || new_name.contains('/')
        || new_name.contains('\\')
        || new_name == "."
        || new_name == ".."
    {
        return Err(LumenError::InvalidPath(format!(
            "invalid target filename: '{new_name}'"
        )));
    }
    let parent = src
        .parent()
        .ok_or_else(|| LumenError::InvalidPath(format!("no parent dir: {}", src.display())))?;
    let dest = parent.join(new_name);
    if dest.exists() {
        return Err(LumenError::AlreadyExists(dest));
    }
    let src_meta = fs::metadata(src).map_err(|e| LumenError::io_path(src, e))?;
    fs::rename(src, &dest).map_err(|e| LumenError::io_path(&dest, e))?;
    let _ = preserve_times(&dest, &src_meta);
    Ok(dest)
}

/// Moves a file to the OS Trash (freedesktop.org on desktop; Android uses `MediaStore` via bridge).
pub fn trash_file(path: &Path) -> Result<()> {
    #[cfg(not(target_os = "android"))]
    {
        trash::delete(path).map_err(|e| LumenError::Trash {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    }
    #[cfg(target_os = "android")]
    {
        Err(LumenError::Trash {
            path: path.to_path_buf(),
            message: "Direct trash_file is unavailable on Android; use PlatformBridge::trash_file"
                .into(),
        })
    }
}

/// Moves multiple files to the OS Trash on desktop, tolerating already-missing files
/// and returning `(removed_or_missing, errors)` so partial success stays synced with the DB.
pub fn trash_files_partial(paths: &[PathBuf]) -> (Vec<PathBuf>, Vec<(PathBuf, String)>) {
    #[cfg_attr(target_os = "android", allow(unused_mut))]
    let mut removed = Vec::new();
    let mut errors = Vec::new();
    #[cfg(not(target_os = "android"))]
    {
        for p in paths {
            if !p.exists() {
                removed.push(p.clone());
                continue;
            }
            match trash::delete(p) {
                Ok(()) => removed.push(p.clone()),
                Err(e) => errors.push((p.clone(), e.to_string())),
            }
        }
    }
    #[cfg(target_os = "android")]
    {
        for p in paths {
            errors.push((
                p.clone(),
                "Direct trash_files is unavailable on Android; use PlatformBridge::moveManyToTrash"
                    .into(),
            ));
        }
    }
    (removed, errors)
}

fn preserve_times(target: &Path, src_meta: &fs::Metadata) -> Result<()> {
    let mut times = FileTimes::new();
    if let Ok(mtime) = src_meta.modified() {
        times = times.set_modified(mtime);
    }
    if let Ok(atime) = src_meta.accessed() {
        times = times.set_accessed(atime);
    }
    let file = File::options()
        .write(true)
        .open(target)
        .map_err(|e| LumenError::io_path(target, e))?;
    file.set_times(times)
        .map_err(|e| LumenError::io_path(target, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};
    use tempfile::tempdir;

    #[test]
    fn copy_move_rename_preserve_name_and_mtime() {
        let dir = tempdir().unwrap();
        let src_dir = dir.path().join("src");
        let dst_dir = dir.path().join("dst");
        fs::create_dir_all(&src_dir).unwrap();

        let src = src_dir.join("IMG_20250101_0001.jpg");
        fs::write(&src, b"hello-lumen").unwrap();
        let fixed_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        File::options()
            .write(true)
            .open(&src)
            .unwrap()
            .set_times(FileTimes::new().set_modified(fixed_time))
            .unwrap();

        let copied = copy_preserving(&src, &dst_dir).unwrap();
        assert_eq!(copied.file_name().unwrap(), "IMG_20250101_0001.jpg");
        assert_eq!(fs::metadata(&copied).unwrap().modified().unwrap(), fixed_time);

        // Must refuse silent overwrite.
        let err = copy_preserving(&src, &dst_dir).unwrap_err();
        assert!(matches!(err, LumenError::AlreadyExists(_)));

        let renamed = rename_preserving(&copied, "renamed.jpg").unwrap();
        assert_eq!(renamed.file_name().unwrap(), "renamed.jpg");
        assert_eq!(
            fs::metadata(&renamed).unwrap().modified().unwrap(),
            fixed_time
        );

        let moved_dir = dir.path().join("moved");
        let moved = move_preserving(&renamed, &moved_dir).unwrap();
        assert_eq!(moved.file_name().unwrap(), "renamed.jpg");
        assert!(!renamed.exists());
        assert_eq!(fs::metadata(&moved).unwrap().modified().unwrap(), fixed_time);

        assert!(rename_preserving(&moved, "bad/name.jpg").is_err());
    }

    #[test]
    fn trash_files_partial_skips_already_missing_files() {
        let dir = tempdir().unwrap();
        let missing = dir.path().join("does-not-exist-lumen-test.jpg");
        let (removed, errors) = trash_files_partial(&[missing.clone()]);
        assert_eq!(removed, vec![missing]);
        assert!(errors.is_empty());
    }
}
