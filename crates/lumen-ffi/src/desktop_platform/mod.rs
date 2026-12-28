use arboard::{Clipboard, ImageData};
use parking_lot::Mutex;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as os;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as os;

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
use windows as os;

pub(crate) static CLIPBOARD: Mutex<Option<Clipboard>> = Mutex::new(None);

pub fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Select Media Folder")
        .pick_folder()
}

pub fn copy_image_to_clipboard(path: &Path) -> Result<(), String> {
    if lumen_media::classify_path(path).is_some_and(|f| f.kind == lumen_core::AssetKind::Video) {
        return copy_file_to_clipboard(path);
    }
    let dec = lumen_media::decode_image(path, None).map_err(|e| e.to_string())?;
    let rgba = dec.image.to_rgba8();
    let (w, h) = rgba.dimensions();
    let bytes = rgba.into_raw();

    let mut guard = CLIPBOARD.lock();
    if guard.is_none() {
        *guard =
            Some(Clipboard::new().map_err(|e| format!("Could not connect to clipboard: {e}"))?);
    }
    let img = ImageData {
        width: w as usize,
        height: h as usize,
        bytes: Cow::Borrowed(&bytes),
    };
    match guard.as_mut().unwrap().set_image(img) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            *guard = None;
            let mut cb = Clipboard::new()
                .map_err(|e| format!("Clipboard error ({first_err}; reconnect: {e})"))?;
            let retry = ImageData {
                width: w as usize,
                height: h as usize,
                bytes: Cow::Borrowed(&bytes),
            };
            let res = cb.set_image(retry).map_err(|e| e.to_string());
            if res.is_ok() {
                *guard = Some(cb);
            }
            res
        }
    }
}

pub fn copy_file_to_clipboard(path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()));
    }
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    os::copy_file_to_clipboard(&canon)
}

pub fn share_file(path: &Path) -> Result<String, String> {
    os::share_file(path)
}

pub fn share_files(paths: &[PathBuf]) -> Result<String, String> {
    let existing: Vec<PathBuf> = paths
        .iter()
        .filter(|p| p.exists())
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .collect();
    match existing.as_slice() {
        [] => Err("No existing files selected".into()),
        [single] => os::share_file(single),
        many => os::share_files(many),
    }
}

pub fn open_external(path: &Path) -> Result<(), String> {
    os::open_external(path)
}

pub fn open_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("https://") && !trimmed.starts_with("http://") {
        return Err(format!("Refusing to open unsupported URL scheme: {trimmed}"));
    }
    os::open_url(trimmed)
}

pub fn trash_file(path: &Path) -> Result<(), String> {
    lumen_media::trash_file(path).map_err(|e| e.to_string())
}

pub fn trash_files(paths: &[PathBuf]) -> Result<Vec<String>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let (removed, errors) = lumen_media::trash_files_partial(paths);
    if removed.is_empty() && !errors.is_empty() {
        let (p, msg) = &errors[0];
        return Err(format!("Could not move {} to Trash: {msg}", p.display()));
    }
    Ok(removed
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn share_files_rejects_all_missing_paths() {
        let res = share_files(&[PathBuf::from("/tmp/definitely-missing-lumen-file.jpg")]);
        assert!(res.is_err());
    }

    #[test]
    fn open_url_rejects_non_http_schemes() {
        assert!(open_url("file:///etc/passwd").is_err());
        assert!(open_url("javascript:alert(1)").is_err());
    }
}
