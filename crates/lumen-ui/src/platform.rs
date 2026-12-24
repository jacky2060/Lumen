use std::path::{Path, PathBuf};

#[cfg(not(target_os = "android"))]
use arboard::{Clipboard, ImageData};
#[cfg(not(target_os = "android"))]
use parking_lot::Mutex;
#[cfg(not(target_os = "android"))]
use std::borrow::Cow;

/// Platform-specific OS integration implemented by Desktop (XDG/Wayland/X11) and Android (JNI).
pub trait PlatformBridge: Send + Sync {
    fn pick_folder(&self) -> Option<PathBuf>;
    fn copy_image(&self, path: &Path, width: u32, height: u32, rgba: Vec<u8>)
        -> Result<(), String>;
    fn share_file(&self, path: &Path) -> Result<(), String>;
    fn open_external(&self, path: &Path) -> Result<(), String>;
    fn trash_file(&self, path: &Path) -> Result<(), String>;
    fn is_android(&self) -> bool {
        false
    }
    fn has_media_permission(&self) -> bool {
        true
    }
    fn request_media_permission(&self) {}
}

/// Validates an RGBA8 buffer's byte length against its declared pixel dimensions.
pub fn validate_rgba_buffer(width: u32, height: u32, bytes_len: usize) -> Result<(), String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| format!("Image dimensions overflowed buffer size: {width}x{height}"))?;
    if width == 0 || height == 0 {
        return Err("Image is empty (0×0).".into());
    }
    if bytes_len != expected {
        return Err(format!(
            "RGBA buffer size mismatch: got {bytes_len} bytes for {width}×{height} (expected {expected})."
        ));
    }
    Ok(())
}

/// Default Linux/desktop implementation using `rfd`, `arboard`, `OpenURI` portal (`zbus`),
/// `xdg-open`, and freedesktop.org Trash (`trash`).
#[cfg(not(target_os = "android"))]
#[derive(Default)]
pub struct DesktopPlatformBridge {
    clipboard: Mutex<Option<Clipboard>>,
}

#[cfg(not(target_os = "android"))]
impl PlatformBridge for DesktopPlatformBridge {
    fn pick_folder(&self) -> Option<PathBuf> {
        rfd::FileDialog::new()
            .set_title("Select Media Folder")
            .pick_folder()
    }

    fn copy_image(
        &self,
        _path: &Path,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<(), String> {
        copy_rgba_to_clipboard(&self.clipboard, width, height, rgba)
    }

    fn share_file(&self, path: &Path) -> Result<(), String> {
        share_file_via_portal(path)
    }

    fn open_external(&self, path: &Path) -> Result<(), String> {
        std::process::Command::new("xdg-open")
            .arg(path)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Could not open file externally: {e}"))
    }

    fn trash_file(&self, path: &Path) -> Result<(), String> {
        lumen_media::trash_file(path).map_err(|e| e.to_string())
    }
}

/// Copies an RGBA8 image into the system clipboard, keeping the `arboard::Clipboard` handle
/// alive in `holder` so Linux Wayland/X11 selection ownership persists until replaced or app exit.
#[cfg(not(target_os = "android"))]
pub fn copy_rgba_to_clipboard(
    holder: &Mutex<Option<Clipboard>>,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> Result<(), String> {
    validate_rgba_buffer(width, height, rgba.len())?;

    let mut guard = holder.lock();
    let img = ImageData {
        width: width as usize,
        height: height as usize,
        bytes: Cow::Borrowed(&rgba),
    };

    if guard.is_none() {
        *guard = Some(
            Clipboard::new().map_err(|e| format!("Could not connect to clipboard: {e}"))?,
        );
    }

    match guard.as_mut().unwrap().set_image(img) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            // Selection/display connection may have gone stale; reconnect once before failing.
            *guard = None;
            let mut cb = Clipboard::new()
                .map_err(|e| format!("Could not copy image ({first_err}; reconnect: {e})"))?;
            let retry_img = ImageData {
                width: width as usize,
                height: height as usize,
                bytes: Cow::Borrowed(&rgba),
            };
            let res = cb
                .set_image(retry_img)
                .map_err(|e| format!("Could not copy image to clipboard: {e}"));
            if res.is_ok() {
                *guard = Some(cb);
            }
            res
        }
    }
}

/// Opens the native desktop "Open with…" chooser for `path` via `org.freedesktop.portal.OpenURI`
/// (`OpenFile` with `ask: true`), falling back to `xdg-open` if the portal is unavailable.
#[cfg(target_os = "linux")]
pub fn share_file_via_portal(path: &Path) -> Result<(), String> {
    match open_uri_portal_ask(path) {
        Ok(()) => Ok(()),
        Err(portal_err) => {
            tracing::warn!(
                path = %path.display(),
                error = %portal_err,
                "OpenURI portal unavailable; falling back to xdg-open"
            );
            std::process::Command::new("xdg-open")
                .arg(path)
                .spawn()
                .map(|_| ())
                .map_err(|e| format!("Share failed ({portal_err}; xdg-open: {e})"))
        }
    }
}

#[cfg(target_os = "linux")]
fn open_uri_portal_ask(path: &Path) -> Result<(), String> {
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::fd::AsFd;
    use zbus::blocking::Connection;
    use zbus::zvariant::{Fd, Value};

    let file = File::open(path).map_err(|e| format!("Could not open file: {e}"))?;
    let conn = Connection::session().map_err(|e| format!("D-Bus session error: {e}"))?;
    let mut options: HashMap<&str, Value<'_>> = HashMap::new();
    options.insert("ask", Value::from(true));

    conn.call_method(
        Some("org.freedesktop.portal.Desktop"),
        "/org/freedesktop/portal/desktop",
        Some("org.freedesktop.portal.OpenURI"),
        "OpenFile",
        &("", Fd::from(file.as_fd()), options),
    )
    .map(|_| ())
    .map_err(|e| format!("OpenURI portal error: {e}"))
}

#[cfg(all(not(target_os = "linux"), not(target_os = "android")))]
pub fn share_file_via_portal(path: &Path) -> Result<(), String> {
    std::process::Command::new("xdg-open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open file: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rgba_buffer_checks_empty_mismatch_and_valid() {
        assert!(validate_rgba_buffer(0, 10, 0).is_err());
        assert!(validate_rgba_buffer(10, 0, 0).is_err());
        assert!(validate_rgba_buffer(2, 2, 15).is_err());
        assert!(validate_rgba_buffer(2, 2, 16).is_ok());
    }
}
