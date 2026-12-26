use arboard::{Clipboard, ImageData};
use parking_lot::Mutex;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

static CLIPBOARD: Mutex<Option<Clipboard>> = Mutex::new(None);

pub fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Select Media Folder")
        .pick_folder()
}

pub fn copy_image_to_clipboard(path: &Path) -> Result<(), String> {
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

#[cfg(target_os = "linux")]
pub fn share_file(path: &Path) -> Result<(), String> {
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::fd::AsFd;
    use zbus::wire::Fd;
    use zbus::{Connection, Variant};

    let portal_res = (|| -> Result<(), String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        zbus::block_on(async {
            let conn = Connection::session().await.map_err(|e| e.to_string())?;
            let mut options: HashMap<&str, Variant<'_>> = HashMap::new();
            options.insert("ask", Variant::from(true));
            conn.call_method(
                Some("org.freedesktop.portal.Desktop"),
                "/org/freedesktop/portal/desktop",
                Some("org.freedesktop.portal.OpenURI"),
                "OpenFile",
                &("", Fd::from(file.as_fd()), options),
            )
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
        })
    })();
    if portal_res.is_ok() {
        return Ok(());
    }
    open_external(path)
}

#[cfg(not(target_os = "linux"))]
pub fn share_file(path: &Path) -> Result<(), String> {
    open_external(path)
}

#[cfg(target_os = "linux")]
fn path_to_file_uri(path: &Path) -> String {
    use std::fmt::Write as _;
    use std::os::unix::ffi::OsStrExt;
    let mut out = String::from("file://");
    for &b in path.as_os_str().as_bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
        if safe {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

pub fn share_files(paths: &[PathBuf]) -> Result<String, String> {
    match paths {
        [] => Err("No files selected".into()),
        [single] => {
            share_file(single)?;
            Ok("Opened share dialog".into())
        }
        many => {
            #[cfg(target_os = "linux")]
            {
                use zbus::Connection;
                let uris: Vec<String> = many.iter().map(|p| path_to_file_uri(p)).collect();
                let show_res = zbus::block_on(async {
                    let conn = Connection::session().await.map_err(|e| e.to_string())?;
                    conn.call_method(
                        Some("org.freedesktop.FileManager1"),
                        "/org/freedesktop/FileManager1",
                        Some("org.freedesktop.FileManager1"),
                        "ShowItems",
                        &(uris.as_slice(), ""),
                    )
                    .await
                    .map(|_| ())
                    .map_err(|e| e.to_string())
                });
                if show_res.is_ok() {
                    return Ok(format!("Revealed {} items in file manager", many.len()));
                }
                // Fallback: copy file URI list to clipboard so the user can paste them directly.
                let uri_text = uris.join("\n");
                let mut guard = CLIPBOARD.lock();
                if guard.is_none() {
                    *guard = Clipboard::new().ok();
                }
                if let Some(cb) = guard.as_mut()
                    && cb.set_text(uri_text).is_ok()
                {
                    return Ok(format!("Copied {} file URIs to clipboard", many.len()));
                }
                Err(show_res
                    .err()
                    .unwrap_or_else(|| "Could not share multiple files on desktop".into()))
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = many;
                Err("Multi-file share is not supported on this platform".into())
            }
        }
    }
}

pub fn open_external(path: &Path) -> Result<(), String> {
    std::process::Command::new("xdg-open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open file externally: {e}"))
}

pub fn trash_file(path: &Path) -> Result<(), String> {
    lumen_media::trash_file(path).map_err(|e| e.to_string())
}

pub fn trash_files(paths: &[PathBuf]) -> Result<(), String> {
    lumen_media::trash_files(paths).map_err(|e| e.to_string())
}
