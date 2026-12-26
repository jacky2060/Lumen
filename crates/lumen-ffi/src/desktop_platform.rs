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
pub fn share_file(path: &Path) -> Result<String, String> {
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
        return Ok("Opened share dialog".into());
    }
    open_external(path)?;
    Ok("Opened externally".into())
}

#[cfg(not(target_os = "linux"))]
pub fn share_file(path: &Path) -> Result<String, String> {
    open_external(path)?;
    Ok("Opened externally".into())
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
    let existing: Vec<PathBuf> = paths
        .iter()
        .filter(|p| p.exists())
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .collect();
    match existing.as_slice() {
        [] => Err("No existing files selected".into()),
        [single] => share_file(single),
        many => {
            #[cfg(target_os = "linux")]
            {
                use std::io::Write;
                use std::process::{Command, Stdio};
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
                let uri_list = format!("{}\r\n", uris.join("\r\n"));
                // Try native text/uri-list via wl-copy on Wayland before plain-text fallback.
                if std::env::var_os("WAYLAND_DISPLAY").is_some()
                    && let Ok(mut child) = Command::new("wl-copy")
                        .args(["--type", "text/uri-list"])
                        .stdin(Stdio::piped())
                        .spawn()
                    && let Some(mut stdin) = child.stdin.take()
                    && stdin.write_all(uri_list.as_bytes()).is_ok()
                    && child.wait().is_ok_and(|st| st.success())
                {
                    return Ok(format!("Copied {} files to clipboard", many.len()));
                }
                let plain = uris.join("\n");
                let mut guard = CLIPBOARD.lock();
                if guard.is_none() {
                    *guard = Clipboard::new().ok();
                }
                let cb_err = if let Some(cb) = guard.as_mut() {
                    match cb.set_text(&plain) {
                        Ok(()) => {
                            return Ok(format!("Copied {} file URI paths as text", many.len()));
                        }
                        Err(_) => {
                            *guard = None;
                            match Clipboard::new().and_then(|mut c| {
                                let r = c.set_text(&plain);
                                if r.is_ok() {
                                    *guard = Some(c);
                                }
                                r
                            }) {
                                Ok(()) => {
                                    return Ok(format!(
                                        "Copied {} file URI paths as text",
                                        many.len()
                                    ));
                                }
                                Err(e) => e.to_string(),
                            }
                        }
                    }
                } else {
                    "Could not connect to clipboard".into()
                };
                Err(format!(
                    "File manager unavailable ({}); clipboard failed ({cb_err})",
                    show_res.err().unwrap_or_default()
                ))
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

    #[cfg(target_os = "linux")]
    #[test]
    fn path_to_file_uri_percent_encodes_special_and_utf8_bytes() {
        let uri = path_to_file_uri(Path::new("/tmp/a b#1?%.jpg"));
        assert_eq!(uri, "file:///tmp/a%20b%231%3F%25.jpg");

        let cyr = path_to_file_uri(Path::new("/tmp/фото.jpg"));
        assert!(cyr.starts_with("file:///tmp/%D1%84%D0%BE%D1%82%D0%BE.jpg"));
    }

    #[test]
    fn share_files_rejects_all_missing_paths() {
        let res = share_files(&[PathBuf::from("/tmp/definitely-missing-lumen-file.jpg")]);
        assert!(res.is_err());
    }
}
