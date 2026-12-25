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
    use zbus::blocking::Connection;
    use zbus::zvariant::{Fd, Value};

    let portal_res = (|| -> Result<(), String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let conn = Connection::session().map_err(|e| e.to_string())?;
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
        .map_err(|e| e.to_string())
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
