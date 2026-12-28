use std::path::{Path, PathBuf};
use std::process::Command;

pub fn share_file(path: &Path) -> Result<String, String> {
    let arg = format!("/select,{}", path.display());
    Command::new("explorer")
        .arg(arg)
        .spawn()
        .map(|_| "Revealed file in Explorer".into())
        .map_err(|e| format!("Could not reveal file in Explorer: {e}"))
}

pub fn share_files(many: &[PathBuf]) -> Result<String, String> {
    if let Some(first) = many.first() {
        return share_file(first);
    }
    Err("No files selected".into())
}

pub fn copy_file_to_clipboard(_path: &Path) -> Result<(), String> {
    Err("Video file copy is not implemented on Windows yet".into())
}

pub fn open_external(path: &Path) -> Result<(), String> {
    Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open file externally: {e}"))
}

pub fn open_url(url: &str) -> Result<(), String> {
    Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open URL: {e}"))
}
