use std::path::{Path, PathBuf};
use std::process::Command;

pub fn share_file(path: &Path) -> Result<String, String> {
    Command::new("open")
        .arg("-R")
        .arg(path)
        .spawn()
        .map(|_| "Revealed file in Finder".into())
        .map_err(|e| format!("Could not reveal file in Finder: {e}"))
}

pub fn share_files(many: &[PathBuf]) -> Result<String, String> {
    let mut cmd = Command::new("open");
    cmd.arg("-R");
    for p in many {
        cmd.arg(p);
    }
    cmd.spawn()
        .map(|_| format!("Revealed {} items in Finder", many.len()))
        .map_err(|e| format!("Could not reveal files in Finder: {e}"))
}

pub fn copy_file_to_clipboard(_path: &Path) -> Result<(), String> {
    Err("Video file copy is not implemented on macOS yet".into())
}

pub fn open_external(path: &Path) -> Result<(), String> {
    Command::new("open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open file externally: {e}"))
}

pub fn open_url(url: &str) -> Result<(), String> {
    Command::new("open")
        .arg(url)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open URL: {e}"))
}
