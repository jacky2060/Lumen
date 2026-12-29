use chrono::{DateTime, Utc};
use image::DynamicImage;
use lumen_core::{LumenError, MediaMetadata, Result};
use serde_json::Value;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const IMAGE_DECODE_TIMEOUT: Duration = Duration::from_secs(30);
const FRAME_EXTRACT_TIMEOUT: Duration = Duration::from_secs(60);

/// Builds a `Command` for a host external tool (`ffmpeg`, `ffprobe`, `xdg-open`, etc.)
/// without letting an AppImage's bundled `LD_LIBRARY_PATH` hijack the child process's
/// system libraries (e.g. minimal playback-only `libav*.so*` lacking `image2pipe`).
pub fn host_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut cmd = Command::new(program);
    strip_appimage_ld_library_path(&mut cmd);
    cmd
}

fn filter_appimage_ld_path(current: &str, appdir: &str) -> String {
    let prefix = appdir.trim_end_matches('/');
    if prefix.is_empty() {
        return current.to_string();
    }
    current
        .split(':')
        .filter(|seg| {
            let s = seg.trim_end_matches('/');
            !s.is_empty() && s != prefix && !s.starts_with(&format!("{prefix}/"))
        })
        .collect::<Vec<_>>()
        .join(":")
}

fn strip_appimage_ld_library_path(cmd: &mut Command) {
    if let Ok(orig) = std::env::var("LUMEN_ORIG_LD_LIBRARY_PATH") {
        if orig.is_empty() {
            cmd.env_remove("LD_LIBRARY_PATH");
        } else {
            cmd.env("LD_LIBRARY_PATH", orig);
        }
        cmd.env_remove("LUMEN_ORIG_LD_LIBRARY_PATH");
        return;
    }
    if let (Ok(appdir), Ok(cur)) = (std::env::var("APPDIR"), std::env::var("LD_LIBRARY_PATH")) {
        let filtered = filter_appimage_ld_path(&cur, &appdir);
        if filtered.is_empty() {
            cmd.env_remove("LD_LIBRARY_PATH");
        } else if filtered != cur {
            cmd.env("LD_LIBRARY_PATH", filtered);
        }
    }
}

/// Runs an external media command with a hard wall-clock timeout while draining stdout/stderr
/// on background threads to avoid pipe-buffer deadlocks.
pub(crate) fn run_command_with_timeout(
    cmd: &mut Command,
    tool: &'static str,
    timeout: Duration,
) -> Result<Output> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| LumenError::ExternalTool {
        tool,
        message: format!("failed to spawn {tool}: {e}"),
    })?;

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout.take() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr.take() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_thread.join();
                    let _ = err_thread.join();
                    return Err(LumenError::ExternalTool {
                        tool,
                        message: format!("{tool} timed out after {}s", timeout.as_secs()),
                    });
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_thread.join();
                let _ = err_thread.join();
                return Err(LumenError::ExternalTool {
                    tool,
                    message: format!("failed waiting for {tool}: {e}"),
                });
            }
        }
    };

    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Splits concatenated PNG streams emitted by `ffmpeg -f image2pipe -vcodec png -`.
fn split_png_stream(bytes: &[u8]) -> Vec<&[u8]> {
    const SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    let mut frames = Vec::new();
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let Some(rel_start) = bytes[i..].windows(SIG.len()).position(|w| w == SIG) else {
            break;
        };
        let start = i + rel_start;
        let mut pos = start + SIG.len();
        let mut end = None;
        while pos + 8 <= bytes.len() {
            let chunk_len = u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]) as usize;
            let chunk_type = &bytes[pos + 4..pos + 8];
            let next = pos.saturating_add(12).saturating_add(chunk_len);
            if next > bytes.len() {
                break;
            }
            if chunk_type == b"IEND" {
                end = Some(next);
                break;
            }
            pos = next;
        }
        if let Some(e) = end {
            frames.push(&bytes[start..e]);
            i = e;
        } else {
            break;
        }
    }
    frames
}

/// Probes video dimensions, duration, display rotation, and creation timestamp
/// (Android `MediaHooks` when registered, otherwise `ffprobe`).
pub fn probe_video(path: &Path) -> Result<MediaMetadata> {
    if let Some(res) = crate::hooks::media_hooks().and_then(|h| h.probe_video(path)) {
        return res;
    }
    let mut cmd = host_command("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
    ])
    .arg(path);
    let output = run_command_with_timeout(&mut cmd, "ffprobe", PROBE_TIMEOUT)?;

    if !output.status.success() {
        return Err(LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!(
                "ffprobe failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }

    let json: Value = serde_json::from_slice(&output.stdout).map_err(|e| {
        LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!("invalid ffprobe JSON: {e}"),
        }
    })?;

    let mut meta = MediaMetadata::default();

    if let Some(stream) = json
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
    {
        let mut w = stream.get("width").and_then(|v| v.as_u64()).map(|v| v as u32);
        let mut h = stream
            .get("height")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

        let rotation = extract_rotation(stream).unwrap_or(0);
        let normalized_rot = rotation.rem_euclid(360);
        if normalized_rot == 90 || normalized_rot == 270 {
            std::mem::swap(&mut w, &mut h);
        }
        meta.width = w;
        meta.height = h;
        meta.orientation = Some(1);

        if let Some(dur_s) = stream
            .get("duration")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
        {
            if dur_s.is_finite() && dur_s >= 0.0 {
                meta.duration_ms = Some((dur_s * 1000.0).round() as u64);
            }
        }
    }

    if let Some(format) = json.get("format") {
        if meta.duration_ms.is_none() {
            if let Some(dur_s) = format
                .get("duration")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f64>().ok())
            {
                if dur_s.is_finite() && dur_s >= 0.0 {
                    meta.duration_ms = Some((dur_s * 1000.0).round() as u64);
                }
            }
        }
        if let Some(ct) = format
            .get("tags")
            .and_then(|t| t.get("creation_time"))
            .and_then(|v| v.as_str())
        {
            if let Ok(dt) = DateTime::parse_from_rfc3339(ct) {
                meta.captured_at = Some(dt.with_timezone(&Utc).timestamp());
            }
        }
    }

    Ok(meta)
}

fn extract_rotation(stream: &Value) -> Option<i64> {
    if let Some(rot) = stream
        .get("tags")
        .and_then(|t| t.get("rotate"))
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<i64>().ok())
    {
        return Some(rot);
    }
    if let Some(side_data) = stream.get("side_data_list").and_then(|v| v.as_array()) {
        for entry in side_data {
            if let Some(rot) = entry.get("rotation").and_then(|v| v.as_i64()) {
                return Some(rot);
            }
        }
    }
    None
}

/// Extracts a single poster frame scaled within `max_edge`
/// (Android `MediaHooks` when registered, otherwise `ffmpeg`).
pub fn extract_video_poster(path: &Path, max_edge: u32) -> Result<DynamicImage> {
    if let Some(res) = crate::hooks::media_hooks().and_then(|h| h.extract_video_poster(path, max_edge))
    {
        return res;
    }
    let filter = format!(
        "scale=w='if(gte(iw,ih),min(iw,{max_edge}),-2)':h='if(gte(iw,ih),-2,min(ih,{max_edge}))'"
    );
    let mut cmd = host_command("ffmpeg");
    cmd.args(["-v", "error", "-ss", "0.5", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &filter,
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]);
    let output = run_command_with_timeout(&mut cmd, "ffmpeg", IMAGE_DECODE_TIMEOUT)?;

    // Retry at t=0 for very short clips (< 0.5s).
    let bytes = if output.status.success() && !output.stdout.is_empty() {
        output.stdout
    } else {
        let mut retry_cmd = host_command("ffmpeg");
        retry_cmd
            .args(["-v", "error", "-i"])
            .arg(path)
            .args([
                "-frames:v",
                "1",
                "-vf",
                &filter,
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]);
        let retry = run_command_with_timeout(&mut retry_cmd, "ffmpeg", IMAGE_DECODE_TIMEOUT)?;
        if !retry.status.success() || retry.stdout.is_empty() {
            return Err(LumenError::MediaDecode {
                path: path.to_path_buf(),
                message: format!(
                    "ffmpeg poster extraction failed: {}",
                    String::from_utf8_lossy(&retry.stderr).trim()
                ),
            });
        }
        retry.stdout
    };

    image::load_from_memory_with_format(&bytes, image::ImageFormat::Png).map_err(|e| {
        LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!("invalid poster PNG: {e}"),
        }
    })
}

/// Samples up to `max_frames` uniformly in a single `ffmpeg` invocation (rotated & scaled <= `max_edge`).
pub fn extract_video_frames(
    path: &Path,
    duration_ms: Option<u64>,
    max_frames: usize,
    max_edge: u32,
) -> Result<Vec<DynamicImage>> {
    if max_frames == 0 {
        return Ok(Vec::new());
    }
    if let Some(res) = crate::hooks::media_hooks()
        .and_then(|h| h.extract_video_frames(path, duration_ms, max_frames, max_edge))
    {
        return res;
    }
    let dur_s = (duration_ms.unwrap_or(1000) as f64 / 1000.0).max(0.1);
    let count = max_frames.max(1);
    let fps = (count as f64 / dur_s).clamp(0.05, 1.0);
    let filter = format!(
        "fps={fps:.4},scale=w='if(gte(iw,ih),min(iw,{max_edge}),-2)':h='if(gte(iw,ih),-2,min(ih,{max_edge}))'"
    );
    let max_str = count.to_string();

    let mut cmd = host_command("ffmpeg");
    cmd.args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &filter,
            "-frames:v",
            &max_str,
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]);
    let output = run_command_with_timeout(&mut cmd, "ffmpeg", FRAME_EXTRACT_TIMEOUT)?;

    let mut frames = Vec::new();
    if !output.stdout.is_empty() {
        for chunk in split_png_stream(&output.stdout).into_iter().take(count) {
            if let Ok(img) = image::load_from_memory_with_format(chunk, image::ImageFormat::Png) {
                frames.push(img);
            }
        }
    }

    let mut poster_err = None;
    if frames.is_empty() {
        // Fallback for ultra-short clips where the fps filter emits 0 frames.
        match extract_video_poster(path, max_edge) {
            Ok(poster) => frames.push(poster),
            Err(e) => poster_err = Some(e),
        }
    }
    if frames.is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if !stderr.is_empty() || !output.status.success() {
            let detail = if !stderr.is_empty() {
                stderr
            } else {
                format!("exit status {}", output.status)
            };
            return Err(LumenError::MediaDecode {
                path: path.to_path_buf(),
                message: format!("ffmpeg frame extraction failed: {detail}"),
            });
        }
        if let Some(err) = poster_err {
            return Err(err);
        }
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_video_frames_terminates_on_unreadable_video() {
        let res = extract_video_frames(
            Path::new("/nonexistent/lumen_missing_video.mp4"),
            Some(60_000),
            5,
            256,
        );
        match res {
            Ok(frames) => assert!(frames.is_empty()),
            Err(LumenError::MediaDecode { .. })
            | Err(LumenError::ExternalTool { tool: "ffmpeg", .. }) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn filter_appimage_ld_path_removes_only_mount_entries() {
        let cur = "/tmp/.mount_lumen.AbC/usr/bin/lib:/tmp/.mount_lumen.AbC/usr/lib:/opt/custom/lib:/tmp/.mount_lumen.AbC";
        let got = filter_appimage_ld_path(cur, "/tmp/.mount_lumen.AbC");
        assert_eq!(got, "/opt/custom/lib");
        assert_eq!(
            filter_appimage_ld_path("/tmp/.mount_lumen.AbC/usr/bin/lib", "/tmp/.mount_lumen.AbC"),
            ""
        );
    }

    #[test]
    fn split_png_stream_extracts_concatenated_pngs() {
        let mut buf = Vec::new();
        let img = DynamicImage::new_rgb8(2, 2);
        let mut one = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut one), image::ImageFormat::Png)
            .unwrap();
        buf.extend_from_slice(&one);
        buf.extend_from_slice(&one);
        let parts = split_png_stream(&buf);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], one.as_slice());
        assert_eq!(parts[1], one.as_slice());
    }

    #[cfg(unix)]
    #[test]
    fn run_command_with_timeout_kills_hanging_process() {
        let mut cmd = Command::new("sleep");
        cmd.arg("10");
        let err = run_command_with_timeout(&mut cmd, "sleep", Duration::from_millis(100))
            .unwrap_err();
        assert!(matches!(err, LumenError::ExternalTool { .. }));
    }
}
