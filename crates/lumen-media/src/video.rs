use chrono::{DateTime, Utc};
use image::DynamicImage;
use lumen_core::{LumenError, MediaMetadata, Result};
use serde_json::Value;
use std::path::Path;
use std::process::Command;

/// Probes video dimensions, duration, display rotation, and creation timestamp
/// (Android `MediaHooks` when registered, otherwise `ffprobe`).
pub fn probe_video(path: &Path) -> Result<MediaMetadata> {
    if let Some(res) = crate::hooks::media_hooks().and_then(|h| h.probe_video(path)) {
        return res;
    }
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-select_streams",
            "v:0",
        ])
        .arg(path)
        .output()
        .map_err(|e| LumenError::ExternalTool {
            tool: "ffprobe",
            message: format!("failed to spawn ffprobe: {e}"),
        })?;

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
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", "0.5", "-i"])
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
        ])
        .output()
        .map_err(|e| LumenError::ExternalTool {
            tool: "ffmpeg",
            message: format!("failed to spawn ffmpeg: {e}"),
        })?;

    // Retry at t=0 for very short clips (< 0.5s).
    let bytes = if output.status.success() && !output.stdout.is_empty() {
        output.stdout
    } else {
        let retry = Command::new("ffmpeg")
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
            ])
            .output()
            .map_err(|e| LumenError::ExternalTool {
                tool: "ffmpeg",
                message: format!("failed to spawn ffmpeg retry: {e}"),
            })?;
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

/// Samples up to `max_frames` uniformly at ~1 fps (rotated & scaled <= `max_edge`).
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
    let dur_s = duration_ms.unwrap_or(1000) as f64 / 1000.0;
    let count = max_frames.max(1);
    let step = if dur_s <= 1.0 || count == 1 {
        dur_s.max(0.0)
    } else {
        (dur_s / count as f64).max(1.0)
    };

    let mut frames = Vec::new();
    let filter = format!(
        "scale=w='if(gte(iw,ih),min(iw,{max_edge}),-2)':h='if(gte(iw,ih),-2,min(ih,{max_edge}))'"
    );

    let mut t = 0.0f64;
    let mut attempts = 0usize;
    let max_attempts = max_frames.max(1);
    let mut consecutive_misses = 0usize;
    while frames.len() < max_frames && attempts < max_attempts && (attempts == 0 || t < dur_s) {
        attempts += 1;
        let ts = format!("{t:.3}");
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-ss", &ts, "-i"])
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
            ])
            .output()
            .map_err(|e| LumenError::ExternalTool {
                tool: "ffmpeg",
                message: format!("failed to spawn ffmpeg: {e}"),
            })?;

        if output.status.success() && !output.stdout.is_empty() {
            if let Ok(img) = image::load_from_memory_with_format(&output.stdout, image::ImageFormat::Png)
            {
                frames.push(img);
                consecutive_misses = 0;
            } else {
                consecutive_misses += 1;
            }
        } else {
            consecutive_misses += 1;
        }
        if consecutive_misses >= 2 || step <= 0.0 {
            break;
        }
        t += step;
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
            Err(LumenError::ExternalTool { tool: "ffmpeg", .. }) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
}
