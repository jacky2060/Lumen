use image::DynamicImage;
use lumen_core::{MediaMetadata, Result};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Optional platform-provided hooks for operations that rely on OS APIs on Android
/// (`MediaMetadataRetriever` for video, `ImageDecoder` for HEIC/RAW) instead of `ffmpeg`/`ffprobe`.
pub trait MediaHooks: Send + Sync {
    fn probe_video(&self, _path: &Path) -> Option<Result<MediaMetadata>> {
        None
    }

    fn extract_video_poster(&self, _path: &Path, _max_edge: u32) -> Option<Result<DynamicImage>> {
        None
    }

    fn extract_video_frames(
        &self,
        _path: &Path,
        _duration_ms: Option<u64>,
        _max_frames: usize,
        _max_edge: u32,
    ) -> Option<Result<Vec<DynamicImage>>> {
        None
    }

    fn decode_image_fallback(&self, _path: &Path) -> Option<Result<DynamicImage>> {
        None
    }

    /// Optional fast OS-cached thumbnail loader (e.g. Android `ContentResolver.loadThumbnail`).
    fn load_os_thumbnail(&self, _path: &Path, _max_edge: u32) -> Option<DynamicImage> {
        None
    }
}

static HOOKS: OnceLock<Arc<dyn MediaHooks>> = OnceLock::new();

/// Registers platform media hooks once during app startup (e.g., from `android_main`).
pub fn set_media_hooks(hooks: Arc<dyn MediaHooks>) {
    let _ = HOOKS.set(hooks);
}

pub(crate) fn media_hooks() -> Option<&'static dyn MediaHooks> {
    HOOKS.get().map(|h| h.as_ref())
}

/// Requests a fast OS-cached thumbnail when a platform hook is registered.
pub fn load_os_thumbnail(path: &Path, max_edge: u32) -> Option<DynamicImage> {
    media_hooks().and_then(|h| h.load_os_thumbnail(path, max_edge))
}
