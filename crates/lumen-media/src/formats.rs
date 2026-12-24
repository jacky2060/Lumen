use lumen_core::AssetKind;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaFormat {
    pub kind: AssetKind,
    pub mime_type: &'static str,
    pub ext: &'static str,
}

pub fn classify_path(path: &Path) -> Option<MediaFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let (kind, mime_type, canonical_ext) = match ext.as_str() {
        "jpg" | "jpeg" | "jpe" => (AssetKind::Image, "image/jpeg", "jpg"),
        "png" => (AssetKind::Image, "image/png", "png"),
        "webp" => (AssetKind::Image, "image/webp", "webp"),
        "tif" | "tiff" => (AssetKind::Image, "image/tiff", "tiff"),
        "gif" => (AssetKind::Image, "image/gif", "gif"),
        "bmp" => (AssetKind::Image, "image/bmp", "bmp"),
        "ico" => (AssetKind::Image, "image/x-icon", "ico"),
        "pnm" | "pgm" | "ppm" | "pbm" => (AssetKind::Image, "image/x-portable-anymap", "pnm"),
        "avif" => (AssetKind::Image, "image/avif", "avif"),
        "jxl" => (AssetKind::Image, "image/jxl", "jxl"),
        "heic" | "heif" => (AssetKind::Image, "image/heif", "heic"),
        "dng" => (AssetKind::Image, "image/x-adobe-dng", "dng"),
        "cr2" | "cr3" => (AssetKind::Image, "image/x-canon-cr2", "cr2"),
        "nef" => (AssetKind::Image, "image/x-nikon-nef", "nef"),
        "arw" => (AssetKind::Image, "image/x-sony-arw", "arw"),
        "raf" => (AssetKind::Image, "image/x-fuji-raf", "raf"),
        "orf" => (AssetKind::Image, "image/x-olympus-orf", "orf"),
        "rw2" => (AssetKind::Image, "image/x-panasonic-rw2", "rw2"),
        "mp4" | "m4v" => (AssetKind::Video, "video/mp4", "mp4"),
        "mov" => (AssetKind::Video, "video/quicktime", "mov"),
        "mkv" => (AssetKind::Video, "video/x-matroska", "mkv"),
        "webm" => (AssetKind::Video, "video/webm", "webm"),
        "avi" => (AssetKind::Video, "video/x-msvideo", "avi"),
        "3gp" => (AssetKind::Video, "video/3gpp", "3gp"),
        "mts" | "m2ts" => (AssetKind::Video, "video/mp2t", "mts"),
        _ => return None,
    };

    Some(MediaFormat {
        kind,
        mime_type,
        ext: canonical_ext,
    })
}

pub fn is_supported_extension(path: &Path) -> bool {
    classify_path(path).is_some()
}
