use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// Strongly-typed SQLite primary key for a media asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AssetId(pub i64);

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed ID for a virtual album.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AlbumId(pub String);

impl fmt::Display for AlbumId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for an ML model variant (e.g., `siglip2-base-patch16-naflex-fp16`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelId(pub String);

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Revision tag persisted with every ML output to support automatic stale-row invalidation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RevisionTag(pub String);

impl fmt::Display for RevisionTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    Image,
    Video,
}

impl AssetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "video" => Self::Video,
            _ => Self::Image,
        }
    }
}

/// Extracted technical and EXIF metadata for an image or video.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MediaMetadata {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    /// EXIF orientation tag (1..=8) or video display rotation in degrees normalized to 1..=8.
    pub orientation: Option<u32>,
    /// Capture timestamp in Unix epoch seconds (EXIF DateTimeOriginal/CreateDate or fallback mtime).
    pub captured_at: Option<i64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
}

/// Core asset record stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub id: AssetId,
    pub path: PathBuf,
    pub sha256: String,
    pub kind: AssetKind,
    pub mime_type: String,
    pub size_bytes: u64,
    /// File modification time in Unix epoch milliseconds.
    pub mtime_ms: i64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    pub orientation: Option<u32>,
    pub captured_at: Option<i64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub is_favorite: bool,
    pub is_corrupt: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Album {
    pub id: AlbumId,
    pub name: String,
    pub cover_asset_id: Option<AssetId>,
    pub created_at: i64,
    pub sort_order: i64,
    pub asset_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ScanPhase {
    SourceSync,
    Metadata,
    SearchIndex,
    CategoryClassification,
    OcrIndex,
    FaceIndex,
    FaceCluster,
}

impl ScanPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SourceSync => "SOURCE_SYNC",
            Self::Metadata => "METADATA",
            Self::SearchIndex => "SEARCH_INDEX",
            Self::CategoryClassification => "CATEGORY_CLASSIFICATION",
            Self::OcrIndex => "OCR_INDEX",
            Self::FaceIndex => "FACE_INDEX",
            Self::FaceCluster => "FACE_CLUSTER",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScanStatus {
    Pending,
    Running,
    Done,
    Failed,
    Skipped,
}

impl ScanStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGroup {
    pub sha256: String,
    pub total_bytes: u64,
    pub reclaimable_bytes: u64,
    pub assets: Vec<Asset>,
}
