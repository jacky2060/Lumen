use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipelineKind {
    Embed,
    Face,
    Ocr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefreshScope {
    All,
    Timeline,
    People,
    Categories,
    Albums,
    Duplicates,
    Models,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetSummary {
    pub id: i64,
    pub path: String,
    pub filename: String,
    pub kind_is_video: bool,
    pub mime_type: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub captured_at: Option<i64>,
    pub date_key: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    pub orientation: Option<u32>,
    pub sha256: String,
    pub is_favorite: bool,
    pub is_corrupt: bool,
    /// On-disk cached thumbnail JPEG path if already present, otherwise empty string.
    pub thumb_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThumbRequestDto {
    pub asset_id: i64,
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub is_video: bool,
    pub orientation: Option<u32>,
    pub max_edge: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHitDto {
    pub asset: AssetSummary,
    pub semantic_score: Option<f32>,
    pub channels: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponseDto {
    pub hits: Vec<SearchHitDto>,
    pub search_model_missing: bool,
    pub status_message: String,
    pub verify_active: bool,
    pub verify_gen: u64,
    pub search_gen: u64,
    pub has_more: bool,
    pub next_is_low_relevance: bool,
    pub remaining_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchVerifyProgressEvent {
    pub verify_gen: u64,
    pub done: u32,
    pub total: u32,
    pub matched: u32,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeatmapDto {
    pub grid_h: u32,
    pub grid_w: u32,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonSummary {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub face_count: u32,
    pub is_hidden: bool,
    pub cover_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonMergeSuggestionDto {
    pub first: PersonSummary,
    pub second: PersonSummary,
    pub similarity: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategorySummary {
    pub id: String,
    pub name: String,
    pub prompt_terms: String,
    pub sensitivity: f32,
    pub is_custom: bool,
    pub asset_count: u32,
    pub cover_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlbumSummary {
    pub dir_path: String,
    pub name: String,
    pub asset_count: u32,
    pub cover_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateEntry {
    pub group_index: u32,
    pub group_label: String,
    pub asset: AssetSummary,
    pub detail: String,
    pub is_keeper: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: String,
    pub description: String,
    pub category: String,
    pub revision_tag: String,
    pub size_label: String,
    pub license: String,
    pub is_desktop_heavy: bool,
    pub deprecated: bool,
    pub installed: bool,
    pub is_local_only: bool,
    /// 2=EG2, 3=CLIP, 4=SigLIP2 INT8, 5=ColQwen3.5, 6=EG2 GGUF, 7=ColQwen3.5 GGUF, -1=non-search
    pub engine_index: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarcodeInfo {
    pub format: String,
    pub payload: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewerDetail {
    pub asset: AssetSummary,
    pub meta_label: String,
    pub date_label: String,
    /// Full-res or JPEG-transcoded preview file path for formats Flutter can't decode natively (e.g. JXL/AVIF).
    pub preview_path: String,
    pub needs_decoded_preview: bool,
    pub barcodes: Vec<BarcodeInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanProgressEvent {
    pub active: bool,
    pub phase: String,
    pub done: u32,
    pub total: u32,
    pub progress: f32,
    pub current_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgressEvent {
    pub active: bool,
    pub progress: f32,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryStatsDto {
    pub total_assets: u64,
    pub favorites: u64,
    pub duplicate_groups: u64,
    pub people_count: u64,
    pub category_count: u64,
    pub embedded_count: u64,
    pub total_embeddable: u64,
    pub face_done: u64,
    pub face_total: u64,
    pub ocr_done: u64,
    pub ocr_total: u64,
    pub coverage_text: String,
    pub has_active_embeddings: bool,
    pub active_engine_installed: bool,
    pub face_model_installed: bool,
    pub ocr_model_installed: bool,
    pub d1_model_installed: bool,
    pub auto_paused_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoScanSettingsDto {
    pub run_on_startup: bool,
    pub embed_enabled: bool,
    pub face_enabled: bool,
    pub ocr_enabled: bool,
    pub max_auto_pending: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfigSnapshot {
    pub watched_dirs: Vec<String>,
    pub theme_mode: i32,
    pub active_engine_index: i32,
    pub eg2_mrl_index: i32,
    pub ep_pref_index: i32,
    pub active_face_model: String,
    pub d1_verify_enabled: bool,
    pub d1_threshold: f32,
    pub d1_max_candidates: u32,
    pub colqwen_image_max_tokens: u32,
    pub active_verifier_model: String,
    pub handover_url: String,
    pub handover_secret: String,
    pub handover_hmac: bool,
    pub handover_remote_search: bool,
    pub auto_scan: AutoScanSettingsDto,
    pub auto_paused_summary: String,
    pub thumb_cache_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaStoreEntry {
    pub path: String,
    pub mime_type: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub captured_at: Option<i64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    pub orientation: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoverResultDto {
    pub ok: bool,
    pub message: String,
    /// 0=warning, 1=ok, 2=error
    pub kind: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LumenEvent {
    StatsChanged(LibraryStatsDto),
    ThumbReady { asset_id: i64, path: String },
    ScanProgress(ScanProgressEvent),
    DownloadProgress(DownloadProgressEvent),
    WatcherStatus(String),
    Status(String),
    Toast(String),
    Error(String),
    AutoPausedChanged(String),
    HandoverStatus(HandoverResultDto),
    RefreshNeeded(RefreshScope),
    SearchVerifyProgress(SearchVerifyProgressEvent),
    SearchVerifyHit { verify_gen: u64, hit: SearchHitDto },
}
