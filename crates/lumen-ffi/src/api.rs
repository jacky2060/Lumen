use crate::frb_generated::StreamSink;
use lumen_core::{LumenConfig, LumenPaths};
use lumen_service::{
    AlbumSummary, AppConfigSnapshot, AssetSummary, AutoScanSettingsDto, BarcodeInfo,
    CategorySummary, DownloadProgressEvent, DuplicateEntry, HandoverResultDto, HeatmapDto,
    LibraryStatsDto, LumenEvent, LumenService, MediaStoreEntry, ModelInfo,
    PersonMergeSuggestionDto, PersonSummary, PipelineKind, RefreshScope, ScanProgressEvent,
    SearchHitDto, SearchResponseDto, SearchVerifyProgressEvent, ThumbRequestDto, ViewerDetail,
};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

static SERVICE: OnceLock<Mutex<Option<Arc<LumenService>>>> = OnceLock::new();

fn service_slot() -> &'static Mutex<Option<Arc<LumenService>>> {
    SERVICE.get_or_init(|| Mutex::new(None))
}

fn svc() -> Result<Arc<LumenService>, String> {
    service_slot()
        .lock()
        .clone()
        .ok_or_else(|| "LumenService is not initialized".into())
}

// ---------- FRB-friendly mirror DTOs ----------

#[derive(Debug, Clone, Copy)]
pub enum FrbPipelineKind {
    Embed,
    Face,
    Ocr,
}

#[derive(Debug, Clone, Copy)]
pub enum FrbRefreshScope {
    All,
    Timeline,
    People,
    Categories,
    Albums,
    Duplicates,
    Models,
}

#[derive(Debug, Clone)]
pub struct FrbAsset {
    pub id: i64,
    pub path: String,
    pub filename: String,
    pub is_video: bool,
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
    pub thumb_path: String,
}

#[derive(Debug, Clone)]
pub struct FrbThumbRequest {
    pub asset_id: i64,
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub is_video: bool,
    pub orientation: Option<u32>,
    pub max_edge: u32,
}

#[derive(Debug, Clone)]
pub struct FrbSearchHit {
    pub asset: FrbAsset,
    pub semantic_score: Option<f32>,
    pub channels: String,
}

#[derive(Debug, Clone)]
pub struct FrbSearchResponse {
    pub hits: Vec<FrbSearchHit>,
    pub search_model_missing: bool,
    pub status_message: String,
    pub verify_active: bool,
    pub verify_gen: u64,
    pub search_gen: u64,
    pub has_more: bool,
    pub next_is_low_relevance: bool,
    pub remaining_count: u32,
}

#[derive(Debug, Clone)]
pub struct FrbSearchVerifyProgress {
    pub verify_gen: u64,
    pub done: u32,
    pub total: u32,
    pub matched: u32,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct FrbHeatmap {
    pub grid_h: u32,
    pub grid_w: u32,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct FrbPerson {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub face_count: u32,
    pub is_hidden: bool,
    pub cover_path: String,
}

#[derive(Debug, Clone)]
pub struct FrbPersonMergeSuggestion {
    pub first: FrbPerson,
    pub second: FrbPerson,
    pub similarity: f32,
}

#[derive(Debug, Clone)]
pub struct FrbCategory {
    pub id: String,
    pub name: String,
    pub prompt_terms: String,
    pub sensitivity: f32,
    pub is_custom: bool,
    pub asset_count: u32,
    pub cover_path: String,
}

#[derive(Debug, Clone)]
pub struct FrbAlbum {
    pub dir_path: String,
    pub name: String,
    pub asset_count: u32,
    pub cover_path: String,
}

#[derive(Debug, Clone)]
pub struct FrbDuplicateEntry {
    pub group_index: u32,
    pub group_label: String,
    pub asset: FrbAsset,
    pub detail: String,
    pub is_keeper: bool,
}

#[derive(Debug, Clone)]
pub struct FrbModelInfo {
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
    pub engine_index: i32,
}

#[derive(Debug, Clone)]
pub struct FrbBarcode {
    pub format: String,
    pub payload: String,
}

#[derive(Debug, Clone)]
pub struct FrbViewerDetail {
    pub asset: FrbAsset,
    pub meta_label: String,
    pub date_label: String,
    pub preview_path: String,
    pub needs_decoded_preview: bool,
    pub barcodes: Vec<FrbBarcode>,
}

#[derive(Debug, Clone)]
pub struct FrbScanProgress {
    pub active: bool,
    pub phase: String,
    pub done: u32,
    pub total: u32,
    pub progress: f32,
    pub current_file: String,
}

#[derive(Debug, Clone)]
pub struct FrbDownloadProgress {
    pub active: bool,
    pub progress: f32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct FrbLibraryStats {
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

#[derive(Debug, Clone)]
pub struct FrbAutoScanSettings {
    pub run_on_startup: bool,
    pub embed_enabled: bool,
    pub face_enabled: bool,
    pub ocr_enabled: bool,
    pub max_auto_pending: u32,
}

#[derive(Debug, Clone)]
pub struct FrbConfigSnapshot {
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
    pub auto_scan: FrbAutoScanSettings,
    pub auto_paused_summary: String,
    pub thumb_cache_dir: String,
}

#[derive(Debug, Clone)]
pub struct FrbMediaStoreEntry {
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

#[derive(Debug, Clone)]
pub struct FrbHandoverResult {
    pub ok: bool,
    pub message: String,
    pub kind: i32,
}

#[derive(Debug, Clone)]
pub enum FrbEvent {
    StatsChanged(FrbLibraryStats),
    ThumbReady { asset_id: i64, path: String },
    ScanProgress(FrbScanProgress),
    DownloadProgress(FrbDownloadProgress),
    WatcherStatus(String),
    Status(String),
    Toast(String),
    Error(String),
    AutoPausedChanged(String),
    HandoverStatus(FrbHandoverResult),
    RefreshNeeded(FrbRefreshScope),
    SearchVerifyProgress(FrbSearchVerifyProgress),
    SearchVerifyHit { verify_gen: u64, hit: FrbSearchHit },
}

// ---------- Conversions ----------

impl From<AssetSummary> for FrbAsset {
    fn from(a: AssetSummary) -> Self {
        Self {
            id: a.id,
            path: a.path,
            filename: a.filename,
            is_video: a.kind_is_video,
            mime_type: a.mime_type,
            size_bytes: a.size_bytes,
            mtime_ms: a.mtime_ms,
            captured_at: a.captured_at,
            date_key: a.date_key,
            width: a.width,
            height: a.height,
            duration_ms: a.duration_ms,
            orientation: a.orientation,
            sha256: a.sha256,
            is_favorite: a.is_favorite,
            is_corrupt: a.is_corrupt,
            thumb_path: a.thumb_path,
        }
    }
}

impl From<SearchHitDto> for FrbSearchHit {
    fn from(h: SearchHitDto) -> Self {
        Self {
            asset: h.asset.into(),
            semantic_score: h.semantic_score,
            channels: h.channels,
        }
    }
}

impl From<SearchResponseDto> for FrbSearchResponse {
    fn from(r: SearchResponseDto) -> Self {
        Self {
            hits: r.hits.into_iter().map(Into::into).collect(),
            search_model_missing: r.search_model_missing,
            status_message: r.status_message,
            verify_active: r.verify_active,
            verify_gen: r.verify_gen,
            search_gen: r.search_gen,
            has_more: r.has_more,
            next_is_low_relevance: r.next_is_low_relevance,
            remaining_count: r.remaining_count,
        }
    }
}

impl From<SearchVerifyProgressEvent> for FrbSearchVerifyProgress {
    fn from(e: SearchVerifyProgressEvent) -> Self {
        Self {
            verify_gen: e.verify_gen,
            done: e.done,
            total: e.total,
            matched: e.matched,
            active: e.active,
        }
    }
}

impl From<HeatmapDto> for FrbHeatmap {
    fn from(h: HeatmapDto) -> Self {
        Self {
            grid_h: h.grid_h,
            grid_w: h.grid_w,
            values: h.values,
        }
    }
}

impl From<PersonSummary> for FrbPerson {
    fn from(p: PersonSummary) -> Self {
        Self {
            id: p.id,
            name: p.name,
            subtitle: p.subtitle,
            face_count: p.face_count,
            is_hidden: p.is_hidden,
            cover_path: p.cover_path,
        }
    }
}

impl From<PersonMergeSuggestionDto> for FrbPersonMergeSuggestion {
    fn from(s: PersonMergeSuggestionDto) -> Self {
        Self {
            first: s.first.into(),
            second: s.second.into(),
            similarity: s.similarity,
        }
    }
}

impl From<CategorySummary> for FrbCategory {
    fn from(c: CategorySummary) -> Self {
        Self {
            id: c.id,
            name: c.name,
            prompt_terms: c.prompt_terms,
            sensitivity: c.sensitivity,
            is_custom: c.is_custom,
            asset_count: c.asset_count,
            cover_path: c.cover_path,
        }
    }
}

impl From<AlbumSummary> for FrbAlbum {
    fn from(a: AlbumSummary) -> Self {
        Self {
            dir_path: a.dir_path,
            name: a.name,
            asset_count: a.asset_count,
            cover_path: a.cover_path,
        }
    }
}

impl From<DuplicateEntry> for FrbDuplicateEntry {
    fn from(d: DuplicateEntry) -> Self {
        Self {
            group_index: d.group_index,
            group_label: d.group_label,
            asset: d.asset.into(),
            detail: d.detail,
            is_keeper: d.is_keeper,
        }
    }
}

impl From<ModelInfo> for FrbModelInfo {
    fn from(m: ModelInfo) -> Self {
        Self {
            id: m.id,
            display_name: m.display_name,
            description: m.description,
            category: m.category,
            revision_tag: m.revision_tag,
            size_label: m.size_label,
            license: m.license,
            is_desktop_heavy: m.is_desktop_heavy,
            deprecated: m.deprecated,
            installed: m.installed,
            is_local_only: m.is_local_only,
            engine_index: m.engine_index,
        }
    }
}

impl From<BarcodeInfo> for FrbBarcode {
    fn from(b: BarcodeInfo) -> Self {
        Self {
            format: b.format,
            payload: b.payload,
        }
    }
}

impl From<ViewerDetail> for FrbViewerDetail {
    fn from(v: ViewerDetail) -> Self {
        Self {
            asset: v.asset.into(),
            meta_label: v.meta_label,
            date_label: v.date_label,
            preview_path: v.preview_path,
            needs_decoded_preview: v.needs_decoded_preview,
            barcodes: v.barcodes.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<ScanProgressEvent> for FrbScanProgress {
    fn from(e: ScanProgressEvent) -> Self {
        Self {
            active: e.active,
            phase: e.phase,
            done: e.done,
            total: e.total,
            progress: e.progress,
            current_file: e.current_file,
        }
    }
}

impl From<DownloadProgressEvent> for FrbDownloadProgress {
    fn from(e: DownloadProgressEvent) -> Self {
        Self {
            active: e.active,
            progress: e.progress,
            label: e.label,
        }
    }
}

impl From<LibraryStatsDto> for FrbLibraryStats {
    fn from(s: LibraryStatsDto) -> Self {
        Self {
            total_assets: s.total_assets,
            favorites: s.favorites,
            duplicate_groups: s.duplicate_groups,
            people_count: s.people_count,
            category_count: s.category_count,
            embedded_count: s.embedded_count,
            total_embeddable: s.total_embeddable,
            face_done: s.face_done,
            face_total: s.face_total,
            ocr_done: s.ocr_done,
            ocr_total: s.ocr_total,
            coverage_text: s.coverage_text,
            has_active_embeddings: s.has_active_embeddings,
            active_engine_installed: s.active_engine_installed,
            face_model_installed: s.face_model_installed,
            ocr_model_installed: s.ocr_model_installed,
            d1_model_installed: s.d1_model_installed,
            auto_paused_summary: s.auto_paused_summary,
        }
    }
}

impl From<HandoverResultDto> for FrbHandoverResult {
    fn from(h: HandoverResultDto) -> Self {
        Self {
            ok: h.ok,
            message: h.message,
            kind: h.kind,
        }
    }
}

impl From<AppConfigSnapshot> for FrbConfigSnapshot {
    fn from(c: AppConfigSnapshot) -> Self {
        Self {
            watched_dirs: c.watched_dirs,
            theme_mode: c.theme_mode,
            active_engine_index: c.active_engine_index,
            eg2_mrl_index: c.eg2_mrl_index,
            ep_pref_index: c.ep_pref_index,
            active_face_model: c.active_face_model,
            d1_verify_enabled: c.d1_verify_enabled,
            d1_threshold: c.d1_threshold,
            d1_max_candidates: c.d1_max_candidates,
            colqwen_image_max_tokens: c.colqwen_image_max_tokens,
            active_verifier_model: c.active_verifier_model,
            handover_url: c.handover_url,
            handover_secret: c.handover_secret,
            handover_hmac: c.handover_hmac,
            handover_remote_search: c.handover_remote_search,
            auto_scan: FrbAutoScanSettings {
                run_on_startup: c.auto_scan.run_on_startup,
                embed_enabled: c.auto_scan.embed_enabled,
                face_enabled: c.auto_scan.face_enabled,
                ocr_enabled: c.auto_scan.ocr_enabled,
                max_auto_pending: c.auto_scan.max_auto_pending,
            },
            auto_paused_summary: c.auto_paused_summary,
            thumb_cache_dir: c.thumb_cache_dir,
        }
    }
}

impl From<RefreshScope> for FrbRefreshScope {
    fn from(s: RefreshScope) -> Self {
        match s {
            RefreshScope::All => Self::All,
            RefreshScope::Timeline => Self::Timeline,
            RefreshScope::People => Self::People,
            RefreshScope::Categories => Self::Categories,
            RefreshScope::Albums => Self::Albums,
            RefreshScope::Duplicates => Self::Duplicates,
            RefreshScope::Models => Self::Models,
        }
    }
}

impl From<LumenEvent> for FrbEvent {
    fn from(e: LumenEvent) -> Self {
        match e {
            LumenEvent::StatsChanged(s) => Self::StatsChanged(s.into()),
            LumenEvent::ThumbReady { asset_id, path } => Self::ThumbReady { asset_id, path },
            LumenEvent::ScanProgress(p) => Self::ScanProgress(p.into()),
            LumenEvent::DownloadProgress(d) => Self::DownloadProgress(d.into()),
            LumenEvent::WatcherStatus(s) => Self::WatcherStatus(s),
            LumenEvent::Status(s) => Self::Status(s),
            LumenEvent::Toast(s) => Self::Toast(s),
            LumenEvent::Error(s) => Self::Error(s),
            LumenEvent::AutoPausedChanged(s) => Self::AutoPausedChanged(s),
            LumenEvent::HandoverStatus(h) => Self::HandoverStatus(h.into()),
            LumenEvent::RefreshNeeded(r) => Self::RefreshNeeded(r.into()),
            LumenEvent::SearchVerifyProgress(p) => Self::SearchVerifyProgress(p.into()),
            LumenEvent::SearchVerifyHit { verify_gen, hit } => Self::SearchVerifyHit {
                verify_gen,
                hit: hit.into(),
            },
        }
    }
}

// ---------- Public FRB API ----------

/// Initializes LumenService reusing existing XDG paths on Linux or internal app storage on Android.
pub fn init_service(
    data_dir: Option<String>,
    cache_dir: Option<String>,
    config_file: Option<String>,
) -> Result<FrbConfigSnapshot, String> {
    let paths = if let (Some(d), Some(c), Some(cf)) = (data_dir, cache_dir, config_file) {
        let data_p = PathBuf::from(d);
        let cache_p = PathBuf::from(c);
        let cfg_p = PathBuf::from(cf);
        if let Some(parent) = cfg_p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::create_dir_all(&data_p);
        let _ = std::fs::create_dir_all(&cache_p);
        (data_p.join("lumen.db"), cache_p, cfg_p)
    } else {
        #[cfg(not(target_os = "android"))]
        {
            let p = LumenPaths::xdg().map_err(|e| e.to_string())?;
            let _ = p.ensure_dirs();
            (p.db_file(), p.cache_dir.clone(), p.config_file())
        }
        #[cfg(target_os = "android")]
        {
            let p = LumenPaths::from_root(std::path::Path::new("/data/user/0/io.github.jacky2060.lumen/files"));
            let _ = p.ensure_dirs();
            (p.db_file(), p.cache_dir.clone(), p.config_file())
        }
    };

    let cfg = LumenConfig::load_or_default(&paths.2).unwrap_or_default();

    let instance = LumenService::new(paths.0, paths.1, paths.2, cfg);
    let snap = instance.config_snapshot().into();
    *service_slot().lock() = Some(instance);
    Ok(snap)
}

pub fn subscribe_events(sink: StreamSink<FrbEvent>) -> Result<(), String> {
    let s = svc()?;
    s.set_event_listener(Some(Arc::new(move |ev: LumenEvent| {
        let _ = sink.add(ev.into());
    })));
    Ok(())
}

pub fn start_background_services(run_auto_scan: bool) -> Result<(), String> {
    svc()?.start_background_services(run_auto_scan);
    Ok(())
}

pub fn shutdown_service() -> Result<(), String> {
    if let Some(s) = service_slot().lock().take() {
        s.shutdown();
    }
    Ok(())
}

pub fn get_config_snapshot() -> Result<FrbConfigSnapshot, String> {
    Ok(svc()?.config_snapshot().into())
}

pub fn get_library_stats() -> Result<FrbLibraryStats, String> {
    Ok(svc()?.library_stats()?.into())
}

pub fn list_timeline(filter: i32, limit: u32, offset: Option<u32>) -> Result<Vec<FrbAsset>, String> {
    Ok(svc()?
        .list_timeline_paged(filter, limit as usize, offset.unwrap_or(0) as usize)?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn request_visible_thumbs(requests: Vec<FrbThumbRequest>) -> Result<(), String> {
    let mapped = requests
        .into_iter()
        .map(|r| ThumbRequestDto {
            asset_id: r.asset_id,
            path: r.path,
            sha256: r.sha256,
            size_bytes: r.size_bytes,
            mtime_ms: r.mtime_ms,
            is_video: r.is_video,
            orientation: r.orientation,
            max_edge: r.max_edge,
        })
        .collect();
    svc()?.request_visible_thumbs(mapped);
    Ok(())
}

pub fn ingest_mediastore_entries(
    entries: Vec<FrbMediaStoreEntry>,
    prune_images: bool,
    prune_videos: bool,
) -> Result<u32, String> {
    let mapped = entries
        .into_iter()
        .map(|e| MediaStoreEntry {
            path: e.path,
            mime_type: e.mime_type,
            size_bytes: e.size_bytes,
            mtime_ms: e.mtime_ms,
            captured_at: e.captured_at,
            width: e.width,
            height: e.height,
            duration_ms: e.duration_ms,
            orientation: e.orientation,
        })
        .collect();
    Ok(svc()?.ingest_mediastore_entries(mapped, prune_images, prune_videos)? as u32)
}

pub fn get_viewer_detail(asset_id: i64) -> Result<FrbViewerDetail, String> {
    Ok(svc()?.viewer_detail(asset_id)?.into())
}

pub fn toggle_favorite(asset_id: i64) -> Result<bool, String> {
    svc()?.toggle_favorite(asset_id)
}

pub fn remove_asset_record(path: String) -> Result<(), String> {
    svc()?.remove_asset_record(&path)
}

pub fn remove_asset_records(paths: Vec<String>) -> Result<(), String> {
    svc()?.remove_asset_records(&paths)
}

pub fn search_hybrid(
    query: String,
    favorites_only: bool,
    has_text_only: bool,
    videos_only: bool,
) -> Result<FrbSearchResponse, String> {
    Ok(svc()?
        .search_hybrid(&query, favorites_only, has_text_only, videos_only)?
        .into())
}

pub fn load_more_search(search_gen: u64) -> Result<FrbSearchResponse, String> {
    Ok(svc()?.load_more_search(search_gen)?.into())
}

pub fn cancel_search_verify() -> Result<(), String> {
    svc()?.cancel_search_verify();
    Ok(())
}

pub fn get_search_heatmap(asset_id: i64, query: String) -> Result<Option<FrbHeatmap>, String> {
    Ok(svc()?
        .get_search_heatmap(asset_id, &query)?
        .map(Into::into))
}

pub fn set_d1_config(enabled: bool, threshold: f32, max_candidates: u32) -> Result<(), String> {
    svc()?.set_d1_config(enabled, threshold, max_candidates)
}

pub fn set_colqwen_max_tokens(tokens: u32) -> Result<(), String> {
    svc()?.set_colqwen_max_tokens(tokens)
}

pub fn clear_embeddings(all_models: bool) -> Result<u64, String> {
    svc()?.clear_embeddings(all_models)
}

pub fn set_verifier_model(model_id: String) -> Result<(), String> {
    svc()?.set_verifier_model(&model_id)
}

pub fn list_people() -> Result<Vec<FrbPerson>, String> {
    Ok(svc()?.list_people()?.into_iter().map(Into::into).collect())
}

pub fn list_person_assets(person_id: String) -> Result<Vec<FrbAsset>, String> {
    Ok(svc()?
        .list_person_assets(&person_id)?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn rename_person(person_id: String, name: String) -> Result<(), String> {
    svc()?.rename_person(&person_id, &name)
}

pub fn set_person_hidden(person_id: String, hidden: bool) -> Result<(), String> {
    svc()?.set_person_hidden(&person_id, hidden)
}

pub fn delete_person(person_id: String) -> Result<(), String> {
    svc()?.delete_person(&person_id)
}

pub fn list_merge_suggestions() -> Result<Vec<FrbPersonMergeSuggestion>, String> {
    Ok(svc()?
        .list_merge_suggestions()?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn merge_people(
    dst_id: String,
    src_ids: Vec<String>,
    new_name: Option<String>,
) -> Result<(), String> {
    svc()?.merge_people(&dst_id, &src_ids, new_name.as_deref())
}

pub fn undo_last_merge() -> Result<(), String> {
    svc()?.undo_last_merge()
}

pub fn exclude_assets_from_person(person_id: String, asset_ids: Vec<i64>) -> Result<u32, String> {
    Ok(svc()?.exclude_assets_from_person(&person_id, &asset_ids)? as u32)
}

pub fn reject_person_pair(first_id: String, second_id: String) -> Result<(), String> {
    svc()?.reject_person_pair(&first_id, &second_id)
}

pub fn recluster_people() -> Result<String, String> {
    svc()?.recluster_people()
}

pub fn list_categories() -> Result<Vec<FrbCategory>, String> {
    Ok(svc()?
        .list_categories()?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn list_albums() -> Result<Vec<FrbAlbum>, String> {
    Ok(svc()?.list_albums()?.into_iter().map(Into::into).collect())
}

pub fn list_collection_assets(id: String, is_album: bool) -> Result<Vec<FrbAsset>, String> {
    Ok(svc()?
        .list_collection_assets(&id, is_album)?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn save_custom_category(
    id: Option<String>,
    name: String,
    terms: String,
    sensitivity: f32,
    is_custom: bool,
) -> Result<(), String> {
    svc()?.save_custom_category(id, &name, &terms, sensitivity, is_custom)
}

pub fn delete_category(name: String) -> Result<(), String> {
    svc()?.delete_category(&name)
}

pub fn exclude_from_category(category_id: String, asset_id: i64) -> Result<(), String> {
    svc()?.exclude_from_category(&category_id, asset_id)
}

pub fn rescore_categories() -> Result<String, String> {
    svc()?.rescore_categories()
}

pub fn list_duplicates(near_mode: bool) -> Result<Vec<FrbDuplicateEntry>, String> {
    Ok(svc()?
        .list_duplicates(near_mode)?
        .into_iter()
        .map(Into::into)
        .collect())
}

pub fn list_models() -> Result<Vec<FrbModelInfo>, String> {
    Ok(svc()?.list_models()?.into_iter().map(Into::into).collect())
}

pub fn download_model(group_id: String) -> Result<(), String> {
    svc()?.download_model(group_id);
    Ok(())
}

pub fn import_model(group_id: String, dir: String) -> Result<String, String> {
    svc()?.import_model(&group_id, &dir)
}

pub fn remove_model(group_id: String) -> Result<(), String> {
    svc()?.remove_model(&group_id)
}

pub fn run_scan_all(is_startup: bool) -> Result<(), String> {
    lumen_service::scan::start_scan_all(svc()?, is_startup);
    Ok(())
}

pub fn run_scan_now() -> Result<(), String> {
    lumen_service::scan::start_scan_now(svc()?);
    Ok(())
}

pub fn run_pipeline(kind: FrbPipelineKind) -> Result<(), String> {
    let k = match kind {
        FrbPipelineKind::Embed => PipelineKind::Embed,
        FrbPipelineKind::Face => PipelineKind::Face,
        FrbPipelineKind::Ocr => PipelineKind::Ocr,
    };
    lumen_service::scan::start_single_pipeline(svc()?, k);
    Ok(())
}

pub fn cancel_scan() -> Result<(), String> {
    svc()?.cancel_scan();
    Ok(())
}

pub fn add_watched_dirs(dirs: Vec<String>, trigger_scan: bool) -> Result<Vec<String>, String> {
    svc()?.add_watched_dirs(dirs, trigger_scan)
}

pub fn remove_watched_dir(dir: String) -> Result<Vec<String>, String> {
    svc()?.remove_watched_dir(&dir)
}

pub fn set_theme_mode(mode_idx: i32) -> Result<(), String> {
    svc()?.set_theme_mode(mode_idx)
}

pub fn set_engine_config(eng_idx: i32, mrl_idx: i32, ep_idx: i32) -> Result<(), String> {
    svc()?.set_engine_config(eng_idx, mrl_idx, ep_idx)
}

pub fn set_face_model(model_id: String) -> Result<(), String> {
    svc()?.set_face_model(&model_id)
}

pub fn set_auto_scan_config(settings: FrbAutoScanSettings) -> Result<String, String> {
    svc()?.set_auto_scan_config(AutoScanSettingsDto {
        run_on_startup: settings.run_on_startup,
        embed_enabled: settings.embed_enabled,
        face_enabled: settings.face_enabled,
        ocr_enabled: settings.ocr_enabled,
        max_auto_pending: settings.max_auto_pending,
    })
}

pub fn save_handover_config(
    url: String,
    secret: String,
    hmac: bool,
    remote_search: bool,
) -> Result<FrbHandoverResult, String> {
    Ok(svc()?
        .save_handover_config(&url, &secret, hmac, remote_search)?
        .into())
}

pub fn test_handover() -> Result<(), String> {
    svc()?.test_handover();
    Ok(())
}

// ---------- Desktop OS helpers (Linux XDG/Wayland/X11) ----------

pub fn desktop_pick_folder() -> Option<String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::pick_folder().map(|p| p.to_string_lossy().into_owned())
    }
    #[cfg(target_os = "android")]
    {
        None
    }
}

pub fn desktop_copy_image(path: String) -> Result<(), String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::copy_image_to_clipboard(std::path::Path::new(&path))
    }
    #[cfg(target_os = "android")]
    {
        let _ = path;
        Err("Use Android MethodChannel for clipboard copy".into())
    }
}

pub fn desktop_share_file(path: String) -> Result<String, String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::share_file(std::path::Path::new(&path))
    }
    #[cfg(target_os = "android")]
    {
        let _ = path;
        Err("Use Android share_plus".into())
    }
}

pub fn desktop_share_files(paths: Vec<String>) -> Result<String, String> {
    #[cfg(not(target_os = "android"))]
    {
        let bufs: Vec<std::path::PathBuf> = paths.into_iter().map(std::path::PathBuf::from).collect();
        crate::desktop_platform::share_files(&bufs)
    }
    #[cfg(target_os = "android")]
    {
        let _ = paths;
        Err("Use Android share_plus".into())
    }
}

pub fn desktop_open_external(path: String) -> Result<(), String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::open_external(std::path::Path::new(&path))
    }
    #[cfg(target_os = "android")]
    {
        let _ = path;
        Err("Use Android intent".into())
    }
}

pub fn desktop_open_url(url: String) -> Result<(), String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::open_url(&url)
    }
    #[cfg(target_os = "android")]
    {
        let _ = url;
        Err("Use Android intent".into())
    }
}

pub fn desktop_trash_file(path: String) -> Result<(), String> {
    #[cfg(not(target_os = "android"))]
    {
        crate::desktop_platform::trash_file(std::path::Path::new(&path))
    }
    #[cfg(target_os = "android")]
    {
        let _ = path;
        Err("Use Android MethodChannel for MediaStore trash".into())
    }
}

pub fn desktop_trash_files(paths: Vec<String>) -> Result<Vec<String>, String> {
    #[cfg(not(target_os = "android"))]
    {
        let bufs: Vec<std::path::PathBuf> = paths.into_iter().map(std::path::PathBuf::from).collect();
        crate::desktop_platform::trash_files(&bufs)
    }
    #[cfg(target_os = "android")]
    {
        let _ = paths;
        Err("Use Android MethodChannel for MediaStore trash".into())
    }
}
