slint::include_modules!();

mod platform;
mod thumb_loader;

pub use platform::{validate_rgba_buffer, PlatformBridge};
#[cfg(not(target_os = "android"))]
pub use platform::DesktopPlatformBridge;
use thumb_loader::{ThumbLoader, ThumbRequest, GRID_THUMB_EDGE};

use chrono::{Datelike, Local, NaiveDate, TimeZone};
use lru::LruCache;
use lumen_core::{
    Asset, AssetId, AssetKind, AutoScanConfig, ExecutionPreference, HandoverAuthMode, LumenConfig,
    MediaMetadata, MrlDim, ScanPhase, ScanStatus, SearchEngineKind, ThemeMode,
};
use lumen_indexer::{
    ensure_builtin_categories, rescore_categories, HandoverClient, SmartScanDag,
};
use lumen_media::{
    decode_image, extract_video_frames, resolve_thumb_key, scan_barcodes, MediaWatchEvent,
    MediaWatcher, ThumbnailCache, ThumbnailKey,
};
use lumen_ml_api::{FaceDetector, FaceEmbedder, OcrEngine, RgbFrame};
use lumen_ml_ort::{
    engine_descriptor, engine_group_id, open_embedding_engine, FaceTier, ModelManager,
    PpOcrEngine, SFaceEmbedder, YuNetFaceDetector,
};
use lumen_ml_preprocess::{align_face_arcface, YUNET_DEFAULT_SCORE_THRESHOLD};
use lumen_store::{LumenStore, SearchFilters};
use parking_lot::Mutex;
use rayon::prelude::*;
use slint::{ComponentHandle, Image, Model, ModelRc, Rgba8Pixel, SharedPixelBuffer, VecModel};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// Send+Sync decoded RGBA thumbnail stored in the UI RAM LRU cache.
pub struct DecodedThumb {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Monotonic generation tracker preventing stale async completions from overwriting newer UI state.
#[derive(Default)]
pub struct GenerationGate {
    counter: AtomicU64,
}

impl GenerationGate {
    pub fn next(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn is_current(&self, token: u64) -> bool {
        self.counter.load(Ordering::Acquire) == token
    }
}

pub struct UiContext {
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub config_path: PathBuf,
    pub config: Mutex<LumenConfig>,
    pub search_gen: GenerationGate,
    pub viewer_gen: GenerationGate,
    pub viewer_feedback_gen: GenerationGate,
    pub timeline_gen: GenerationGate,
    pub visible_asset_ids: Mutex<Vec<i64>>,
    pub grid_cols: AtomicUsize,
    pub search_grid_cols: AtomicUsize,
    pub collection_grid_cols: AtomicUsize,
    pub category_cards_per_row: AtomicUsize,
    pub people_grid_cols: AtomicUsize,
    pub people_cards_per_row: AtomicUsize,
    pub group_mode: AtomicUsize,
    pub timeline_limit: AtomicUsize,
    pub active_timeline_filter: Mutex<i32>,
    pub active_dupes_near: Mutex<bool>,
    pub active_collection: Mutex<Option<(String, String, bool)>>,
    pub active_person: Mutex<Option<(String, String, bool)>>,
    pub scan_running: AtomicBool,
    pub download_running: AtomicBool,
    pub user_cancelled: AtomicBool,
    pub scan_cancel: Mutex<Arc<AtomicBool>>,
    pub watcher_stop: Mutex<Option<Arc<AtomicBool>>>,
    pub thumb_cache: Arc<Mutex<LruCache<String, Arc<DecodedThumb>>>>,
    pub thumb_loader: Arc<ThumbLoader>,
    pub timeline_rows_meta: Mutex<Vec<Vec<Asset>>>,
    pub timeline_slot_map: Mutex<std::collections::HashMap<i64, (usize, usize)>>,
    pub bridge: Arc<dyn PlatformBridge>,
}

/// Represents a display row in the date-grouped timeline grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupedGridRow<T> {
    MajorHeader { title: String, count: usize },
    DayHeader { title: String, count: usize },
    Tiles(Vec<T>),
}

/// Formats a Unix timestamp (seconds) as a local `YYYY-MM-DD` date key.
pub fn format_date_key(ts_secs: i64) -> String {
    Local
        .timestamp_opt(ts_secs, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_default()
}

/// Formats a `(year, month)` pair as `"Month YYYY"` (e.g. `"April 2020"`).
pub fn format_month_header(year: i32, month: u32) -> String {
    NaiveDate::from_ymd_opt(year, month, 1)
        .map(|d| d.format("%B %Y").to_string())
        .unwrap_or_else(|| "Unknown date".into())
}

/// Formats a calendar day with relative labels for recent days (`Today`, `Yesterday`, `2 days ago`).
pub fn format_day_header(date: NaiveDate, today: NaiveDate) -> String {
    let days_ago = today.signed_duration_since(date).num_days();
    match days_ago {
        0 => "Today".into(),
        1 => "Yesterday".into(),
        2 => "2 days ago".into(),
        _ => date.format("%a, %-d %b %Y").to_string(),
    }
}

fn format_item_count(count: usize) -> String {
    if count == 1 {
        "1 item".into()
    } else {
        format!("{count} items")
    }
}

pub fn format_face_count(count: usize) -> String {
    if count == 1 {
        "1 face".into()
    } else {
        format!("{count} faces")
    }
}

/// Maps a normalized `[0, 1]` face bounding box into a padded square pixel crop `(x, y, side)`
/// clamped cleanly inside `[0, img_w] x [0, img_h]`.
pub fn compute_padded_square_crop(
    img_w: u32,
    img_h: u32,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    pad_factor: f32,
) -> Option<(u32, u32, u32)> {
    if img_w == 0 || img_h == 0 || right <= left || bottom <= top {
        return None;
    }
    let fw = (right - left) * img_w as f32;
    let fh = (bottom - top) * img_h as f32;
    let cx = (left + right) * 0.5 * img_w as f32;
    let cy = (top + bottom) * 0.5 * img_h as f32;
    let max_side = img_w.min(img_h) as f32;
    let side = (fw.max(fh) * pad_factor.max(1.0)).clamp(1.0, max_side);
    let x0 = (cx - side * 0.5).clamp(0.0, (img_w as f32 - side).max(0.0));
    let y0 = (cy - side * 0.5).clamp(0.0, (img_h as f32 - side).max(0.0));
    let side_u = (side.round() as u32).clamp(1, img_w.min(img_h));
    let x = (x0.round() as u32).min(img_w - side_u);
    let y = (y0.round() as u32).min(img_h - side_u);
    Some((x, y, side_u))
}

fn build_person_grid_model(people: &[PersonRow], cols: usize) -> ModelRc<PersonGridRow> {
    let rows: Vec<PersonGridRow> = chunk_into_grid_rows(people, cols)
        .into_iter()
        .map(|items| PersonGridRow {
            items: ModelRc::from(Rc::new(VecModel::from(items))),
        })
        .collect();
    ModelRc::from(Rc::new(VecModel::from(rows)))
}

fn parse_date_key(date_key: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(date_key, "%Y-%m-%d").ok()
}

/// Groups ordered tiles into major Month headers, Day sub-headers, and chunked thumbnail rows.
///
/// - `group_mode == 0` (**Day**): `Month Year` major header + `Day` sub-header + day rows
/// - `group_mode == 1` (**Month**): `Month Year` major header + month rows
/// - `group_mode == 2` (**Flat**): flat chunked thumbnail rows with no headers
pub fn group_tiles_by_date<T: Clone>(
    tiles: &[T],
    cols: usize,
    group_mode: usize,
    today: NaiveDate,
    date_key_of: impl Fn(&T) -> &str,
) -> Vec<GroupedGridRow<T>> {
    if tiles.is_empty() {
        return Vec::new();
    }
    if group_mode == 2 {
        return chunk_into_grid_rows(tiles, cols)
            .into_iter()
            .map(GroupedGridRow::Tiles)
            .collect();
    }

    let mut out = Vec::new();
    let mut i = 0;
    while i < tiles.len() {
        let month_key = parse_date_key(date_key_of(&tiles[i])).map(|d| (d.year(), d.month()));
        let mut month_end = i + 1;
        while month_end < tiles.len()
            && parse_date_key(date_key_of(&tiles[month_end])).map(|d| (d.year(), d.month()))
                == month_key
        {
            month_end += 1;
        }
        let month_slice = &tiles[i..month_end];
        let month_title = match month_key {
            Some((y, m)) => format_month_header(y, m),
            None => "Unknown date".into(),
        };
        out.push(GroupedGridRow::MajorHeader {
            title: month_title,
            count: month_slice.len(),
        });

        if group_mode == 1 {
            for row in chunk_into_grid_rows(month_slice, cols) {
                out.push(GroupedGridRow::Tiles(row));
            }
        } else {
            let mut j = 0;
            while j < month_slice.len() {
                let day_date = parse_date_key(date_key_of(&month_slice[j]));
                let mut day_end = j + 1;
                while day_end < month_slice.len()
                    && parse_date_key(date_key_of(&month_slice[day_end])) == day_date
                {
                    day_end += 1;
                }
                let day_slice = &month_slice[j..day_end];
                if let Some(d) = day_date {
                    out.push(GroupedGridRow::DayHeader {
                        title: format_day_header(d, today),
                        count: day_slice.len(),
                    });
                }
                for row in chunk_into_grid_rows(day_slice, cols) {
                    out.push(GroupedGridRow::Tiles(row));
                }
                j = day_end;
            }
        }
        i = month_end;
    }
    out
}

/// Groups a flat slice into fixed-width rows for responsive Slint grid layout.
pub fn chunk_into_grid_rows<T: Clone>(items: &[T], cols: usize) -> Vec<Vec<T>> {
    let c = cols.max(1);
    items.chunks(c).map(|ch| ch.to_vec()).collect()
}

/// Computes a safe clamped progress ratio in `[0.0, 1.0]`.
pub fn scan_progress_fraction(done: usize, total: usize) -> f32 {
    if total == 0 {
        0.0
    } else {
        (done as f32 / total as f32).clamp(0.0, 1.0)
    }
}

pub const MAX_CONSECUTIVE_FAILURES: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineKind {
    Embed,
    Face,
    Ocr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineSkipReason {
    Disabled,
    ModelMissing,
    Paused,
    NothingPending,
    TooManyPending { pending: usize, cap: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineDecision {
    Run { pending: usize },
    Skip(PipelineSkipReason),
}

/// Decides whether an AI indexing pipeline should execute during startup or manual `Scan All`.
pub fn decide_pipeline_run(
    is_manual_all: bool,
    enabled: bool,
    model_installed: bool,
    paused: bool,
    pending: usize,
    max_auto_pending: usize,
) -> PipelineDecision {
    if !enabled {
        return PipelineDecision::Skip(PipelineSkipReason::Disabled);
    }
    if !model_installed {
        return PipelineDecision::Skip(PipelineSkipReason::ModelMissing);
    }
    if pending == 0 {
        return PipelineDecision::Skip(PipelineSkipReason::NothingPending);
    }
    if !is_manual_all && paused {
        return PipelineDecision::Skip(PipelineSkipReason::Paused);
    }
    if !is_manual_all && max_auto_pending > 0 && pending > max_auto_pending {
        return PipelineDecision::Skip(PipelineSkipReason::TooManyPending {
            pending,
            cap: max_auto_pending,
        });
    }
    PipelineDecision::Run { pending }
}

pub fn format_paused_summary(auto: &AutoScanConfig) -> String {
    let mut paused = Vec::new();
    if auto.embed_enabled && auto.embed_paused {
        paused.push("Embeddings");
    }
    if auto.face_enabled && auto.face_paused {
        paused.push("Faces");
    }
    if auto.ocr_enabled && auto.ocr_paused {
        paused.push("OCR");
    }
    if paused.is_empty() {
        String::new()
    } else {
        format!(
            "Auto-scan paused after stop/error: {} — click Scan All to resume",
            paused.join(", ")
        )
    }
}

/// Returns true for fatal inference/runtime errors (e.g., WebGPU device lost or GPU reset)
/// where continuing to index subsequent assets will only cascade-fail.
pub fn is_fatal_inference_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    const FATAL_SUBSTRINGS: &[&str] = &[
        "device is lost",
        "device lost",
        "vk_error_device_lost",
        "context lost",
        "engine reset",
        "gpu reset",
        "out of memory",
        "failed to map",
        "command buffer",
        "invalid session",
        "ort session",
        "webgpu",
        "wgpu",
        "dawn",
        "hung",
        "timed out",
        "timedout",
    ];
    FATAL_SUBSTRINGS.iter().any(|s| lower.contains(s))
}

/// Decides whether background indexing or scanning should abort immediately.
pub fn should_abort_after_error(err: &str, consecutive_failures: usize) -> bool {
    is_fatal_inference_error(err) || consecutive_failures >= MAX_CONSECUTIVE_FAILURES
}

/// Material 3 Window Size Class for adaptive desktop/tablet/mobile layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowSizeClass {
    Compact,
    Medium,
    Expanded,
}

pub fn window_size_class(width_px: f32) -> WindowSizeClass {
    if width_px < 600.0 {
        WindowSizeClass::Compact
    } else if width_px < 840.0 {
        WindowSizeClass::Medium
    } else {
        WindowSizeClass::Expanded
    }
}

pub fn compute_grid_cols(content_width_px: f32, density: usize, is_compact: bool) -> usize {
    let (target, gap, min_cols) = if is_compact {
        let t = match density {
            0 => 92.0,
            2 => 160.0,
            _ => 116.0,
        };
        (t, 3.0, 3usize)
    } else {
        let t = match density {
            0 => 132.0,
            2 => 240.0,
            _ => 180.0,
        };
        (t, 6.0, 2usize)
    };
    let raw = ((content_width_px.max(180.0) + gap) / (target + gap)).floor() as usize;
    raw.max(min_cols)
}

fn build_album_grid_model(albums: &[AlbumRow], cols: usize) -> ModelRc<AlbumGridRow> {
    let rows: Vec<AlbumGridRow> = chunk_into_grid_rows(albums, cols)
        .into_iter()
        .map(|items| AlbumGridRow {
            items: ModelRc::from(Rc::new(VecModel::from(items))),
        })
        .collect();
    ModelRc::from(Rc::new(VecModel::from(rows)))
}

fn build_category_grid_model(cats: &[CategoryRow], cols: usize) -> ModelRc<CategoryGridRow> {
    let rows: Vec<CategoryGridRow> = chunk_into_grid_rows(cats, cols)
        .into_iter()
        .map(|items| CategoryGridRow {
            items: ModelRc::from(Rc::new(VecModel::from(items))),
        })
        .collect();
    ModelRc::from(Rc::new(VecModel::from(rows)))
}

fn build_search_grid_model(hits: &[SearchHitRow], cols: usize) -> ModelRc<SearchGridRow> {
    let rows: Vec<SearchGridRow> = chunk_into_grid_rows(hits, cols)
        .into_iter()
        .map(|items| SearchGridRow {
            items: ModelRc::from(Rc::new(VecModel::from(items))),
        })
        .collect();
    ModelRc::from(Rc::new(VecModel::from(rows)))
}

#[cfg(not(target_os = "android"))]
pub fn run_desktop_ui(
    db_path: PathBuf,
    cache_dir: PathBuf,
    config_path: PathBuf,
    config: LumenConfig,
) -> Result<(), slint::PlatformError> {
    let bridge = Arc::new(DesktopPlatformBridge::default());
    let (window, ctx) = init_ui(db_path, cache_dir, config_path, config, bridge)?;
    start_background_services(window.as_weak(), ctx.clone(), true);
    let result = window.run();
    shutdown_ui(&ctx);
    result
}

/// Initializes the Slint `MainWindow` and `UiContext` with a platform bridge (shared by desktop & Android).
pub fn init_ui(
    db_path: PathBuf,
    cache_dir: PathBuf,
    config_path: PathBuf,
    config: LumenConfig,
    bridge: Arc<dyn PlatformBridge>,
) -> Result<(MainWindow, Arc<UiContext>), slint::PlatformError> {
    let window = MainWindow::new()?;
    let thumb_cache = Arc::new(Mutex::new(LruCache::new(NonZeroUsize::new(800).unwrap())));
    let worker_count = if bridge.is_android() { 2 } else { 4 };
    let weak_flush = window.as_weak();
    let flush_ctx_holder: Arc<Mutex<Option<Arc<UiContext>>>> = Arc::new(Mutex::new(None));
    let flush_holder_cb = flush_ctx_holder.clone();
    let thumb_loader = ThumbLoader::new(
        cache_dir.join("thumbs"),
        thumb_cache.clone(),
        worker_count,
        move || {
            let weak2 = weak_flush.clone();
            let holder = flush_holder_cb.clone();
            let _ = slint::invoke_from_event_loop(move || {
                let Some(ctx) = holder.lock().clone() else {
                    return;
                };
                slint::Timer::single_shot(Duration::from_millis(40), move || {
                    flush_completed_timeline_thumbs(&weak2, &ctx);
                });
            });
        },
    );
    let ctx = Arc::new(UiContext {
        db_path,
        cache_dir,
        config_path,
        config: Mutex::new(config.clone()),
        search_gen: GenerationGate::default(),
        viewer_gen: GenerationGate::default(),
        viewer_feedback_gen: GenerationGate::default(),
        timeline_gen: GenerationGate::default(),
        visible_asset_ids: Mutex::new(Vec::new()),
        grid_cols: AtomicUsize::new(5),
        search_grid_cols: AtomicUsize::new(5),
        collection_grid_cols: AtomicUsize::new(5),
        category_cards_per_row: AtomicUsize::new(4),
        people_grid_cols: AtomicUsize::new(5),
        people_cards_per_row: AtomicUsize::new(4),
        group_mode: AtomicUsize::new(0),
        timeline_limit: AtomicUsize::new(500),
        active_timeline_filter: Mutex::new(0),
        active_dupes_near: Mutex::new(false),
        active_collection: Mutex::new(None),
        active_person: Mutex::new(None),
        scan_running: AtomicBool::new(false),
        download_running: AtomicBool::new(false),
        user_cancelled: AtomicBool::new(false),
        scan_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
        watcher_stop: Mutex::new(None),
        thumb_cache,
        thumb_loader,
        timeline_rows_meta: Mutex::new(Vec::new()),
        timeline_slot_map: Mutex::new(std::collections::HashMap::new()),
        bridge,
    });
    *flush_ctx_holder.lock() = Some(ctx.clone());

    // Populate initial settings fields.
    window.set_is_android(ctx.bridge.is_android());
    window.set_media_permission_granted(ctx.bridge.has_media_permission());
    window.set_theme_mode(theme_to_idx(config.theme_mode));
    {
        let c = ctx.clone();
        window.on_request_media_permission(move || {
            c.bridge.request_media_permission();
        });
    }
    window.set_watched_dirs(dirs_model(&config.watched_dirs));
    window.set_active_engine_index(engine_to_idx(config.active_search_engine));
    window.set_selected_face_id(config.active_face_model.clone().into());
    window.set_eg2_mrl_index(mrl_to_idx(config.eg2_mrl_dim));
    window.set_ep_pref_index(ep_to_idx(config.default_execution_provider));
    window.set_handover_url(config.handover.server_url.clone().into());
    window.set_handover_secret(config.handover.access_secret.clone().into());
    window.set_handover_hmac(config.handover.auth_mode == HandoverAuthMode::Hmac);
    window.set_handover_remote_search(config.handover.remote_search);
    window.set_auto_run_on_startup(config.auto_scan.run_on_startup);
    window.set_auto_embed_enabled(config.auto_scan.embed_enabled);
    window.set_auto_face_enabled(config.auto_scan.face_enabled);
    window.set_auto_ocr_enabled(config.auto_scan.ocr_enabled);
    window.set_auto_max_pending(config.auto_scan.max_auto_pending as i32);
    window.set_auto_paused_summary(format_paused_summary(&config.auto_scan).into());
    if config.handover.server_url.starts_with("http://") {
        window.set_handover_status("Warning: Handover URL uses unencrypted http://".into());
        window.set_handover_status_kind(0);
    }

    // Wire callbacks (all heavy work dispatched off the Slint event loop).
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_refresh_all(move || refresh_all_async(weak.clone(), c.clone()));
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_select_timeline_filter(move |filter| {
            *c.active_timeline_filter.lock() = filter;
            refresh_timeline_async(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_select_timeline_group_mode(move |mode| {
            let mode = mode.max(0) as usize;
            c.group_mode.store(mode, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let cols = c.grid_cols.load(Ordering::Relaxed).max(1);
                let current_model = w.get_assets();
                let tiles: Vec<AssetTile> = (0..current_model.row_count())
                    .filter_map(|i| current_model.row_data(i))
                    .collect();
                w.set_asset_rows(build_grouped_grid_model(&tiles, cols, mode));
            }
        });
    }
    {
        let c = ctx.clone();
        let weak = window.as_weak();
        window.on_set_theme_mode(move |mode_idx| {
            let mut cfg = c.config.lock();
            cfg.theme_mode = idx_to_theme(mode_idx);
            if let Err(e) = cfg.save(&c.config_path) {
                set_error(&weak, format!("Theme save error: {e}"));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_search_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.search_grid_cols.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let current = w.get_search_hits();
                let hits: Vec<SearchHitRow> = (0..current.row_count())
                    .filter_map(|i| current.row_data(i))
                    .collect();
                w.set_search_rows(build_search_grid_model(&hits, cols));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_timeline_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.grid_cols.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let mode = c.group_mode.load(Ordering::Relaxed);
                let current_model = w.get_assets();
                let tiles: Vec<AssetTile> = (0..current_model.row_count())
                    .filter_map(|i| current_model.row_data(i))
                    .collect();
                w.set_asset_rows(build_grouped_grid_model(&tiles, cols, mode));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_clear_search(move || {
            let _ = c.search_gen.next();
            if let Some(w) = weak.upgrade() {
                w.set_search_hits(ModelRc::default());
                w.set_search_rows(ModelRc::default());
                w.set_search_loading(false);
                w.set_search_has_run(false);
                w.set_status_text("Ready".into());
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_search(move |q, fav, has_text, videos| {
            let token = c.search_gen.next();
            let q_str = q.trim().to_string();
            let c2 = c.clone();
            let weak2 = weak.clone();
            if let Some(w) = weak.upgrade() {
                w.set_search_loading(true);
                w.set_search_has_run(true);
                w.set_status_text(if q_str.is_empty() {
                    "Filtering library...".into()
                } else {
                    format!("Searching \"{q_str}\"...").into()
                });
            }
            thread::spawn(move || {
                let result = (|| -> Result<(Vec<(Asset, Option<f32>, String)>, bool), String> {
                    let store = LumenStore::open(&c2.db_path).map_err(|e| e.to_string())?;
                    let filters = SearchFilters {
                        kind: if videos { Some(AssetKind::Video) } else { None },
                        favorites_only: fav,
                        has_text_only: has_text,
                        ..Default::default()
                    };

                    // Filter-only browsing when query is empty (never embed "").
                    if q_str.is_empty() {
                        let (rows, _) = store
                            .list_assets_filtered(filters.kind, filters.favorites_only, 100, 0)
                            .map_err(|e| e.to_string())?;
                        let mut out = Vec::new();
                        for a in rows {
                            if filters.has_text_only && !store.has_ocr_text(a.id).unwrap_or(false) {
                                continue;
                            }
                            out.push((a, None, String::new()));
                        }
                        return Ok((out, false));
                    }

                    let cfg = c2.config.lock().clone();
                    let mgr = ModelManager::new(c2.cache_dir.join("models")).map_err(|e| e.to_string())?;
                    let active_group = engine_group_id(cfg.active_search_engine);
                    let search_model_missing = !mgr.is_group_ready(active_group);
                    let eng = open_embedding_engine(
                        &mgr,
                        cfg.active_search_engine,
                        cfg.default_execution_provider,
                        &cfg.model_ep_overrides,
                        false,
                    )
                    .ok();
                    let (idx_opt, qv_opt, min_sem) = if let Some(ref e) = eng {
                        let d = e.descriptor();
                        let mrl = if d.supports_mrl {
                            Some(cfg.eg2_mrl_dim.as_usize())
                        } else {
                            None
                        };
                        let idx = store
                            .load_vector_index(&d.id.0, &d.revision_tag.0, mrl)
                            .map_err(|err| err.to_string())?;
                        let qv = e.embed_text(&q_str).map_err(|err| err.to_string())?;
                        // Rank all indexed items from most to least relevant with no hard cutoff.
                        (Some(idx), Some(qv), f32::NEG_INFINITY)
                    } else {
                        (None, None, f32::NEG_INFINITY)
                    };
                    let hits = store
                        .hybrid_search_rrf(&q_str, idx_opt.as_ref(), qv_opt.as_deref(), min_sem, &filters, 100)
                        .map_err(|e| e.to_string())?;
                    let mut out = Vec::with_capacity(hits.len());
                    for h in hits {
                        let mut tags = Vec::new();
                        if h.semantic_score.is_some() {
                            tags.push("SEM");
                        }
                        if h.ocr_match {
                            tags.push("OCR");
                        }
                        if h.metadata_match {
                            tags.push("META");
                        }
                        out.push((h.asset, h.semantic_score, tags.join(" ")));
                    }
                    Ok((out, search_model_missing))
                })();

                if !c2.search_gen.is_current(token) {
                    return; // Drop stale async completion.
                }
                let thumb_root = c2.cache_dir.join("thumbs");
                let prepared: Result<(Vec<(Asset, Option<f32>, String, Option<Arc<DecodedThumb>>)>, bool), String> =
                    result.map(|(rows, missing)| {
                        let prep = rows
                            .into_par_iter()
                            .map(|(a, sem_score, channels)| {
                                let thumb = load_cached_thumb_rgba(&c2, &thumb_root, &a.sha256, 512);
                                (a, sem_score, channels, thumb)
                            })
                            .collect();
                        (prep, missing)
                    });
                let _ = slint::invoke_from_event_loop(move || {
                    if !c2.search_gen.is_current(token) {
                        return;
                    }
                    if let Some(w) = weak2.upgrade() {
                        w.set_search_loading(false);
                        match prepared {
                            Ok((rows, model_missing)) => {
                                let count = rows.len();
                                let model: Vec<SearchHitRow> = rows
                                    .into_iter()
                                    .map(|(a, sem_score, channels, thumb_opt)| {
                                        let thumb = thumb_opt.map(|d| thumb_to_slint_image(&d));
                                        let filename = a
                                            .path
                                            .file_name()
                                            .map(|n| n.to_string_lossy().into_owned())
                                            .unwrap_or_default();
                                        let score_label = sem_score
                                            .map(|s| format!("{s:.3}"))
                                            .unwrap_or_default();
                                        SearchHitRow {
                                            id: a.id.0 as i32,
                                            filename: filename.into(),
                                            path: a.path.to_string_lossy().into_owned().into(),
                                            score_label: score_label.into(),
                                            channels: channels.into(),
                                            is_favorite: a.is_favorite,
                                            has_thumb: thumb.is_some(),
                                            thumb: thumb.unwrap_or_default(),
                                        }
                                    })
                                    .collect();
                                let cols = c2.search_grid_cols.load(Ordering::Relaxed).max(1);
                                *c2.visible_asset_ids.lock() = model.iter().map(|h| h.id as i64).collect();
                                w.set_search_rows(build_search_grid_model(&model, cols));
                                w.set_search_hits(ModelRc::from(Rc::new(VecModel::from(model))));
                                let status = if model_missing {
                                    format!("Found {count} filename/OCR result(s) — download a Smart Search model in Models & Setup for semantic search")
                                } else {
                                    format!("Found {count} result(s)")
                                };
                                w.set_status_text(status.into());
                            }
                            Err(err) => {
                                let msg = format!("Search error: {err}");
                                w.set_status_is_error(true);
                                w.set_error_banner(msg.clone().into());
                                w.set_status_text(msg.into());
                            }
                        }
                    }
                });
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_open_viewer(move |id| open_viewer_async(weak.clone(), c.clone(), id as i64));
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_close_viewer(move || {
            let _ = c.viewer_gen.next();
            let _ = c.viewer_feedback_gen.next();
            if let Some(w) = weak.upgrade() {
                w.set_viewer_open(false);
                w.set_viewer_has_image(false);
                w.set_viewer_feedback("".into());
                w.set_viewer_feedback_error(false);
                w.set_viewer_barcodes(ModelRc::default());
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_viewer_copy_image(move |id| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let res = (|| -> Result<(), String> {
                    let store = LumenStore::open(&c2.db_path)
                        .map_err(|e| format!("Could not open database: {e}"))?;
                    let asset = store
                        .get_asset(AssetId(id as i64))
                        .map_err(|e| format!("Could not load asset: {e}"))?
                        .ok_or_else(|| "Image no longer exists in library.".to_string())?;
                    if asset.kind != AssetKind::Image || asset.is_corrupt {
                        return Err("Only readable images can be copied to clipboard.".into());
                    }
                    let decoded = decode_image(&asset.path, asset.orientation)
                        .map_err(|e| format!("Could not decode image: {e}"))?;
                    let rgba = decoded.image.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    c2.bridge.copy_image(&asset.path, w, h, rgba.into_raw())
                })();
                match res {
                    Ok(()) => {
                        set_viewer_feedback(&weak2, &c2, "Copied image to clipboard".into(), false);
                    }
                    Err(err) => {
                        set_viewer_feedback(&weak2, &c2, err, true);
                    }
                }
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_viewer_share_file(move |path| {
            let p = path.to_string();
            if p.is_empty() {
                return;
            }
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                if let Err(err) = c2.bridge.share_file(Path::new(&p)) {
                    set_viewer_feedback(&weak2, &c2, err, true);
                }
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_viewer_prev(move || step_viewer(weak.clone(), c.clone(), -1));
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_viewer_next(move || step_viewer(weak.clone(), c.clone(), 1));
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_toggle_favorite(move |id| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let Ok(store) = LumenStore::open(&c2.db_path) else {
                    return;
                };
                if let Ok(Some(asset)) = store.get_asset(AssetId(id as i64)) {
                    let next = !asset.is_favorite;
                    if let Err(err) = store.set_favorite(asset.id, next) {
                        set_error(&weak2, format!("Favorite update failed: {err}"));
                        return;
                    }
                    let weak3 = weak2.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(w) = weak3.upgrade() {
                            if w.get_viewer_asset_id() == id {
                                w.set_viewer_favorite(next);
                            }
                        }
                    });
                    refresh_all_async(weak2, c2);
                }
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_open_external(move |path| {
            let p = path.to_string();
            if p.is_empty() {
                return;
            }
            if let Err(e) = c.bridge.open_external(Path::new(&p)) {
                set_error(&weak, e);
            }
        });
    }
    {
        let c = ctx.clone();
        let weak = window.as_weak();
        window.on_exclude_from_category(move |asset_id| {
            let Some((cid, cname, false)) = c.active_collection.lock().clone() else {
                return;
            };
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                match LumenStore::open(&c2.db_path) {
                    Ok(store) => match store.exclude_asset_from_category(&cid, AssetId(asset_id as i64)) {
                        Ok(()) => {
                            let weak3 = weak2.clone();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(w) = weak3.upgrade() {
                                    if w.get_viewer_asset_id() == asset_id {
                                        w.set_viewer_open(false);
                                    }
                                }
                            });
                            set_toast(&weak2, format!("Removed from '{cname}' (excluded permanently)"));
                            open_collection_async(weak2.clone(), c2.clone(), cid, cname, false);
                            refresh_all_async(weak2, c2);
                        }
                        Err(e) => set_error(&weak2, format!("Exclude error: {e}")),
                    },
                    Err(e) => set_error(&weak2, format!("DB error: {e}")),
                }
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_trash_asset(move |id| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let msg = (|| -> Result<String, String> {
                    let store = LumenStore::open(&c2.db_path).map_err(|e| e.to_string())?;
                    let Some(asset) = store.get_asset(AssetId(id as i64)).map_err(|e| e.to_string())? else {
                        return Err("Asset not found".into());
                    };
                    c2.bridge.trash_file(&asset.path)?;
                    store.remove_asset_by_path(&asset.path).map_err(|e| e.to_string())?;
                    Ok(format!("Moved {} to OS Trash", asset.path.display()))
                })();
                let weak3 = weak2.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w) = weak3.upgrade() {
                        match msg {
                            Ok(m) => {
                                if w.get_viewer_asset_id() == id {
                                    w.set_viewer_open(false);
                                }
                                w.set_status_text(m.clone().into());
                                w.set_toast_text(m.into());
                            }
                            Err(e) => {
                                let err = format!("Trash error: {e}");
                                w.set_status_is_error(true);
                                w.set_error_banner(err.clone().into());
                                w.set_status_text(err.into());
                            }
                        }
                    }
                });
                let active_col = c2.active_collection.lock().clone();
                if let Some((cid, cname, is_album)) = active_col {
                    open_collection_async(weak2.clone(), c2.clone(), cid, cname, is_album);
                }
                let active_ppl = c2.active_person.lock().clone();
                if let Some((pid, pname, phidden)) = active_ppl {
                    open_person_async(weak2.clone(), c2.clone(), pid, pname, phidden);
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_recluster_people(move || {
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let has_face_model = ModelManager::new(c2.cache_dir.join("models"))
                    .ok()
                    .is_some_and(|mgr| {
                        mgr.is_group_ready("face-balanced") || mgr.is_group_ready("face-accurate")
                    });
                if !has_face_model {
                    set_error(
                        &weak2,
                        "No Face Grouping model installed. Download 'Faces Balanced' or 'Faces Accurate' in Models & Setup."
                            .into(),
                    );
                    return;
                }
                let result = match LumenStore::open(&c2.db_path) {
                    Ok(store) => {
                        let dag = SmartScanDag::new(Arc::new(AtomicBool::new(false)));
                        match dag.run_face_cluster(&store) {
                            Ok((0, 0, 0)) => Ok("No face embeddings stored yet — face detection indexing hasn't run.".to_string()),
                            Ok((r, f, u)) => Ok(format!("Reclustered: resolved={r} fresh={f} unassigned={u}")),
                            Err(e) => Err(format!("Cluster error: {e}")),
                        }
                    }
                    Err(e) => Err(format!("DB error: {e}")),
                };
                match result {
                    Ok(msg) => {
                        clear_error(&weak2);
                        set_status(&weak2, msg);
                    }
                    Err(err) => set_error(&weak2, err),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_toggle_person_hidden(move |pid, hidden| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            let pid = pid.to_string();
            thread::spawn(move || {
                match LumenStore::open(&c2.db_path) {
                    Ok(store) => {
                        if let Err(e) = store.set_person_hidden(&pid, hidden) {
                            set_error(&weak2, format!("Failed to update person: {e}"));
                        } else {
                            let mut ap = c2.active_person.lock();
                            if let Some((ref id, _, ref mut h)) = *ap {
                                if id == &pid {
                                    *h = hidden;
                                    let weak3 = weak2.clone();
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(w) = weak3.upgrade() {
                                            w.set_active_person_hidden(hidden);
                                        }
                                    });
                                }
                            }
                        }
                    }
                    Err(e) => set_error(&weak2, format!("DB error: {e}")),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_delete_person(move |pid| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            let pid = pid.to_string();
            {
                let mut ap = c2.active_person.lock();
                if ap.as_ref().is_some_and(|(id, _, _)| id == &pid) {
                    *ap = None;
                }
            }
            thread::spawn(move || {
                match LumenStore::open(&c2.db_path) {
                    Ok(store) => match store.delete_person_with_suppressions(&pid) {
                        Ok(_) => set_status(&weak2, "Deleted person".into()),
                        Err(e) => set_error(&weak2, format!("Failed to delete person: {e}")),
                    },
                    Err(e) => set_error(&weak2, format!("DB error: {e}")),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_rename_person(move |pid, name| {
            let c2 = c.clone();
            let weak2 = weak.clone();
            let pid = pid.to_string();
            let name = name.trim().to_string();
            let stored = if name.is_empty() { None } else { Some(name.clone()) };
            let display = if name.is_empty() { "Unnamed".to_string() } else { name };
            thread::spawn(move || {
                match LumenStore::open(&c2.db_path) {
                    Ok(store) => {
                        if let Err(e) = store.rename_person(&pid, stored.as_deref()) {
                            set_error(&weak2, format!("Failed to rename person: {e}"));
                        } else {
                            let mut ap = c2.active_person.lock();
                            if let Some((ref id, ref mut nm, _)) = *ap {
                                if id == &pid {
                                    *nm = display.clone();
                                    let weak3 = weak2.clone();
                                    let _ = slint::invoke_from_event_loop(move || {
                                        if let Some(w) = weak3.upgrade() {
                                            w.set_active_person_name(display.into());
                                        }
                                    });
                                }
                            }
                        }
                    }
                    Err(e) => set_error(&weak2, format!("DB error: {e}")),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_open_person(move |id, name, hidden| {
            open_person_async(weak.clone(), c.clone(), id.to_string(), name.to_string(), hidden);
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_close_person(move || {
            let _ = c.timeline_gen.next();
            *c.active_person.lock() = None;
            if let Some(w) = weak.upgrade() {
                w.set_person_assets(ModelRc::default());
                w.set_person_rows(ModelRc::default());
                w.set_active_person_id("".into());
                w.set_active_person_name("".into());
                w.set_active_person_hidden(false);
                w.set_active_person_count(0);
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_people_grid_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.people_cards_per_row.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let current = w.get_people();
                let people: Vec<PersonRow> = (0..current.row_count())
                    .filter_map(|i| current.row_data(i))
                    .collect();
                w.set_people_grid_rows(build_person_grid_model(&people, cols));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_person_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.people_grid_cols.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let current = w.get_person_assets();
                let tiles: Vec<AssetTile> = (0..current.row_count())
                    .filter_map(|i| current.row_data(i))
                    .collect();
                w.set_person_rows(build_grouped_grid_model(&tiles, cols, 2));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_open_category(move |id, name| {
            open_collection_async(weak.clone(), c.clone(), id.to_string(), name.to_string(), false);
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_open_album(move |dir_path, name| {
            open_collection_async(weak.clone(), c.clone(), dir_path.to_string(), name.to_string(), true);
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_close_collection(move || {
            let _ = c.timeline_gen.next();
            *c.active_collection.lock() = None;
            if let Some(w) = weak.upgrade() {
                w.set_collection_assets(ModelRc::default());
                w.set_collection_rows(ModelRc::default());
                w.set_active_collection_name("".into());
                w.set_active_collection_count(0);
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_category_grid_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.category_cards_per_row.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let current = w.get_categories();
                let cats: Vec<CategoryRow> = (0..current.row_count())
                    .filter_map(|i| current.row_data(i))
                    .collect();
                w.set_category_grid_rows(build_category_grid_model(&cats, cols));
                let cur_albs = w.get_albums();
                let albs: Vec<AlbumRow> = (0..cur_albs.row_count())
                    .filter_map(|i| cur_albs.row_data(i))
                    .collect();
                w.set_album_grid_rows(build_album_grid_model(&albs, cols));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_collection_layout_changed(move |cols| {
            let cols = cols.max(1) as usize;
            c.collection_grid_cols.store(cols, Ordering::Relaxed);
            if let Some(w) = weak.upgrade() {
                let current = w.get_collection_assets();
                let tiles: Vec<AssetTile> = (0..current.row_count())
                    .filter_map(|i| current.row_data(i))
                    .collect();
                w.set_collection_rows(build_grouped_grid_model(&tiles, cols, 2));
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_save_custom_category(move |id, name, terms, sens, is_custom| {
            let id_opt = {
                let t = id.trim();
                if t.is_empty() { None } else { Some(t.to_string()) }
            };
            let name = name.trim().to_string();
            let terms = terms.trim().to_string();
            if name.is_empty() || terms.is_empty() {
                set_error(&weak, "Category name and prompt terms are required.".into());
                return;
            }
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let res = match LumenStore::open(&c2.db_path) {
                    Ok(store) => store
                        .upsert_category(id_opt.as_deref(), &name, &terms, sens, is_custom)
                        .map(|_| format!("Saved category '{name}'"))
                        .map_err(|e| format!("Save failed: {e}")),
                    Err(e) => Err(format!("DB error: {e}")),
                };
                match res {
                    Ok(msg) => {
                        clear_error(&weak2);
                        set_toast(&weak2, msg);
                    }
                    Err(err) => set_error(&weak2, err),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_delete_category(move |name| {
            let name = name.to_string();
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                match LumenStore::open(&c2.db_path) {
                    Ok(store) => match store.delete_category(&name) {
                        Ok(_) => set_toast(&weak2, format!("Deleted category '{name}'")),
                        Err(e) => set_error(&weak2, format!("Delete failed: {e}")),
                    },
                    Err(e) => set_error(&weak2, format!("DB error: {e}")),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_rescore_categories(move || {
            let c2 = c.clone();
            let weak2 = weak.clone();
            set_status(&weak, "Rescoring categories...".into());
            thread::spawn(move || {
                let msg = (|| -> Result<String, String> {
                    let store = LumenStore::open(&c2.db_path).map_err(|e| e.to_string())?;
                    ensure_builtin_categories(&store).map_err(|e| e.to_string())?;
                    let cfg = c2.config.lock().clone();
                    let mgr = ModelManager::new(c2.cache_dir.join("models")).map_err(|e| e.to_string())?;
                    let active_group = engine_group_id(cfg.active_search_engine);
                    if !mgr.is_group_ready(active_group) {
                        return Err(format!(
                            "Active search model '{active_group}' is not installed. Download or import it in Models & Setup first."
                        ));
                    }
                    let eng = open_embedding_engine(
                        &mgr,
                        cfg.active_search_engine,
                        cfg.default_execution_provider,
                        &cfg.model_ep_overrides,
                        false,
                    )
                    .map_err(|e| e.to_string())?;
                    let desc = eng.descriptor();
                    let idx = store
                        .load_vector_index(&desc.id.0, &desc.revision_tag.0, None)
                        .map_err(|e| e.to_string())?;
                    if idx.is_empty() {
                        return Err(format!(
                            "No embeddings generated yet for '{}'. Click Generate Embeddings in Models & Setup first.",
                            desc.id.0
                        ));
                    }
                    let res = rescore_categories(&store, eng.as_ref(), &idx).map_err(|e| e.to_string())?;
                    Ok(format!("Rescored {} categories", res.len()))
                })();
                match msg {
                    Ok(ok) => {
                        clear_error(&weak2);
                        set_status(&weak2, ok);
                    }
                    Err(err) => set_error(&weak2, err),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_toggle_dupes_mode(move |near| {
            *c.active_dupes_near.lock() = near;
            refresh_dupes_async(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_set_engine_config(move |eng_idx, mrl_idx, ep_idx| {
            let mut cfg = c.config.lock();
            cfg.active_search_engine = idx_to_engine(eng_idx);
            cfg.eg2_mrl_dim = idx_to_mrl(mrl_idx);
            cfg.default_execution_provider = idx_to_ep(ep_idx);
            let status = match cfg.save(&c.config_path) {
                Ok(()) => format!(
                    "Saved engine={:?} mrl={:?} ep={:?}",
                    cfg.active_search_engine, cfg.eg2_mrl_dim, cfg.default_execution_provider
                ),
                Err(e) => format!("Config save error: {e}"),
            };
            drop(cfg);
            set_status(&weak, status);
            refresh_all_async(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_set_face_model(move |model_id| {
            let id = model_id.trim().to_string();
            if id.is_empty() {
                return;
            }
            let mut cfg = c.config.lock();
            cfg.active_face_model = id.clone();
            let err = cfg.save(&c.config_path).err().map(|e| e.to_string());
            drop(cfg);
            if let Some(e) = err {
                set_error(&weak, format!("Config save error: {e}"));
            } else {
                set_status(&weak, format!("Selected face model: {id}"));
            }
            refresh_all_async(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_add_watched_dir(move |raw| {
            add_watched_dir_impl(&weak, &c, raw.trim());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_remove_watched_dir(move |raw| {
            let target = PathBuf::from(raw.to_string());
            let mut cfg = c.config.lock();
            cfg.watched_dirs.retain(|d| d != &target);
            let save_err = cfg.save(&c.config_path).err().map(|e| e.to_string());
            let dirs = cfg.watched_dirs.clone();
            drop(cfg);
            if let Some(w) = weak.upgrade() {
                w.set_watched_dirs(dirs_model(&dirs));
            }
            if let Some(err) = save_err {
                set_error(&weak, format!("Config save error: {err}"));
            } else {
                set_toast(&weak, format!("Removed watched folder {}", target.display()));
            }
            restart_watcher(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_browse_watched_dir(move || {
            let weak2 = weak.clone();
            let c2 = c.clone();
            thread::spawn(move || {
                let picked = c2.bridge.pick_folder();
                match picked {
                    Some(path) => {
                        let path_str = path.to_string_lossy().into_owned();
                        let _ = slint::invoke_from_event_loop(move || {
                            add_watched_dir_impl(&weak2, &c2, &path_str);
                        });
                    }
                    None => {
                        set_status(
                            &weak2,
                            "No folder selected (enter a path manually if zenity/kdialog is unavailable)".into(),
                        );
                    }
                }
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_download_model(move |group_id| {
            if c.download_running
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                set_toast(&weak, "Another model download is already in progress.".into());
                return;
            }
            let group_id = group_id.to_string();
            let c2 = c.clone();
            let weak2 = weak.clone();
            clear_error(&weak);
            set_status(&weak, format!("Downloading '{group_id}'..."));
            update_download_progress(&weak, true, 0.0, &group_id);
            thread::spawn(move || {
                let mut last_emit = Instant::now() - Duration::from_secs(1);
                let result = match ModelManager::new(c2.cache_dir.join("models")) {
                    Ok(mgr) => mgr
                        .download_group(&group_id, |file, done, total| {
                            if last_emit.elapsed() >= Duration::from_millis(120)
                                || total.is_some_and(|t| done >= t)
                            {
                                let (cur_mb, tot_mb) = match total {
                                    Some(t) if t > 0 => (
                                        (done / (1024 * 1024)) as usize,
                                        (t / (1024 * 1024)).max(1) as usize,
                                    ),
                                    _ => ((done / (1024 * 1024)) as usize, 0),
                                };
                                let label = if tot_mb > 0 {
                                    format!("{file} ({cur_mb}/{tot_mb} MB)")
                                } else {
                                    format!("{file} ({cur_mb} MB)")
                                };
                                let frac = scan_progress_fraction(cur_mb, tot_mb.max(1));
                                update_download_progress(&weak2, true, frac, &label);
                                last_emit = Instant::now();
                            }
                        })
                        .map(|files| format!("Installed {} file(s) for '{group_id}'", files.len()))
                        .map_err(|e| format!("Download error: {e}")),
                    Err(e) => Err(format!("ModelManager error: {e}")),
                };
                c2.download_running.store(false, Ordering::Release);
                update_download_progress(&weak2, false, 0.0, "");
                match result {
                    Ok(msg) => set_toast(&weak2, msg),
                    Err(err) => set_error(&weak2, err),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_import_model(move |group_id| {
            let group_id = group_id.to_string();
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let Some(dir) = c2.bridge.pick_folder() else {
                    return;
                };
                set_status(&weak2, format!("Importing '{group_id}' from {}...", dir.display()));
                let msg = match ModelManager::new(c2.cache_dir.join("models")) {
                    Ok(mgr) => match mgr.import_local_group(&group_id, &dir) {
                        Ok(files) => format!("Imported {} verified file(s) for '{group_id}'", files.len()),
                        Err(e) => format!("Import error: {e}"),
                    },
                    Err(e) => format!("ModelManager error: {e}"),
                };
                set_status(&weak2, msg);
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_index_now(move || {
            start_background_index(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_face_index(move || {
            start_background_face_index(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_ocr_index(move || {
            start_background_ocr_index(weak.clone(), c.clone());
        });
    }
    {
        let c = ctx.clone();
        window.on_timeline_visible_rows_changed(move |first, last| {
            enqueue_visible_timeline_thumbs(&c, first, last);
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_load_more_timeline(move || {
            c.timeline_limit.fetch_add(500, Ordering::AcqRel);
            refresh_timeline_async(weak.clone(), c.clone());
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_remove_model(move |group_id| {
            let group_id = group_id.to_string();
            let c2 = c.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let res = match ModelManager::new(c2.cache_dir.join("models")) {
                    Ok(mgr) => mgr
                        .remove_group(&group_id)
                        .map(|_| format!("Removed '{group_id}'"))
                        .map_err(|e| format!("Failed to remove '{group_id}': {e}")),
                    Err(e) => Err(format!("ModelManager error: {e}")),
                };
                match res {
                    Ok(msg) => set_toast(&weak2, msg),
                    Err(err) => set_error(&weak2, err),
                }
                refresh_all_async(weak2, c2);
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_save_handover_config(move |url, secret, hmac, remote_search| {
            let mut cfg = c.config.lock();
            let url_s = url.trim().to_string();
            cfg.handover.server_url = url_s.clone();
            cfg.handover.access_secret = secret.to_string();
            cfg.handover.auth_mode = if hmac {
                HandoverAuthMode::Hmac
            } else {
                HandoverAuthMode::Bearer
            };
            cfg.handover.remote_search = remote_search;
            cfg.handover.enabled = !url_s.is_empty();
            let save_res = cfg.save(&c.config_path);
            drop(cfg);
            if let Err(e) = save_res {
                set_error(&weak, format!("Handover config save error: {e}"));
                return;
            }
            let (warn, kind) = if url_s.starts_with("http://") {
                ("Saved (warning: plain http:// is unencrypted)", 0)
            } else {
                ("Handover configuration saved", 1)
            };
            if let Some(w) = weak.upgrade() {
                w.set_handover_status(warn.into());
                w.set_handover_status_kind(kind);
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_test_handover(move || {
            let cfg = c.config.lock().handover.clone();
            let weak2 = weak.clone();
            thread::spawn(move || {
                let (status, kind) = match HandoverClient::new(cfg) {
                    Ok(client) => match client.test_connection() {
                        Ok(h) => (
                            format!("Connected: status={:?} engines={:?}", h.status, h.engines),
                            1,
                        ),
                        Err(e) => (format!("Failed: {e}"), 2),
                    },
                    Err(e) => (format!("Config error: {e}"), 2),
                };
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w) = weak2.upgrade() {
                        w.set_handover_status(status.into());
                        w.set_handover_status_kind(kind);
                    }
                });
            });
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_set_auto_scan_config(move |run_on_startup, embed, face, ocr, max_pending| {
            let mut cfg = c.config.lock();
            cfg.auto_scan.run_on_startup = run_on_startup;
            cfg.auto_scan.embed_enabled = embed;
            cfg.auto_scan.face_enabled = face;
            cfg.auto_scan.ocr_enabled = ocr;
            cfg.auto_scan.max_auto_pending = max_pending.max(0) as usize;
            let summary = format_paused_summary(&cfg.auto_scan);
            let err = cfg.save(&c.config_path).err().map(|e| e.to_string());
            drop(cfg);
            if let Some(e) = err {
                set_error(&weak, format!("Config save error: {e}"));
            } else if let Some(w) = weak.upgrade() {
                w.set_auto_paused_summary(summary.into());
            }
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_scan_all(move || {
            start_background_scan_all(weak.clone(), c.clone(), false);
        });
    }
    {
        let weak = window.as_weak();
        let c = ctx.clone();
        window.on_run_scan_now(move || {
            start_background_scan(weak.clone(), c.clone());
        });
    }
    {
        let c = ctx.clone();
        let weak = window.as_weak();
        window.on_cancel_scan(move || {
            c.user_cancelled.store(true, Ordering::Release);
            c.scan_cancel.lock().store(true, Ordering::Relaxed);
            set_status(&weak, "Stopping scan...".into());
        });
    }

    Ok((window, ctx))
}

/// Loads cached UI state, starts the file watcher (on desktop), and kicks off smart startup scanning.
pub fn start_background_services(
    weak: slint::Weak<MainWindow>,
    ctx: Arc<UiContext>,
    run_auto_scan: bool,
) {
    refresh_all_async(weak.clone(), ctx.clone());
    #[cfg(not(target_os = "android"))]
    restart_watcher(weak.clone(), ctx.clone());
    if run_auto_scan {
        let has_dirs = !ctx.config.lock().watched_dirs.is_empty();
        if has_dirs {
            start_background_scan_all(weak, ctx, true);
        }
    }
}

/// Cleanly stops background watcher, thumbnail loader, and scanning threads on shutdown.
pub fn shutdown_ui(ctx: &Arc<UiContext>) {
    ctx.thumb_loader.stop();
    if let Some(stop) = ctx.watcher_stop.lock().take() {
        stop.store(true, Ordering::Relaxed);
    }
    ctx.scan_cancel.lock().store(true, Ordering::Relaxed);
}

pub fn refresh_all_async(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    refresh_timeline_async(weak.clone(), ctx.clone());
    refresh_dupes_async(weak.clone(), ctx.clone());
    thread::spawn(move || {
        let store = match LumenStore::open(&ctx.db_path) {
            Ok(s) => s,
            Err(e) => {
                set_status(&weak, format!("DB error: {e}"));
                return;
            }
        };
        let _ = ensure_builtin_categories(&store);
        let stats = store.stats().unwrap_or_default();
        let people_db = store.list_persons().unwrap_or_default();
        let cats_db = store.list_categories().unwrap_or_default();
        let albums_db = store.list_folder_albums().unwrap_or_default();
        let thumb_root = ctx.cache_dir.join("thumbs");

        // Load cropped face cover thumbnail for each Person (from RAM LRU / cached 512px thumb).
        let people_prepared: Vec<_> = people_db
            .into_iter()
            .map(|p| {
                let cover = store
                    .get_person_cover(&p.id)
                    .ok()
                    .flatten()
                    .and_then(|c| load_face_cover_rgba(&ctx, &thumb_root, &c));
                (p, cover)
            })
            .collect();

        // Load top-scoring cover thumbnail for each Category (from LRU cache / disk).
        let cats_prepared: Vec<_> = cats_db
            .into_iter()
            .map(|cat| {
                let cover = store
                    .list_category_assets(&cat.id)
                    .ok()
                    .and_then(|list| list.into_iter().next())
                    .and_then(|(aid, _)| store.get_asset(aid).ok().flatten())
                    .and_then(|a| load_cached_thumb_rgba(&ctx, &thumb_root, &a.sha256, 512));
                (cat, cover)
            })
            .collect();

        // Load cover thumbnail for each directory-based Album (newest item in folder).
        let albums_prepared: Vec<_> = albums_db
            .into_iter()
            .map(|alb| {
                let cover = load_cached_thumb_rgba(&ctx, &thumb_root, &alb.cover_asset.sha256, 512);
                (alb, cover)
            })
            .collect();

        let cfg = ctx.config.lock().clone();
        let active_desc = engine_descriptor(cfg.active_search_engine, "cpu");
        let active_group = engine_group_id(cfg.active_search_engine);
        let (embedded_cnt, total_embeddable) = store
            .embedding_coverage(&active_desc.id.0, &active_desc.revision_tag.0)
            .unwrap_or((0, stats.total_assets));
        let (models_info, active_installed, face_installed, ocr_installed) =
            ModelManager::new(ctx.cache_dir.join("models"))
                .ok()
                .map(|mgr| {
                    let installed = mgr.is_group_ready(active_group);
                    let face_ready = mgr.is_group_ready(&cfg.active_face_model)
                        || mgr.is_group_ready("face-balanced")
                        || mgr.is_group_ready("face-accurate");
                    let ocr_ready = mgr.is_group_ready("ocr-core");
                    let rows = mgr
                        .manifest()
                        .groups
                        .iter()
                        .map(|g| {
                            let engine_index = match g.id.as_str() {
                                "embeddinggemma-2" => 2,
                                "clip-vit-b32" => 3,
                                "siglip2-naflex-base-int8" => 4,
                                _ => -1,
                            };
                            let total_bytes: u64 = g
                                .artifacts
                                .iter()
                                .filter_map(|a| a.size_bytes)
                                .sum();
                            let size_label = if total_bytes > 0 {
                                format_bytes(total_bytes)
                            } else {
                                String::new()
                            };
                            ModelRow {
                                id: g.id.clone().into(),
                                display_name: g.display_name.clone().into(),
                                description: g.description.clone().into(),
                                category: g.category.clone().into(),
                                revision_tag: g.revision_tag.clone().into(),
                                size_label: size_label.into(),
                                installed: mgr.is_group_ready(&g.id),
                                is_local_only: g.artifacts.iter().all(|a| a.url.is_none()),
                                engine_index,
                            }
                        })
                        .collect::<Vec<_>>();
                    (Some(rows), installed, face_ready, ocr_ready)
                })
                .unwrap_or((None, false, false, false));

        let coverage_label = format!(
            "{embedded_cnt} / {total_embeddable} embedded • {}",
            active_desc.id.0
        );
        let auto_summary = format_paused_summary(&cfg.auto_scan);

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak.upgrade() {
                w.set_auto_paused_summary(auto_summary.into());
                w.set_stats_summary(
                    format!(
                        "{} items • {} fav • {} dup",
                        stats.total_assets, stats.favorites, stats.exact_duplicate_groups
                    )
                    .into(),
                );
                w.set_total_assets(stats.total_assets as i32);
                w.set_favorite_count(stats.favorites as i32);
                w.set_duplicate_count(stats.exact_duplicate_groups as i32);
                w.set_people_count(people_prepared.len() as i32);
                w.set_category_count(cats_prepared.len() as i32);
                w.set_index_coverage_text(coverage_label.into());
                w.set_has_active_embeddings(embedded_cnt > 0);
                w.set_active_engine_installed(active_installed);
                w.set_face_model_installed(face_installed);
                w.set_ocr_model_installed(ocr_installed);
                let p_rows: Vec<PersonRow> = people_prepared
                    .into_iter()
                    .map(|(p, cover_opt)| {
                        let cover = cover_opt.map(|d| thumb_to_slint_image(&d));
                        PersonRow {
                            id: p.id.into(),
                            name: p.display_name.unwrap_or_else(|| "Unnamed".into()).into(),
                            subtitle: format_face_count(p.face_count).into(),
                            face_count: p.face_count as i32,
                            is_hidden: p.is_hidden,
                            has_cover: cover.is_some(),
                            cover: cover.unwrap_or_default(),
                        }
                    })
                    .collect();
                let ppl_cols = ctx.people_cards_per_row.load(Ordering::Relaxed).max(1);
                w.set_people_grid_rows(build_person_grid_model(&p_rows, ppl_cols));
                w.set_people(ModelRc::from(Rc::new(VecModel::from(p_rows))));

                let c_rows: Vec<CategoryRow> = cats_prepared
                    .into_iter()
                    .map(|(c, cover_opt)| {
                        let cover = cover_opt.map(|d| thumb_to_slint_image(&d));
                        CategoryRow {
                            id: c.id.into(),
                            name: c.name.into(),
                            prompt_terms: c.prompt_terms.into(),
                            sensitivity: c.sensitivity,
                            is_custom: c.is_custom,
                            asset_count: c.asset_count as i32,
                            has_cover: cover.is_some(),
                            cover: cover.unwrap_or_default(),
                        }
                    })
                    .collect();
                let cat_cols = ctx.category_cards_per_row.load(Ordering::Relaxed).max(1);
                w.set_category_grid_rows(build_category_grid_model(&c_rows, cat_cols));
                w.set_categories(ModelRc::from(Rc::new(VecModel::from(c_rows))));

                let a_rows: Vec<AlbumRow> = albums_prepared
                    .into_iter()
                    .map(|(alb, cover_opt)| {
                        let cover = cover_opt.map(|d| thumb_to_slint_image(&d));
                        AlbumRow {
                            id: alb.dir_path.into(),
                            name: alb.display_name.into(),
                            subtitle: format!("{} items", alb.asset_count).into(),
                            asset_count: alb.asset_count as i32,
                            has_cover: cover.is_some(),
                            cover: cover.unwrap_or_default(),
                        }
                    })
                    .collect();
                w.set_album_grid_rows(build_album_grid_model(&a_rows, cat_cols));
                w.set_albums(ModelRc::from(Rc::new(VecModel::from(a_rows))));

                if let Some(ms) = models_info {
                    let search_ms: Vec<ModelRow> = ms.iter().filter(|m| m.category == "search").cloned().collect();
                    let face_ms: Vec<ModelRow> = ms.iter().filter(|m| m.category == "face").cloned().collect();
                    let ocr_ms: Vec<ModelRow> = ms.iter().filter(|m| m.category == "ocr").cloned().collect();
                    let cutout_ms: Vec<ModelRow> = ms.iter().filter(|m| m.category == "cutout").cloned().collect();
                    w.set_search_models(ModelRc::from(Rc::new(VecModel::from(search_ms))));
                    w.set_face_models(ModelRc::from(Rc::new(VecModel::from(face_ms))));
                    w.set_ocr_models(ModelRc::from(Rc::new(VecModel::from(ocr_ms))));
                    w.set_cutout_models(ModelRc::from(Rc::new(VecModel::from(cutout_ms))));
                    w.set_models(ModelRc::from(Rc::new(VecModel::from(ms))));
                }
            }
        });
    });
}

fn enqueue_visible_timeline_thumbs(ctx: &Arc<UiContext>, first_row: i32, last_row: i32) {
    let generation = ctx.timeline_gen.counter.load(Ordering::Acquire);
    let rows = ctx.timeline_rows_meta.lock();
    if rows.is_empty() {
        return;
    }
    let start = first_row.max(0) as usize;
    let end = (last_row.max(0) as usize).min(rows.len().saturating_sub(1));
    if start > end {
        return;
    }
    let mut batch = Vec::new();
    let cache = ctx.thumb_cache.lock();
    for r in &rows[start..=end] {
        for a in r {
            let base = resolve_thumb_key(&a.sha256, &a.path, a.size_bytes, a.mtime_ms);
            let k256 = format!("{base}_{GRID_THUMB_EDGE}");
            let k512 = format!("{}_512", a.sha256);
            if cache.contains(&k256) || (a.sha256.len() >= 2 && cache.contains(&k512)) {
                continue;
            }
            batch.push(ThumbRequest {
                asset_id: a.id.0,
                path: a.path.clone(),
                sha256: a.sha256.clone(),
                size_bytes: a.size_bytes,
                mtime_ms: a.mtime_ms,
                kind: a.kind,
                orientation: a.orientation,
                max_edge: GRID_THUMB_EDGE,
                generation,
            });
        }
    }
    drop(cache);
    drop(rows);
    ctx.thumb_loader.request_visible(batch, generation);
}

fn flush_completed_timeline_thumbs(weak: &slint::Weak<MainWindow>, ctx: &Arc<UiContext>) {
    let generation = ctx.timeline_gen.counter.load(Ordering::Acquire);
    let completed = ctx.thumb_loader.take_completed(generation);
    if completed.is_empty() {
        return;
    }
    let Some(w) = weak.upgrade() else {
        return;
    };
    let rows_rc = w.get_asset_rows();
    let slots = ctx.timeline_slot_map.lock();
    for item in completed {
        let Some(&(row_idx, col_idx)) = slots.get(&item.asset_id) else {
            continue;
        };
        let Some(row) = rows_rc.row_data(row_idx) else {
            continue;
        };
        let Some(items_vec) = row.items.as_any().downcast_ref::<VecModel<AssetTile>>() else {
            continue;
        };
        let Some(mut tile) = items_vec.row_data(col_idx) else {
            continue;
        };
        tile.thumb = thumb_to_slint_image(&item.thumb);
        tile.has_thumb = true;
        items_vec.set_row_data(col_idx, tile);
    }
}

fn refresh_timeline_async(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    let token = ctx.timeline_gen.next();
    ctx.thumb_loader.reset_generation(token);
    let filter = *ctx.active_timeline_filter.lock();
    thread::spawn(move || {
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let limit = ctx.timeline_limit.load(Ordering::Acquire).max(100);
        let (kind_filter, fav_filter) = match filter {
            1 => (None, true),
            2 => (Some(AssetKind::Image), false),
            3 => (Some(AssetKind::Video), false),
            _ => (None, false),
        };
        let (filtered, total_matching) = store
            .list_assets_filtered(kind_filter, fav_filter, limit, 0)
            .unwrap_or_default();
        let shown_count = filtered.len();
        let has_more_raw = total_matching > shown_count;
        let count_label = format!("Showing {shown_count} of {total_matching}");
        let ids: Vec<i64> = filtered.iter().map(|a| a.id.0).collect();

        if !ctx.timeline_gen.is_current(token) {
            return;
        }
        *ctx.visible_asset_ids.lock() = ids;

        let cols = ctx.grid_cols.load(Ordering::Relaxed).max(1);
        let group_mode = ctx.group_mode.load(Ordering::Relaxed);
        let today = Local::now().date_naive();
        let keyed: Vec<(Asset, String)> = filtered
            .into_iter()
            .map(|a| {
                let dk = format_date_key(a.captured_at.unwrap_or(a.mtime_ms / 1000));
                (a, dk)
            })
            .collect();
        let grouped_assets =
            group_tiles_by_date(&keyed, cols, group_mode, today, |(_, dk)| dk.as_str());

        let mut rows_meta: Vec<Vec<Asset>> = Vec::with_capacity(grouped_assets.len());
        let mut slot_map = std::collections::HashMap::with_capacity(keyed.len());
        for (row_idx, gr) in grouped_assets.iter().enumerate() {
            if let GroupedGridRow::Tiles(items) = gr {
                for (col_idx, (a, _)) in items.iter().enumerate() {
                    slot_map.insert(a.id.0, (row_idx, col_idx));
                }
                rows_meta.push(items.iter().map(|(a, _)| a.clone()).collect());
            } else {
                rows_meta.push(Vec::new());
            }
        }
        *ctx.timeline_rows_meta.lock() = rows_meta;
        *ctx.timeline_slot_map.lock() = slot_map;

        let ctx_ui = ctx.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if !ctx_ui.timeline_gen.is_current(token) {
                return;
            }
            if let Some(w) = weak.upgrade() {
                let cache = ctx_ui.thumb_cache.lock();
                let to_tile = |a: &Asset| -> AssetTile {
                    let base = resolve_thumb_key(&a.sha256, &a.path, a.size_bytes, a.mtime_ms);
                    let k256 = format!("{base}_{GRID_THUMB_EDGE}");
                    let thumb_opt = cache
                        .peek(&k256)
                        .cloned()
                        .or_else(|| {
                            if a.sha256.len() >= 2 {
                                cache.peek(&format!("{}_512", a.sha256)).cloned()
                            } else {
                                None
                            }
                        });
                    let thumb = thumb_opt.map(|d| thumb_to_slint_image(&d));
                    let filename = a
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let dims = match (a.width, a.height) {
                        (Some(wi), Some(hi)) => format!("{wi}×{hi}"),
                        _ => "unknown".into(),
                    };
                    let meta_label = format!("{}  •  {}", dims, format_bytes(a.size_bytes));
                    let ts_secs = a.captured_at.unwrap_or(a.mtime_ms / 1000);
                    let date_key = format_date_key(ts_secs);
                    AssetTile {
                        id: a.id.0 as i32,
                        filename: filename.into(),
                        path: a.path.to_string_lossy().into_owned().into(),
                        meta_label: meta_label.into(),
                        date_key: date_key.into(),
                        is_video: a.kind == AssetKind::Video,
                        is_favorite: a.is_favorite,
                        badge: if a.is_corrupt { "CORRUPT".into() } else { "".into() },
                        has_thumb: thumb.is_some(),
                        thumb: thumb.unwrap_or_default(),
                    }
                };

                let grid_rows: Vec<AssetGridRow> = grouped_assets
                    .iter()
                    .map(|row| match row {
                        GroupedGridRow::MajorHeader { title, count } => AssetGridRow {
                            is_header: true,
                            is_major_header: true,
                            header_title: title.clone().into(),
                            header_count: format_item_count(*count).into(),
                            items: ModelRc::default(),
                        },
                        GroupedGridRow::DayHeader { title, count } => AssetGridRow {
                            is_header: true,
                            is_major_header: false,
                            header_title: title.clone().into(),
                            header_count: format_item_count(*count).into(),
                            items: ModelRc::default(),
                        },
                        GroupedGridRow::Tiles(items) => AssetGridRow {
                            is_header: false,
                            is_major_header: false,
                            header_title: "".into(),
                            header_count: "".into(),
                            items: ModelRc::from(Rc::new(VecModel::from(
                                items.iter().map(|(a, _)| to_tile(a)).collect::<Vec<_>>(),
                            ))),
                        },
                    })
                    .collect();

                let flat_tiles: Vec<AssetTile> = keyed.iter().map(|(a, _)| to_tile(a)).collect();
                drop(cache);

                w.set_asset_rows(ModelRc::from(Rc::new(VecModel::from(grid_rows))));
                w.set_assets(ModelRc::from(Rc::new(VecModel::from(flat_tiles))));
                w.set_timeline_has_more(has_more_raw);
                w.set_timeline_count_label(count_label.into());

                // Kick off visible thumbnails immediately after first blank-square paint.
                enqueue_visible_timeline_thumbs(&ctx_ui, 0, 14);
            }
        });
    });
}

fn refresh_dupes_async(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    let near = *ctx.active_dupes_near.lock();
    thread::spawn(move || {
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let thumb_root = ctx.cache_dir.join("thumbs");
        let mut raw_rows: Vec<(String, Asset, String, bool)> = Vec::new();
        if near {
            let cfg = ctx.config.lock().clone();
            let desc = engine_descriptor(cfg.active_search_engine, "cpu");
            let mrl = if desc.supports_mrl {
                Some(cfg.eg2_mrl_dim.as_usize())
            } else {
                None
            };
            if let Ok(idx) = store.load_vector_index(&desc.id.0, &desc.revision_tag.0, mrl) {
                if let Ok(groups) = store.resolve_near_duplicates(&idx, cfg.near_duplicate_threshold) {
                    for (gi, g) in groups.into_iter().enumerate() {
                        let label = format!("Near Group {} (sim ≥ {:.3})", gi + 1, g.min_pair_similarity);
                        for (i, a) in g.assets.into_iter().enumerate() {
                            let detail = format!(
                                "{}×{} • {}",
                                a.width.unwrap_or(0),
                                a.height.unwrap_or(0),
                                format_bytes(a.size_bytes)
                            );
                            raw_rows.push((label.clone(), a, detail, i == 0));
                        }
                    }
                }
            }
        } else if let Ok(groups) = store.find_exact_duplicates() {
            for (gi, g) in groups.into_iter().enumerate() {
                let label = format!("Group {} ({} reclaim)", gi + 1, format_bytes(g.reclaimable_bytes));
                for (i, a) in g.assets.into_iter().enumerate() {
                    let detail = format!("{} • {}", format_bytes(a.size_bytes), a.path.display());
                    raw_rows.push((label.clone(), a, detail, i == 0));
                }
            }
        }
        let prepared: Vec<(String, Asset, String, bool, Option<Arc<DecodedThumb>>)> = raw_rows
            .into_par_iter()
            .map(|(label, a, detail, is_keeper)| {
                let thumb = load_cached_thumb_rgba(&ctx, &thumb_root, &a.sha256, 512);
                (label, a, detail, is_keeper, thumb)
            })
            .collect();
        let visible_dupe_ids: Vec<i64> = prepared.iter().map(|(_, a, _, _, _)| a.id.0).collect();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak.upgrade() {
                let rows: Vec<DuplicateItem> = prepared
                    .into_iter()
                    .map(|(label, a, detail, is_keeper, thumb_opt)| {
                        let thumb = thumb_opt.map(|d| thumb_to_slint_image(&d));
                        DuplicateItem {
                            group_label: label.into(),
                            asset_id: a.id.0 as i32,
                            filename: a
                                .path
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default()
                                .into(),
                            detail: detail.into(),
                            is_keeper,
                            has_thumb: thumb.is_some(),
                            thumb: thumb.unwrap_or_default(),
                        }
                    })
                    .collect();
                if w.get_active_tab() == 4 {
                    *ctx.visible_asset_ids.lock() = visible_dupe_ids;
                }
                w.set_duplicates(ModelRc::from(Rc::new(VecModel::from(rows))));
            }
        });
    });
}

fn open_viewer_async(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>, id: i64) {
    let token = ctx.viewer_gen.next();
    thread::spawn(move || {
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let Ok(Some(asset)) = store.get_asset(AssetId(id)) else {
            return;
        };
        let thumb_root = ctx.cache_dir.join("thumbs");
        let (rgba_opt, codes, fallback_thumb) = if asset.kind == AssetKind::Image && !asset.is_corrupt {
            match decode_image(&asset.path, asset.orientation) {
                Ok(dec) => {
                    let qr = scan_barcodes(&dec.image, 1280);
                    let preview = dec.into_thumbnail(1600).to_rgba8();
                    let (w, h) = preview.dimensions();
                    (Some((w, h, preview.into_raw())), qr, None)
                }
                Err(_) => {
                    let fb = load_cached_thumb_rgba(&ctx, &thumb_root, &asset.sha256, 512);
                    (None, Vec::new(), fb)
                }
            }
        } else {
            let fb = load_cached_thumb_rgba(&ctx, &thumb_root, &asset.sha256, 512);
            (None, Vec::new(), fb)
        };

        let (can_prev, can_next) = {
            let ids = ctx.visible_asset_ids.lock();
            if let Some(pos) = ids.iter().position(|&aid| aid == asset.id.0) {
                (pos > 0, pos + 1 < ids.len())
            } else {
                (false, false)
            }
        };

        if !ctx.viewer_gen.is_current(token) {
            return;
        }
        let _ = slint::invoke_from_event_loop(move || {
            if !ctx.viewer_gen.is_current(token) {
                return;
            }
            if let Some(w) = weak.upgrade() {
                w.set_viewer_open(true);
                w.set_viewer_asset_id(asset.id.0 as i32);
                w.set_viewer_filename(
                    asset
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                        .into(),
                );
                w.set_viewer_path(asset.path.to_string_lossy().into_owned().into());
                w.set_viewer_favorite(asset.is_favorite);
                w.set_viewer_is_video(asset.kind == AssetKind::Video);
                w.set_viewer_is_corrupt(asset.is_corrupt);
                w.set_viewer_can_prev(can_prev);
                w.set_viewer_can_next(can_next);
                w.set_viewer_scale(1.0);
                w.set_viewer_rotation(0.0);
                let _ = ctx.viewer_feedback_gen.next();
                w.set_viewer_feedback("".into());
                w.set_viewer_feedback_error(false);
                let ts = asset.captured_at.unwrap_or(asset.mtime_ms / 1000);
                let date_label = Local
                    .timestamp_opt(ts, 0)
                    .single()
                    .map(|dt| dt.format("%Y-%m-%d %H:%M").to_string())
                    .unwrap_or_default();
                let meta = format!(
                    "{}×{}  •  {}  •  {}  •  {}",
                    asset.width.unwrap_or(0),
                    asset.height.unwrap_or(0),
                    format_bytes(asset.size_bytes),
                    asset.mime_type,
                    date_label
                );
                w.set_viewer_meta(meta.into());
                if let Some((iw, ih, bytes)) = rgba_opt {
                    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&bytes, iw, ih);
                    w.set_viewer_image(Image::from_rgba8(buf));
                    w.set_viewer_has_image(true);
                    w.set_viewer_has_fallback_thumb(false);
                } else {
                    w.set_viewer_has_image(false);
                    if let Some(fb) = fallback_thumb {
                        w.set_viewer_fallback_thumb(thumb_to_slint_image(&fb));
                        w.set_viewer_has_fallback_thumb(true);
                    } else {
                        w.set_viewer_has_fallback_thumb(false);
                    }
                }
                let chips: Vec<BarcodeChip> = codes
                    .into_iter()
                    .map(|c| BarcodeChip {
                        format: c.format.into(),
                        payload: c.payload.into(),
                    })
                    .collect();
                w.set_viewer_barcodes(ModelRc::from(Rc::new(VecModel::from(chips))));
            }
        });
    });
}

fn step_viewer(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>, delta: isize) {
    let Some(w) = weak.upgrade() else {
        return;
    };
    let current = w.get_viewer_asset_id() as i64;
    let ids = ctx.visible_asset_ids.lock().clone();
    if let Some(pos) = ids.iter().position(|&id| id == current) {
        let next = pos as isize + delta;
        if next >= 0 && (next as usize) < ids.len() {
            open_viewer_async(weak, ctx, ids[next as usize]);
        }
    }
}

fn load_cached_thumb_rgba(
    ctx: &UiContext,
    thumb_root: &Path,
    sha256: &str,
    max_edge: u32,
) -> Option<Arc<DecodedThumb>> {
    if sha256.len() < 2 {
        return None;
    }
    let key = format!("{sha256}_{max_edge}");
    if let Some(hit) = ctx.thumb_cache.lock().get(&key).cloned() {
        return Some(hit);
    }
    let path = thumb_root.join(&sha256[..2]).join(format!("{key}.jpg"));
    if !path.exists() {
        return None;
    }
    let img = image::open(&path).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    let decoded = Arc::new(DecodedThumb {
        width,
        height,
        rgba: img.into_raw(),
    });
    ctx.thumb_cache.lock().put(key, decoded.clone());
    Some(decoded)
}

fn thumb_to_slint_image(d: &DecodedThumb) -> Image {
    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&d.rgba, d.width, d.height);
    Image::from_rgba8(buf)
}

fn dirs_model(dirs: &[PathBuf]) -> ModelRc<slint::SharedString> {
    let items: Vec<slint::SharedString> = dirs
        .iter()
        .map(|d| d.to_string_lossy().into_owned().into())
        .collect();
    ModelRc::from(Rc::new(VecModel::from(items)))
}

pub fn add_watched_dirs_batch(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    raw_dirs: &[PathBuf],
) {
    let mut cfg = ctx.config.lock();
    let mut added = 0usize;
    for path in raw_dirs {
        if !path.is_dir() {
            continue;
        }
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        if !cfg.watched_dirs.contains(&canonical) {
            cfg.watched_dirs.push(canonical);
            added += 1;
        }
    }
    if added == 0 {
        return;
    }
    let _ = cfg.save(&ctx.config_path);
    let dirs = cfg.watched_dirs.clone();
    drop(cfg);
    if let Some(w) = weak.upgrade() {
        w.set_watched_dirs(dirs_model(&dirs));
        w.set_status_text(format!("Added {added} media folder(s)").into());
    }
    #[cfg(not(target_os = "android"))]
    restart_watcher(weak.clone(), ctx.clone());
}

pub fn add_watched_dir_impl(weak: &slint::Weak<MainWindow>, ctx: &Arc<UiContext>, raw: &str) {
    if raw.is_empty() {
        set_status(weak, "Enter a directory path first".into());
        return;
    }
    let path = PathBuf::from(raw);
    if !path.is_dir() {
        set_status(weak, format!("Directory does not exist: {}", path.display()));
        return;
    }
    let canonical = path.canonicalize().unwrap_or(path);
    let mut cfg = ctx.config.lock();
    if !cfg.watched_dirs.contains(&canonical) {
        cfg.watched_dirs.push(canonical.clone());
    }
    let status = match cfg.save(&ctx.config_path) {
        Ok(()) => format!("Added watched folder {}", canonical.display()),
        Err(e) => format!("Config save error: {e}"),
    };
    let dirs = cfg.watched_dirs.clone();
    drop(cfg);
    if let Some(w) = weak.upgrade() {
        w.set_watched_dirs(dirs_model(&dirs));
        w.set_new_watched_dir("".into());
        w.set_status_text(status.into());
    }
    restart_watcher(weak.clone(), ctx.clone());
    start_background_scan(weak.clone(), ctx.clone());
}

fn build_grouped_grid_model(
    tiles: &[AssetTile],
    cols: usize,
    group_mode: usize,
) -> ModelRc<AssetGridRow> {
    let today = Local::now().date_naive();
    let grouped = group_tiles_by_date(tiles, cols, group_mode, today, |t| t.date_key.as_str());
    let rows: Vec<AssetGridRow> = grouped
        .into_iter()
        .map(|row| match row {
            GroupedGridRow::MajorHeader { title, count } => AssetGridRow {
                is_header: true,
                is_major_header: true,
                header_title: title.into(),
                header_count: format_item_count(count).into(),
                items: ModelRc::default(),
            },
            GroupedGridRow::DayHeader { title, count } => AssetGridRow {
                is_header: true,
                is_major_header: false,
                header_title: title.into(),
                header_count: format_item_count(count).into(),
                items: ModelRc::default(),
            },
            GroupedGridRow::Tiles(items) => AssetGridRow {
                is_header: false,
                is_major_header: false,
                header_title: "".into(),
                header_count: "".into(),
                items: ModelRc::from(Rc::new(VecModel::from(items))),
            },
        })
        .collect();
    ModelRc::from(Rc::new(VecModel::from(rows)))
}

fn update_scan_progress(
    weak: &slint::Weak<MainWindow>,
    active: bool,
    phase: &str,
    done: usize,
    total: usize,
    current_file: &str,
) {
    let phase = phase.to_string();
    let counts = if total > 0 {
        format!("{done} / {total}")
    } else {
        String::new()
    };
    let frac = scan_progress_fraction(done, total);
    let current = current_file.to_string();
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_scan_active(active);
            w.set_scan_phase(phase.into());
            w.set_scan_counts(counts.into());
            w.set_scan_progress(frac);
            w.set_scan_current_file(current.into());
        }
    });
}

fn persist_pipeline_paused(weak: &slint::Weak<MainWindow>, ctx: &Arc<UiContext>, kind: PipelineKind, paused: bool) {
    let (changed, summary) = {
        let mut cfg = ctx.config.lock();
        let slot = match kind {
            PipelineKind::Embed => &mut cfg.auto_scan.embed_paused,
            PipelineKind::Face => &mut cfg.auto_scan.face_paused,
            PipelineKind::Ocr => &mut cfg.auto_scan.ocr_paused,
        };
        if *slot == paused {
            (false, String::new())
        } else {
            *slot = paused;
            let _ = cfg.save(&ctx.config_path);
            (true, format_paused_summary(&cfg.auto_scan))
        }
    };
    if changed {
        let weak = weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak.upgrade() {
                w.set_auto_paused_summary(summary.into());
            }
        });
    }
}

fn resolve_face_tier(mgr: &ModelManager, preferred_id: &str) -> Option<FaceTier> {
    let preferred = if preferred_id == "face-accurate" {
        FaceTier::Accurate
    } else {
        FaceTier::Balanced
    };
    if mgr.is_group_ready(preferred.group_id()) {
        Some(preferred)
    } else if mgr.is_group_ready(FaceTier::Balanced.group_id()) {
        Some(FaceTier::Balanced)
    } else if mgr.is_group_ready(FaceTier::Accurate.group_id()) {
        Some(FaceTier::Accurate)
    } else {
        None
    }
}

fn start_background_index(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    start_single_ai_phase(weak, ctx, PipelineKind::Embed);
}

fn start_background_face_index(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    start_single_ai_phase(weak, ctx, PipelineKind::Face);
}

fn start_background_ocr_index(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    start_single_ai_phase(weak, ctx, PipelineKind::Ocr);
}

fn start_single_ai_phase(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>, kind: PipelineKind) {
    if ctx
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        set_status(&weak, "Another scan or indexing job is already running".into());
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    ctx.user_cancelled.store(false, Ordering::Release);
    *ctx.scan_cancel.lock() = cancel.clone();
    clear_error(&weak);
    // Manual single-phase start explicitly resumes this pipeline.
    persist_pipeline_paused(&weak, &ctx, kind, false);

    thread::spawn(move || {
        let res = match kind {
            PipelineKind::Embed => run_embed_phase(&weak, &ctx, &cancel),
            PipelineKind::Face => run_face_phase(&weak, &ctx, &cancel),
            PipelineKind::Ocr => run_ocr_phase(&weak, &ctx, &cancel),
        };
        let user_stopped = ctx.user_cancelled.load(Ordering::Acquire);
        ctx.scan_running.store(false, Ordering::Release);
        update_scan_progress(&weak, false, "", 0, 0, "");
        match res {
            Ok((msg, cancelled_early)) => {
                if cancelled_early && user_stopped {
                    persist_pipeline_paused(&weak, &ctx, kind, true);
                }
                set_status(&weak, msg);
            }
            Err(err) => {
                persist_pipeline_paused(&weak, &ctx, kind, true);
                set_error(&weak, err);
            }
        }
        refresh_all_async(weak, ctx);
    });
}

pub fn start_background_scan_all(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>, is_startup: bool) {
    if ctx
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        if !is_startup {
            set_status(&weak, "Another scan or indexing job is already running".into());
        }
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    ctx.user_cancelled.store(false, Ordering::Release);
    *ctx.scan_cancel.lock() = cancel.clone();
    clear_error(&weak);
    update_scan_progress(&weak, true, "Discovering", 0, 0, "");

    thread::spawn(move || {
        let mut summaries = Vec::new();
        let mut skipped_notes = Vec::new();
        let mut had_error: Option<String> = None;

        // 1. Always run filesystem SourceSync first so pending counts reflect current disk state.
        match run_source_sync_phase(&weak, &ctx, &cancel) {
            Ok((msg, cancelled_early)) => {
                summaries.push(msg);
                if cancelled_early {
                    ctx.scan_running.store(false, Ordering::Release);
                    update_scan_progress(&weak, false, "", 0, 0, "");
                    set_status(&weak, summaries.join(" • "));
                    refresh_all_async(weak, ctx);
                    return;
                }
            }
            Err(err) => {
                had_error = Some(err);
            }
        }

        if had_error.is_none() {
            let cfg = ctx.config.lock().clone();
            let auto = cfg.auto_scan.clone();
            let should_check_ai = !is_startup || auto.run_on_startup;

            if should_check_ai {
                let mgr_opt = ModelManager::new(ctx.cache_dir.join("models")).ok();
                let store_opt = LumenStore::open(&ctx.db_path).ok();

                if let (Some(mgr), Some(store)) = (mgr_opt, store_opt) {
                    // Sequential order guarantees only one ONNX session sits in RAM at a time.
                    let plan: [(PipelineKind, &str, bool, bool, bool, usize); 3] = {
                        let emb_desc = engine_descriptor(cfg.active_search_engine, "cpu");
                        let emb_group = engine_group_id(cfg.active_search_engine);
                        let emb_installed = mgr.is_group_ready(emb_group);
                        let emb_pending = if emb_installed {
                            store
                                .assets_needing_embedding(&emb_desc.id.0, &emb_desc.revision_tag.0)
                                .map(|v| v.len())
                                .unwrap_or(0)
                        } else {
                            0
                        };

                        let face_tier = resolve_face_tier(&mgr, &cfg.active_face_model);
                        let face_installed = face_tier.is_some();
                        let face_pending = match face_tier {
                            Some(t) => store
                                .assets_needing_scan_phase(ScanPhase::FaceIndex, t.revision_tag(), true)
                                .map(|v| v.len())
                                .unwrap_or(0),
                            None => 0,
                        };

                        let ocr_installed = mgr.is_group_ready("ocr-core");
                        let ocr_rev = mgr
                            .manifest()
                            .find_group("ocr-core")
                            .map(|g| g.revision_tag.clone())
                            .unwrap_or_else(|| "ocr-core-v1".into());
                        let ocr_pending = if ocr_installed {
                            store
                                .assets_needing_scan_phase(ScanPhase::OcrIndex, &ocr_rev, true)
                                .map(|v| v.len())
                                .unwrap_or(0)
                        } else {
                            0
                        };

                        [
                            (PipelineKind::Embed, "Embeddings", auto.embed_enabled, emb_installed, auto.embed_paused, emb_pending),
                            (PipelineKind::Face, "Faces", auto.face_enabled, face_installed, auto.face_paused, face_pending),
                            (PipelineKind::Ocr, "OCR", auto.ocr_enabled, ocr_installed, auto.ocr_paused, ocr_pending),
                        ]
                    };
                    drop(store);

                    for (kind, label, enabled, installed, paused, pending) in plan {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        match decide_pipeline_run(!is_startup, enabled, installed, paused, pending, auto.max_auto_pending) {
                            PipelineDecision::Run { .. } => {
                                if !is_startup {
                                    persist_pipeline_paused(&weak, &ctx, kind, false);
                                }
                                let phase_res = match kind {
                                    PipelineKind::Embed => run_embed_phase(&weak, &ctx, &cancel),
                                    PipelineKind::Face => run_face_phase(&weak, &ctx, &cancel),
                                    PipelineKind::Ocr => run_ocr_phase(&weak, &ctx, &cancel),
                                };
                                match phase_res {
                                    Ok((msg, cancelled_early)) => {
                                        summaries.push(msg);
                                        if cancelled_early {
                                            if ctx.user_cancelled.load(Ordering::Acquire) {
                                                persist_pipeline_paused(&weak, &ctx, kind, true);
                                            }
                                            break;
                                        } else {
                                            persist_pipeline_paused(&weak, &ctx, kind, false);
                                        }
                                    }
                                    Err(err) => {
                                        persist_pipeline_paused(&weak, &ctx, kind, true);
                                        had_error = Some(err);
                                        break;
                                    }
                                }
                            }
                            PipelineDecision::Skip(PipelineSkipReason::Paused) if is_startup => {
                                skipped_notes.push(format!("{label} (paused)"));
                            }
                            PipelineDecision::Skip(PipelineSkipReason::TooManyPending { pending, cap }) if is_startup => {
                                skipped_notes.push(format!("{label} ({pending} pending > {cap})"));
                            }
                            PipelineDecision::Skip(_) => {}
                        }
                    }
                }
            }
        }

        ctx.scan_running.store(false, Ordering::Release);
        update_scan_progress(&weak, false, "", 0, 0, "");
        if let Some(err) = had_error {
            set_error(&weak, err);
        } else if !skipped_notes.is_empty() {
            let msg = format!(
                "{} • Skipped auto-scan: {} — click Scan All to run",
                summaries.join(" • "),
                skipped_notes.join(", ")
            );
            set_toast(&weak, msg);
        } else {
            set_status(&weak, summaries.join(" • "));
        }
        refresh_all_async(weak, ctx);
    });
}

fn run_embed_phase(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    cancel: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    update_scan_progress(weak, true, "Indexing", 0, 0, "Loading model...");
    let cfg = ctx.config.lock().clone();
    let mgr = ModelManager::new(ctx.cache_dir.join("models")).map_err(|e| e.to_string())?;
    let engine = open_embedding_engine(
        &mgr,
        cfg.active_search_engine,
        cfg.default_execution_provider,
        &cfg.model_ep_overrides,
        true,
    )
    .map_err(|e| e.to_string())?;
    let desc = engine.descriptor().clone();
    let store = LumenStore::open(&ctx.db_path).map_err(|e| e.to_string())?;
    let pending = store
        .assets_needing_embedding(&desc.id.0, &desc.revision_tag.0)
        .map_err(|e| e.to_string())?;
    let total = pending.len();
    if total == 0 {
        return Ok((format!("All items already embedded ({})", desc.id.0), false));
    }

    let mut indexed = 0usize;
    let mut failed = 0usize;
    let mut cancelled_early = false;
    let mut consecutive_failures = 0usize;
    let mut first_error: Option<String> = None;
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    for (i, asset) in pending.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            update_scan_progress(weak, true, "Indexing", i + 1, total, &fname);
            last_emit = Instant::now();
        }

        let emb_res: Result<Vec<f32>, String> = match asset.kind {
            AssetKind::Image => decode_image(&asset.path, asset.orientation)
                .map_err(|e| e.to_string())
                .and_then(|dec| {
                    let rgb = dec.image.to_rgb8();
                    let (w, h) = rgb.dimensions();
                    RgbFrame::new(w, h, rgb.into_raw())
                        .map_err(|e| e.to_string())
                        .and_then(|f| engine.embed_image(&f).map_err(|e| e.to_string()))
                }),
            AssetKind::Video => {
                extract_video_frames(&asset.path, asset.duration_ms, cfg.video_max_frames.max(1), 768)
                    .map_err(|e| e.to_string())
                    .and_then(|frames| {
                        if frames.is_empty() {
                            return Err("no video frames extracted".into());
                        }
                        let mut rgb_frames = Vec::with_capacity(frames.len());
                        for fr in frames {
                            let rgb = fr.to_rgb8();
                            let (w, h) = rgb.dimensions();
                            rgb_frames.push(
                                RgbFrame::new(w, h, rgb.into_raw()).map_err(|e| e.to_string())?,
                            );
                        }
                        engine.embed_video(&rgb_frames).map_err(|e| e.to_string())
                    })
            }
        };

        let step_err: Option<String> = match emb_res {
            Ok(vec) => match store.upsert_embedding(
                asset.id,
                &desc.id.0,
                &desc.revision_tag.0,
                &vec,
            ) {
                Ok(()) => {
                    indexed += 1;
                    consecutive_failures = 0;
                    None
                }
                Err(err) => Some(format!("DB write failed: {err}")),
            },
            Err(err) => Some(err),
        };

        if let Some(err) = step_err {
            tracing::warn!(path = %asset.path.display(), error = %err, "embedding failed");
            failed += 1;
            consecutive_failures += 1;
            if first_error.is_none() {
                first_error = Some(err.clone());
            }
            if should_abort_after_error(&err, consecutive_failures) {
                let ep_hint = if desc.active_ep == "webgpu" {
                    " Try switching EP to CPU Only in Models & Setup."
                } else {
                    ""
                };
                let reason = if is_fatal_inference_error(&err) {
                    "fatal error"
                } else {
                    "repeated errors"
                };
                return Err(format!(
                    "Indexing stopped due to {reason} on '{fname}' ({indexed} saved, {failed} failed): {err}.{ep_hint}"
                ));
            }
        }

        if (i + 1) % 25 == 0 {
            refresh_all_async(weak.clone(), ctx.clone());
        }
    }

    let cat_note = if indexed > 0 {
        update_scan_progress(weak, true, "Categorizing", 0, 0, "Rescoring categories...");
        let _ = ensure_builtin_categories(&store);
        match store
            .load_vector_index(&desc.id.0, &desc.revision_tag.0, None)
            .ok()
            .and_then(|idx| rescore_categories(&store, engine.as_ref(), &idx).ok())
        {
            Some(res) => format!(" • rescored {} categories", res.len()),
            None => String::new(),
        }
    } else {
        String::new()
    };

    let msg = if cancelled_early {
        format!("Indexing stopped ({indexed} embedded, {failed} failed) — progress saved{cat_note}")
    } else if failed > 0 {
        let sample = first_error.as_deref().unwrap_or("unknown error");
        format!(
            "Embedded {indexed}/{total} with {} ({}) • failed={failed} (first error: {sample}){cat_note}",
            desc.id.0, desc.active_ep
        )
    } else {
        format!(
            "Embedded {indexed}/{total} with {} ({}){cat_note}",
            desc.id.0, desc.active_ep
        )
    };
    Ok((msg, cancelled_early))
}

fn run_face_phase(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    cancel: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    update_scan_progress(weak, true, "Faces", 0, 0, "Loading face models...");
    let cfg = ctx.config.lock().clone();
    let mgr = ModelManager::new(ctx.cache_dir.join("models")).map_err(|e| e.to_string())?;
    let Some(tier) = resolve_face_tier(&mgr, &cfg.active_face_model) else {
        return Err(
            "No Face Grouping model installed. Download 'Faces Balanced' or 'Faces Accurate' in Models & Setup."
                .into(),
        );
    };
    let rev = tier.revision_tag();
    let detector = YuNetFaceDetector::load(&mgr, tier, cfg.default_execution_provider)
        .map_err(|e| e.to_string())?;
    let embedder = SFaceEmbedder::load(&mgr, tier, cfg.default_execution_provider)
        .map_err(|e| e.to_string())?;
    let store = LumenStore::open(&ctx.db_path).map_err(|e| e.to_string())?;
    let pending = store
        .assets_needing_scan_phase(ScanPhase::FaceIndex, rev, true)
        .map_err(|e| e.to_string())?;
    let total = pending.len();
    let mut processed = 0usize;
    let mut faces_found = 0usize;
    let mut failed = 0usize;
    let mut cancelled_early = false;
    let mut consecutive_failures = 0usize;
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    for (i, asset) in pending.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            update_scan_progress(weak, true, "Faces", i + 1, total, &fname);
            last_emit = Instant::now();
        }

        let step_res: Result<usize, String> = decode_image(&asset.path, asset.orientation)
            .map_err(|e| e.to_string())
            .and_then(|dec| {
                let rgb = dec.image.to_rgb8();
                let (w, h) = rgb.dimensions();
                let frame = RgbFrame::new(w, h, rgb.into_raw()).map_err(|e| e.to_string())?;
                let detected = detector
                    .detect(&frame, YUNET_DEFAULT_SCORE_THRESHOLD)
                    .map_err(|e| e.to_string())?;
                let mut stored = Vec::with_capacity(detected.len());
                for f in detected {
                    let aligned = align_face_arcface(&frame, &f.landmarks);
                    let emb = embedder.embed_aligned(&aligned).map_err(|e| e.to_string())?;
                    stored.push((f.left, f.top, f.right, f.bottom, f.confidence, emb));
                }
                let count = stored.len();
                store
                    .replace_faces_for_asset(asset.id, rev, &stored)
                    .map_err(|e| e.to_string())?;
                store
                    .set_scan_phase(asset.id, ScanPhase::FaceIndex, rev, ScanStatus::Done, None)
                    .map_err(|e| e.to_string())?;
                Ok(count)
            });

        match step_res {
            Ok(c) => {
                processed += 1;
                faces_found += c;
                consecutive_failures = 0;
            }
            Err(err) => {
                tracing::warn!(path = %asset.path.display(), error = %err, "face indexing failed");
                failed += 1;
                consecutive_failures += 1;
                let _ = store.set_scan_phase(
                    asset.id,
                    ScanPhase::FaceIndex,
                    rev,
                    ScanStatus::Failed,
                    Some(&err),
                );
                if should_abort_after_error(&err, consecutive_failures) {
                    return Err(format!(
                        "Face scan stopped on '{fname}' ({processed} done, {failed} failed): {err}"
                    ));
                }
            }
        }
    }

    update_scan_progress(weak, true, "Faces", total, total, "Clustering people...");
    let dag = SmartScanDag::new(Arc::new(AtomicBool::new(false)));
    let (resolved, fresh, unassigned) =
        dag.run_face_cluster(&store).map_err(|e| e.to_string())?;
    let msg = if cancelled_early {
        format!(
            "Face scan stopped ({processed}/{total} images, {faces_found} faces) • People: {resolved} resolved, {fresh} new"
        )
    } else if failed > 0 {
        format!(
            "Face scan complete: {processed}/{total} images ({faces_found} faces, {failed} failed) • People: {resolved} resolved, {fresh} new, {unassigned} unassigned"
        )
    } else {
        format!(
            "Face scan complete: {processed}/{total} images ({faces_found} faces) • People: {resolved} resolved, {fresh} new, {unassigned} unassigned"
        )
    };
    Ok((msg, cancelled_early))
}

fn run_ocr_phase(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    cancel: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    update_scan_progress(weak, true, "OCR", 0, 0, "Loading OCR model...");
    let cfg = ctx.config.lock().clone();
    let mgr = ModelManager::new(ctx.cache_dir.join("models")).map_err(|e| e.to_string())?;
    if !mgr.is_group_ready("ocr-core") {
        return Err(
            "OCR model pack 'ocr-core' is not installed. Download it in Models & Setup first."
                .into(),
        );
    }
    let rev = mgr
        .manifest()
        .find_group("ocr-core")
        .map(|g| g.revision_tag.clone())
        .unwrap_or_else(|| "ocr-core-v1".into());
    let engine = PpOcrEngine::load(&mgr, cfg.default_execution_provider)
        .map_err(|e| e.to_string())?;
    let store = LumenStore::open(&ctx.db_path).map_err(|e| e.to_string())?;
    let pending = store
        .assets_needing_scan_phase(ScanPhase::OcrIndex, &rev, true)
        .map_err(|e| e.to_string())?;
    let total = pending.len();
    if total == 0 {
        return Ok(("All images already OCR-indexed".into(), false));
    }

    let mut processed = 0usize;
    let mut with_text = 0usize;
    let mut failed = 0usize;
    let mut cancelled_early = false;
    let mut consecutive_failures = 0usize;
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    for (i, asset) in pending.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            update_scan_progress(weak, true, "OCR", i + 1, total, &fname);
            last_emit = Instant::now();
        }

        let step_res: Result<bool, String> = decode_image(&asset.path, asset.orientation)
            .map_err(|e| e.to_string())
            .and_then(|dec| {
                let rgb = dec.image.to_rgb8();
                let (w, h) = rgb.dimensions();
                let frame = RgbFrame::new(w, h, rgb.into_raw()).map_err(|e| e.to_string())?;
                let lines = engine
                    .recognize_tile(&frame, &[])
                    .map_err(|e| e.to_string())?;
                let plain_text = lines
                    .iter()
                    .map(|l| l.text.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let has_text = !plain_text.is_empty();
                if has_text {
                    let lines_json =
                        serde_json::to_string(&lines).unwrap_or_else(|_| "[]".into());
                    store
                        .upsert_ocr_document(asset.id, &rev, "primary", &plain_text, &lines_json)
                        .map_err(|e| e.to_string())?;
                }
                store
                    .set_scan_phase(asset.id, ScanPhase::OcrIndex, &rev, ScanStatus::Done, None)
                    .map_err(|e| e.to_string())?;
                Ok(has_text)
            });

        match step_res {
            Ok(has_text) => {
                processed += 1;
                if has_text {
                    with_text += 1;
                }
                consecutive_failures = 0;
            }
            Err(err) => {
                tracing::warn!(path = %asset.path.display(), error = %err, "ocr indexing failed");
                failed += 1;
                consecutive_failures += 1;
                let _ = store.set_scan_phase(
                    asset.id,
                    ScanPhase::OcrIndex,
                    &rev,
                    ScanStatus::Failed,
                    Some(&err),
                );
                if should_abort_after_error(&err, consecutive_failures) {
                    return Err(format!(
                        "OCR scan stopped on '{fname}' ({processed} done, {failed} failed): {err}"
                    ));
                }
            }
        }
    }

    let msg = if cancelled_early {
        format!("OCR scan stopped ({processed}/{total} images, {with_text} with text) — progress saved")
    } else if failed > 0 {
        format!("OCR scan complete: {processed}/{total} images ({with_text} with text, {failed} failed)")
    } else {
        format!("OCR scan complete: {processed}/{total} images ({with_text} with text)")
    };
    Ok((msg, cancelled_early))
}

fn start_background_scan(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    if ctx
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return; // Scan already running.
    }
    let cancel = Arc::new(AtomicBool::new(false));
    ctx.user_cancelled.store(false, Ordering::Release);
    *ctx.scan_cancel.lock() = cancel.clone();
    clear_error(&weak);
    update_scan_progress(&weak, true, "Discovering", 0, 0, "");

    thread::spawn(move || {
        let outcome = run_source_sync_phase(&weak, &ctx, &cancel);
        ctx.scan_running.store(false, Ordering::Release);
        update_scan_progress(&weak, false, "", 0, 0, "");
        match outcome {
            Ok((msg, _)) => set_status(&weak, msg),
            Err(err) => set_error(&weak, err),
        }
        refresh_all_async(weak, ctx);
    });
}

fn run_source_sync_phase(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    cancel: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    let cfg = ctx.config.lock().clone();
    if cfg.watched_dirs.is_empty() {
        return Ok(("No watched folders configured".into(), false));
    }
    let discovered = lumen_media::walk_media_dirs(&cfg.watched_dirs, &cfg.ignore_globs)
        .map_err(|e| e.to_string())?;
    let store = LumenStore::open(&ctx.db_path).map_err(|e| e.to_string())?;

    let pending: Vec<_> = discovered
        .into_iter()
        .filter(|f| {
            store
                .needs_source_sync(&f.path, f.size_bytes, f.mtime_ms)
                .unwrap_or(false)
        })
        .collect();
    let total = pending.len();
    let mut processed = 0usize;
    let mut synced = 0usize;
    let mut failed_upserts = 0usize;
    let mut last_emit = Instant::now() - Duration::from_secs(1);
    let mut last_refresh = Instant::now() - Duration::from_secs(10);

    if total > 0 {
        let start = Instant::now();
        // Fast metadata-only discovery: no full image decode, no ffmpeg/MediaMetadataRetriever,
        // no full-file SHA-256. Thumbnails load on-demand for visible rows via ThumbLoader.
        for chunk in pending.chunks(200) {
            if cancel.load(Ordering::Relaxed) {
                return Ok((
                    format!("Scan cancelled ({processed}/{total}, synced {synced})"),
                    true,
                ));
            }
            let batch: Vec<lumen_store::AssetUpsert> = chunk
                .par_iter()
                .filter_map(|f| {
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    Some(fast_discover_file(
                        &f.path,
                        f.format,
                        f.size_bytes,
                        f.mtime_ms,
                    ))
                })
                .collect();

            match store.upsert_assets_batch(&batch) {
                Ok((ok, err_cnt)) => {
                    synced += ok;
                    failed_upserts += err_cnt;
                }
                Err(err) => {
                    return Err(format!("Scan database batch error: {err}"));
                }
            }
            processed += chunk.len();
            if last_emit.elapsed() >= Duration::from_millis(80) || processed >= total {
                let fname = chunk
                    .last()
                    .and_then(|f| f.path.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                update_scan_progress(weak, true, "Scanning", processed, total, &fname);
                last_emit = Instant::now();
            }
            // Refresh timeline sparingly (first chunk + >=750ms throttle + end) so UI never floods.
            if last_refresh.elapsed() >= Duration::from_millis(750) || processed >= total {
                refresh_timeline_async(weak.clone(), ctx.clone());
                last_refresh = Instant::now();
            }
        }
        tracing::info!(
            synced,
            total,
            elapsed_ms = start.elapsed().as_millis(),
            "fast metadata discovery finished"
        );
    }

    let online_roots: Vec<PathBuf> = cfg
        .watched_dirs
        .iter()
        .filter(|d| d.exists())
        .cloned()
        .collect();
    let pruned = if !online_roots.is_empty() {
        store.prune_missing_under(&online_roots).unwrap_or(0)
    } else {
        0
    };

    // Spawn low-priority SHA-256 backfill for exact-duplicate detection without blocking UI.
    spawn_sha256_backfill(ctx.clone());

    let msg = if failed_upserts > 0 {
        format!("Synced {synced} new/updated • pruned {pruned} • {failed_upserts} failed")
    } else {
        format!("Synced {synced} new/updated • pruned {pruned}")
    };
    Ok((msg, false))
}

fn fast_discover_file(
    path: &Path,
    format: lumen_media::MediaFormat,
    size_bytes: u64,
    mtime_ms: i64,
) -> lumen_store::AssetUpsert {
    if size_bytes == 0 {
        return lumen_store::AssetUpsert {
            path: path.to_path_buf(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
            kind: format.kind,
            mime_type: format.mime_type.to_string(),
            size_bytes: 0,
            mtime_ms,
            metadata: MediaMetadata::default(),
            is_corrupt: true,
            last_error: Some("0-byte file".into()),
        };
    }
    let mut meta = match format.kind {
        AssetKind::Image => lumen_media::read_exif_metadata(path),
        AssetKind::Video => MediaMetadata::default(),
    };
    if meta.captured_at.is_none() {
        meta.captured_at = Some(mtime_ms / 1000);
    }
    lumen_store::AssetUpsert {
        path: path.to_path_buf(),
        // Deferred to background SHA-256 backfill (find_exact_duplicates ignores empty sha256).
        sha256: String::new(),
        kind: format.kind,
        mime_type: format.mime_type.to_string(),
        size_bytes,
        mtime_ms,
        metadata: meta,
        is_corrupt: false,
        last_error: None,
    }
}

fn spawn_sha256_backfill(ctx: Arc<UiContext>) {
    static RUNNING: AtomicBool = AtomicBool::new(false);
    if RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _ = thread::Builder::new()
        .name("lumen-sha256".into())
        .spawn(move || {
            let Ok(store) = LumenStore::open(&ctx.db_path) else {
                RUNNING.store(false, Ordering::Release);
                return;
            };
            loop {
                let batch = store.assets_needing_sha256(64).unwrap_or_default();
                if batch.is_empty() {
                    break;
                }
                let hashed: Vec<(AssetId, String)> = batch
                    .par_iter()
                    .filter_map(|a| lumen_media::sha256_file(&a.path).ok().map(|h| (a.id, h)))
                    .collect();
                for (id, sha) in hashed {
                    let _ = store.update_asset_sha256(id, &sha);
                }
                thread::sleep(Duration::from_millis(50));
            }
            RUNNING.store(false, Ordering::Release);
        });
}

fn process_file_for_scan(
    tc: &ThumbnailCache,
    path: &Path,
    format: lumen_media::MediaFormat,
    size_bytes: u64,
    mtime_ms: i64,
    max_edge: u32,
) -> Option<lumen_store::AssetUpsert> {
    if size_bytes == 0 {
        return Some(lumen_store::AssetUpsert {
            path: path.to_path_buf(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
            kind: format.kind,
            mime_type: format.mime_type.to_string(),
            size_bytes: 0,
            mtime_ms,
            metadata: MediaMetadata::default(),
            is_corrupt: true,
            last_error: Some("0-byte file".into()),
        });
    }
    let sha = match lumen_media::sha256_file(path) {
        Ok(h) => h,
        Err(_) => return None,
    };
    let mut meta = match format.kind {
        AssetKind::Image => lumen_media::read_exif_metadata(path),
        AssetKind::Video => lumen_media::probe_video(path).unwrap_or_default(),
    };
    if meta.captured_at.is_none() {
        meta.captured_at = Some(mtime_ms / 1000);
    }

    let key = ThumbnailKey {
        sha256: sha.clone(),
        max_edge,
    };
    let mut is_corrupt = false;
    let mut last_error = None;

    if format.kind == AssetKind::Image {
        if !tc.exists_on_disk(&key) {
            match decode_image(path, meta.orientation) {
                Ok(dec) => {
                    if meta.width.is_none() || meta.height.is_none() {
                        meta.width = Some(dec.width);
                        meta.height = Some(dec.height);
                    }
                    let _ = tc.store_decoded(&key, dec);
                }
                Err(err) => {
                    is_corrupt = true;
                    last_error = Some(err.to_string());
                }
            }
        } else if meta.width.is_none() || meta.height.is_none() {
            if let Ok((w, h)) = lumen_media::probe_image_dimensions(path) {
                meta.width = Some(w);
                meta.height = Some(h);
            }
        }
    } else if !tc.exists_on_disk(&key) {
        if let Err(err) = tc.get_or_generate(&key, path, format.kind, meta.orientation) {
            is_corrupt = true;
            last_error = Some(err.to_string());
        }
    }

    Some(lumen_store::AssetUpsert {
        path: path.to_path_buf(),
        sha256: sha,
        kind: format.kind,
        mime_type: format.mime_type.to_string(),
        size_bytes,
        mtime_ms,
        metadata: meta,
        is_corrupt,
        last_error,
    })
}

fn sync_single_file(
    store: &LumenStore,
    tc: &ThumbnailCache,
    path: &Path,
    format: lumen_media::MediaFormat,
    size_bytes: u64,
    mtime_ms: i64,
    max_edge: u32,
) -> bool {
    if !store
        .needs_source_sync(path, size_bytes, mtime_ms)
        .unwrap_or(false)
    {
        return false;
    }
    let Some(upsert) = process_file_for_scan(tc, path, format, size_bytes, mtime_ms, max_edge) else {
        return false;
    };
    store.upsert_asset(&upsert).is_ok()
}

fn restart_watcher(weak: slint::Weak<MainWindow>, ctx: Arc<UiContext>) {
    if let Some(prev) = ctx.watcher_stop.lock().take() {
        prev.store(true, Ordering::Relaxed);
    }
    let cfg = ctx.config.lock().clone();
    if cfg.watched_dirs.is_empty() {
        set_watcher_status(&weak, "Watcher idle".into());
        return;
    }

    let stop = Arc::new(AtomicBool::new(false));
    *ctx.watcher_stop.lock() = Some(stop.clone());
    let dir_count = cfg.watched_dirs.len();
    set_watcher_status(&weak, format!("Watching {dir_count} folder(s)"));

    thread::spawn(move || {
        let watcher = match MediaWatcher::start(&cfg.watched_dirs, &cfg.ignore_globs) {
            Ok(w) => w,
            Err(e) => {
                set_watcher_status(&weak, format!("Watch error: {e}"));
                return;
            }
        };
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let Ok(tc) = ThumbnailCache::new(ctx.cache_dir.join("thumbs"), 64) else {
            return;
        };

        let mut pending: Vec<MediaWatchEvent> = Vec::new();
        while !stop.load(Ordering::Relaxed) {
            match watcher.rx.recv_timeout(Duration::from_millis(350)) {
                Ok(ev) => pending.push(ev),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    if pending.is_empty() {
                        continue;
                    }
                    let mut changed = false;
                    for ev in pending.drain(..) {
                        match ev {
                            MediaWatchEvent::CreatedOrModified(p) => {
                                if let (Some(fmt), Ok(meta)) =
                                    (lumen_media::classify_path(&p), std::fs::metadata(&p))
                                {
                                    if meta.is_file() {
                                        let mtime_ms = meta
                                            .modified()
                                            .ok()
                                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                            .map(|d| d.as_millis() as i64)
                                            .unwrap_or(0);
                                        if sync_single_file(
                                            &store,
                                            &tc,
                                            &p,
                                            fmt,
                                            meta.len(),
                                            mtime_ms,
                                            cfg.thumbnail_max_edge,
                                        ) {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                            MediaWatchEvent::Removed(p) => {
                                if store.remove_asset_by_path(&p).unwrap_or(false) {
                                    changed = true;
                                }
                            }
                            MediaWatchEvent::Renamed { from, to } => {
                                if store.update_asset_path(&from, &to).unwrap_or(false) {
                                    changed = true;
                                } else if let (Some(fmt), Ok(meta)) =
                                    (lumen_media::classify_path(&to), std::fs::metadata(&to))
                                {
                                    if meta.is_file() {
                                        let mtime_ms = meta
                                            .modified()
                                            .ok()
                                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                            .map(|d| d.as_millis() as i64)
                                            .unwrap_or(0);
                                        if sync_single_file(
                                            &store,
                                            &tc,
                                            &to,
                                            fmt,
                                            meta.len(),
                                            mtime_ms,
                                            cfg.thumbnail_max_edge,
                                        ) {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if changed {
                        refresh_all_async(weak.clone(), ctx.clone());
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }
    });
}

fn set_watcher_status(weak: &slint::Weak<MainWindow>, msg: String) {
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_watcher_status(msg.into());
        }
    });
}

fn set_toast(weak: &slint::Weak<MainWindow>, msg: String) {
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_toast_text(msg.clone().into());
            w.set_status_text(msg.into());
        }
    });
}

fn set_viewer_feedback(
    weak: &slint::Weak<MainWindow>,
    ctx: &Arc<UiContext>,
    msg: String,
    is_error: bool,
) {
    let token = ctx.viewer_feedback_gen.next();
    let weak_show = weak.clone();
    let weak_clear = weak.clone();
    let ctx_clear = ctx.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if !ctx_clear.viewer_feedback_gen.is_current(token) {
            return;
        }
        if let Some(w) = weak_show.upgrade() {
            w.set_viewer_feedback(msg.into());
            w.set_viewer_feedback_error(is_error);
        }
        slint::Timer::single_shot(Duration::from_millis(2500), move || {
            if !ctx_clear.viewer_feedback_gen.is_current(token) {
                return;
            }
            if let Some(w) = weak_clear.upgrade() {
                w.set_viewer_feedback("".into());
                w.set_viewer_feedback_error(false);
            }
        });
    });
}

fn update_download_progress(
    weak: &slint::Weak<MainWindow>,
    active: bool,
    progress: f32,
    label: &str,
) {
    let label = label.to_string();
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_download_active(active);
            w.set_download_progress(progress.clamp(0.0, 1.0));
            w.set_download_label(label.into());
        }
    });
}

fn set_status(weak: &slint::Weak<MainWindow>, msg: String) {
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_status_text(msg.into());
        }
    });
}

fn set_error(weak: &slint::Weak<MainWindow>, msg: String) {
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_status_is_error(true);
            w.set_error_banner(msg.clone().into());
            w.set_status_text(msg.into());
        }
    });
}

fn clear_error(weak: &slint::Weak<MainWindow>) {
    let weak = weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            w.set_status_is_error(false);
            w.set_error_banner("".into());
        }
    });
}

fn load_face_cover_rgba(
    ctx: &UiContext,
    thumb_root: &Path,
    cover: &lumen_store::PersonCover,
) -> Option<Arc<DecodedThumb>> {
    let key = format!("face_{}", cover.face_id);
    if let Some(hit) = ctx.thumb_cache.lock().get(&key).cloned() {
        return Some(hit);
    }
    let src = load_cached_thumb_rgba(ctx, thumb_root, &cover.asset_sha256, 512)?;
    let (x, y, side) = compute_padded_square_crop(
        src.width,
        src.height,
        cover.left,
        cover.top,
        cover.right,
        cover.bottom,
        1.45,
    )?;
    let mut rgba = Vec::with_capacity((side * side * 4) as usize);
    let stride = src.width as usize * 4;
    let row_bytes = side as usize * 4;
    for row in y..(y + side) {
        let start = row as usize * stride + x as usize * 4;
        rgba.extend_from_slice(&src.rgba[start..start + row_bytes]);
    }
    let cropped = Arc::new(DecodedThumb {
        width: side,
        height: side,
        rgba,
    });
    ctx.thumb_cache.lock().put(key, cropped.clone());
    Some(cropped)
}

fn open_person_async(
    weak: slint::Weak<MainWindow>,
    ctx: Arc<UiContext>,
    person_id: String,
    name: String,
    is_hidden: bool,
) {
    *ctx.active_person.lock() = Some((person_id.clone(), name.clone(), is_hidden));
    let token = ctx.timeline_gen.next();
    thread::spawn(move || {
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let assets = store.list_person_assets(&person_id).unwrap_or_default();
        let count = assets.len();
        let ids: Vec<i64> = assets.iter().map(|a| a.id.0).collect();
        let thumb_root = ctx.cache_dir.join("thumbs");
        let prepared: Vec<(Asset, Option<Arc<DecodedThumb>>)> = assets
            .into_par_iter()
            .map(|a| {
                let thumb = load_cached_thumb_rgba(&ctx, &thumb_root, &a.sha256, 512);
                (a, thumb)
            })
            .collect();

        if !ctx.timeline_gen.is_current(token) {
            return;
        }
        *ctx.visible_asset_ids.lock() = ids;
        let _ = slint::invoke_from_event_loop(move || {
            if !ctx.timeline_gen.is_current(token) {
                return;
            }
            if let Some(w) = weak.upgrade() {
                let cols = ctx.people_grid_cols.load(Ordering::Relaxed).max(1);
                let tiles: Vec<AssetTile> = prepared
                    .into_iter()
                    .map(|(a, thumb_opt)| {
                        let thumb = thumb_opt.map(|d| thumb_to_slint_image(&d));
                        let filename = a
                            .path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let dims = match (a.width, a.height) {
                            (Some(wi), Some(hi)) => format!("{wi}×{hi}"),
                            _ => "unknown".into(),
                        };
                        AssetTile {
                            id: a.id.0 as i32,
                            filename: filename.into(),
                            path: a.path.to_string_lossy().into_owned().into(),
                            meta_label: format!("{dims}  •  {}", format_bytes(a.size_bytes)).into(),
                            date_key: "".into(),
                            is_video: a.kind == AssetKind::Video,
                            is_favorite: a.is_favorite,
                            badge: "".into(),
                            has_thumb: thumb.is_some(),
                            thumb: thumb.unwrap_or_default(),
                        }
                    })
                    .collect();
                w.set_active_person_id(person_id.into());
                w.set_active_person_name(name.into());
                w.set_active_person_hidden(is_hidden);
                w.set_active_person_count(count as i32);
                w.set_person_rows(build_grouped_grid_model(&tiles, cols, 2));
                w.set_person_assets(ModelRc::from(Rc::new(VecModel::from(tiles))));
            }
        });
    });
}

fn open_collection_async(
    weak: slint::Weak<MainWindow>,
    ctx: Arc<UiContext>,
    id: String,
    name: String,
    is_album: bool,
) {
    *ctx.active_collection.lock() = Some((id.clone(), name.clone(), is_album));
    let token = ctx.timeline_gen.next();
    thread::spawn(move || {
        let Ok(store) = LumenStore::open(&ctx.db_path) else {
            return;
        };
        let assets: Vec<Asset> = if is_album {
            store.list_assets_in_dir(&id).unwrap_or_default()
        } else {
            store
                .list_category_assets(&id)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(aid, _)| store.get_asset(aid).ok().flatten())
                .collect()
        };
        let count = assets.len();
        let ids: Vec<i64> = assets.iter().map(|a| a.id.0).collect();
        let thumb_root = ctx.cache_dir.join("thumbs");
        let prepared: Vec<(Asset, Option<Arc<DecodedThumb>>)> = assets
            .into_par_iter()
            .map(|a| {
                let thumb = load_cached_thumb_rgba(&ctx, &thumb_root, &a.sha256, 512);
                (a, thumb)
            })
            .collect();

        if !ctx.timeline_gen.is_current(token) {
            return;
        }
        *ctx.visible_asset_ids.lock() = ids;
        let _ = slint::invoke_from_event_loop(move || {
            if !ctx.timeline_gen.is_current(token) {
                return;
            }
            if let Some(w) = weak.upgrade() {
                let cols = ctx.collection_grid_cols.load(Ordering::Relaxed).max(1);
                let tiles: Vec<AssetTile> = prepared
                    .into_iter()
                    .map(|(a, thumb_opt)| {
                        let thumb = thumb_opt.map(|d| thumb_to_slint_image(&d));
                        let filename = a
                            .path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let dims = match (a.width, a.height) {
                            (Some(wi), Some(hi)) => format!("{wi}×{hi}"),
                            _ => "unknown".into(),
                        };
                        AssetTile {
                            id: a.id.0 as i32,
                            filename: filename.into(),
                            path: a.path.to_string_lossy().into_owned().into(),
                            meta_label: format!("{dims}  •  {}", format_bytes(a.size_bytes)).into(),
                            date_key: "".into(),
                            is_video: a.kind == AssetKind::Video,
                            is_favorite: a.is_favorite,
                            badge: "".into(),
                            has_thumb: thumb.is_some(),
                            thumb: thumb.unwrap_or_default(),
                        }
                    })
                    .collect();
                w.set_active_collection_name(name.into());
                w.set_active_collection_count(count as i32);
                w.set_collection_rows(build_grouped_grid_model(&tiles, cols, 2));
                w.set_collection_assets(ModelRc::from(Rc::new(VecModel::from(tiles))));
            }
        });
    });
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn theme_to_idx(t: ThemeMode) -> i32 {
    match t {
        ThemeMode::System => 0,
        ThemeMode::Dark => 1,
        ThemeMode::Light => 2,
        ThemeMode::Amoled => 3,
    }
}
fn idx_to_theme(i: i32) -> ThemeMode {
    match i {
        1 => ThemeMode::Dark,
        2 => ThemeMode::Light,
        3 => ThemeMode::Amoled,
        _ => ThemeMode::System,
    }
}

fn engine_to_idx(k: SearchEngineKind) -> i32 {
    match k {
        SearchEngineKind::EmbeddingGemma2 => 2,
        SearchEngineKind::ClipVitB32 => 3,
        SearchEngineKind::Siglip2NaflexBaseInt8 => 4,
    }
}
fn idx_to_engine(i: i32) -> SearchEngineKind {
    match i {
        3 => SearchEngineKind::ClipVitB32,
        4 => SearchEngineKind::Siglip2NaflexBaseInt8,
        _ => SearchEngineKind::EmbeddingGemma2,
    }
}
fn mrl_to_idx(m: MrlDim) -> i32 {
    match m {
        MrlDim::Full768 => 0,
        MrlDim::Dim512 => 1,
        MrlDim::Dim256 => 2,
    }
}
fn idx_to_mrl(i: i32) -> MrlDim {
    match i {
        1 => MrlDim::Dim512,
        2 => MrlDim::Dim256,
        _ => MrlDim::Full768,
    }
}
fn ep_to_idx(e: ExecutionPreference) -> i32 {
    match e {
        ExecutionPreference::CpuOnly => 1,
        _ => 0,
    }
}
fn idx_to_ep(i: i32) -> ExecutionPreference {
    match i {
        1 => ExecutionPreference::CpuOnly,
        _ => ExecutionPreference::WebGpuThenCpu,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_stale_callback_suite_generation_gate() {
        let gate = GenerationGate::default();
        let t1 = gate.next();
        assert!(gate.is_current(t1));
        let t2 = gate.next();
        assert!(!gate.is_current(t1));
        assert!(gate.is_current(t2));
        let t3 = gate.next();
        assert!(!gate.is_current(t1));
        assert!(!gate.is_current(t2));
        assert!(gate.is_current(t3));
    }

    #[test]
    fn grid_row_chunking_handles_empty_exact_and_remainder() {
        assert!(chunk_into_grid_rows::<i32>(&[], 4).is_empty());
        assert_eq!(
            chunk_into_grid_rows(&[1, 2, 3, 4], 2),
            vec![vec![1, 2], vec![3, 4]]
        );
        assert_eq!(
            chunk_into_grid_rows(&[1, 2, 3, 4, 5], 3),
            vec![vec![1, 2, 3], vec![4, 5]]
        );
        assert_eq!(chunk_into_grid_rows(&[1, 2], 0), vec![vec![1], vec![2]]);
    }

    #[test]
    fn progress_fraction_clamps_safely() {
        assert_eq!(scan_progress_fraction(0, 0), 0.0);
        assert_eq!(scan_progress_fraction(5, 0), 0.0);
        assert!((scan_progress_fraction(1, 4) - 0.25).abs() < 1e-6);
        assert_eq!(scan_progress_fraction(10, 4), 1.0);
    }

    #[test]
    fn date_headers_format_relative_and_calendar_dates() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        assert_eq!(format_day_header(today, today), "Today");
        assert_eq!(
            format_day_header(NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(), today),
            "Yesterday"
        );
        assert_eq!(
            format_day_header(NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(), today),
            "2 days ago"
        );
        assert_eq!(
            format_day_header(NaiveDate::from_ymd_opt(2020, 4, 4).unwrap(), today),
            "Sat, 4 Apr 2020"
        );
        assert_eq!(format_month_header(2020, 4), "April 2020");
        assert_eq!(format_item_count(1), "1 item");
        assert_eq!(format_item_count(8), "8 items");
    }

    #[test]
    fn group_tiles_by_date_supports_day_month_and_flat_modes() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let tiles = vec![
            (1, "2026-12-24"),
            (2, "2026-12-24"),
            (3, "2026-12-24"),
            (4, "2026-12-23"),
            (5, "2020-04-04"),
            (6, ""),
        ];

        // Day mode: Month header + Day sub-header, no cross-day row mixing.
        let day_rows = group_tiles_by_date(&tiles, 2, 0, today, |t| t.1);
        assert_eq!(
            day_rows,
            vec![
                GroupedGridRow::MajorHeader {
                    title: "December 2026".into(),
                    count: 4,
                },
                GroupedGridRow::DayHeader {
                    title: "Today".into(),
                    count: 3,
                },
                GroupedGridRow::Tiles(vec![(1, "2026-12-24"), (2, "2026-12-24")]),
                GroupedGridRow::Tiles(vec![(3, "2026-12-24")]),
                GroupedGridRow::DayHeader {
                    title: "Yesterday".into(),
                    count: 1,
                },
                GroupedGridRow::Tiles(vec![(4, "2026-12-23")]),
                GroupedGridRow::MajorHeader {
                    title: "April 2020".into(),
                    count: 1,
                },
                GroupedGridRow::DayHeader {
                    title: "Sat, 4 Apr 2020".into(),
                    count: 1,
                },
                GroupedGridRow::Tiles(vec![(5, "2020-04-04")]),
                GroupedGridRow::MajorHeader {
                    title: "Unknown date".into(),
                    count: 1,
                },
                GroupedGridRow::Tiles(vec![(6, "")]),
            ]
        );

        // Month mode: Month headers only, packs across days within same month.
        let month_rows = group_tiles_by_date(&tiles, 3, 1, today, |t| t.1);
        assert_eq!(
            month_rows,
            vec![
                GroupedGridRow::MajorHeader {
                    title: "December 2026".into(),
                    count: 4,
                },
                GroupedGridRow::Tiles(vec![
                    (1, "2026-12-24"),
                    (2, "2026-12-24"),
                    (3, "2026-12-24"),
                ]),
                GroupedGridRow::Tiles(vec![(4, "2026-12-23")]),
                GroupedGridRow::MajorHeader {
                    title: "April 2020".into(),
                    count: 1,
                },
                GroupedGridRow::Tiles(vec![(5, "2020-04-04")]),
                GroupedGridRow::MajorHeader {
                    title: "Unknown date".into(),
                    count: 1,
                },
                GroupedGridRow::Tiles(vec![(6, "")]),
            ]
        );

        // Flat mode: no headers at all.
        let flat_rows = group_tiles_by_date(&tiles, 4, 2, today, |t| t.1);
        assert_eq!(
            flat_rows,
            vec![
                GroupedGridRow::Tiles(vec![
                    (1, "2026-12-24"),
                    (2, "2026-12-24"),
                    (3, "2026-12-24"),
                    (4, "2026-12-23"),
                ]),
                GroupedGridRow::Tiles(vec![(5, "2020-04-04"), (6, "")]),
            ]
        );
    }

    #[test]
    fn fatal_and_repeated_errors_abort_indexing() {
        assert!(is_fatal_inference_error("WebGPU error: Device is lost"));
        assert!(is_fatal_inference_error("VK_ERROR_DEVICE_LOST during submit"));
        assert!(is_fatal_inference_error("GPU engine reset occurred"));
        assert!(is_fatal_inference_error("Dawn buffer allocation out of memory"));
        assert!(!is_fatal_inference_error("corrupt PNG CRC mismatch"));

        assert!(should_abort_after_error("Device is lost", 1));
        assert!(!should_abort_after_error("corrupt PNG CRC mismatch", 1));
        assert!(!should_abort_after_error("corrupt PNG CRC mismatch", 4));
        assert!(should_abort_after_error(
            "corrupt PNG CRC mismatch",
            MAX_CONSECUTIVE_FAILURES
        ));
    }

    #[test]
    fn adaptive_breakpoints_and_grid_cols_behave_accurately() {
        assert_eq!(window_size_class(359.0), WindowSizeClass::Compact);
        assert_eq!(window_size_class(599.9), WindowSizeClass::Compact);
        assert_eq!(window_size_class(600.0), WindowSizeClass::Medium);
        assert_eq!(window_size_class(839.9), WindowSizeClass::Medium);
        assert_eq!(window_size_class(840.0), WindowSizeClass::Expanded);
        assert_eq!(window_size_class(1280.0), WindowSizeClass::Expanded);

        // Compact phone keeps at least 3 tight columns.
        assert!(compute_grid_cols(374.0, 1, true) >= 3);
        assert!(compute_grid_cols(374.0, 0, true) >= compute_grid_cols(374.0, 2, true));

        // Desktop scales smoothly with density.
        let s = compute_grid_cols(1024.0, 0, false);
        let m = compute_grid_cols(1024.0, 1, false);
        let l = compute_grid_cols(1024.0, 2, false);
        assert!(s > m && m > l && l >= 2);
    }

    #[test]
    fn theme_mode_index_roundtrips() {
        for mode in [
            ThemeMode::System,
            ThemeMode::Dark,
            ThemeMode::Light,
            ThemeMode::Amoled,
        ] {
            assert_eq!(idx_to_theme(theme_to_idx(mode)), mode);
        }
        assert_eq!(idx_to_theme(99), ThemeMode::System);
    }

    #[test]
    fn format_face_count_pluralizes_correctly() {
        assert_eq!(format_face_count(0), "0 faces");
        assert_eq!(format_face_count(1), "1 face");
        assert_eq!(format_face_count(2), "2 faces");
        assert_eq!(format_face_count(76), "76 faces");
    }

    #[test]
    fn face_crop_centers_pads_and_clamps_near_edges() {
        // Centered face in 400x400 image: 100x100 box -> 145px padded square.
        let (x, y, side) = compute_padded_square_crop(400, 400, 0.375, 0.375, 0.625, 0.625, 1.45).unwrap();
        assert_eq!(side, 145);
        assert!(x > 120 && x < 135);
        assert!(y > 120 && y < 135);

        // Near top-left corner: shifts cleanly to origin (0, 0).
        let (x, y, side) = compute_padded_square_crop(400, 300, 0.0, 0.0, 0.2, 0.2, 1.5).unwrap();
        assert_eq!(x, 0);
        assert_eq!(y, 0);
        assert!(side > 0 && side <= 300);

        // Very large face clamps to shortest image edge (300).
        let (x, y, side) = compute_padded_square_crop(400, 300, 0.1, 0.1, 0.95, 0.95, 1.5).unwrap();
        assert_eq!(side, 300);
        assert!(x + side <= 400 && y + side <= 300);

        // Degenerate inputs return None.
        assert!(compute_padded_square_crop(0, 300, 0.1, 0.1, 0.5, 0.5, 1.45).is_none());
        assert!(compute_padded_square_crop(300, 300, 0.5, 0.1, 0.5, 0.5, 1.45).is_none());
    }

    #[test]
    fn decide_pipeline_run_handles_startup_manual_pause_and_caps() {
        // Disabled skips on both startup and manual Scan All.
        assert_eq!(
            decide_pipeline_run(false, false, true, false, 10, 0),
            PipelineDecision::Skip(PipelineSkipReason::Disabled)
        );
        assert_eq!(
            decide_pipeline_run(true, false, true, false, 10, 0),
            PipelineDecision::Skip(PipelineSkipReason::Disabled)
        );

        // Missing model or nothing pending skips cleanly.
        assert_eq!(
            decide_pipeline_run(true, true, false, false, 10, 0),
            PipelineDecision::Skip(PipelineSkipReason::ModelMissing)
        );
        assert_eq!(
            decide_pipeline_run(false, true, true, false, 0, 100),
            PipelineDecision::Skip(PipelineSkipReason::NothingPending)
        );

        // Paused skips on startup, runs on manual Scan All.
        assert_eq!(
            decide_pipeline_run(false, true, true, true, 5, 0),
            PipelineDecision::Skip(PipelineSkipReason::Paused)
        );
        assert_eq!(
            decide_pipeline_run(true, true, true, true, 5, 0),
            PipelineDecision::Run { pending: 5 }
        );

        // Cap skips on startup when exceeded, unlimited (0) always runs, manual always runs.
        assert_eq!(
            decide_pipeline_run(false, true, true, false, 101, 100),
            PipelineDecision::Skip(PipelineSkipReason::TooManyPending { pending: 101, cap: 100 })
        );
        assert_eq!(
            decide_pipeline_run(false, true, true, false, 100, 100),
            PipelineDecision::Run { pending: 100 }
        );
        assert_eq!(
            decide_pipeline_run(false, true, true, false, 5000, 0),
            PipelineDecision::Run { pending: 5000 }
        );
        assert_eq!(
            decide_pipeline_run(true, true, true, false, 5000, 100),
            PipelineDecision::Run { pending: 5000 }
        );
    }

    #[test]
    fn format_paused_summary_lists_only_enabled_paused_pipelines() {
        let mut auto = AutoScanConfig::default();
        assert_eq!(format_paused_summary(&auto), "");
        auto.embed_paused = true;
        auto.face_paused = true;
        auto.face_enabled = false;
        auto.ocr_paused = true;
        assert_eq!(
            format_paused_summary(&auto),
            "Auto-scan paused after stop/error: Embeddings, OCR — click Scan All to resume"
        );
    }
}
