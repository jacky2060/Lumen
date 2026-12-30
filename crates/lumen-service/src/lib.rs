pub mod events;
pub mod helpers;
pub mod scan;
pub mod thumbs;

pub use events::*;
pub use helpers::*;
pub use thumbs::{ensure_face_cover_path, find_existing_thumb_path, DiskThumbLoader, ThumbJob, GRID_THUMB_EDGE};

use chrono::{Local, TimeZone};
use lumen_core::{
    Asset, AssetId, AssetKind, HandoverAuthMode, LumenConfig, MediaMetadata,
};
use lumen_indexer::{
    build_or_resume_category_anchors, ensure_builtin_categories,
    rescore_categories_with_anchors_ext, CategoryAnchors, HandoverClient, SmartScanDag,
};
use lumen_media::{decode_image, scan_barcodes};
use lumen_ml_api::{EmbeddingEngine, MlError, MultiVectorEmbeddingEngine, RgbFrame, SearchVerifier};
use lumen_ml_ort::{
    default_near_duplicate_threshold, engine_descriptor, engine_group_id, open_embedding_engine,
    ColQwen35Engine, D1Verifier, ModelManager,
};
use lumen_store::{
    compute_patch_heatmap_with_pad, rotation_matrix_for_dim, AssetUpsert, LumenStore,
    MergeUndoSnapshot, SearchFilters,
};
use parking_lot::Mutex;
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub const D1_THRESHOLD_MIN: f32 = 0.05;
pub const D1_THRESHOLD_MAX: f32 = 0.95;
pub const D1_MAX_CANDIDATES_MIN: u32 = 5;
pub const D1_MAX_CANDIDATES_MAX: u32 = 200;
pub const SEARCH_PAGE_SIZE: usize = 60;
pub const SEARCH_POOL_MAX: usize = 1000;

#[derive(Clone)]
struct CachedSearchEntry {
    asset_id: AssetId,
    semantic_score: Option<f32>,
    channels: String,
    is_low_relevance: bool,
}

struct CachedSearch {
    search_gen: u64,
    query: String,
    d1_active: bool,
    d1_threshold: f32,
    d1_batch_size: usize,
    cursor: usize,
    entries: Vec<CachedSearchEntry>,
}

#[derive(Clone, PartialEq, Eq)]
struct NearDupesCacheKey {
    model_id: String,
    revision_tag: String,
    mrl_dim: Option<usize>,
    threshold_bits: u32,
    emb_count: usize,
    max_indexed_at: i64,
}

struct NearDupesCache {
    key: NearDupesCacheKey,
    groups: Vec<(Vec<AssetId>, f32)>,
}

pub type EventCallback = Arc<dyn Fn(LumenEvent) + Send + Sync>;

/// Best-effort cleanup of cached cropped face cover JPEGs for deleted faces.
pub fn cleanup_deleted_face_covers(thumb_root: &Path, face_ids: &[i64]) {
    if face_ids.is_empty() {
        return;
    }
    let faces_dir = thumb_root.join("faces");
    let prefixes: Vec<String> = face_ids.iter().map(|fid| format!("{fid}_")).collect();
    let exact: HashSet<String> = face_ids.iter().map(|fid| format!("{fid}.jpg")).collect();
    if let Ok(entries) = std::fs::read_dir(&faces_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if exact.contains(name.as_ref()) || prefixes.iter().any(|p| name.starts_with(p.as_str()))
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

pub struct LumenService {
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub models_dir: PathBuf,
    pub config_path: PathBuf,
    pub thumb_root: PathBuf,
    pub config: Mutex<LumenConfig>,
    pub scan_running: AtomicBool,
    pub sha256_running: AtomicBool,
    pub download_running: AtomicBool,
    download_queue: Mutex<VecDeque<String>>,
    last_merge_undo: Mutex<Option<MergeUndoSnapshot>>,
    near_dupes_cache: Mutex<Option<NearDupesCache>>,
    category_anchors_cache: Mutex<Option<CategoryAnchors>>,
    pub user_cancelled: AtomicBool,
    pub shutting_down: AtomicBool,
    pub scan_cancel: Mutex<Arc<AtomicBool>>,
    pub watcher_stop: Mutex<Option<Arc<AtomicBool>>>,
    pub search_gen: GenerationGate,
    pub search_verify_gen: GenerationGate,
    pub search_verify_cancel: Mutex<Arc<AtomicBool>>,
    cached_search: Mutex<Option<CachedSearch>>,
    verifier: Mutex<Option<(String, Arc<dyn SearchVerifier>)>>,
    colqwen_engine: Mutex<Option<(lumen_core::SearchEngineKind, u32, Arc<dyn MultiVectorEmbeddingEngine>)>>,
    pub thumb_loader: Arc<DiskThumbLoader>,
    pending_album_covers: Mutex<HashSet<i64>>,
    pending_category_covers: Mutex<HashSet<i64>>,
    last_cover_refresh: Mutex<Instant>,
    listener: Mutex<Option<EventCallback>>,
}

impl LumenService {
    pub fn new(db_path: PathBuf, cache_dir: PathBuf, config_path: PathBuf, config: LumenConfig) -> Arc<Self> {
        let thumb_root = cache_dir.join("thumbs");
        let _ = std::fs::create_dir_all(&thumb_root);
        let legacy_models_dir = cache_dir.join("models");
        let models_dir = if cfg!(target_os = "android") {
            let mut target = db_path
                .parent()
                .and_then(|p| p.parent())
                .map(|root| root.join("no_backup").join("models"))
                .unwrap_or_else(|| {
                    db_path
                        .parent()
                        .unwrap_or(cache_dir.as_path())
                        .join("models")
                });
            // One-time seamless move of models previously stored in evictable cacheDir.
            if legacy_models_dir.is_dir() && !target.exists() {
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Err(err) = std::fs::rename(&legacy_models_dir, &target) {
                    tracing::warn!(
                        from = %legacy_models_dir.display(),
                        to = %target.display(),
                        error = %err,
                        "failed to migrate models dir out of cacheDir; keeping legacy path"
                    );
                    target = legacy_models_dir.clone();
                }
            }
            let _ = std::fs::create_dir_all(&target);
            target
        } else {
            legacy_models_dir
        };
        // Ensure DB exists, is in WAL mode, and is migrated before concurrent workers open it.
        if let Ok(store) = LumenStore::open(&db_path) {
            let _ = ensure_builtin_categories(&store);
        }
        let workers = lumen_ml_ort::lightweight_thread_count();

        // Self-weak pattern so thumb worker threads can emit LumenEvent::ThumbReady
        // and refresh album/category cover grids once requested covers finish.
        let holder: Arc<Mutex<Option<std::sync::Weak<LumenService>>>> = Arc::new(Mutex::new(None));
        let holder_cb = holder.clone();
        let loader = DiskThumbLoader::new(thumb_root.clone(), workers, move |asset_id, path| {
            if let Some(svc) = holder_cb.lock().as_ref().and_then(|w| w.upgrade()) {
                svc.emit(LumenEvent::ThumbReady { asset_id, path });
                let (album_hit, album_empty) = {
                    let mut set = svc.pending_album_covers.lock();
                    (set.remove(&asset_id), set.is_empty())
                };
                let (cat_hit, cat_empty) = {
                    let mut set = svc.pending_category_covers.lock();
                    (set.remove(&asset_id), set.is_empty())
                };
                if album_hit || cat_hit {
                    let should_emit = {
                        let mut last = svc.last_cover_refresh.lock();
                        if last.elapsed() >= Duration::from_millis(250)
                            || (album_hit && album_empty)
                            || (cat_hit && cat_empty)
                        {
                            *last = Instant::now();
                            true
                        } else {
                            false
                        }
                    };
                    if should_emit {
                        if album_hit {
                            svc.emit(LumenEvent::RefreshNeeded(RefreshScope::Albums));
                        }
                        if cat_hit {
                            svc.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
                        }
                    }
                }
            }
        });

        let svc = Arc::new(Self {
            db_path,
            cache_dir,
            models_dir,
            config_path,
            thumb_root,
            config: Mutex::new(config),
            scan_running: AtomicBool::new(false),
            sha256_running: AtomicBool::new(false),
            download_running: AtomicBool::new(false),
            download_queue: Mutex::new(VecDeque::new()),
            last_merge_undo: Mutex::new(None),
            near_dupes_cache: Mutex::new(None),
            category_anchors_cache: Mutex::new(None),
            user_cancelled: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            scan_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
            watcher_stop: Mutex::new(None),
            search_gen: GenerationGate::default(),
            search_verify_gen: GenerationGate::default(),
            search_verify_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
            cached_search: Mutex::new(None),
            verifier: Mutex::new(None),
            colqwen_engine: Mutex::new(None),
            thumb_loader: loader,
            pending_album_covers: Mutex::new(HashSet::new()),
            pending_category_covers: Mutex::new(HashSet::new()),
            last_cover_refresh: Mutex::new(Instant::now() - Duration::from_secs(10)),
            listener: Mutex::new(None),
        });
        *holder.lock() = Some(Arc::downgrade(&svc));
        svc
    }

    pub fn set_event_listener(&self, cb: Option<EventCallback>) {
        *self.listener.lock() = cb;
    }

    pub fn emit(&self, event: LumenEvent) {
        if let Some(cb) = self.listener.lock().clone() {
            cb(event);
        }
    }

    pub fn config_snapshot(&self) -> AppConfigSnapshot {
        let cfg = self.config.lock().clone();
        AppConfigSnapshot {
            watched_dirs: cfg
                .watched_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            theme_mode: theme_to_idx(cfg.theme_mode),
            active_engine_index: engine_to_idx(cfg.active_search_engine),
            eg2_mrl_index: mrl_to_idx(cfg.eg2_mrl_dim),
            ep_pref_index: ep_to_idx(cfg.default_execution_provider),
            active_face_model: cfg.active_face_model.clone(),
            d1_verify_enabled: cfg.d1_verify_enabled,
            d1_threshold: cfg.d1_threshold,
            d1_max_candidates: cfg.d1_max_candidates as u32,
            colqwen_image_max_tokens: cfg.colqwen_image_max_tokens,
            active_verifier_model: cfg.active_verifier_model.clone(),
            handover_url: cfg.handover.server_url.clone(),
            handover_secret: cfg.handover.access_secret.clone(),
            handover_hmac: cfg.handover.auth_mode == HandoverAuthMode::Hmac,
            handover_remote_search: cfg.handover.remote_search,
            auto_scan: AutoScanSettingsDto {
                run_on_startup: cfg.auto_scan.run_on_startup,
                embed_enabled: cfg.auto_scan.embed_enabled,
                face_enabled: cfg.auto_scan.face_enabled,
                ocr_enabled: cfg.auto_scan.ocr_enabled,
                max_auto_pending: cfg.auto_scan.max_auto_pending as u32,
            },
            auto_paused_summary: format_paused_summary(&cfg.auto_scan),
            thumb_cache_dir: self.thumb_root.to_string_lossy().into_owned(),
        }
    }

    pub fn start_background_services(self: &Arc<Self>, run_auto_scan: bool) {
        self.emit_stats();
        scan::restart_watcher(self.clone());
        if run_auto_scan && !self.config.lock().watched_dirs.is_empty() {
            scan::start_scan_all(self.clone(), true);
        }
    }

    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        self.thumb_loader.stop();
        if let Some(stop) = self.watcher_stop.lock().take() {
            stop.store(true, Ordering::Release);
        }
        self.scan_cancel.lock().store(true, Ordering::Release);
        self.search_verify_cancel.lock().store(true, Ordering::Release);
    }

    pub fn cancel_search_verify(&self) {
        let verify_gen = self.search_verify_gen.next();
        self.search_verify_cancel.lock().store(true, Ordering::Release);
        self.emit(LumenEvent::SearchVerifyProgress(SearchVerifyProgressEvent {
            verify_gen,
            done: 0,
            total: 0,
            matched: 0,
            active: false,
        }));
    }

    pub fn cancel_scan(&self) {
        self.user_cancelled.store(true, Ordering::Release);
        self.scan_cancel.lock().store(true, Ordering::Release);
        self.emit(LumenEvent::Status("Stopping scan...".into()));
    }

    pub fn asset_to_summary(&self, a: &Asset) -> AssetSummary {
        let ts = a.captured_at.unwrap_or(a.mtime_ms / 1000);
        let thumb_path = find_existing_thumb_path(
            &self.thumb_root,
            &a.sha256,
            &a.path,
            a.size_bytes,
            a.mtime_ms,
            GRID_THUMB_EDGE,
        )
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
        let filename = a
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        AssetSummary {
            id: a.id.0,
            path: a.path.to_string_lossy().into_owned(),
            filename,
            kind_is_video: a.kind == AssetKind::Video,
            mime_type: a.mime_type.clone(),
            size_bytes: a.size_bytes,
            mtime_ms: a.mtime_ms,
            captured_at: a.captured_at,
            date_key: format_date_key(ts),
            width: a.width,
            height: a.height,
            duration_ms: a.duration_ms,
            orientation: a.orientation,
            sha256: a.sha256.clone(),
            is_favorite: a.is_favorite,
            is_corrupt: a.is_corrupt,
            thumb_path,
        }
    }

    pub fn library_stats(&self) -> Result<LibraryStatsDto, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let _ = ensure_builtin_categories(&store);
        let stats = store.stats().map_err(|e| e.to_string())?;
        let people_count = store.list_persons().map(|v| v.len() as u64).unwrap_or(0);
        let category_count = store.list_categories().map(|v| v.len() as u64).unwrap_or(0);
        let cfg = self.config.lock().clone();
        let active_desc = engine_descriptor(cfg.active_search_engine, "cpu");
        let active_group = engine_group_id(cfg.active_search_engine);
        let (embedded_cnt, total_embeddable) =
            if is_multivector_engine(cfg.active_search_engine) {
                store
                    .multivector_coverage(&active_desc.id.0, &active_desc.revision_tag.0)
                    .unwrap_or((0, stats.total_assets))
            } else {
                store
                    .embedding_coverage(&active_desc.id.0, &active_desc.revision_tag.0)
                    .unwrap_or((0, stats.total_assets))
            };
        let (active_installed, face_tier, ocr_installed, ocr_rev, d1_installed) =
            ModelManager::new(self.models_dir.clone())
                .ok()
                .map(|mgr| {
                    let ocr_ready = mgr.is_group_ready("ocr-core");
                    let ocr_rev = mgr
                        .manifest()
                        .find_group("ocr-core")
                        .map(|g| g.revision_tag.clone())
                        .unwrap_or_else(|| "ocr-core-v1".into());
                    (
                        mgr.is_group_ready(active_group)
                            && self.is_engine_supported(cfg.active_search_engine),
                        scan::resolve_face_tier(&mgr, &cfg.active_face_model),
                        ocr_ready,
                        ocr_rev,
                        self.active_verifier_id(&mgr, &cfg).is_some(),
                    )
                })
                .unwrap_or((false, None, false, "ocr-core-v1".into(), false));
        let face_installed = face_tier.is_some();
        let (face_done, face_total) = match face_tier {
            Some(t) => store
                .scan_phase_coverage(lumen_core::ScanPhase::FaceIndex, t.revision_tag(), true)
                .unwrap_or((0, 0)),
            None => (0, 0),
        };
        let (ocr_done, ocr_total) = if ocr_installed {
            store
                .scan_phase_coverage(lumen_core::ScanPhase::OcrIndex, &ocr_rev, true)
                .unwrap_or((0, 0))
        } else {
            (0, 0)
        };

        Ok(LibraryStatsDto {
            total_assets: stats.total_assets as u64,
            favorites: stats.favorites as u64,
            duplicate_groups: stats.exact_duplicate_groups as u64,
            people_count,
            category_count,
            embedded_count: embedded_cnt as u64,
            total_embeddable: total_embeddable as u64,
            face_done: face_done as u64,
            face_total: face_total as u64,
            ocr_done: ocr_done as u64,
            ocr_total: ocr_total as u64,
            coverage_text: format!(
                "{embedded_cnt} / {total_embeddable} embedded • {}",
                active_desc.id.0
            ),
            has_active_embeddings: embedded_cnt > 0,
            active_engine_installed: active_installed,
            face_model_installed: face_installed,
            ocr_model_installed: ocr_installed,
            d1_model_installed: d1_installed,
            auto_paused_summary: format_paused_summary(&cfg.auto_scan),
        })
    }

    pub fn emit_stats(&self) {
        if let Ok(s) = self.library_stats() {
            self.emit(LumenEvent::StatsChanged(s));
        }
    }

    /// Lists timeline assets. filter: 0=All, 1=Favorites, 2=Photos, 3=Videos.
    pub fn list_timeline(&self, filter: i32, limit: usize) -> Result<Vec<AssetSummary>, String> {
        self.list_timeline_paged(filter, limit, 0)
    }

    /// Lists a paginated slice of timeline assets. filter: 0=All, 1=Favorites, 2=Photos, 3=Videos.
    pub fn list_timeline_paged(
        &self,
        filter: i32,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AssetSummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let (kind, fav_only) = match filter {
            1 => (None, true),
            2 => (Some(AssetKind::Image), false),
            3 => (Some(AssetKind::Video), false),
            _ => (None, false),
        };
        let (assets, _) = store
            .list_assets_filtered(kind, fav_only, limit.max(1), offset)
            .map_err(|e| e.to_string())?;
        Ok(assets.iter().map(|a| self.asset_to_summary(a)).collect())
    }

    pub fn request_visible_thumbs(&self, reqs: Vec<ThumbRequestDto>) {
        let jobs = reqs
            .into_iter()
            .map(|r| ThumbJob {
                asset_id: r.asset_id,
                path: PathBuf::from(r.path),
                sha256: r.sha256,
                size_bytes: r.size_bytes,
                mtime_ms: r.mtime_ms,
                kind: if r.is_video {
                    AssetKind::Video
                } else {
                    AssetKind::Image
                },
                orientation: r.orientation,
                max_edge: if r.max_edge == 0 {
                    GRID_THUMB_EDGE
                } else {
                    r.max_edge
                },
            })
            .collect();
        self.thumb_loader.request_visible(jobs);
    }

    /// Incremental sync from Android `MediaStore` cursor discovery (upserts new/changed rows
    /// and prunes rows that disappeared from `MediaStore` for permitted media kinds).
    pub fn ingest_mediastore_entries(
        self: &Arc<Self>,
        entries: Vec<MediaStoreEntry>,
        prune_images: bool,
        prune_videos: bool,
    ) -> Result<usize, String> {
        if entries.is_empty() {
            return Ok(0);
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let present_paths: HashSet<String> = entries.iter().map(|e| e.path.clone()).collect();
        let fingerprints = store.load_sync_fingerprints().map_err(|e| e.to_string())?;
        let batch: Vec<AssetUpsert> = entries
            .into_iter()
            .filter(|e| {
                match fingerprints.get(&e.path) {
                    Some(&(prev_size, prev_mtime_sec)) => {
                        prev_size != e.size_bytes as i64 || prev_mtime_sec != (e.mtime_ms / 1000)
                    }
                    None => true,
                }
            })
            .map(|e| {
                let is_video = e.mime_type.starts_with("video/");
                AssetUpsert {
                    path: PathBuf::from(e.path),
                    sha256: String::new(),
                    kind: if is_video {
                        AssetKind::Video
                    } else {
                        AssetKind::Image
                    },
                    mime_type: e.mime_type,
                    size_bytes: e.size_bytes,
                    mtime_ms: e.mtime_ms,
                    metadata: MediaMetadata {
                        width: e.width,
                        height: e.height,
                        duration_ms: e.duration_ms,
                        captured_at: e.captured_at.or(Some(e.mtime_ms / 1000)),
                        orientation: e.orientation,
                        ..Default::default()
                    },
                    is_corrupt: e.size_bytes == 0,
                    last_error: if e.size_bytes == 0 {
                        Some("0-byte file".into())
                    } else {
                        None
                    },
                }
            })
            .collect();

        let upserted = if batch.is_empty() {
            0
        } else {
            let (ok, _) = store.upsert_assets_batch(&batch).map_err(|e| e.to_string())?;
            ok
        };

        let (pruned, deleted_face_ids) = store
            .prune_assets_not_in(&present_paths, prune_images, prune_videos)
            .map_err(|e| e.to_string())?;
        cleanup_deleted_face_covers(&self.thumb_root, &deleted_face_ids);

        if upserted > 0 {
            scan::spawn_sha256_backfill(self.clone());
        }
        if pruned > 0 || upserted > 0 {
            self.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
            self.emit_stats();
        }
        Ok(upserted + pruned)
    }

    pub fn viewer_detail(&self, asset_id: i64) -> Result<ViewerDetail, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let asset = store
            .get_asset(AssetId(asset_id))
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "Asset not found".to_string())?;
        let summary = self.asset_to_summary(&asset);
        let ts = asset.captured_at.unwrap_or(asset.mtime_ms / 1000);
        let date_label = Local
            .timestamp_opt(ts, 0)
            .single()
            .map(|dt| dt.format("%Y-%m-%d %H:%M").to_string())
            .unwrap_or_default();
        let meta_label = format!(
            "{}×{}  •  {}  •  {}  •  {}",
            asset.width.unwrap_or(0),
            asset.height.unwrap_or(0),
            format_bytes(asset.size_bytes),
            asset.mime_type,
            date_label
        );

        let ext = asset
            .path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let flutter_native = matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp")
            || asset.mime_type.eq_ignore_ascii_case("image/gif");

        let mut barcodes = Vec::new();
        let mut preview_path = summary.path.clone();
        let mut needs_decoded_preview = false;

        if asset.kind == AssetKind::Image && !asset.is_corrupt {
            if !flutter_native {
                needs_decoded_preview = true;
                let dest = self.thumb_root.join("previews").join(format!("{asset_id}.jpg"));
                if !dest.exists() {
                    if let Ok(dec) = decode_image(&asset.path, asset.orientation) {
                        barcodes = scan_barcodes(&dec.image, 1280)
                            .into_iter()
                            .map(|c| BarcodeInfo {
                                format: c.format,
                                payload: c.payload,
                            })
                            .collect();
                        let resized = dec.into_thumbnail(1600);
                        let _ = thumbs::write_jpg_atomic(&dest, &resized);
                    }
                }
                if dest.exists() {
                    preview_path = dest.to_string_lossy().into_owned();
                }
            } else if let Ok(dec) = decode_image(&asset.path, asset.orientation) {
                barcodes = scan_barcodes(&dec.image, 1280)
                    .into_iter()
                    .map(|c| BarcodeInfo {
                        format: c.format,
                        payload: c.payload,
                    })
                    .collect();
            }
        }

        Ok(ViewerDetail {
            asset: summary,
            meta_label,
            date_label,
            preview_path,
            needs_decoded_preview,
            barcodes,
        })
    }

    pub fn toggle_favorite(&self, asset_id: i64) -> Result<bool, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let Some(asset) = store.get_asset(AssetId(asset_id)).map_err(|e| e.to_string())? else {
            return Err("Asset not found".into());
        };
        let next = !asset.is_favorite;
        store
            .set_favorite(asset.id, next)
            .map_err(|e| e.to_string())?;
        self.emit_stats();
        Ok(next)
    }

    pub fn remove_asset_record(&self, path: &str) -> Result<(), String> {
        self.remove_asset_records(&[path.to_string()])
    }

    pub fn remove_asset_records(&self, paths: &[String]) -> Result<(), String> {
        if paths.is_empty() {
            return Ok(());
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let bufs: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
        let (_, all_deleted_face_ids) = store
            .remove_assets_by_paths_with_faces(&bufs)
            .map_err(|e| e.to_string())?;
        cleanup_deleted_face_covers(&self.thumb_root, &all_deleted_face_ids);
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
        self.emit_stats();
        Ok(())
    }

    pub fn search_hybrid(
        self: &Arc<Self>,
        query: &str,
        favorites_only: bool,
        has_text_only: bool,
        videos_only: bool,
    ) -> Result<SearchResponseDto, String> {
        self.cancel_search_verify();
        *self.cached_search.lock() = None;
        let token = self.search_gen.next();
        let q_str = query.trim();
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let filters = SearchFilters {
            kind: if videos_only {
                Some(AssetKind::Video)
            } else {
                None
            },
            favorites_only,
            has_text_only,
            ..Default::default()
        };

        if q_str.is_empty() {
            let (rows, _) = store
                .list_assets_filtered(filters.kind, filters.favorites_only, SEARCH_POOL_MAX, 0)
                .map_err(|e| e.to_string())?;
            let mut entries = Vec::new();
            for a in rows {
                if filters.has_text_only && !store.has_ocr_text(a.id).unwrap_or(false) {
                    continue;
                }
                entries.push(CachedSearchEntry {
                    asset_id: a.id,
                    semantic_score: None,
                    channels: String::new(),
                    is_low_relevance: false,
                });
            }
            let (hits, cursor) = self.hydrate_search_slice(&store, &entries, 0, SEARCH_PAGE_SIZE);
            let (has_more, next_is_low_relevance, remaining_count) =
                remaining_search_meta(&entries, cursor);
            let count = hits.len();
            *self.cached_search.lock() = Some(CachedSearch {
                search_gen: token,
                query: String::new(),
                d1_active: false,
                d1_threshold: 0.0,
                d1_batch_size: SEARCH_PAGE_SIZE,
                cursor,
                entries,
            });
            return Ok(SearchResponseDto {
                hits,
                search_model_missing: false,
                status_message: format!("Found {count} result(s)"),
                verify_active: false,
                verify_gen: 0,
                search_gen: token,
                has_more,
                next_is_low_relevance,
                remaining_count,
            });
        }

        let cfg = self.config.lock().clone();
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        let active_group = engine_group_id(cfg.active_search_engine);
        let search_model_missing = !mgr.is_group_ready(active_group)
            || !self.is_engine_supported(cfg.active_search_engine);
        let d1_ready = self.active_verifier_id(&mgr, &cfg).is_some();
        let d1_active = cfg.d1_verify_enabled && d1_ready;
        let max_cand = cfg.d1_max_candidates.clamp(
            D1_MAX_CANDIDATES_MIN as usize,
            D1_MAX_CANDIDATES_MAX as usize,
        );

        let entries: Vec<CachedSearchEntry> =
            if is_multivector_engine(cfg.active_search_engine) && !search_model_missing {
                let engine = self.get_or_load_colqwen_engine(cfg.active_search_engine, &mgr)?;
                let desc = engine.descriptor();
                let mv_idx = store
                    .load_multivector_index(&desc.id.0, &desc.revision_tag.0)
                    .map_err(|e| e.to_string())?;
                let (_, q_tokens) = engine.embed_query_tokens(q_str).map_err(|e| e.to_string())?;
                let rot = rotation_matrix_for_dim(mv_idx.dim).map_err(|e| e.to_string())?;
                let sem_hits: Vec<(AssetId, f32)> = mv_idx
                    .score_maxsim(&q_tokens, mv_idx.len().min(SEARCH_POOL_MAX).max(400), rot)
                    .into_iter()
                    .map(|sh| (sh.asset_id, sh.score))
                    .collect();
                let raw = store
                    .fuse_hybrid_rrf(q_str, sem_hits, &filters, SEARCH_POOL_MAX)
                    .map_err(|e| e.to_string())?;
                partition_search_hits(raw, "COL", desc.default_threshold)
            } else {
                let eng = self
                    .open_any_embedding_engine(&mgr, &cfg, false)
                    .ok();
                let default_threshold = eng
                    .as_ref()
                    .map(|e| e.descriptor().default_threshold)
                    .unwrap_or(f32::NEG_INFINITY);

                let (idx_opt, qv_opt) = if let Some(ref e) = eng {
                    let d = e.descriptor();
                    let mrl = if d.supports_mrl {
                        Some(cfg.eg2_mrl_dim.as_usize())
                    } else {
                        None
                    };
                    let idx = store
                        .load_vector_index(&d.id.0, &d.revision_tag.0, mrl)
                        .map_err(|err| err.to_string())?;
                    let qv = e.embed_text(q_str).map_err(|err| err.to_string())?;
                    (Some(idx), Some(qv))
                } else {
                    (None, None)
                };

                if !self.search_gen.is_current(token) {
                    return Ok(empty_search_response(search_model_missing, token));
                }

                let raw = store
                    .hybrid_search_rrf(
                        q_str,
                        idx_opt.as_ref(),
                        qv_opt.as_deref(),
                        f32::NEG_INFINITY,
                        &filters,
                        SEARCH_POOL_MAX,
                    )
                    .map_err(|e| e.to_string())?;
                partition_search_hits(raw, "SEM", default_threshold)
            };

        if !self.search_gen.is_current(token) {
            return Ok(empty_search_response(search_model_missing, token));
        }

        // Optional Stage-2 streaming verification via LiquidAI/d1-2B-ONNX.
        // Accepted hits stream in Stage-1 order (zero grid jumping, no re-sort).
        if d1_active && !entries.is_empty() {
            let (candidates, cursor) = self.hydrate_search_slice(&store, &entries, 0, max_cand);
            let total = candidates.len() as u32;
            let (has_more, next_is_low_relevance, remaining_count) =
                remaining_search_meta(&entries, cursor);
            *self.cached_search.lock() = Some(CachedSearch {
                search_gen: token,
                query: q_str.to_string(),
                d1_active: true,
                d1_threshold: cfg.d1_threshold,
                d1_batch_size: max_cand,
                cursor,
                entries,
            });
            let v_gen =
                self.spawn_d1_verify_batch(candidates, q_str.to_string(), cfg.d1_threshold);
            return Ok(SearchResponseDto {
                hits: Vec::new(),
                search_model_missing,
                status_message: format!("Verifying top {total} results with d1…"),
                verify_active: true,
                verify_gen: v_gen,
                search_gen: token,
                has_more,
                next_is_low_relevance,
                remaining_count,
            });
        }

        let primary_count = entries
            .iter()
            .take_while(|e| !e.is_low_relevance)
            .count();
        let initial_target = primary_count.min(SEARCH_PAGE_SIZE);
        let (hits, cursor) = self.hydrate_search_slice(&store, &entries, 0, initial_target);
        let (has_more, next_is_low_relevance, remaining_count) =
            remaining_search_meta(&entries, cursor);
        *self.cached_search.lock() = Some(CachedSearch {
            search_gen: token,
            query: q_str.to_string(),
            d1_active: false,
            d1_threshold: cfg.d1_threshold,
            d1_batch_size: SEARCH_PAGE_SIZE,
            cursor,
            entries,
        });

        let count = hits.len();
        let msg = if search_model_missing {
            format!("Found {count} filename/OCR result(s) — download a Smart Search model for semantic search")
        } else if count == 0 && has_more && next_is_low_relevance {
            format!("No strong matches found ({remaining_count} less relevant available)")
        } else {
            format!("Found {count} result(s)")
        };
        Ok(SearchResponseDto {
            hits,
            search_model_missing,
            status_message: msg,
            verify_active: false,
            verify_gen: 0,
            search_gen: token,
            has_more,
            next_is_low_relevance,
            remaining_count,
        })
    }

    /// Loads the next page from the active cached search pool (without re-embedding the query).
    pub fn load_more_search(self: &Arc<Self>, search_gen: u64) -> Result<SearchResponseDto, String> {
        if !self.search_gen.is_current(search_gen) {
            return Ok(empty_search_response(false, search_gen));
        }
        let (query, d1_active, d1_threshold, batch_size, start, entries_len) = {
            let guard = self.cached_search.lock();
            let Some(cached) = guard.as_ref() else {
                return Ok(empty_search_response(false, search_gen));
            };
            if cached.search_gen != search_gen || cached.cursor >= cached.entries.len() {
                return Ok(empty_search_response(false, search_gen));
            }
            (
                cached.query.clone(),
                cached.d1_active,
                cached.d1_threshold,
                cached.d1_batch_size.max(1),
                cached.cursor,
                cached.entries.len(),
            )
        };

        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let slice_entries: Vec<CachedSearchEntry> = {
            let guard = self.cached_search.lock();
            let Some(cached) = guard.as_ref() else {
                return Ok(empty_search_response(false, search_gen));
            };
            if cached.search_gen != search_gen {
                return Ok(empty_search_response(false, search_gen));
            }
            cached.entries[start..entries_len].to_vec()
        };

        let (hits, consumed) = self.hydrate_search_slice(&store, &slice_entries, 0, batch_size);
        let new_cursor = start + consumed;

        let (has_more, next_is_low_relevance, remaining_count) = {
            let mut guard = self.cached_search.lock();
            if let Some(cached) = guard.as_mut() {
                if cached.search_gen == search_gen {
                    cached.cursor = new_cursor.min(cached.entries.len());
                    remaining_search_meta(&cached.entries, cached.cursor)
                } else {
                    (false, false, 0)
                }
            } else {
                (false, false, 0)
            }
        };

        if d1_active && !hits.is_empty() {
            let total = hits.len() as u32;
            let v_gen = self.spawn_d1_verify_batch(hits, query, d1_threshold);
            return Ok(SearchResponseDto {
                hits: Vec::new(),
                search_model_missing: false,
                status_message: format!("Verifying next {total} results with d1…"),
                verify_active: true,
                verify_gen: v_gen,
                search_gen,
                has_more,
                next_is_low_relevance,
                remaining_count,
            });
        }

        let count = hits.len();
        Ok(SearchResponseDto {
            hits,
            search_model_missing: false,
            status_message: format!("Loaded {count} more result(s)"),
            verify_active: false,
            verify_gen: 0,
            search_gen,
            has_more,
            next_is_low_relevance,
            remaining_count,
        })
    }

    fn hydrate_search_slice(
        &self,
        store: &LumenStore,
        entries: &[CachedSearchEntry],
        start: usize,
        target: usize,
    ) -> (Vec<SearchHitDto>, usize) {
        let mut out = Vec::with_capacity(target);
        let mut idx = start;
        while idx < entries.len() && out.len() < target {
            let e = &entries[idx];
            idx += 1;
            if let Ok(Some(asset)) = store.get_asset(e.asset_id) {
                if !asset.is_corrupt {
                    out.push(SearchHitDto {
                        asset: self.asset_to_summary(&asset),
                        semantic_score: e.semantic_score,
                        channels: e.channels.clone(),
                    });
                }
            }
        }
        (out, idx)
    }

    fn spawn_d1_verify_batch(
        self: &Arc<Self>,
        candidates: Vec<SearchHitDto>,
        query_owned: String,
        threshold: f32,
    ) -> u64 {
        let total = candidates.len() as u32;
        let v_gen = self.search_verify_gen.next();
        let cancel = Arc::new(AtomicBool::new(false));
        *self.search_verify_cancel.lock() = cancel.clone();

        self.emit(LumenEvent::SearchVerifyProgress(SearchVerifyProgressEvent {
            verify_gen: v_gen,
            done: 0,
            total,
            matched: 0,
            active: true,
        }));

        let svc = self.clone();
        let fallback_hits = candidates.clone();
        thread::Builder::new()
            .name("lumen-d1-verify".into())
            .spawn(move || {
                let verifier = match svc.get_or_load_d1_verifier() {
                    Ok(v) => v,
                    Err(err) => {
                        svc.emit(LumenEvent::Toast(format!(
                            "d1 verifier unavailable ({err}); showing Stage-1 results"
                        )));
                        if !cancel.load(Ordering::Acquire) && svc.search_verify_gen.is_current(v_gen)
                        {
                            for h in fallback_hits {
                                svc.emit(LumenEvent::SearchVerifyHit {
                                    verify_gen: v_gen,
                                    hit: h,
                                });
                            }
                        }
                        svc.emit(LumenEvent::SearchVerifyProgress(SearchVerifyProgressEvent {
                            verify_gen: v_gen,
                            done: 0,
                            total,
                            matched: 0,
                            active: false,
                        }));
                        return;
                    }
                };

                let mut matched = 0u32;
                let mut done = 0u32;
                for mut hit in candidates {
                    if cancel.load(Ordering::Acquire) || !svc.search_verify_gen.is_current(v_gen) {
                        break;
                    }
                    let rgb_opt = load_rgb_for_d1(&hit.asset);
                    if let Some(rgb) = rgb_opt {
                        match verifier.verify_candidate(
                            &rgb,
                            &query_owned,
                            Some((hit.asset.id, hit.asset.mtime_ms)),
                        ) {
                            Ok(vs) => {
                                if vs.score >= threshold
                                    && !cancel.load(Ordering::Acquire)
                                    && svc.search_verify_gen.is_current(v_gen)
                                {
                                    matched += 1;
                                    hit.semantic_score = Some(vs.score);
                                    hit.channels = if hit.channels.is_empty() {
                                        "D1".into()
                                    } else {
                                        format!("{} D1", hit.channels)
                                    };
                                    svc.emit(LumenEvent::SearchVerifyHit {
                                        verify_gen: v_gen,
                                        hit,
                                    });
                                }
                            }
                            Err(err) => {
                                tracing::warn!(asset = hit.asset.id, error = %err, "d1 verify candidate failed");
                            }
                        }
                    }
                    done += 1;
                    if svc.search_verify_gen.is_current(v_gen) {
                        svc.emit(LumenEvent::SearchVerifyProgress(SearchVerifyProgressEvent {
                            verify_gen: v_gen,
                            done,
                            total,
                            matched,
                            active: true,
                        }));
                    }
                }

                if svc.search_verify_gen.is_current(v_gen) {
                    svc.emit(LumenEvent::SearchVerifyProgress(SearchVerifyProgressEvent {
                        verify_gen: v_gen,
                        done,
                        total,
                        matched,
                        active: false,
                    }));
                }
            })
            .ok();

        v_gen
    }

    pub(crate) fn is_engine_supported(&self, kind: lumen_core::SearchEngineKind) -> bool {
        match kind {
            lumen_core::SearchEngineKind::EmbeddingGemma2Gguf
            | lumen_core::SearchEngineKind::ColQwen35Gguf
            | lumen_core::SearchEngineKind::PplxEmbedV2LateGguf => cfg!(feature = "llama"),
            _ => true,
        }
    }

    pub(crate) fn active_verifier_id(
        &self,
        mgr: &ModelManager,
        cfg: &LumenConfig,
    ) -> Option<String> {
        let pref = cfg.active_verifier_model.trim();
        if !pref.is_empty() {
            let is_llama = pref == "d1-omni-2b-gguf";
            if (!is_llama || cfg!(feature = "llama")) && mgr.is_group_ready(pref) {
                return Some(pref.to_string());
            }
        }
        #[cfg(feature = "llama")]
        if mgr.is_group_ready("d1-omni-2b-gguf") {
            return Some("d1-omni-2b-gguf".to_string());
        }
        if mgr.is_group_ready("d1-2b-verifier") {
            return Some("d1-2b-verifier".to_string());
        }
        None
    }

    pub(crate) fn open_any_embedding_engine(
        &self,
        mgr: &ModelManager,
        cfg: &LumenConfig,
        need_vision: bool,
    ) -> Result<Box<dyn EmbeddingEngine>, String> {
        #[cfg(feature = "llama")]
        if cfg.active_search_engine == lumen_core::SearchEngineKind::EmbeddingGemma2Gguf {
            let group = lumen_ml_llama::EG2_GGUF_GROUP_ID;
            if !mgr.is_group_ready(group) {
                return Err(format!("'{group}' is not installed. Download or import it in Settings."));
            }
            let dir = mgr.group_dir(group);
            let ep = lumen_ml_api::resolve_ep(
                group,
                cfg.default_execution_provider,
                &cfg.model_ep_overrides,
            );
            let eng = lumen_ml_llama::LlamaEmbeddingGemma2Engine::load_from_paths(
                &dir.join("embeddinggemma-2-UD-Q5_K_XL.gguf"),
                &dir.join("mmproj-Q8_0.gguf"),
                ep,
            )
            .map_err(|e| e.to_string())?;
            return Ok(Box::new(eng));
        }
        let _ = need_vision;
        open_embedding_engine(
            mgr,
            cfg.active_search_engine,
            cfg.default_execution_provider,
            &cfg.model_ep_overrides,
            need_vision,
        )
        .map_err(|e| e.to_string())
    }

    fn get_or_load_d1_verifier(&self) -> Result<Arc<dyn SearchVerifier>, String> {
        let cfg = self.config.lock().clone();
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        let verifier_id = self
            .active_verifier_id(&mgr, &cfg)
            .ok_or_else(|| "No search verifier model is installed.".to_string())?;
        {
            if let Some((cached_id, v)) = self.verifier.lock().as_ref()
                && cached_id == &verifier_id
            {
                return Ok(v.clone());
            }
        }
        let ep = lumen_ml_api::resolve_ep(
            &verifier_id,
            cfg.default_execution_provider,
            &cfg.model_ep_overrides,
        );
        let v: Arc<dyn SearchVerifier> = {
            #[cfg(feature = "llama")]
            if verifier_id == lumen_ml_llama::D1_OMNI_GGUF_GROUP_ID {
                let dir = mgr.group_dir(&verifier_id);
                Arc::new(
                    lumen_ml_llama::LlamaD1OmniVerifier::load_from_paths(
                        &dir.join("d1-Omni-2B-Q4_K_M.gguf"),
                        &dir.join("mmproj-d1-Omni-2B-Q8_0.gguf"),
                        ep,
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                Arc::new(D1Verifier::load_from_models(&mgr, ep).map_err(|e| e.to_string())?)
            }
            #[cfg(not(feature = "llama"))]
            {
                Arc::new(D1Verifier::load_from_models(&mgr, ep).map_err(|e| e.to_string())?)
            }
        };
        *self.verifier.lock() = Some((verifier_id, v.clone()));
        Ok(v)
    }

    pub(crate) fn get_or_load_colqwen_engine(
        &self,
        kind: lumen_core::SearchEngineKind,
        mgr: &ModelManager,
    ) -> Result<Arc<dyn MultiVectorEmbeddingEngine>, String> {
        let cfg = self.config.lock().clone();
        let max_tokens = cfg.colqwen_image_max_tokens.clamp(128, 1024);
        let uses_max_tokens = matches!(
            kind,
            lumen_core::SearchEngineKind::ColQwen35Gguf
                | lumen_core::SearchEngineKind::PplxEmbedV2LateGguf
        );
        {
            if let Some((cached_kind, cached_tokens, e)) = self.colqwen_engine.lock().as_ref()
                && *cached_kind == kind
                && (!uses_max_tokens || *cached_tokens == max_tokens)
            {
                return Ok(e.clone());
            }
        }
        let group = engine_group_id(kind);
        let ep = lumen_ml_api::resolve_ep(
            group,
            cfg.default_execution_provider,
            &cfg.model_ep_overrides,
        );
        let e: Arc<dyn MultiVectorEmbeddingEngine> = match kind {
            lumen_core::SearchEngineKind::ColQwen35Gguf => {
                #[cfg(feature = "llama")]
                {
                    let dir = mgr.group_dir(group);
                    Arc::new(
                        lumen_ml_llama::LlamaColQwen35Engine::load_from_paths(
                            &dir.join("colqwen3.5-4.5B-v3-q4_k_m-headbf16.gguf"),
                            &dir.join("mmproj-colqwen3.5-4.5B-v3-q8_0.gguf"),
                            ep,
                            max_tokens,
                        )
                        .map_err(|err| err.to_string())?,
                    )
                }
                #[cfg(not(feature = "llama"))]
                {
                    return Err("ColQwen3.5 GGUF requires a build with llama.cpp enabled.".into());
                }
            }
            lumen_core::SearchEngineKind::PplxEmbedV2LateGguf => {
                #[cfg(feature = "llama")]
                {
                    let dir = mgr.group_dir(group);
                    Arc::new(
                        lumen_ml_llama::LlamaPplxLateEngine::load_from_paths(
                            &dir.join("pplx-late-Q8_0.gguf"),
                            &dir.join("pplx-late-mmproj-Q8_0.gguf"),
                            ep,
                            max_tokens,
                        )
                        .map_err(|err| err.to_string())?,
                    )
                }
                #[cfg(not(feature = "llama"))]
                {
                    return Err(
                        "pplx-embed-v2-late GGUF requires a build with llama.cpp enabled.".into(),
                    );
                }
            }
            _ => Arc::new(
                ColQwen35Engine::load_from_models(mgr, ep, false)
                    .map_err(|err| err.to_string())?,
            ),
        };
        *self.colqwen_engine.lock() = Some((kind, max_tokens, e.clone()));
        Ok(e)
    }

    pub fn get_search_heatmap(&self, asset_id: i64, query: &str) -> Result<Option<HeatmapDto>, String> {
        let q_str = query.trim();
        if q_str.is_empty() {
            return Ok(None);
        }
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let active = self.config.lock().active_search_engine;
        let all_mv = [
            lumen_core::SearchEngineKind::PplxEmbedV2LateGguf,
            lumen_core::SearchEngineKind::ColQwen35Gguf,
            lumen_core::SearchEngineKind::ColQwen35,
        ];
        let mut candidates = Vec::with_capacity(all_mv.len());
        if is_multivector_engine(active) {
            candidates.push(active);
        }
        for kind in all_mv {
            if !candidates.contains(&kind) {
                candidates.push(kind);
            }
        }
        for kind in candidates {
            let group = engine_group_id(kind);
            if !self.is_engine_supported(kind) || !mgr.is_group_ready(group) {
                continue;
            }
            let desc = engine_descriptor(kind, "cpu");
            if let Some(entry) = store
                .load_multivector_entry(asset_id, &desc.id.0, &desc.revision_tag.0)
                .map_err(|e| e.to_string())?
            {
                let rot = rotation_matrix_for_dim(entry.dim).map_err(|e| e.to_string())?;
                let engine = self.get_or_load_colqwen_engine(kind, &mgr)?;
                let (_, q_tokens) = engine.embed_query_tokens(q_str).map_err(|e| e.to_string())?;
                return Ok(compute_patch_heatmap_with_pad(
                    &entry,
                    &q_tokens,
                    rot,
                    engine.query_pad_tokens(),
                )
                .map(|h| HeatmapDto {
                    grid_h: h.grid_h,
                    grid_w: h.grid_w,
                    values: h.values,
                }));
            }
        }
        Ok(None)
    }

    pub fn list_people(&self) -> Result<Vec<PersonSummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let rows = store.list_persons().map_err(|e| e.to_string())?;
        Ok(rows
            .into_iter()
            .map(|p| {
                let cover_path = store
                    .get_person_cover(&p.id)
                    .ok()
                    .flatten()
                    .and_then(|c| ensure_face_cover_path(&self.thumb_root, &c))
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_default();
                PersonSummary {
                    id: p.id,
                    name: p.display_name.unwrap_or_else(|| "Unnamed".into()),
                    subtitle: format_face_count(p.face_count),
                    face_count: p.face_count as u32,
                    is_hidden: p.is_hidden,
                    cover_path,
                }
            })
            .collect())
    }

    pub fn list_person_assets(&self, person_id: &str) -> Result<Vec<AssetSummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let assets = store
            .list_person_assets(person_id)
            .map_err(|e| e.to_string())?;
        Ok(assets.iter().map(|a| self.asset_to_summary(a)).collect())
    }

    pub fn rename_person(&self, person_id: &str, name: &str) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let trimmed = name.trim();
        let opt = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        };
        store
            .rename_person(person_id, opt)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        Ok(())
    }

    pub fn set_person_hidden(&self, person_id: &str, hidden: bool) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store
            .set_person_hidden(person_id, hidden)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        Ok(())
    }

    pub fn delete_person(&self, person_id: &str) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store
            .delete_person_with_suppressions(person_id)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        self.emit_stats();
        Ok(())
    }

    pub fn list_merge_suggestions(&self) -> Result<Vec<PersonMergeSuggestionDto>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let raw = store
            .list_merge_suggestions(0.52, 250, 30)
            .map_err(|e| e.to_string())?;
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let needed: HashSet<&str> = raw
            .iter()
            .flat_map(|s| [s.first_id.as_str(), s.second_id.as_str()])
            .collect();
        let people: std::collections::HashMap<String, PersonSummary> = store
            .list_persons()
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter(|p| needed.contains(p.id.as_str()))
            .map(|p| {
                let cover_path = store
                    .get_person_cover(&p.id)
                    .ok()
                    .flatten()
                    .and_then(|c| ensure_face_cover_path(&self.thumb_root, &c))
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let summary = PersonSummary {
                    id: p.id.clone(),
                    name: p.display_name.unwrap_or_else(|| "Unnamed".into()),
                    subtitle: format_face_count(p.face_count),
                    face_count: p.face_count as u32,
                    is_hidden: p.is_hidden,
                    cover_path,
                };
                (p.id, summary)
            })
            .collect();
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            if let (Some(first), Some(second)) = (people.get(&s.first_id), people.get(&s.second_id))
            {
                out.push(PersonMergeSuggestionDto {
                    first: first.clone(),
                    second: second.clone(),
                    similarity: s.similarity,
                });
            }
        }
        Ok(out)
    }

    pub fn merge_people(
        &self,
        dst_id: &str,
        src_ids: &[String],
        new_name: Option<&str>,
    ) -> Result<(), String> {
        if self.scan_running.load(Ordering::Acquire) {
            return Err("Wait for active scan to finish before merging faces.".into());
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let (merged, undo) = store
            .merge_persons_batch_with_undo(dst_id, src_ids, new_name)
            .map_err(|e| e.to_string())?;
        if merged == 0 && new_name.is_none() {
            return Err("Selected face groups are no longer available.".into());
        }
        if undo.is_some() {
            *self.last_merge_undo.lock() = undo;
        }
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        self.emit_stats();
        Ok(())
    }

    pub fn undo_last_merge(&self) -> Result<(), String> {
        let Some(snap) = self.last_merge_undo.lock().take() else {
            return Err("No merge to undo.".into());
        };
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store
            .restore_merge_snapshot(&snap)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        self.emit_stats();
        Ok(())
    }

    pub fn exclude_assets_from_person(
        &self,
        person_id: &str,
        asset_ids: &[i64],
    ) -> Result<usize, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let removed = store
            .exclude_assets_from_person(person_id, asset_ids)
            .map_err(|e| e.to_string())?;
        if removed > 0 {
            self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
            self.emit_stats();
        }
        Ok(removed)
    }

    pub fn reject_person_pair(&self, first_id: &str, second_id: &str) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store
            .reject_person_pair(first_id, second_id)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        Ok(())
    }

    pub fn recluster_people(&self) -> Result<String, String> {
        if self.scan_running.load(Ordering::Acquire) {
            return Err("Wait for active scan to finish before reclustering faces.".into());
        }
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        if !mgr.is_group_ready("face-balanced") && !mgr.is_group_ready("face-accurate") {
            return Err(
                "No Face Grouping model installed. Download 'Faces Balanced' or 'Faces Accurate' in Settings."
                    .into(),
            );
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let dag = SmartScanDag::new(Arc::new(AtomicBool::new(false)));
        let (r, f, u) = dag.run_face_cluster(&store).map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::People));
        self.emit_stats();
        if r == 0 && f == 0 && u == 0 {
            Ok("No face embeddings stored yet — face detection indexing hasn't run.".into())
        } else {
            Ok(format!("Reclustered: resolved={r} fresh={f} unassigned={u}"))
        }
    }

    fn enqueue_cover_thumb(&self, asset: &Asset, is_album: bool) {
        let inserted = if is_album {
            self.pending_album_covers.lock().insert(asset.id.0)
        } else {
            self.pending_category_covers.lock().insert(asset.id.0)
        };
        if inserted {
            self.thumb_loader.request_visible(vec![ThumbJob {
                asset_id: asset.id.0,
                path: asset.path.clone(),
                sha256: asset.sha256.clone(),
                size_bytes: asset.size_bytes,
                mtime_ms: asset.mtime_ms,
                kind: asset.kind,
                orientation: asset.orientation,
                max_edge: GRID_THUMB_EDGE,
            }]);
        }
    }

    pub fn list_categories(&self) -> Result<Vec<CategorySummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let _ = ensure_builtin_categories(&store);
        let cats = store.list_categories().map_err(|e| e.to_string())?;
        Ok(cats
            .into_iter()
            .map(|c| {
                let cover_path = store
                    .list_category_assets(&c.id)
                    .ok()
                    .and_then(|v| v.into_iter().next())
                    .and_then(|(aid, _)| store.get_asset(aid).ok().flatten())
                    .map(|a| {
                        let tp = self.asset_to_summary(&a).thumb_path;
                        if tp.is_empty() && !a.is_corrupt {
                            self.enqueue_cover_thumb(&a, false);
                        }
                        tp
                    })
                    .unwrap_or_default();
                CategorySummary {
                    id: c.id,
                    name: c.name,
                    prompt_terms: c.prompt_terms,
                    sensitivity: c.sensitivity,
                    is_custom: c.is_custom,
                    asset_count: c.asset_count as u32,
                    cover_path,
                }
            })
            .collect())
    }

    pub fn list_albums(&self) -> Result<Vec<AlbumSummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let albums = store.list_folder_albums().map_err(|e| e.to_string())?;
        Ok(albums
            .into_iter()
            .map(|alb| {
                let cover_path = self.asset_to_summary(&alb.cover_asset).thumb_path;
                if cover_path.is_empty() && !alb.cover_asset.is_corrupt {
                    self.enqueue_cover_thumb(&alb.cover_asset, true);
                }
                AlbumSummary {
                    dir_path: alb.dir_path,
                    name: alb.display_name,
                    asset_count: alb.asset_count as u32,
                    cover_path,
                }
            })
            .collect())
    }

    pub fn list_collection_assets(&self, id: &str, is_album: bool) -> Result<Vec<AssetSummary>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let assets: Vec<Asset> = if is_album {
            store.list_assets_in_dir(id).map_err(|e| e.to_string())?
        } else {
            store.list_category_assets_by_date(id).map_err(|e| e.to_string())?
        };
        Ok(assets.iter().map(|a| self.asset_to_summary(a)).collect())
    }

    pub fn save_custom_category(
        &self,
        id: Option<String>,
        name: &str,
        terms: &str,
        sensitivity: f32,
        is_custom: bool,
    ) -> Result<(), String> {
        let n = name.trim();
        let t = terms.trim();
        if n.is_empty() || t.is_empty() {
            return Err("Category name and prompt terms are required.".into());
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let id_clean = id.as_deref().map(str::trim).filter(|s| !s.is_empty());
        store
            .upsert_category(id_clean, n, t, sensitivity, is_custom)
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::Toast(format!("Saved category '{n}'")));
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
        self.emit_stats();
        Ok(())
    }

    pub fn delete_category(&self, name: &str) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store.delete_category(name).map_err(|e| e.to_string())?;
        self.emit(LumenEvent::Toast(format!("Deleted category '{name}'")));
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
        self.emit_stats();
        Ok(())
    }

    pub fn exclude_from_category(&self, category_id: &str, asset_id: i64) -> Result<(), String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        store
            .exclude_asset_from_category(category_id, AssetId(asset_id))
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
        Ok(())
    }

    fn category_anchors_path(&self, model_id: &str, rev: &str, dim: usize) -> PathBuf {
        let safe_id = model_id.replace(['/', '\\', ' '], "_");
        let safe_rev = rev.replace(['/', '\\', ' '], "_");
        self.cache_dir
            .join(format!("category_anchors_{safe_id}_{safe_rev}_{dim}.json"))
    }

    pub(crate) fn rescore_categories_cached(
        &self,
        store: &LumenStore,
        eng: &dyn lumen_ml_api::EmbeddingEngine,
        idx: &lumen_store::VectorIndex,
        cancel: Option<&AtomicBool>,
        on_progress: &mut dyn FnMut(usize, usize, &str),
    ) -> Result<Vec<(lumen_store::StoredCategory, usize)>, MlError> {
        let desc = eng.descriptor();
        let disk_path = self.category_anchors_path(&desc.id.0, &desc.revision_tag.0, idx.dim);
        let cached = self
            .category_anchors_cache
            .lock()
            .as_ref()
            .filter(|a| a.matches(&desc.id.0, &desc.revision_tag.0, idx.dim))
            .cloned();
        let mut anchors = match cached {
            Some(a) => a,
            None => match CategoryAnchors::load_from_file(
                &disk_path,
                &desc.id.0,
                &desc.revision_tag.0,
                idx.dim,
            ) {
                Some(a) => a,
                None => {
                    let partial = CategoryAnchors::load_partial_from_file(
                        &disk_path,
                        &desc.id.0,
                        &desc.revision_tag.0,
                        idx.dim,
                    );
                    let built = build_or_resume_category_anchors(
                        eng,
                        idx.dim,
                        partial,
                        cancel,
                        on_progress,
                        &mut |ckpt| {
                            let _ = ckpt.save_to_file(&disk_path);
                        },
                    )?;
                    built
                }
            },
        };
        let (res, dirty) = rescore_categories_with_anchors_ext(
            store,
            eng,
            idx,
            &mut anchors,
            cancel,
            on_progress,
            &mut |ckpt| {
                let _ = ckpt.save_to_file(&disk_path);
            },
        )?;
        if dirty && anchors.bank_complete {
            let _ = anchors.save_to_file(&disk_path);
        }
        if anchors.bank_complete {
            *self.category_anchors_cache.lock() = Some(anchors);
        }
        Ok(res)
    }

    pub fn rescore_categories(&self) -> Result<String, String> {
        if self
            .scan_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err("Another scan or indexing job is already running".into());
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.user_cancelled.store(false, Ordering::Release);
        *self.scan_cancel.lock() = cancel.clone();
        scan::emit_scan_progress(self, true, "Categorizing", 0, 0, "Preparing categories...");

        let result = (|| -> Result<String, String> {
            let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
            ensure_builtin_categories(&store).map_err(|e| e.to_string())?;
            let cfg = self.config.lock().clone();
            let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
            let active_group = engine_group_id(cfg.active_search_engine);
            if !mgr.is_group_ready(active_group) {
                return Err(format!(
                    "Active search model '{active_group}' is not installed. Download it in Settings first."
                ));
            }
            let eng = self.open_any_embedding_engine(&mgr, &cfg, false)?;
            let desc = eng.descriptor();
            let idx = store
                .load_vector_index(&desc.id.0, &desc.revision_tag.0, None)
                .map_err(|e| e.to_string())?;
            if idx.is_empty() {
                return Err(format!(
                    "No embeddings generated yet for '{}'. Run Embeddings first.",
                    desc.id.0
                ));
            }
            let mut last_emit = Instant::now() - Duration::from_secs(1);
            let res = self.rescore_categories_cached(
                &store,
                eng.as_ref(),
                &idx,
                Some(cancel.as_ref()),
                &mut |done, total, label| {
                    if last_emit.elapsed() >= Duration::from_millis(100) || (total > 0 && done >= total) {
                        scan::emit_scan_progress(self, true, "Categorizing", done, total, label);
                        last_emit = Instant::now();
                    }
                },
            );
            match res {
                Ok(rows) => {
                    self.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
                    Ok(format!("Rescored {} categories", rows.len()))
                }
                Err(MlError::Cancelled) => {
                    self.emit(LumenEvent::RefreshNeeded(RefreshScope::Categories));
                    Ok("Category rescore stopped — progress saved".into())
                }
                Err(err) => Err(err.to_string()),
            }
        })();

        self.scan_running.store(false, Ordering::Release);
        scan::emit_scan_progress(self, false, "", 0, 0, "");
        self.emit_stats();
        result
    }

    pub fn list_duplicates(&self, near_mode: bool) -> Result<Vec<DuplicateEntry>, String> {
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        if near_mode {
            let cfg = self.config.lock().clone();
            let desc = engine_descriptor(cfg.active_search_engine, "cpu");
            let mrl = if desc.supports_mrl {
                Some(cfg.eg2_mrl_dim.as_usize())
            } else {
                None
            };
            let threshold = cfg
                .near_duplicate_threshold_override
                .unwrap_or_else(|| default_near_duplicate_threshold(cfg.active_search_engine));
            let (emb_count, max_indexed_at) = store
                .embedding_fingerprint(&desc.id.0, &desc.revision_tag.0)
                .unwrap_or((0, 0));
            let cache_key = NearDupesCacheKey {
                model_id: desc.id.0.clone(),
                revision_tag: desc.revision_tag.0.clone(),
                mrl_dim: mrl,
                threshold_bits: threshold.to_bits(),
                emb_count,
                max_indexed_at,
            };

            let raw_groups = {
                let cached = self.near_dupes_cache.lock();
                if let Some(c) = cached.as_ref() {
                    if c.key == cache_key {
                        Some(c.groups.clone())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            let groups = match raw_groups {
                Some(g) => g,
                None => {
                    let computed = store
                        .load_vector_index(&desc.id.0, &desc.revision_tag.0, mrl)
                        .map(|idx| idx.find_near_duplicate_ids(threshold))
                        .unwrap_or_default();
                    *self.near_dupes_cache.lock() = Some(NearDupesCache {
                        key: cache_key,
                        groups: computed.clone(),
                    });
                    computed
                }
            };

            let mut out_group_idx = 0u32;
            for (ids, min_sim) in groups {
                let mut assets: Vec<Asset> = ids
                    .into_iter()
                    .filter_map(|id| store.get_asset(id).ok().flatten())
                    .map(|mut a| {
                        // Fast desktop discovery leaves width/height empty; read header-only
                        // dimensions for near-dupe candidates so keeper sorting and labels are exact.
                        if a.kind == AssetKind::Image
                            && (a.width.unwrap_or(0) == 0 || a.height.unwrap_or(0) == 0)
                        {
                            if let Ok((w, h)) = image::image_dimensions(&a.path) {
                                if w > 0 && h > 0 {
                                    a.width = Some(w);
                                    a.height = Some(h);
                                }
                            }
                        }
                        a
                    })
                    .collect();
                if assets.len() < 2 {
                    continue;
                }
                // Keeper suggestion: favorite first, then highest pixel count, then largest file size.
                assets.sort_by(|a, b| {
                    b.is_favorite
                        .cmp(&a.is_favorite)
                        .then_with(|| {
                            let pa = a.width.unwrap_or(0) as u64 * a.height.unwrap_or(0) as u64;
                            let pb = b.width.unwrap_or(0) as u64 * b.height.unwrap_or(0) as u64;
                            pb.cmp(&pa)
                        })
                        .then_with(|| b.size_bytes.cmp(&a.size_bytes))
                });

                // Resolve summaries once so we reuse thumb_path for both dHash verification and output.
                let summarized: Vec<(Asset, AssetSummary)> = assets
                    .into_iter()
                    .map(|a| {
                        let s = self.asset_to_summary(&a);
                        (a, s)
                    })
                    .collect();

                // Perceptual dHash check on thumbnails (generating 256px thumbs on demand when
                // missing) so near-duplicate results stay deterministic even without prior scrolling.
                let resolve_dhash = |a: &Asset, s: &mut AssetSummary| -> Option<u64> {
                    if let Some(h) = compute_dhash_from_thumb(Path::new(&s.thumb_path)) {
                        return Some(h);
                    }
                    let job = ThumbJob {
                        asset_id: a.id.0,
                        path: a.path.clone(),
                        sha256: a.sha256.clone(),
                        size_bytes: a.size_bytes,
                        mtime_ms: a.mtime_ms,
                        kind: a.kind,
                        orientation: a.orientation,
                        max_edge: GRID_THUMB_EDGE,
                    };
                    let generated = thumbs::ensure_thumb_file(&self.thumb_root, &job)?;
                    s.thumb_path = generated.to_string_lossy().into_owned();
                    compute_dhash_from_thumb(&generated)
                };

                let mut summarized = summarized;
                let keeper_hash = {
                    let (a0, s0) = &mut summarized[0];
                    resolve_dhash(a0, s0)
                };

                let filtered: Vec<(Asset, AssetSummary)> = if let Some(kh) = keeper_hash {
                    summarized
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, (a, mut s))| {
                            if i == 0 {
                                return Some((a, s));
                            }
                            let keep = match resolve_dhash(&a, &mut s) {
                                Some(h) => (kh ^ h).count_ones() <= DHASH_MAX_HAMMING,
                                None => true,
                            };
                            keep.then_some((a, s))
                        })
                        .collect()
                } else {
                    summarized
                };

                if filtered.len() < 2 {
                    continue;
                }
                let label = format!("Near Group {} (sim ≥ {:.3})", out_group_idx + 1, min_sim);
                for (i, (a, summary)) in filtered.into_iter().enumerate() {
                    let detail = match (a.width, a.height) {
                        (Some(w), Some(h)) if w > 0 && h > 0 => {
                            format!("{w}×{h} • {}", format_bytes(a.size_bytes))
                        }
                        _ => format_bytes(a.size_bytes),
                    };
                    out.push(DuplicateEntry {
                        group_index: out_group_idx,
                        group_label: label.clone(),
                        asset: summary,
                        detail,
                        is_keeper: i == 0,
                    });
                }
                out_group_idx += 1;
            }
        } else {
            let groups = store.find_exact_duplicates().map_err(|e| e.to_string())?;
            for (gi, g) in groups.into_iter().enumerate() {
                let label = format!("Group {} ({} reclaim)", gi + 1, format_bytes(g.reclaimable_bytes));
                for (i, a) in g.assets.into_iter().enumerate() {
                    let detail = format!("{} • {}", format_bytes(a.size_bytes), a.path.display());
                    out.push(DuplicateEntry {
                        group_index: gi as u32,
                        group_label: label.clone(),
                        asset: self.asset_to_summary(&a),
                        detail,
                        is_keeper: i == 0,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn list_models(&self) -> Result<Vec<ModelInfo>, String> {
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        Ok(mgr
            .manifest()
            .groups
            .iter()
            .filter(|g| cfg!(feature = "llama") || g.backend != "llama")
            .map(|g| {
                let engine_index = [
                    lumen_core::SearchEngineKind::EmbeddingGemma2,
                    lumen_core::SearchEngineKind::EmbeddingGemma2Gguf,
                    lumen_core::SearchEngineKind::ClipVitB32,
                    lumen_core::SearchEngineKind::Siglip2NaflexBaseInt8,
                    lumen_core::SearchEngineKind::Siglip2Patch32W8A8,
                    lumen_core::SearchEngineKind::ColQwen35,
                    lumen_core::SearchEngineKind::ColQwen35Gguf,
                    lumen_core::SearchEngineKind::PplxEmbedV2LateGguf,
                ]
                .into_iter()
                .find(|k| engine_group_id(*k) == g.id.as_str())
                .map(engine_to_idx)
                .unwrap_or(-1);
                let is_desktop_heavy = g.is_desktop_heavy;
                let installed = mgr.is_group_ready(&g.id);
                let total_bytes: u64 = if installed {
                    std::fs::read_dir(mgr.group_dir(&g.id))
                        .ok()
                        .map(|entries| {
                            entries
                                .flatten()
                                .filter_map(|e| e.metadata().ok())
                                .filter(|m| m.is_file())
                                .map(|m| m.len())
                                .sum()
                        })
                        .filter(|&b| b > 0)
                        .unwrap_or_else(|| g.artifacts.iter().filter_map(|a| a.size_bytes).sum())
                } else {
                    g.artifacts.iter().filter_map(|a| a.size_bytes).sum()
                };
                let size_label = if total_bytes > 0 {
                    format_bytes(total_bytes)
                } else {
                    String::new()
                };
                ModelInfo {
                    id: g.id.clone(),
                    display_name: g.display_name.clone(),
                    description: g.description.clone(),
                    category: g.category.clone(),
                    revision_tag: g.revision_tag.clone(),
                    size_label,
                    license: g.license.clone(),
                    is_desktop_heavy,
                    deprecated: g.deprecated && cfg!(feature = "llama"),
                    installed,
                    is_local_only: g.artifacts.iter().all(|a| a.url.is_none()),
                    engine_index,
                }
            })
            .collect())
    }

    pub fn download_model(self: &Arc<Self>, group_id: String) {
        {
            let mut q = self.download_queue.lock();
            if !q.contains(&group_id) {
                q.push_back(group_id.clone());
            }
        }
        if self
            .download_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.emit(LumenEvent::Toast(format!("Queued download for '{group_id}'")));
            return;
        }
        let svc = self.clone();
        thread::spawn(move || {
            loop {
                let next_id = svc.download_queue.lock().pop_front();
                let Some(gid) = next_id else {
                    svc.download_running.store(false, Ordering::Release);
                    // Re-check in case another item arrived right before clearing the flag.
                    if svc.download_queue.lock().is_empty() {
                        break;
                    }
                    if svc
                        .download_running
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        break;
                    }
                    continue;
                };
                svc.emit(LumenEvent::DownloadProgress(DownloadProgressEvent {
                    active: true,
                    progress: 0.0,
                    label: gid.clone(),
                }));
                let mut last_emit = Instant::now() - Duration::from_secs(1);
                let res = match ModelManager::new(svc.models_dir.clone()) {
                    Ok(mgr) => mgr
                        .download_group(&gid, |file, done, total| {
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
                                svc.emit(LumenEvent::DownloadProgress(DownloadProgressEvent {
                                    active: true,
                                    progress: scan_progress_fraction(cur_mb, tot_mb.max(1)),
                                    label,
                                }));
                                last_emit = Instant::now();
                            }
                        })
                        .map(|files| format!("Installed {} file(s) for '{gid}'", files.len()))
                        .map_err(|e| format!("Download error: {e}")),
                    Err(e) => Err(format!("ModelManager error: {e}")),
                };
                match res {
                    Ok(msg) => svc.emit(LumenEvent::Toast(msg)),
                    Err(err) => svc.emit(LumenEvent::Error(err)),
                }
                svc.emit(LumenEvent::RefreshNeeded(RefreshScope::Models));
                svc.emit_stats();
            }
            svc.emit(LumenEvent::DownloadProgress(DownloadProgressEvent {
                active: false,
                progress: 0.0,
                label: String::new(),
            }));
        });
    }

    pub fn import_model(&self, group_id: &str, dir: &str) -> Result<String, String> {
        if self.download_running.load(Ordering::Acquire) || self.scan_running.load(Ordering::Acquire)
        {
            return Err("Wait for active download or scan to finish before importing a model.".into());
        }
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        let files = mgr
            .import_local_group(group_id, Path::new(dir))
            .map_err(|e| e.to_string())?;
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::Models));
        self.emit_stats();
        Ok(format!("Imported {} verified file(s) for '{group_id}'", files.len()))
    }

    pub fn remove_model(&self, group_id: &str) -> Result<(), String> {
        if self.download_running.load(Ordering::Acquire) || self.scan_running.load(Ordering::Acquire)
        {
            return Err("Wait for active download or scan to finish before removing a model.".into());
        }
        if group_id == "d1-2b-verifier" || group_id == "d1-omni-2b-gguf" {
            self.cancel_search_verify();
            *self.verifier.lock() = None;
        }
        if group_id == "colqwen3.5-4.5b-v3"
            || group_id == "colqwen3.5-4.5b-v3-gguf"
            || group_id == "pplx-embed-v2-late-0.6b-gguf"
        {
            *self.colqwen_engine.lock() = None;
        }
        let mgr = ModelManager::new(self.models_dir.clone()).map_err(|e| e.to_string())?;
        mgr.remove_group(group_id).map_err(|e| e.to_string())?;
        self.emit(LumenEvent::Toast(format!("Removed '{group_id}'")));
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::Models));
        self.emit_stats();
        Ok(())
    }

    pub fn add_watched_dirs(self: &Arc<Self>, raw_dirs: Vec<String>, trigger_scan: bool) -> Result<Vec<String>, String> {
        let mut cfg = self.config.lock();
        let mut added = 0usize;
        for raw in raw_dirs {
            let p = PathBuf::from(raw.trim());
            if !p.is_dir() {
                continue;
            }
            let canon = p.canonicalize().unwrap_or(p);
            if !cfg.watched_dirs.contains(&canon) {
                cfg.watched_dirs.push(canon);
                added += 1;
            }
        }
        if added > 0 {
            cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        }
        let out: Vec<String> = cfg
            .watched_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        drop(cfg);
        if added > 0 {
            scan::restart_watcher(self.clone());
            if trigger_scan {
                scan::start_scan_now(self.clone());
            }
        }
        Ok(out)
    }

    pub fn remove_watched_dir(self: &Arc<Self>, raw: &str) -> Result<Vec<String>, String> {
        let raw_path = PathBuf::from(raw.trim());
        let canon = raw_path
            .canonicalize()
            .unwrap_or_else(|_| raw_path.clone());

        let mut removed_roots = vec![raw_path.clone()];
        if canon != raw_path {
            removed_roots.push(canon.clone());
        }

        let mut cfg = self.config.lock();
        cfg.watched_dirs.retain(|d| {
            let d_canon = d.canonicalize().unwrap_or_else(|_| d.clone());
            d != &raw_path && d != &canon && d_canon != canon
        });
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        let mut keep_roots = Vec::new();
        for d in &cfg.watched_dirs {
            keep_roots.push(d.clone());
            if let Ok(dc) = d.canonicalize() {
                if dc != *d {
                    keep_roots.push(dc);
                }
            }
        }
        let out: Vec<String> = cfg
            .watched_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        drop(cfg);

        if self.scan_running.load(Ordering::Acquire) {
            self.cancel_scan();
            let deadline = Instant::now() + Duration::from_secs(5);
            while self.scan_running.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(25));
            }
            if self.scan_running.load(Ordering::Acquire) {
                return Err(
                    "Scan is still stopping; try removing the folder again in a moment".into(),
                );
            }
        }

        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let (deleted_count, deleted_face_ids) = store
            .remove_assets_under(&removed_roots, &keep_roots)
            .map_err(|e| e.to_string())?;

        cleanup_deleted_face_covers(&self.thumb_root, &deleted_face_ids);

        scan::restart_watcher(self.clone());
        self.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
        self.emit_stats();
        let msg = if deleted_count > 0 {
            format!("Removed folder and {deleted_count} item(s) from library")
        } else {
            "Removed folder".to_string()
        };
        self.emit(LumenEvent::Toast(msg));
        Ok(out)
    }

    pub fn set_theme_mode(&self, mode_idx: i32) -> Result<(), String> {
        let mut cfg = self.config.lock();
        cfg.theme_mode = idx_to_theme(mode_idx);
        cfg.save(&self.config_path).map_err(|e| e.to_string())
    }

    pub fn set_engine_config(&self, eng_idx: i32, mrl_idx: i32, ep_idx: i32) -> Result<(), String> {
        let mut cfg = self.config.lock();
        let new_eng = idx_to_engine(eng_idx);
        let new_ep = idx_to_ep(ep_idx);
        let clear_colqwen = cfg.active_search_engine != new_eng
            || cfg.default_execution_provider != new_ep;
        let clear_verifier = cfg.default_execution_provider != new_ep;
        cfg.active_search_engine = new_eng;
        cfg.eg2_mrl_dim = idx_to_mrl(mrl_idx);
        cfg.default_execution_provider = new_ep;
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        if clear_colqwen {
            *self.colqwen_engine.lock() = None;
        }
        if clear_verifier {
            *self.verifier.lock() = None;
        }
        self.emit_stats();
        Ok(())
    }

    pub fn set_colqwen_max_tokens(&self, tokens: u32) -> Result<(), String> {
        let clamped = tokens.clamp(128, 1024);
        let mut cfg = self.config.lock();
        cfg.colqwen_image_max_tokens = clamped;
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        *self.colqwen_engine.lock() = None;
        self.emit_stats();
        Ok(())
    }

    /// Deletes stored search embeddings (for the active search model or all models) and
    /// clears derived auto category scores and in-memory search/near-duplicate caches.
    /// Assets, albums, favorites, faces, OCR text, manual categories, and exclusions are kept.
    pub fn clear_embeddings(&self, all_models: bool) -> Result<u64, String> {
        if self.scan_running.load(Ordering::SeqCst) {
            return Err("Cannot clear embeddings while indexing or scanning is running.".into());
        }
        let store = LumenStore::open(&self.db_path).map_err(|e| e.to_string())?;
        let deleted = if all_models {
            let dense = store.delete_all_embeddings().map_err(|e| e.to_string())?;
            let mv = store.delete_all_multivector().map_err(|e| e.to_string())?;
            let _ = store
                .clear_all_auto_category_scores()
                .map_err(|e| e.to_string())?;
            dense + mv
        } else {
            let engine = self.config.lock().active_search_engine;
            let desc = engine_descriptor(engine, "cpu");
            if is_multivector_engine(engine) {
                store
                    .delete_multivector_for_model(&desc.id.0)
                    .map_err(|e| e.to_string())?
            } else {
                let dense = store
                    .delete_embeddings_for_model(&desc.id.0)
                    .map_err(|e| e.to_string())?;
                let _ = store
                    .clear_auto_category_scores_for_model(&desc.id.0)
                    .map_err(|e| e.to_string())?;
                dense
            }
        };

        self.cancel_search_verify();
        let _ = self.search_gen.next();
        *self.cached_search.lock() = None;
        *self.near_dupes_cache.lock() = None;
        self.emit_stats();
        Ok(deleted as u64)
    }

    pub fn set_verifier_model(&self, model_id: &str) -> Result<(), String> {
        let mut cfg = self.config.lock();
        cfg.active_verifier_model = model_id.trim().to_string();
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        self.cancel_search_verify();
        *self.verifier.lock() = None;
        self.emit_stats();
        Ok(())
    }

    pub fn set_d1_config(
        &self,
        enabled: bool,
        threshold: f32,
        max_candidates: u32,
    ) -> Result<(), String> {
        let mut cfg = self.config.lock();
        cfg.d1_verify_enabled = enabled;
        cfg.d1_threshold = threshold.clamp(D1_THRESHOLD_MIN, D1_THRESHOLD_MAX);
        cfg.d1_max_candidates = max_candidates
            .clamp(D1_MAX_CANDIDATES_MIN, D1_MAX_CANDIDATES_MAX) as usize;
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        if !enabled {
            self.cancel_search_verify();
            *self.verifier.lock() = None;
        }
        self.emit_stats();
        Ok(())
    }

    pub fn set_face_model(&self, model_id: &str) -> Result<(), String> {
        let id = model_id.trim();
        if id.is_empty() {
            return Ok(());
        }
        let mut cfg = self.config.lock();
        cfg.active_face_model = id.to_string();
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        self.emit_stats();
        Ok(())
    }

    pub fn set_auto_scan_config(&self, dto: AutoScanSettingsDto) -> Result<String, String> {
        let mut cfg = self.config.lock();
        cfg.auto_scan.run_on_startup = dto.run_on_startup;
        cfg.auto_scan.embed_enabled = dto.embed_enabled;
        cfg.auto_scan.face_enabled = dto.face_enabled;
        cfg.auto_scan.ocr_enabled = dto.ocr_enabled;
        cfg.auto_scan.max_auto_pending = dto.max_auto_pending as usize;
        let summary = format_paused_summary(&cfg.auto_scan);
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        drop(cfg);
        self.emit(LumenEvent::AutoPausedChanged(summary.clone()));
        Ok(summary)
    }

    pub fn save_handover_config(
        &self,
        url: &str,
        secret: &str,
        hmac: bool,
        remote_search: bool,
    ) -> Result<HandoverResultDto, String> {
        let mut cfg = self.config.lock();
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
        cfg.save(&self.config_path).map_err(|e| e.to_string())?;
        if url_s.starts_with("http://") {
            Ok(HandoverResultDto {
                ok: true,
                message: "Saved (warning: plain http:// is unencrypted)".into(),
                kind: 0,
            })
        } else {
            Ok(HandoverResultDto {
                ok: true,
                message: "Handover configuration saved".into(),
                kind: 1,
            })
        }
    }

    pub fn test_handover(self: &Arc<Self>) {
        let cfg = self.config.lock().handover.clone();
        let svc = self.clone();
        thread::spawn(move || {
            let dto = match HandoverClient::new(cfg) {
                Ok(client) => match client.test_connection() {
                    Ok(h) => HandoverResultDto {
                        ok: true,
                        message: format!("Connected: status={:?} engines={:?}", h.status, h.engines),
                        kind: 1,
                    },
                    Err(e) => HandoverResultDto {
                        ok: false,
                        message: format!("Failed: {e}"),
                        kind: 2,
                    },
                },
                Err(e) => HandoverResultDto {
                    ok: false,
                    message: format!("Config error: {e}"),
                    kind: 2,
                },
            };
            svc.emit(LumenEvent::HandoverStatus(dto));
        });
    }
}

fn empty_search_response(search_model_missing: bool, search_gen: u64) -> SearchResponseDto {
    SearchResponseDto {
        hits: Vec::new(),
        search_model_missing,
        status_message: String::new(),
        verify_active: false,
        verify_gen: 0,
        search_gen,
        has_more: false,
        next_is_low_relevance: false,
        remaining_count: 0,
    }
}

fn remaining_search_meta(entries: &[CachedSearchEntry], cursor: usize) -> (bool, bool, u32) {
    let has_more = cursor < entries.len();
    let remaining_count = entries.len().saturating_sub(cursor) as u32;
    let next_is_low_relevance = has_more && entries[cursor].is_low_relevance;
    (has_more, next_is_low_relevance, remaining_count)
}

fn partition_search_hits(
    raw: Vec<lumen_store::HybridSearchHit>,
    sem_tag: &str,
    default_threshold: f32,
) -> Vec<CachedSearchEntry> {
    let mut primary = Vec::new();
    let mut low = Vec::new();
    for h in raw {
        let mut tags = Vec::new();
        if h.semantic_score.is_some() {
            tags.push(sem_tag);
        }
        if h.ocr_match {
            tags.push("OCR");
        }
        if h.metadata_match {
            tags.push("META");
        }
        let is_primary = h.ocr_match
            || h.metadata_match
            || h.semantic_score.is_some_and(|s| s >= default_threshold);
        let entry = CachedSearchEntry {
            asset_id: h.asset.id,
            semantic_score: h.semantic_score,
            channels: tags.join(" "),
            is_low_relevance: !is_primary,
        };
        if is_primary {
            primary.push(entry);
        } else {
            low.push(entry);
        }
    }
    primary.extend(low);
    primary
}

fn load_rgb_for_d1(asset: &AssetSummary) -> Option<RgbFrame> {
    // Prefer cached thumbnail (~512px max edge, already EXIF-oriented, works for videos too).
    if !asset.thumb_path.is_empty() {
        let tp = Path::new(&asset.thumb_path);
        if tp.is_file() {
            if let Ok(img) = image::open(tp) {
                let rgb = img.to_rgb8();
                let (w, h) = rgb.dimensions();
                if let Ok(f) = RgbFrame::new(w, h, rgb.into_raw()) {
                    return Some(f);
                }
            }
        }
    }
    if asset.kind_is_video {
        let img = lumen_media::extract_video_poster(Path::new(&asset.path), 512).ok()?;
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        return RgbFrame::new(w, h, rgb.into_raw()).ok();
    }
    let dec = decode_image(Path::new(&asset.path), asset.orientation).ok()?;
    let resized = dec.into_thumbnail(512);
    let rgb = resized.to_rgb8();
    let (w, h) = rgb.dimensions();
    RgbFrame::new(w, h, rgb.into_raw()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lumen_core::LumenConfig;

    fn make_temp_service(tag: &str) -> (PathBuf, Arc<LumenService>) {
        let dir = std::env::temp_dir().join(format!(
            "lumen_svc_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let svc = LumenService::new(
            dir.join("lumen.db"),
            dir.join("cache"),
            dir.join("config.toml"),
            LumenConfig::default(),
        );
        (dir, svc)
    }

    #[test]
    fn ingest_mediastore_entries_prunes_permitted_kinds_and_skips_empty() {
        let (dir, svc) = make_temp_service("mediastore");
        let e_img1 = MediaStoreEntry {
            path: "/m/keep.jpg".into(),
            mime_type: "image/jpeg".into(),
            size_bytes: 100,
            mtime_ms: 1_000,
            captured_at: None,
            width: Some(10),
            height: Some(10),
            duration_ms: None,
            orientation: None,
        };
        let e_img2 = MediaStoreEntry {
            path: "/m/gone.jpg".into(),
            ..e_img1.clone()
        };
        let e_vid = MediaStoreEntry {
            path: "/m/clip.mp4".into(),
            mime_type: "video/mp4".into(),
            ..e_img1.clone()
        };

        assert_eq!(svc.ingest_mediastore_entries(vec![e_img1.clone(), e_img2, e_vid], true, true).unwrap(), 3);
        // Empty snapshot must never wipe DB rows.
        assert_eq!(svc.ingest_mediastore_entries(vec![], true, true).unwrap(), 0);
        // Photo-only prune removes gone.jpg while preserving clip.mp4.
        assert_eq!(svc.ingest_mediastore_entries(vec![e_img1], true, false).unwrap(), 1);
        let store = LumenStore::open(&svc.db_path).unwrap();
        let fps = store.load_sync_fingerprints().unwrap();
        assert!(fps.contains_key("/m/keep.jpg"));
        assert!(!fps.contains_key("/m/gone.jpg"));
        assert!(fps.contains_key("/m/clip.mp4"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn service_guards_block_mutations_while_scan_or_download_active() {
        let (dir, svc) = make_temp_service("guards");
        svc.scan_running.store(true, Ordering::Release);
        assert!(svc.merge_people("a", &["b".into()], None).is_err());
        assert!(svc.recluster_people().is_err());
        assert!(svc.remove_model("clip-vit-b32").is_err());
        assert!(svc.import_model("clip-vit-b32", dir.to_str().unwrap()).is_err());
        svc.scan_running.store(false, Ordering::Release);

        svc.download_running.store(true, Ordering::Release);
        assert!(svc.remove_model("clip-vit-b32").is_err());
        assert!(svc.import_model("clip-vit-b32", dir.to_str().unwrap()).is_err());
        svc.download_running.store(false, Ordering::Release);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_model_queue_dedups_and_drains() {
        let (dir, svc) = make_temp_service("dlq");
        let events = Arc::new(Mutex::new(Vec::<(bool, String)>::new()));
        let events_cb = events.clone();
        svc.set_event_listener(Some(Arc::new(move |ev| {
            if let LumenEvent::DownloadProgress(p) = ev {
                events_cb.lock().push((p.active, p.label));
            }
        })));

        // Unknown group IDs fail immediately without network while still exercising queue dedup + drain.
        svc.download_model("nonexistent-a".to_string());
        svc.download_model("nonexistent-a".to_string());
        svc.download_model("nonexistent-b".to_string());

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if !svc.download_running.load(Ordering::Acquire)
                && svc.download_queue.lock().is_empty()
                && events.lock().iter().any(|(active, _)| !*active)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        assert!(!svc.download_running.load(Ordering::Acquire));
        assert!(svc.download_queue.lock().is_empty());
        let recorded = events.lock();
        assert_eq!(recorded.last().map(|(a, _)| *a), Some(false));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_hybrid_paginates_primary_then_low_relevance_without_dupes() {
        let (dir, svc) = make_temp_service("search_load_more");
        let store = LumenStore::open(&svc.db_path).unwrap();
        let mk_asset = |name: &str, sem: Option<f32>, ocr: bool, meta: bool| {
            let id = store
                .upsert_asset(&AssetUpsert {
                    path: dir.join(name),
                    sha256: name.to_string(),
                    kind: AssetKind::Image,
                    mime_type: "image/jpeg".into(),
                    size_bytes: 123,
                    mtime_ms: 1_000,
                    metadata: MediaMetadata::default(),
                    is_corrupt: false,
                    last_error: None,
                })
                .unwrap();
            let asset = store.get_asset(id).unwrap().unwrap();
            lumen_store::HybridSearchHit {
                asset,
                rrf_score: sem.unwrap_or(0.0),
                semantic_score: sem,
                ocr_match: ocr,
                metadata_match: meta,
            }
        };

        let raw = vec![
            mk_asset("low_first.jpg", Some(0.40), false, false),
            mk_asset("strong.jpg", Some(0.75), false, false),
            mk_asset("ocr_hit.jpg", Some(0.20), true, false),
            mk_asset("deleted_low.jpg", Some(0.35), false, false),
            mk_asset("low_last.jpg", Some(0.30), false, false),
        ];
        let entries = partition_search_hits(raw, "SEM", 0.55);
        assert_eq!(entries.len(), 5);
        // Primary hits come before low-relevance semantic hits.
        assert!(!entries[0].is_low_relevance);
        assert!(!entries[1].is_low_relevance);
        assert!(entries[2].is_low_relevance);
        assert_eq!(entries[1].channels, "SEM OCR");

        let token = svc.search_gen.next();
        *svc.cached_search.lock() = Some(CachedSearch {
            search_gen: token,
            query: "test".into(),
            d1_active: false,
            d1_threshold: 0.3,
            d1_batch_size: 2,
            cursor: 2,
            entries,
        });

        // Delete one cached item before loading more to verify graceful skipping.
        store
            .remove_assets_by_paths_with_faces(&[dir.join("deleted_low.jpg")])
            .unwrap();

        // Stale generation returns empty.
        let stale = svc.load_more_search(token.saturating_sub(1)).unwrap();
        assert!(stale.hits.is_empty());
        assert!(!stale.has_more);

        // Current generation returns remaining live low-relevance items without dupes.
        let page = svc.load_more_search(token).unwrap();
        let names: Vec<String> = page.hits.iter().map(|h| h.asset.filename.clone()).collect();
        assert_eq!(names, vec!["low_first.jpg", "low_last.jpg"]);
        assert!(!page.has_more);
        assert_eq!(page.remaining_count, 0);

        // Empty-query browsing also paginates past SEARCH_PAGE_SIZE.
        let mut batch = Vec::new();
        for i in 0..(SEARCH_PAGE_SIZE + 5) {
            batch.push(AssetUpsert {
                path: dir.join(format!("p_{i:03}.jpg")),
                sha256: format!("h_{i:03}"),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 100,
                mtime_ms: 1_000 + i as i64,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            });
        }
        store.upsert_assets_batch(&batch).unwrap();
        let first = svc.search_hybrid("", false, false, false).unwrap();
        assert_eq!(first.hits.len(), SEARCH_PAGE_SIZE);
        assert!(first.has_more);
        assert!(!first.next_is_low_relevance);
        let second = svc.load_more_search(first.search_gen).unwrap();
        assert_eq!(second.hits.len(), 9); // 4 surviving from earlier + 5 overflow
        assert!(!second.has_more);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_embeddings_scopes_model_preserves_manual_categories_and_blocks_during_scan() {
        let (dir, svc) = make_temp_service("clear_embeddings");
        let store = LumenStore::open(&svc.db_path).unwrap();
        let asset_id = store
            .upsert_asset(&AssetUpsert {
                path: dir.join("photo.jpg"),
                sha256: "hash1".into(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 100,
                mtime_ms: 1_000,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();

        let active_engine = svc.config.lock().active_search_engine;
        let active_desc = engine_descriptor(active_engine, "cpu");
        let other_model = "other-dense-model";
        let vec4 = [0.5f32, 0.5, 0.5, 0.5];
        store
            .upsert_embedding(asset_id, &active_desc.id.0, &active_desc.revision_tag.0, &vec4)
            .unwrap();
        store
            .upsert_embedding(asset_id, other_model, "rev1", &vec4)
            .unwrap();
        store
            .upsert_multivector(asset_id.0, "colqwen-mv", "v1", 2, 2, 4, 320, &[0u8; 320])
            .unwrap();

        let cat = store
            .upsert_category(None, "TestCat", "test", 0.5, true)
            .unwrap();
        store
            .replace_category_scores(&cat.id, &active_desc.id.0, &[(asset_id, 0.9)])
            .unwrap();

        // Refuse while scan/indexing is running.
        svc.scan_running.store(true, Ordering::SeqCst);
        assert!(svc.clear_embeddings(false).is_err());
        svc.scan_running.store(false, Ordering::SeqCst);

        // Clearing active model only removes active dense embeddings and its auto scores.
        let removed_active = svc.clear_embeddings(false).unwrap();
        assert_eq!(removed_active, 1);
        assert_eq!(
            store
                .embedding_coverage(&active_desc.id.0, &active_desc.revision_tag.0)
                .unwrap()
                .0,
            0
        );
        assert_eq!(store.embedding_coverage(other_model, "rev1").unwrap().0, 1);
        assert_eq!(store.multivector_coverage("colqwen-mv", "v1").unwrap().0, 1);
        assert!(store.list_category_assets(&cat.id).unwrap().is_empty());

        // Clearing all models removes remaining dense + multivector rows while keeping assets.
        let removed_all = svc.clear_embeddings(true).unwrap();
        assert_eq!(removed_all, 2);
        assert_eq!(store.embedding_coverage(other_model, "rev1").unwrap().0, 0);
        assert_eq!(store.multivector_coverage("colqwen-mv", "v1").unwrap().0, 0);
        assert!(store.get_asset(asset_id).unwrap().is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
