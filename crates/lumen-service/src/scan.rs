use crate::events::{LumenEvent, PipelineKind, RefreshScope, ScanProgressEvent};
use crate::helpers::{
    decide_pipeline_run, format_paused_summary, is_fatal_inference_error, is_multivector_engine,
    scan_progress_fraction, should_abort_after_error, PipelineDecision, PipelineSkipReason,
};
use crate::LumenService;
use lumen_core::{AssetKind, MediaMetadata, ScanPhase, ScanStatus};
use lumen_indexer::{ensure_builtin_categories, SmartScanDag};
use lumen_media::{decode_image, extract_video_frames};
#[cfg(not(target_os = "android"))]
use lumen_media::{MediaWatchEvent, MediaWatcher};
use lumen_ml_api::{FaceDetector, FaceEmbedder, MlError, OcrEngine, OcrLine, RgbFrame};
use lumen_ml_ort::{
    engine_descriptor, engine_group_id, ColQwen35Engine, FaceTier,
    ModelManager, PpOcrEngine, SFaceEmbedder, YuNetFaceDetector,
};
use lumen_ml_preprocess::{
    align_face_arcface, plan_ocr_tiles, OcrTileKind, OCR_OVERVIEW_MAX_DIM,
    YUNET_DEFAULT_SCORE_THRESHOLD,
};
use lumen_store::{pack_rot_2bit_lloyd, rotation_matrix_for_dim, AssetUpsert, LumenStore};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub fn resolve_face_tier(mgr: &ModelManager, preferred_id: &str) -> Option<FaceTier> {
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

pub fn emit_scan_progress(
    svc: &LumenService,
    active: bool,
    phase: &str,
    done: usize,
    total: usize,
    current_file: &str,
) {
    svc.emit(LumenEvent::ScanProgress(ScanProgressEvent {
        active,
        phase: phase.to_string(),
        done: done as u32,
        total: total as u32,
        progress: scan_progress_fraction(done, total),
        current_file: current_file.to_string(),
    }));
}

fn persist_pipeline_paused(svc: &LumenService, kind: PipelineKind, paused: bool) {
    let (changed, summary) = {
        let mut cfg = svc.config.lock();
        let slot = match kind {
            PipelineKind::Embed => &mut cfg.auto_scan.embed_paused,
            PipelineKind::Face => &mut cfg.auto_scan.face_paused,
            PipelineKind::Ocr => &mut cfg.auto_scan.ocr_paused,
        };
        if *slot == paused {
            (false, String::new())
        } else {
            *slot = paused;
            let _ = cfg.save(&svc.config_path);
            (true, format_paused_summary(&cfg.auto_scan))
        }
    };
    if changed {
        svc.emit(LumenEvent::AutoPausedChanged(summary));
    }
}

pub fn start_scan_all(svc: Arc<LumenService>, is_startup: bool) {
    if svc
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        if !is_startup {
            svc.emit(LumenEvent::Status(
                "Another scan or indexing job is already running".into(),
            ));
        }
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    svc.user_cancelled.store(false, Ordering::Release);
    *svc.scan_cancel.lock() = cancel.clone();
    emit_scan_progress(&svc, true, "Discovering", 0, 0, "");

    thread::spawn(move || {
        let mut summaries = Vec::new();
        let mut skipped_notes = Vec::new();
        let mut had_error: Option<String> = None;

        match run_source_sync_phase(&svc, &cancel) {
            Ok((msg, cancelled_early)) => {
                summaries.push(msg);
                if cancelled_early {
                    svc.scan_running.store(false, Ordering::Release);
                    emit_scan_progress(&svc, false, "", 0, 0, "");
                    svc.emit(LumenEvent::Status(summaries.join(" • ")));
                    svc.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
                    svc.emit_stats();
                    return;
                }
            }
            Err(err) => {
                had_error = Some(err);
            }
        }

        if had_error.is_none() {
            let cfg = svc.config.lock().clone();
            let auto = cfg.auto_scan.clone();
            let should_check_ai = !is_startup || auto.run_on_startup;

            if should_check_ai {
                let mgr_opt = ModelManager::new(svc.models_dir.clone()).ok();
                let store_opt = LumenStore::open(&svc.db_path).ok();

                if let (Some(mgr), Some(store)) = (mgr_opt, store_opt) {
                    let plan: [(PipelineKind, &str, bool, bool, bool, usize); 3] = {
                        let emb_desc = engine_descriptor(cfg.active_search_engine, "cpu");
                        let emb_group = engine_group_id(cfg.active_search_engine);
                        let emb_installed = mgr.is_group_ready(emb_group)
                            && svc.is_engine_supported(cfg.active_search_engine);
                        let emb_pending = if emb_installed {
                            if is_multivector_engine(cfg.active_search_engine) {
                                store
                                    .count_assets_needing_multivector(
                                        &emb_desc.id.0,
                                        &emb_desc.revision_tag.0,
                                    )
                                    .unwrap_or(0)
                            } else {
                                store
                                    .assets_needing_embedding(
                                        &emb_desc.id.0,
                                        &emb_desc.revision_tag.0,
                                    )
                                    .map(|v| v.len())
                                    .unwrap_or(0)
                            }
                        } else {
                            0
                        };

                        let face_tier = resolve_face_tier(&mgr, &cfg.active_face_model);
                        let face_installed = face_tier.is_some();
                        let face_pending = match face_tier {
                            Some(t) => store
                                .assets_needing_scan_phase(
                                    ScanPhase::FaceIndex,
                                    t.revision_tag(),
                                    true,
                                )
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
                            (
                                PipelineKind::Embed,
                                "Embeddings",
                                auto.embed_enabled,
                                emb_installed,
                                auto.embed_paused,
                                emb_pending,
                            ),
                            (
                                PipelineKind::Face,
                                "Faces",
                                auto.face_enabled,
                                face_installed,
                                auto.face_paused,
                                face_pending,
                            ),
                            (
                                PipelineKind::Ocr,
                                "OCR",
                                auto.ocr_enabled,
                                ocr_installed,
                                auto.ocr_paused,
                                ocr_pending,
                            ),
                        ]
                    };
                    drop(store);

                    for (kind, label, enabled, installed, paused, pending) in plan {
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        match decide_pipeline_run(
                            !is_startup,
                            enabled,
                            installed,
                            paused,
                            pending,
                            auto.max_auto_pending,
                        ) {
                            PipelineDecision::Run { .. } => {
                                if !is_startup {
                                    persist_pipeline_paused(&svc, kind, false);
                                }
                                let phase_res = match kind {
                                    PipelineKind::Embed => run_embed_phase(&svc, &cancel),
                                    PipelineKind::Face => run_face_phase(&svc, &cancel),
                                    PipelineKind::Ocr => run_ocr_phase(&svc, &cancel),
                                };
                                match phase_res {
                                    Ok((msg, cancelled_early)) => {
                                        summaries.push(msg);
                                        if cancelled_early {
                                            break;
                                        } else {
                                            persist_pipeline_paused(&svc, kind, false);
                                        }
                                    }
                                    Err(err) => {
                                        persist_pipeline_paused(&svc, kind, true);
                                        had_error = Some(err);
                                        break;
                                    }
                                }
                            }
                            PipelineDecision::Skip(PipelineSkipReason::Paused) if is_startup => {
                                skipped_notes.push(format!("{label} (paused)"));
                            }
                            PipelineDecision::Skip(PipelineSkipReason::TooManyPending {
                                pending,
                                cap,
                            }) if is_startup => {
                                skipped_notes.push(format!("{label} ({pending} pending > {cap})"));
                            }
                            PipelineDecision::Skip(_) => {}
                        }
                    }
                }
            }
        }

        svc.scan_running.store(false, Ordering::Release);
        emit_scan_progress(&svc, false, "", 0, 0, "");
        if let Some(err) = had_error {
            svc.emit(LumenEvent::Error(err));
        } else if !skipped_notes.is_empty() {
            let msg = format!(
                "{} • Skipped auto-scan: {} — tap Scan All to run",
                summaries.join(" • "),
                skipped_notes.join(", ")
            );
            svc.emit(LumenEvent::Toast(msg));
        } else {
            svc.emit(LumenEvent::Status(summaries.join(" • ")));
        }
        svc.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
        svc.emit_stats();
    });
}

pub fn start_scan_now(svc: Arc<LumenService>) {
    if svc
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    svc.user_cancelled.store(false, Ordering::Release);
    *svc.scan_cancel.lock() = cancel.clone();
    emit_scan_progress(&svc, true, "Discovering", 0, 0, "");

    thread::spawn(move || {
        let outcome = run_source_sync_phase(&svc, &cancel);
        svc.scan_running.store(false, Ordering::Release);
        emit_scan_progress(&svc, false, "", 0, 0, "");
        match outcome {
            Ok((msg, _)) => svc.emit(LumenEvent::Status(msg)),
            Err(err) => svc.emit(LumenEvent::Error(err)),
        }
        svc.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
        svc.emit_stats();
    });
}

pub fn start_single_pipeline(svc: Arc<LumenService>, kind: PipelineKind) {
    if svc
        .scan_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        svc.emit(LumenEvent::Status(
            "Another scan or indexing job is already running".into(),
        ));
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    svc.user_cancelled.store(false, Ordering::Release);
    *svc.scan_cancel.lock() = cancel.clone();
    persist_pipeline_paused(&svc, kind, false);

    thread::spawn(move || {
        let res = match kind {
            PipelineKind::Embed => run_embed_phase(&svc, &cancel),
            PipelineKind::Face => run_face_phase(&svc, &cancel),
            PipelineKind::Ocr => run_ocr_phase(&svc, &cancel),
        };
        svc.scan_running.store(false, Ordering::Release);
        emit_scan_progress(&svc, false, "", 0, 0, "");
        match res {
            Ok((msg, _cancelled_early)) => {
                svc.emit(LumenEvent::Status(msg));
            }
            Err(err) => {
                persist_pipeline_paused(&svc, kind, true);
                svc.emit(LumenEvent::Error(err));
            }
        }
        svc.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
        svc.emit_stats();
    });
}

pub fn run_source_sync_phase(
    svc: &Arc<LumenService>,
    cancel: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    let cfg = svc.config.lock().clone();
    if cfg.watched_dirs.is_empty() {
        return Ok(("No watched folders configured".into(), false));
    }
    let discovered = lumen_media::walk_media_dirs(&cfg.watched_dirs, &cfg.ignore_globs)
        .map_err(|e| e.to_string())?;
    let store = LumenStore::open(&svc.db_path).map_err(|e| e.to_string())?;
    let fingerprints = store.load_sync_fingerprints().map_err(|e| e.to_string())?;

    let pending: Vec<_> = discovered
        .into_iter()
        .filter(|f| {
            let key = f.path.to_string_lossy();
            match fingerprints.get(key.as_ref()) {
                Some(&(prev_size, prev_mtime_sec)) => {
                    prev_size != f.size_bytes as i64 || prev_mtime_sec != (f.mtime_ms / 1000)
                }
                None => true,
            }
        })
        .collect();
    let total = pending.len();
    let mut processed = 0usize;
    let mut synced = 0usize;
    let mut failed_upserts = 0usize;
    let mut last_emit = Instant::now() - Duration::from_secs(1);
    let mut last_refresh = Instant::now() - Duration::from_secs(10);

    if total > 0 {
        for chunk in pending.chunks(200) {
            if cancel.load(Ordering::Acquire) {
                return Ok((
                    format!("Scan cancelled ({processed}/{total}, synced {synced})"),
                    true,
                ));
            }
            let batch: Vec<AssetUpsert> = chunk
                .par_iter()
                .filter_map(|f| {
                    if cancel.load(Ordering::Acquire) {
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
                Err(err) => return Err(format!("Scan database batch error: {err}")),
            }
            processed += chunk.len();
            if last_emit.elapsed() >= Duration::from_millis(80) || processed >= total {
                let fname = chunk
                    .last()
                    .and_then(|f| f.path.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                emit_scan_progress(svc, true, "Scanning", processed, total, &fname);
                last_emit = Instant::now();
            }
            if last_refresh.elapsed() >= Duration::from_millis(750) || processed >= total {
                svc.emit(LumenEvent::RefreshNeeded(RefreshScope::Timeline));
                last_refresh = Instant::now();
            }
        }
    }

    let online_roots: Vec<PathBuf> = cfg
        .watched_dirs
        .iter()
        .filter(|d| d.exists())
        .cloned()
        .collect();
    let pruned = if !online_roots.is_empty() {
        let (count, face_ids) = store
            .prune_missing_under_with_faces(&online_roots)
            .unwrap_or((0, Vec::new()));
        crate::cleanup_deleted_face_covers(&svc.thumb_root, &face_ids);
        count
    } else {
        0
    };

    spawn_sha256_backfill(svc.clone());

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
) -> AssetUpsert {
    if size_bytes == 0 {
        return AssetUpsert {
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
    AssetUpsert {
        path: path.to_path_buf(),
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

pub fn spawn_sha256_backfill(svc: Arc<LumenService>) {
    if svc
        .sha256_running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _ = thread::Builder::new()
        .name("lumen-svc-sha256".into())
        .spawn(move || {
            let Ok(store) = LumenStore::open(&svc.db_path) else {
                svc.sha256_running.store(false, Ordering::Release);
                return;
            };
            let mut failed_ids = std::collections::HashSet::<lumen_core::AssetId>::new();
            loop {
                if svc.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                let batch_limit = if cfg!(target_os = "android") { 16 } else { 64 };
                let batch: Vec<_> = store
                    .assets_needing_sha256(batch_limit)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|a| !failed_ids.contains(&a.id))
                    .collect();
                if batch.is_empty() {
                    break;
                }
                let results: Vec<(lumen_core::AssetId, Option<String>)> =
                    if cfg!(target_os = "android") {
                        batch
                            .iter()
                            .map(|a| (a.id, lumen_media::sha256_file(&a.path).ok()))
                            .collect()
                    } else {
                        batch
                            .par_iter()
                            .map(|a| (a.id, lumen_media::sha256_file(&a.path).ok()))
                            .collect()
                    };
                for (id, sha) in results {
                    if let Some(h) = sha {
                        let _ = store.update_asset_sha256(id, &h);
                    } else {
                        failed_ids.insert(id);
                    }
                }
                thread::sleep(Duration::from_millis(if cfg!(target_os = "android") {
                    200
                } else {
                    50
                }));
            }
            svc.sha256_running.store(false, Ordering::Release);
        });
}

fn run_colqwen_embed_phase(
    svc: &Arc<LumenService>,
    cancel: &Arc<AtomicBool>,
    cfg: &lumen_core::LumenConfig,
    mgr: &ModelManager,
) -> Result<(String, bool), String> {
    let kind = cfg.active_search_engine;
    let engine: std::sync::Arc<dyn lumen_ml_api::MultiVectorEmbeddingEngine> =
        if matches!(
            kind,
            lumen_core::SearchEngineKind::ColQwen35Gguf
                | lumen_core::SearchEngineKind::PplxEmbedV2LateGguf
        ) {
            // Reuse the single cached llama.cpp instance across indexing, search, and heatmaps.
            svc.get_or_load_colqwen_engine(kind, mgr)?
        } else {
            // Drop any cached ONNX query-only backbone so two backbones never sit in VRAM at once.
            *svc.colqwen_engine.lock() = None;
            let ep = lumen_ml_api::resolve_ep(
                "colqwen3.5-4.5b-v3",
                cfg.default_execution_provider,
                &cfg.model_ep_overrides,
            );
            std::sync::Arc::new(
                ColQwen35Engine::load_from_models(mgr, ep, true).map_err(|e| e.to_string())?,
            )
        };
    let desc = engine.descriptor().clone();
    let store = LumenStore::open(&svc.db_path).map_err(|e| e.to_string())?;
    let total = store
        .count_assets_needing_multivector(&desc.id.0, &desc.revision_tag.0)
        .map_err(|e| e.to_string())?;
    if total == 0 {
        return Ok((format!("All images already embedded ({})", desc.id.0), false));
    }

    let rot = rotation_matrix_for_dim(desc.stored_dim).map_err(|e| e.to_string())?;
    let mut indexed = 0usize;
    let mut failed = 0usize;
    let mut cancelled_early = false;
    let mut consecutive_failures = 0usize;
    let mut first_error: Option<String> = None;
    let mut last_id = 0i64;
    let mut seen_count = 0usize;
    const BATCH_LIMIT: usize = 256;

    'outer: loop {
        let batch = store
            .assets_needing_multivector_after(&desc.id.0, &desc.revision_tag.0, last_id, BATCH_LIMIT)
            .map_err(|e| e.to_string())?;
        if batch.is_empty() {
            break;
        }
        for (asset_id, path_str, _kind) in &batch {
            last_id = *asset_id;
            seen_count += 1;
            if cancel.load(Ordering::Acquire) {
                cancelled_early = true;
                break 'outer;
            }
            let path = Path::new(path_str);
            let fname = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            emit_scan_progress(svc, true, "Indexing", seen_count, total, &fname);

            let orientation = store
                .get_asset(lumen_core::AssetId(*asset_id))
                .ok()
                .flatten()
                .and_then(|a| a.orientation);

            let res = decode_image(path, orientation)
                .map_err(|e| e.to_string())
                .and_then(|dec| {
                    let rgb = dec.image.to_rgb8();
                    let (w, h) = rgb.dimensions();
                    RgbFrame::new(w, h, rgb.into_raw())
                        .map_err(|e| e.to_string())
                        .and_then(|f| engine.embed_image_tokens(&f).map_err(|e| e.to_string()))
                });

            let step_err = match res {
                Ok(out) => {
                    let n_tokens = (out.grid_h * out.grid_w) as usize;
                    let packed = pack_rot_2bit_lloyd(&out.tokens, out.dim, rot);
                    match store.upsert_multivector(
                        *asset_id,
                        &desc.id.0,
                        &desc.revision_tag.0,
                        out.grid_h,
                        out.grid_w,
                        n_tokens,
                        out.dim,
                        &packed,
                    ) {
                        Ok(()) => {
                            indexed += 1;
                            consecutive_failures = 0;
                            None
                        }
                        Err(e) => Some(format!("DB write failed: {e}")),
                    }
                }
                Err(e) => Some(e),
            };

            if let Some(err) = step_err {
                tracing::warn!(path = %path.display(), error = %err, "colqwen embedding failed");
                failed += 1;
                consecutive_failures += 1;
                if first_error.is_none() {
                    first_error = Some(err.clone());
                }
                if should_abort_after_error(&err, consecutive_failures) {
                    return Err(format!(
                        "{} indexing stopped on '{fname}' ({indexed} saved, {failed} failed): {err}",
                        desc.id.0
                    ));
                }
            }
            if seen_count % 5 == 0 {
                svc.emit_stats();
            }
        }
    }

    let msg = if cancelled_early {
        format!(
            "{} indexing stopped ({indexed} embedded, {failed} failed) — progress saved",
            desc.id.0
        )
    } else if failed > 0 {
        format!(
            "Embedded {indexed}/{total} images with {} ({}) • failed={failed} (first: {})",
            desc.id.0,
            desc.active_ep,
            first_error.as_deref().unwrap_or("unknown")
        )
    } else {
        format!("Embedded {indexed}/{total} images with {} ({})", desc.id.0, desc.active_ep)
    };
    Ok((msg, cancelled_early))
}

fn run_embed_phase(svc: &Arc<LumenService>, cancel: &Arc<AtomicBool>) -> Result<(String, bool), String> {
    emit_scan_progress(svc, true, "Indexing", 0, 0, "Loading model...");
    let cfg = svc.config.lock().clone();
    let mgr = ModelManager::new(svc.models_dir.clone()).map_err(|e| e.to_string())?;
    if is_multivector_engine(cfg.active_search_engine) {
        return run_colqwen_embed_phase(svc, cancel, &cfg, &mgr);
    }
    let engine = svc.open_any_embedding_engine(&mgr, &cfg, true)?;
    let desc = engine.descriptor().clone();
    let store = LumenStore::open(&svc.db_path).map_err(|e| e.to_string())?;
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
        if cancel.load(Ordering::Acquire) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            emit_scan_progress(svc, true, "Indexing", i + 1, total, &fname);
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
            AssetKind::Video => extract_video_frames(
                &asset.path,
                asset.duration_ms,
                if desc.supports_video {
                    cfg.video_max_frames.max(1)
                } else {
                    1
                },
                768,
            )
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
            }),
        };

        let step_err: Option<String> = match emb_res {
            Ok(vec) => match store.upsert_embedding(asset.id, &desc.id.0, &desc.revision_tag.0, &vec) {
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
                    if cfg!(target_os = "android") {
                        " Try switching Processor back to Auto in Settings."
                    } else {
                        " Try switching Processor to CPU Only in Settings."
                    }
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
            svc.emit_stats();
        }
    }

    let cat_note = if indexed > 0 && !cancelled_early {
        emit_scan_progress(svc, true, "Categorizing", 0, 0, "Rescoring categories...");
        let _ = ensure_builtin_categories(&store);
        let mut last_cat_emit = Instant::now() - Duration::from_secs(1);
        match store.load_vector_index(&desc.id.0, &desc.revision_tag.0, None) {
            Ok(idx) => match svc.rescore_categories_cached(
                &store,
                engine.as_ref(),
                &idx,
                Some(cancel.as_ref()),
                &mut |done, total, label| {
                    if last_cat_emit.elapsed() >= Duration::from_millis(100)
                        || (total > 0 && done >= total)
                    {
                        emit_scan_progress(svc, true, "Categorizing", done, total, label);
                        last_cat_emit = Instant::now();
                    }
                },
            ) {
                Ok(res) => format!(" • rescored {} categories", res.len()),
                Err(MlError::Cancelled) => {
                    cancelled_early = true;
                    String::new()
                }
                Err(_) => String::new(),
            },
            Err(_) => String::new(),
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

fn run_face_phase(svc: &Arc<LumenService>, cancel: &Arc<AtomicBool>) -> Result<(String, bool), String> {
    emit_scan_progress(svc, true, "Faces", 0, 0, "Loading face models...");
    let cfg = svc.config.lock().clone();
    let mgr = ModelManager::new(svc.models_dir.clone()).map_err(|e| e.to_string())?;
    let Some(tier) = resolve_face_tier(&mgr, &cfg.active_face_model) else {
        return Err(
            "No Face Grouping model installed. Download 'Faces Balanced' or 'Faces Accurate' in Settings."
                .into(),
        );
    };
    let rev = tier.revision_tag();
    let detector =
        YuNetFaceDetector::load(&mgr, tier, cfg.default_execution_provider).map_err(|e| e.to_string())?;
    let embedder =
        SFaceEmbedder::load(&mgr, tier, cfg.default_execution_provider).map_err(|e| e.to_string())?;
    let store = LumenStore::open(&svc.db_path).map_err(|e| e.to_string())?;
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
        if cancel.load(Ordering::Acquire) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            emit_scan_progress(svc, true, "Faces", i + 1, total, &fname);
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

    emit_scan_progress(svc, true, "Faces", total, total, "Clustering people...");
    let dag = SmartScanDag::new(Arc::new(AtomicBool::new(false)));
    let (resolved, fresh, unassigned) = dag.run_face_cluster(&store).map_err(|e| e.to_string())?;
    let msg = if cancelled_early {
        format!("Face scan stopped ({processed}/{total} images, {faces_found} faces) • People: {resolved} resolved, {fresh} new")
    } else if failed > 0 {
        format!("Face scan complete: {processed}/{total} ({faces_found} faces, {failed} failed) • People: {resolved} resolved, {fresh} new, {unassigned} unassigned")
    } else {
        format!("Face scan complete: {processed}/{total} ({faces_found} faces) • People: {resolved} resolved, {fresh} new, {unassigned} unassigned")
    };
    Ok((msg, cancelled_early))
}

fn run_ocr_phase(svc: &Arc<LumenService>, cancel: &Arc<AtomicBool>) -> Result<(String, bool), String> {
    emit_scan_progress(svc, true, "OCR", 0, 0, "Loading OCR model...");
    let cfg = svc.config.lock().clone();
    let mgr = ModelManager::new(svc.models_dir.clone()).map_err(|e| e.to_string())?;
    if !mgr.is_group_ready("ocr-core") {
        return Err(
            "OCR model pack 'ocr-core' is not installed. Download it in Settings first."
                .into(),
        );
    }
    let rev = mgr
        .manifest()
        .find_group("ocr-core")
        .map(|g| g.revision_tag.clone())
        .unwrap_or_else(|| "ocr-core-v1".into());
    let engine = PpOcrEngine::load(&mgr, cfg.default_execution_provider).map_err(|e| e.to_string())?;
    let store = LumenStore::open(&svc.db_path).map_err(|e| e.to_string())?;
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
        if cancel.load(Ordering::Acquire) {
            cancelled_early = true;
            break;
        }
        let fname = asset
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if last_emit.elapsed() >= Duration::from_millis(100) || i + 1 == total {
            emit_scan_progress(svc, true, "OCR", i + 1, total, &fname);
            last_emit = Instant::now();
        }

        let step_res: Result<bool, String> = decode_image(&asset.path, asset.orientation)
            .map_err(|e| e.to_string())
            .and_then(|dec| {
                let lines = recognize_image_with_tiles(&engine, &dec.image)?;
                let plain_text = lines
                    .iter()
                    .map(|l| l.text.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let has_text = !plain_text.is_empty();
                if has_text {
                    let lines_json = serde_json::to_string(&lines).unwrap_or_else(|_| "[]".into());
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
        format!("OCR scan stopped ({processed}/{total}, {with_text} with text) — progress saved")
    } else if failed > 0 {
        format!("OCR scan complete: {processed}/{total} ({with_text} with text, {failed} failed)")
    } else {
        format!("OCR scan complete: {processed}/{total} ({with_text} with text)")
    };
    Ok((msg, cancelled_early))
}

const OCR_MAX_FINE_TILES: usize = 4;

fn image_to_rgb_frame(img: &image::DynamicImage) -> Result<RgbFrame, String> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    RgbFrame::new(w, h, rgb.into_raw()).map_err(|e| e.to_string())
}

fn remap_quad(
    quad: [(f32, f32); 4],
    left: u32,
    top: u32,
    tile_w: u32,
    tile_h: u32,
    src_w: u32,
    src_h: u32,
) -> [(f32, f32); 4] {
    let sw = src_w.max(1) as f32;
    let sh = src_h.max(1) as f32;
    let ox = left as f32;
    let oy = top as f32;
    let tw = tile_w as f32;
    let th = tile_h as f32;
    quad.map(|(x, y)| (((ox + x * tw) / sw).clamp(0.0, 1.0), ((oy + y * th) / sh).clamp(0.0, 1.0)))
}

fn quad_bounds(quad: &[(f32, f32); 4]) -> (f32, f32, f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in quad {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    (min_x, min_y, max_x, max_y)
}

fn quad_iou(a: &[(f32, f32); 4], b: &[(f32, f32); 4]) -> f32 {
    let (ax0, ay0, ax1, ay1) = quad_bounds(a);
    let (bx0, by0, bx1, by1) = quad_bounds(b);
    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (ax1 - ax0).max(0.0) * (ay1 - ay0).max(0.0);
    let area_b = (bx1 - bx0).max(0.0) * (by1 - by0).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-9 {
        0.0
    } else {
        inter / union
    }
}

fn normalize_ocr_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub(crate) fn dedupe_ocr_lines(mut lines: Vec<OcrLine>) -> Vec<OcrLine> {
    lines.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<(OcrLine, String)> = Vec::with_capacity(lines.len());
    for line in lines {
        let norm = normalize_ocr_text(&line.text);
        if norm.is_empty() {
            continue;
        }
        let is_dup = kept.iter().any(|(existing, ex_norm)| {
            let iou = quad_iou(&line.quad, &existing.quad);
            if iou >= 0.70 {
                return true;
            }
            if iou >= 0.45 && (norm == *ex_norm || ex_norm.contains(&norm) || norm.contains(ex_norm))
            {
                return true;
            }
            false
        });
        if !is_dup {
            kept.push((line, norm));
        }
    }
    let mut out: Vec<OcrLine> = kept.into_iter().map(|(l, _)| l).collect();
    out.sort_by(|a, b| {
        let (_, ay0, _, _) = quad_bounds(&a.quad);
        let (_, by0, _, _) = quad_bounds(&b.quad);
        let (ax0, _, _, _) = quad_bounds(&a.quad);
        let (bx0, _, _, _) = quad_bounds(&b.quad);
        ay0.total_cmp(&by0).then_with(|| ax0.total_cmp(&bx0))
    });
    out
}

fn recognize_image_with_tiles(
    engine: &PpOcrEngine,
    image: &image::DynamicImage,
) -> Result<Vec<OcrLine>, String> {
    let src_w = image.width();
    let src_h = image.height();
    if src_w.max(src_h) <= OCR_OVERVIEW_MAX_DIM {
        let frame = image_to_rgb_frame(image)?;
        return engine.recognize_tile(&frame, &[]).map_err(|e| e.to_string());
    }

    let Some(plan) = plan_ocr_tiles(src_w, src_h, true, OCR_OVERVIEW_MAX_DIM) else {
        let frame = image_to_rgb_frame(image)?;
        return engine.recognize_tile(&frame, &[]).map_err(|e| e.to_string());
    };

    let Some(overview) = plan.tiles.iter().find(|t| t.kind == OcrTileKind::Overview) else {
        let frame = image_to_rgb_frame(image)?;
        return engine.recognize_tile(&frame, &[]).map_err(|e| e.to_string());
    };
    let ov_img = if src_w > overview.decode_width || src_h > overview.decode_height {
        image.resize_exact(
            overview.decode_width,
            overview.decode_height,
            image::imageops::FilterType::Triangle,
        )
    } else {
        image.clone()
    };
    let ov_frame = image_to_rgb_frame(&ov_img)?;
    let mut all_lines = engine.recognize_tile(&ov_frame, &[]).map_err(|e| e.to_string())?;
    if all_lines.is_empty() {
        return Ok(all_lines);
    }

    for tile in plan
        .tiles
        .iter()
        .filter(|t| t.kind == OcrTileKind::Fine)
        .take(OCR_MAX_FINE_TILES)
    {
        let r = tile.source;
        let tw = r.width();
        let th = r.height();
        if tw == 0 || th == 0 {
            continue;
        }
        let crop = image.crop_imm(r.left, r.top, tw, th);
        let tile_img = if tw > tile.decode_width || th > tile.decode_height {
            crop.resize_exact(
                tile.decode_width,
                tile.decode_height,
                image::imageops::FilterType::Triangle,
            )
        } else {
            crop
        };
        let frame = image_to_rgb_frame(&tile_img)?;
        if let Ok(lines) = engine.recognize_tile(&frame, &[]) {
            for mut line in lines {
                line.quad = remap_quad(line.quad, r.left, r.top, tw, th, src_w, src_h);
                for w in &mut line.words {
                    w.quad = remap_quad(w.quad, r.left, r.top, tw, th, src_w, src_h);
                }
                all_lines.push(line);
            }
        }
    }

    Ok(dedupe_ocr_lines(all_lines))
}

#[cfg(test)]
mod ocr_tile_tests {
    use super::*;
    use lumen_ml_api::ScriptPack;

    #[test]
    fn dedupe_ocr_lines_merges_overlapping_duplicates_and_keeps_distinct() {
        let mk = |text: &str, x0: f32, y0: f32, x1: f32, y1: f32, conf: f32| OcrLine {
            text: text.into(),
            quad: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            confidence: conf,
            words: Vec::new(),
            script: ScriptPack("latin".into()),
        };
        let lines = vec![
            mk("Hello World", 0.10, 0.10, 0.50, 0.20, 0.80),
            mk("hello  world", 0.11, 0.10, 0.51, 0.20, 0.95),
            mk("Hello World", 0.60, 0.70, 0.90, 0.80, 0.85),
        ];
        let deduped = dedupe_ocr_lines(lines);
        assert_eq!(deduped.len(), 2);
        assert!((deduped[0].confidence - 0.95).abs() < 1e-6);
        assert_eq!(deduped[1].text, "Hello World");
    }
}

#[cfg(not(target_os = "android"))]
pub fn restart_watcher(svc: Arc<LumenService>) {
    if let Some(prev) = svc.watcher_stop.lock().take() {
        prev.store(true, Ordering::Release);
    }
    let cfg = svc.config.lock().clone();
    if cfg.watched_dirs.is_empty() {
        svc.emit(LumenEvent::WatcherStatus("Watcher idle".into()));
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    *svc.watcher_stop.lock() = Some(stop.clone());
    svc.emit(LumenEvent::WatcherStatus(format!(
        "Watching {} folder(s)",
        cfg.watched_dirs.len()
    )));

    thread::spawn(move || {
        let watcher = match MediaWatcher::start(&cfg.watched_dirs, &cfg.ignore_globs) {
            Ok(w) => w,
            Err(e) => {
                svc.emit(LumenEvent::WatcherStatus(format!("Watch error: {e}")));
                return;
            }
        };
        let Ok(store) = LumenStore::open(&svc.db_path) else {
            return;
        };
        let mut pending: Vec<MediaWatchEvent> = Vec::new();
        while !stop.load(Ordering::Acquire) {
            match watcher.rx.recv_timeout(Duration::from_millis(350)) {
                Ok(ev) => pending.push(ev),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    if pending.is_empty() {
                        continue;
                    }
                    let mut changed = false;
                    let mut batch = Vec::new();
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
                                        batch.push(fast_discover_file(&p, fmt, meta.len(), mtime_ms));
                                    }
                                }
                            }
                            MediaWatchEvent::Removed(p) => {
                                if let Ok((true, face_ids)) = store.remove_asset_by_path_with_faces(&p) {
                                    crate::cleanup_deleted_face_covers(&svc.thumb_root, &face_ids);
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
                                        batch.push(fast_discover_file(&to, fmt, meta.len(), mtime_ms));
                                    }
                                }
                            }
                        }
                    }
                    if !batch.is_empty() {
                        if let Ok((ok, _)) = store.upsert_assets_batch(&batch) {
                            if ok > 0 {
                                changed = true;
                                spawn_sha256_backfill(svc.clone());
                            }
                        }
                    }
                    if changed {
                        svc.emit(LumenEvent::RefreshNeeded(RefreshScope::All));
                        svc.emit_stats();
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }
    });
}

#[cfg(target_os = "android")]
pub fn restart_watcher(_svc: Arc<LumenService>) {}
