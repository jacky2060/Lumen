use anyhow::{Context, Result};
use clap::{Subcommand, ValueEnum};
use lumen_core::{
    AssetKind, ExecutionPreference, LumenConfig, MrlDim, ScanPhase, ScanStatus, SearchEngineKind,
};
use lumen_media::{decode_image, extract_video_frames};
use lumen_ml_api::{EmbeddingEngine, RgbFrame};
use lumen_ml_ort::{engine_descriptor, engine_group_id, open_embedding_engine, ModelManager};
use lumen_store::LumenStore;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum EngineArg {
    Siglip2,
    #[value(name = "siglip2-int8")]
    Siglip2Int8,
    #[value(name = "siglip2-so400m")]
    Siglip2So400m,
    Eg2,
    Clip,
}

impl EngineArg {
    pub fn into_kind(self) -> SearchEngineKind {
        match self {
            Self::Siglip2 => SearchEngineKind::Siglip2NaflexBase,
            Self::Siglip2Int8 => SearchEngineKind::Siglip2NaflexBaseInt8,
            Self::Siglip2So400m => SearchEngineKind::Siglip2NaflexSo400m,
            Self::Eg2 => SearchEngineKind::EmbeddingGemma2,
            Self::Clip => SearchEngineKind::ClipVitB32,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum EpArg {
    Webgpu,
    Cpu,
}

impl EpArg {
    pub fn into_pref(self) -> ExecutionPreference {
        match self {
            Self::Webgpu => ExecutionPreference::WebGpuThenCpu,
            Self::Cpu => ExecutionPreference::CpuOnly,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum MrlArg {
    #[value(name = "768")]
    D768,
    #[value(name = "512")]
    D512,
    #[value(name = "256")]
    D256,
}

impl MrlArg {
    pub fn into_dim(self) -> MrlDim {
        match self {
            Self::D768 => MrlDim::Full768,
            Self::D512 => MrlDim::Dim512,
            Self::D256 => MrlDim::Dim256,
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum ModelsCmd {
    /// List available model groups and local install status.
    List,
    /// Download a model group from pinned URLs with SHA-256 verification.
    Download { group: String },
    /// Import a model group from a local folder (offline/air-gapped).
    Import { group: String, dir: PathBuf },
    /// Remove an installed model group from cache.
    Remove { group: String },
}

pub fn handle_models(cmd: ModelsCmd, models_dir: PathBuf) -> Result<()> {
    let mgr = ModelManager::new(models_dir)?;
    match cmd {
        ModelsCmd::List => {
            for g in &mgr.manifest().groups {
                let status = if mgr.is_group_ready(&g.id) {
                    "installed"
                } else {
                    "missing"
                };
                println!(
                    "{:<24} [{:<9}] rev={}  {}",
                    g.id, status, g.revision_tag, g.display_name
                );
            }
        }
        ModelsCmd::Download { group } => {
            let mut last_file = String::new();
            let files = mgr.download_group(&group, |file, done, total| {
                if file != last_file {
                    println!("Downloading {file}...");
                    last_file = file.to_string();
                }
                if let Some(t) = total {
                    let pct = (done as f64 / t.max(1) as f64) * 100.0;
                    if done == t || done % (2 * 1024 * 1024) < 65_536 {
                        eprintln!("  {file}: {pct:5.1}% ({done}/{t} bytes)");
                    }
                }
            })?;
            println!("Installed {} artifact(s) for '{group}'.", files.len());
        }
        ModelsCmd::Import { group, dir } => {
            let files = mgr.import_local_group(&group, &dir)?;
            println!(
                "Imported {} verified artifact(s) for '{group}' from {}.",
                files.len(),
                dir.display()
            );
        }
        ModelsCmd::Remove { group } => {
            if mgr.remove_group(&group)? {
                println!("Removed model group '{group}'.");
            } else {
                println!("Model group '{group}' was not installed.");
            }
        }
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct IndexSummary {
    engine: String,
    revision_tag: String,
    active_ep: String,
    pending: usize,
    indexed: usize,
    failed: usize,
    elapsed_ms: u128,
}

pub fn handle_index(
    store: &LumenStore,
    config: &LumenConfig,
    models_dir: PathBuf,
    engine_arg: Option<EngineArg>,
    ep_arg: Option<EpArg>,
    max_frames: usize,
    json: bool,
) -> Result<()> {
    let kind = engine_arg.map(|e| e.into_kind()).unwrap_or(config.active_search_engine);
    let ep = ep_arg
        .map(|e| e.into_pref())
        .unwrap_or(config.default_execution_provider);
    let mgr = ModelManager::new(models_dir)?;
    let engine = open_embedding_engine(&mgr, kind, ep, &config.model_ep_overrides, true)?;
    let desc = engine.descriptor().clone();

    let pending_assets = store.assets_needing_embedding(&desc.id.0, &desc.revision_tag.0)?;
    let start = Instant::now();
    let mut indexed = 0usize;
    let mut failed = 0usize;

    for asset in &pending_assets {
        let res = embed_asset(engine.as_ref(), asset, max_frames);
        match res {
            Ok(vec) => {
                store.upsert_embedding(asset.id, &desc.id.0, &desc.revision_tag.0, &vec)?;
                store.set_scan_phase(
                    asset.id,
                    ScanPhase::SearchIndex,
                    &desc.revision_tag.0,
                    ScanStatus::Done,
                    None,
                )?;
                indexed += 1;
            }
            Err(err) => {
                tracing::warn!(path = %asset.path.display(), error = %err, "embedding failed");
                store.set_scan_phase(
                    asset.id,
                    ScanPhase::SearchIndex,
                    &desc.revision_tag.0,
                    ScanStatus::Failed,
                    Some(&err.to_string()),
                )?;
                failed += 1;
            }
        }
    }

    let summary = IndexSummary {
        engine: desc.id.0,
        revision_tag: desc.revision_tag.0,
        active_ep: desc.active_ep,
        pending: pending_assets.len(),
        indexed,
        failed,
        elapsed_ms: start.elapsed().as_millis(),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Indexed {}/{} asset(s) with {} ({}) in {} ms (failed={})",
            summary.indexed,
            summary.pending,
            summary.engine,
            summary.active_ep,
            summary.elapsed_ms,
            summary.failed
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct SearchResultItem {
    asset_id: i64,
    score: f32,
    path: PathBuf,
    kind: AssetKind,
}

#[allow(clippy::too_many_arguments)]
pub fn handle_search(
    store: &LumenStore,
    config: &LumenConfig,
    models_dir: PathBuf,
    query: &str,
    engine_arg: Option<EngineArg>,
    mrl_arg: Option<MrlArg>,
    ep_arg: Option<EpArg>,
    limit: usize,
    min_score: Option<f32>,
    json: bool,
) -> Result<()> {
    let kind = engine_arg.map(|e| e.into_kind()).unwrap_or(config.active_search_engine);
    let ep = ep_arg
        .map(|e| e.into_pref())
        .unwrap_or(config.default_execution_provider);
    let mgr = ModelManager::new(models_dir)?;
    let engine = open_embedding_engine(&mgr, kind, ep, &config.model_ep_overrides, false)?;
    let desc = engine.descriptor().clone();

    let mrl_dim = if desc.supports_mrl {
        Some(
            mrl_arg
                .map(|m| m.into_dim())
                .unwrap_or(config.eg2_mrl_dim)
                .as_usize(),
        )
    } else {
        None
    };

    let q_vec = engine.embed_text(query)?;
    let index = store.load_vector_index(&desc.id.0, &desc.revision_tag.0, mrl_dim)?;
    let threshold = min_score.unwrap_or(f32::NEG_INFINITY);
    let hits = index.search(&q_vec, limit, threshold);

    let mut items = Vec::with_capacity(hits.len());
    for h in hits {
        if let Some(asset) = store.get_asset(h.asset_id)? {
            items.push(SearchResultItem {
                asset_id: asset.id.0,
                score: h.score,
                path: asset.path,
                kind: asset.kind,
            });
        }
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&items)?);
    } else if items.is_empty() {
        if threshold.is_finite() {
            println!(
                "No matches >= {threshold:.3} for \"{query}\" ({}, dim={}, {} indexed).",
                desc.id,
                index.dim,
                index.len()
            );
        } else {
            println!(
                "No indexed matches for \"{query}\" ({}, dim={}, {} indexed).",
                desc.id,
                index.dim,
                index.len()
            );
        }
    } else {
        if threshold.is_finite() {
            println!(
                "Results for \"{query}\" ({}, ep={}, dim={}, threshold={threshold:.2}):",
                desc.id, desc.active_ep, index.dim
            );
        } else {
            println!(
                "Results for \"{query}\" ({}, ep={}, dim={}):",
                desc.id, desc.active_ep, index.dim
            );
        }
        for item in &items {
            println!("  {:.4}  #{}  {}", item.score, item.asset_id, item.path.display());
        }
    }
    Ok(())
}

pub fn handle_near_dupes(
    store: &LumenStore,
    config: &LumenConfig,
    engine_arg: Option<EngineArg>,
    mrl_arg: Option<MrlArg>,
    threshold: Option<f32>,
    json: bool,
) -> Result<()> {
    let kind = engine_arg.map(|e| e.into_kind()).unwrap_or(config.active_search_engine);
    let desc = engine_descriptor(kind, "cpu");
    let mrl_dim = if desc.supports_mrl {
        Some(
            mrl_arg
                .map(|m| m.into_dim())
                .unwrap_or(config.eg2_mrl_dim)
                .as_usize(),
        )
    } else {
        None
    };
    let thresh = threshold.unwrap_or(config.near_duplicate_threshold);
    let index = store.load_vector_index(&desc.id.0, &desc.revision_tag.0, mrl_dim)?;
    let groups = store.resolve_near_duplicates(&index, thresh)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&groups)?);
    } else if groups.is_empty() {
        println!(
            "No near-duplicate groups >= {thresh:.3} ({}, {} indexed).",
            desc.id,
            index.len()
        );
    } else {
        println!("Found {} near-duplicate group(s) (threshold={thresh:.2}):", groups.len());
        for (gi, g) in groups.iter().enumerate() {
            println!("\nGroup {} (min_sim={:.4}):", gi + 1, g.min_pair_similarity);
            for (idx, a) in g.assets.iter().enumerate() {
                let tag = if idx == 0 { "KEEP" } else { "NEAR" };
                println!(
                    "  [{tag}] #{} ({:?}x{:?}, {} B) {}",
                    a.id,
                    a.width.unwrap_or(0),
                    a.height.unwrap_or(0),
                    a.size_bytes,
                    a.path.display()
                );
            }
        }
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct BenchmarkRow {
    engine: String,
    requested_ep: String,
    active_ep: String,
    text_avg_ms: f64,
    image_avg_ms: f64,
}

pub fn handle_benchmark(
    config: &LumenConfig,
    models_dir: PathBuf,
    engine_arg: Option<EngineArg>,
    image_path: Option<PathBuf>,
    runs: usize,
) -> Result<()> {
    let kind = engine_arg.map(|e| e.into_kind()).unwrap_or(config.active_search_engine);
    let mgr = ModelManager::new(models_dir)?;
    let group_id = engine_group_id(kind);
    if !mgr.is_group_ready(group_id) {
        anyhow::bail!("Model group '{group_id}' is not installed.");
    }

    let frame = if let Some(path) = image_path {
        let dec = decode_image(&path, None).with_context(|| format!("decoding {}", path.display()))?;
        dynamic_to_rgb_frame(dec.image)?
    } else {
        // Deterministic 256x256 synthetic test image.
        let mut data = vec![0u8; 256 * 256 * 3];
        for y in 0..256 {
            for x in 0..256 {
                let i = (y * 256 + x) * 3;
                data[i] = x as u8;
                data[i + 1] = y as u8;
                data[i + 2] = ((x + y) / 2) as u8;
            }
        }
        RgbFrame::new(256, 256, data)?
    };

    let runs = runs.max(1);
    let mut rows = Vec::new();
    for (label, pref) in [
        ("webgpu-then-cpu", ExecutionPreference::WebGpuThenCpu),
        ("cpu-only", ExecutionPreference::CpuOnly),
    ] {
        let engine = open_embedding_engine(&mgr, kind, pref, &Default::default(), true)?;
        // Warmup.
        let _ = engine.embed_text("red car")?;
        let _ = engine.embed_image(&frame)?;

        let t0 = Instant::now();
        for _ in 0..runs {
            let _ = engine.embed_text("red car")?;
        }
        let text_avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / runs as f64;

        let t1 = Instant::now();
        for _ in 0..runs {
            let _ = engine.embed_image(&frame)?;
        }
        let image_avg_ms = t1.elapsed().as_secs_f64() * 1000.0 / runs as f64;

        rows.push(BenchmarkRow {
            engine: engine.descriptor().id.0.clone(),
            requested_ep: label.to_string(),
            active_ep: engine.descriptor().active_ep.clone(),
            text_avg_ms,
            image_avg_ms,
        });
    }

    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}

fn embed_asset(
    engine: &dyn EmbeddingEngine,
    asset: &lumen_core::Asset,
    max_frames: usize,
) -> Result<Vec<f32>> {
    match asset.kind {
        AssetKind::Image => {
            let dec = decode_image(&asset.path, asset.orientation)?;
            let frame = dynamic_to_rgb_frame(dec.image)?;
            Ok(engine.embed_image(&frame)?)
        }
        AssetKind::Video => {
            let frames = extract_video_frames(&asset.path, asset.duration_ms, max_frames, 768)?;
            if frames.is_empty() {
                anyhow::bail!("no video frames extracted from {}", asset.path.display());
            }
            let rgb_frames: Vec<RgbFrame> = frames
                .into_iter()
                .map(dynamic_to_rgb_frame)
                .collect::<Result<Vec<_>>>()?;
            Ok(engine.embed_video(&rgb_frames)?)
        }
    }
}

fn dynamic_to_rgb_frame(img: image::DynamicImage) -> Result<RgbFrame> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(RgbFrame::new(w, h, rgb.into_raw())?)
}

#[allow(dead_code)]
fn _unused_path(_p: &Path) {}
