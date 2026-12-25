mod ml_cli;
mod smart_cli;
mod tools_cli;

use anyhow::Result;
use clap::{Parser, Subcommand};
use lumen_core::{
    AssetId, AssetKind, LumenConfig, LumenPaths, MediaMetadata, ScanPhase, ScanStatus,
};
use lumen_media::{
    classify_path, probe_image_dimensions, probe_video, read_exif_metadata, sha256_file,
    walk_media_dirs, DiscoveredFile, MediaWatchEvent, MediaWatcher, ThumbnailCache, ThumbnailKey,
};
use lumen_store::{AssetUpsert, LumenStore};
use ml_cli::{EngineArg, EpArg, ModelsCmd, MrlArg};
use smart_cli::{CategoriesCmd, PeopleCmd};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "lumen", version, about = "Lumen local-first AI media gallery")]
struct Cli {
    /// Override SQLite database path (defaults to $XDG_DATA_HOME/lumen/lumen.db).
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    /// Override cache directory (defaults to $XDG_CACHE_HOME/lumen).
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,

    /// Override config file path (defaults to $XDG_CONFIG_HOME/lumen/config.toml).
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch the Flutter desktop GUI (`lumen_app`) if installed.
    Gui,
    /// Scan one or more directories and sync assets into SQLite.
    Scan {
        /// Directories to index.
        dirs: Vec<PathBuf>,
        /// Generate persistent JPEG thumbnails for discovered media.
        #[arg(long)]
        thumbs: bool,
        /// Thumbnail maximum edge length in pixels.
        #[arg(long, default_value_t = 512)]
        max_edge: u32,
        /// Remove DB records for files deleted under the scanned directories.
        #[arg(long)]
        prune: bool,
        /// Print summary as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show duplicate media groups (exact SHA-256 or embedding near-duplicates).
    Dupes {
        /// Show near-duplicate groups from active search embeddings.
        #[arg(long)]
        near: bool,
        /// Search engine whose embeddings are used for `--near`.
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        /// Optional EmbeddingGemma 2 MRL dimension for `--near`.
        #[arg(long, value_enum)]
        mrl: Option<MrlArg>,
        /// Cosine similarity threshold for `--near`.
        #[arg(long)]
        threshold: Option<f32>,
        /// Print output as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Manage ML model groups (list, download, offline import, remove).
    Models {
        #[command(subcommand)]
        action: ModelsCmd,
    },
    /// Compute search embeddings for all unindexed or stale assets.
    Index {
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        #[arg(long, value_enum)]
        ep: Option<EpArg>,
        #[arg(long, default_value_t = 8)]
        max_frames: usize,
        #[arg(long)]
        json: bool,
    },
    /// Semantic text search across indexed assets.
    Search {
        query: String,
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        #[arg(long, value_enum)]
        mrl: Option<MrlArg>,
        #[arg(long, value_enum)]
        ep: Option<EpArg>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        min_score: Option<f32>,
        #[arg(long)]
        json: bool,
    },
    /// Benchmark WebGPU vs CPU latency for a search engine.
    Benchmark {
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        runs: usize,
    },
    /// Print library statistics.
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Watch directories live for media changes and sync incrementally.
    Watch {
        dirs: Vec<PathBuf>,
        #[arg(long)]
        thumbs: bool,
    },
    /// Manage virtual albums.
    Albums {
        #[command(subcommand)]
        action: AlbumCmd,
    },
    /// Manage clustered people and face assertions.
    People {
        #[command(subcommand)]
        action: PeopleCmd,
    },
    /// Manage built-in and custom smart categories.
    Categories {
        #[command(subcommand)]
        action: CategoriesCmd,
    },
    /// Scan an image for QR codes and barcodes (pure-Rust rxing).
    ScanQr {
        image: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Unified hybrid RRF search across Semantic + OCR FTS5 + Metadata.
    SearchHybrid {
        query: String,
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        #[arg(long, value_enum)]
        mrl: Option<MrlArg>,
        #[arg(long, value_enum)]
        ep: Option<EpArg>,
        #[arg(long)]
        favorites: bool,
        #[arg(long)]
        has_text: bool,
        #[arg(long)]
        videos: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Test connection and authentication against a ReFra Handover server.
    HandoverTest {
        #[arg(long)]
        url: String,
        #[arg(long)]
        secret: String,
        #[arg(long)]
        hmac: bool,
    },
    /// Toggle favorite flag on an asset.
    Favorite {
        asset_id: i64,
        #[arg(long)]
        off: bool,
    },
}

#[derive(Debug, Subcommand)]
enum AlbumCmd {
    List,
    Create { name: String },
    Add { album: String, asset_id: i64 },
    Remove { album: String, asset_id: i64 },
}

#[derive(Debug, serde::Serialize)]
struct ScanSummary {
    discovered: usize,
    indexed: usize,
    skipped_unchanged: usize,
    corrupt: usize,
    pruned: usize,
    thumbnails_generated: usize,
    elapsed_ms: u128,
}

fn launch_flutter_gui() -> Result<()> {
    let mut candidates = vec![PathBuf::from("lumen_app")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.insert(0, dir.join("lumen_app"));
        }
    }
    for bin in candidates {
        if let Ok(mut child) = std::process::Command::new(&bin).spawn() {
            let status = child.wait()?;
            if status.success() {
                return Ok(());
            }
            anyhow::bail!("lumen_app exited with status {status}");
        }
    }
    anyhow::bail!(
        "Could not find the Flutter GUI binary 'lumen_app'. Build it under apps/flutter or add it to PATH."
    )
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let paths = LumenPaths::xdg()?;
    let config_path = cli.config.clone().unwrap_or_else(|| paths.config_file());
    let db_path = cli.db.clone().unwrap_or_else(|| paths.db_file());
    let cache_dir = cli.cache_dir.clone().unwrap_or_else(|| paths.cache_dir.clone());
    let config = LumenConfig::load_or_default(&config_path)?;
    let store = LumenStore::open(&db_path)?;

    match cli.command.unwrap_or(Commands::Gui) {
        Commands::Gui => {
            launch_flutter_gui()?;
        }
        Commands::Scan {
            dirs,
            thumbs,
            max_edge,
            prune,
            json,
        } => {
            let roots = if dirs.is_empty() {
                config.watched_dirs.clone()
            } else {
                dirs
            };
            if roots.is_empty() {
                anyhow::bail!("No directories provided and config.watched_dirs is empty.");
            }
            let summary = run_scan(&store, &roots, &config.ignore_globs, thumbs, max_edge, &cache_dir, prune)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "Scan complete in {} ms: discovered={} indexed={} unchanged={} corrupt={} pruned={} thumbs={}",
                    summary.elapsed_ms,
                    summary.discovered,
                    summary.indexed,
                    summary.skipped_unchanged,
                    summary.corrupt,
                    summary.pruned,
                    summary.thumbnails_generated
                );
            }
        }
        Commands::Dupes {
            near,
            engine,
            mrl,
            threshold,
            json,
        } => {
            if near {
                ml_cli::handle_near_dupes(&store, &config, engine, mrl, threshold, json)?;
                return Ok(());
            }
            let groups = store.find_exact_duplicates()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&groups)?);
            } else if groups.is_empty() {
                println!("No exact duplicate groups found.");
            } else {
                let total_reclaim: u64 = groups.iter().map(|g| g.reclaimable_bytes).sum();
                println!(
                    "Found {} exact duplicate group(s), {} bytes reclaimable:",
                    groups.len(),
                    total_reclaim
                );
                for g in groups {
                    println!(
                        "\nSHA-256: {} ({} files, {} bytes reclaimable)",
                        &g.sha256[..16.min(g.sha256.len())],
                        g.assets.len(),
                        g.reclaimable_bytes
                    );
                    for (idx, a) in g.assets.iter().enumerate() {
                        let tag = if idx == 0 { "KEEP" } else { "DUPE" };
                        println!("  [{tag}] #{} ({} B) {}", a.id, a.size_bytes, a.path.display());
                    }
                }
            }
        }
        Commands::Models { action } => {
            ml_cli::handle_models(action, cache_dir.join("models"))?;
        }
        Commands::Index {
            engine,
            ep,
            max_frames,
            json,
        } => {
            ml_cli::handle_index(
                &store,
                &config,
                cache_dir.join("models"),
                engine,
                ep,
                max_frames,
                json,
            )?;
        }
        Commands::Search {
            query,
            engine,
            mrl,
            ep,
            limit,
            min_score,
            json,
        } => {
            ml_cli::handle_search(
                &store,
                &config,
                cache_dir.join("models"),
                &query,
                engine,
                mrl,
                ep,
                limit,
                min_score,
                json,
            )?;
        }
        Commands::Benchmark {
            engine,
            image,
            runs,
        } => {
            ml_cli::handle_benchmark(&config, cache_dir.join("models"), engine, image, runs)?;
        }
        Commands::Stats { json } => {
            let s = store.stats()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&s)?);
            } else {
                println!(
                    "Assets: {} ({} images, {} videos, {} favorites, {} corrupt)\nAlbums: {}\nExact duplicate groups: {}\nTotal size: {} bytes",
                    s.total_assets, s.images, s.videos, s.favorites, s.corrupt,
                    s.albums, s.exact_duplicate_groups, s.total_bytes
                );
            }
        }
        Commands::Watch { dirs, thumbs } => {
            let roots = if dirs.is_empty() {
                config.watched_dirs.clone()
            } else {
                dirs
            };
            if roots.is_empty() {
                anyhow::bail!("No directories provided to watch.");
            }
            let _ = run_scan(
                &store,
                &roots,
                &config.ignore_globs,
                thumbs,
                config.thumbnail_max_edge,
                &cache_dir,
                false,
            )?;
            let thumb_cache = if thumbs {
                Some(ThumbnailCache::new(cache_dir.join("thumbs"), 128)?)
            } else {
                None
            };
            let watcher = MediaWatcher::start(&roots, &config.ignore_globs)?;
            println!("Watching {} director(ies). Press Ctrl-C to stop.", roots.len());
            for event in watcher.rx.iter() {
                match event {
                    MediaWatchEvent::CreatedOrModified(p) => {
                        if let Some(upsert) = inspect_file_path(&p) {
                            let id = store.upsert_asset(&upsert)?;
                            if let (Some(tc), false) = (&thumb_cache, upsert.is_corrupt) {
                                let key = ThumbnailKey {
                                    sha256: upsert.sha256.clone(),
                                    max_edge: config.thumbnail_max_edge,
                                };
                                let _ = tc.get_or_generate(
                                    &key,
                                    &upsert.path,
                                    upsert.kind,
                                    upsert.metadata.orientation,
                                );
                            }
                            println!("synced #{id}: {}", p.display());
                        }
                    }
                    MediaWatchEvent::Removed(p) => {
                        if store.remove_asset_by_path(&p)? {
                            println!("removed: {}", p.display());
                        }
                    }
                    MediaWatchEvent::Renamed { from, to } => {
                        if store.update_asset_path(&from, &to)? {
                            println!("renamed: {} -> {}", from.display(), to.display());
                        } else if let Some(upsert) = inspect_file_path(&to) {
                            let id = store.upsert_asset(&upsert)?;
                            println!("synced renamed #{id}: {}", to.display());
                        }
                    }
                }
            }
        }
        Commands::Albums { action } => match action {
            AlbumCmd::List => {
                for a in store.list_albums()? {
                    println!("{}  ({} items)  id={}", a.name, a.asset_count, a.id);
                }
            }
            AlbumCmd::Create { name } => {
                let a = store.create_album(&name)?;
                println!("Created album '{}' (id={})", a.name, a.id);
            }
            AlbumCmd::Add { album, asset_id } => {
                store.add_asset_to_album(&album, AssetId(asset_id))?;
                println!("Added #{asset_id} to '{album}'");
            }
            AlbumCmd::Remove { album, asset_id } => {
                store.remove_asset_from_album(&album, AssetId(asset_id))?;
                println!("Removed #{asset_id} from '{album}'");
            }
        },
        Commands::People { action } => {
            smart_cli::handle_people(&store, action)?;
        }
        Commands::Categories { action } => {
            smart_cli::handle_categories(&store, &config, cache_dir.join("models"), action)?;
        }
        Commands::ScanQr { image, json } => {
            tools_cli::handle_scan_qr(&image, json)?;
        }
        Commands::SearchHybrid {
            query,
            engine,
            mrl,
            ep,
            favorites,
            has_text,
            videos,
            limit,
            json,
        } => {
            tools_cli::handle_hybrid_search(
                &store,
                &config,
                cache_dir.join("models"),
                &query,
                engine,
                mrl,
                ep,
                favorites,
                has_text,
                videos,
                limit,
                json,
            )?;
        }
        Commands::HandoverTest { url, secret, hmac } => {
            tools_cli::handle_handover_test(url, secret, hmac)?;
        }
        Commands::Favorite { asset_id, off } => {
            if !store.set_favorite(AssetId(asset_id), !off)? {
                anyhow::bail!("Asset #{asset_id} not found");
            }
            println!(
                "Asset #{asset_id} favorite={}",
                if off { "false" } else { "true" }
            );
        }
    }

    Ok(())
}

fn run_scan(
    store: &LumenStore,
    roots: &[PathBuf],
    ignore_globs: &[String],
    generate_thumbs: bool,
    max_edge: u32,
    cache_dir: &Path,
    prune: bool,
) -> Result<ScanSummary> {
    let start = Instant::now();
    let discovered = walk_media_dirs(roots, ignore_globs)?;
    let mut to_process = Vec::new();
    let mut skipped_unchanged = 0usize;

    for file in &discovered {
        if store.needs_source_sync(&file.path, file.size_bytes, file.mtime_ms)? {
            to_process.push(file.clone());
        } else {
            skipped_unchanged += 1;
        }
    }

    // Parallel hashing & metadata probing across worker threads; single-writer SQLite commits.
    let inspected: Vec<AssetUpsert> = to_process.par_iter().map(inspect_discovered).collect();

    let thumb_cache = if generate_thumbs {
        Some(ThumbnailCache::new(cache_dir.join("thumbs"), 128)?)
    } else {
        None
    };

    let mut corrupt = 0usize;
    let mut thumbs_generated = 0usize;

    for upsert in &inspected {
        if upsert.is_corrupt {
            corrupt += 1;
        }
        let asset_id = store.upsert_asset(upsert)?;
        store.set_scan_phase(
            asset_id,
            ScanPhase::SourceSync,
            "v1",
            if upsert.is_corrupt {
                ScanStatus::Failed
            } else {
                ScanStatus::Done
            },
            upsert.last_error.as_deref(),
        )?;

        if let (Some(tc), false) = (&thumb_cache, upsert.is_corrupt) {
            let key = ThumbnailKey {
                sha256: upsert.sha256.clone(),
                max_edge,
            };
            let existed = tc.exists_on_disk(&key);
            match tc.get_or_generate(&key, &upsert.path, upsert.kind, upsert.metadata.orientation) {
                Ok(_) if !existed => thumbs_generated += 1,
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(path = %upsert.path.display(), error = %err, "thumbnail generation failed");
                    store.set_scan_phase(
                        asset_id,
                        ScanPhase::Metadata,
                        "v1",
                        ScanStatus::Failed,
                        Some(&err.to_string()),
                    )?;
                }
            }
        }
    }

    let pruned = if prune {
        store.prune_missing_under(roots)?
    } else {
        0
    };

    Ok(ScanSummary {
        discovered: discovered.len(),
        indexed: inspected.len(),
        skipped_unchanged,
        corrupt,
        pruned,
        thumbnails_generated: thumbs_generated,
        elapsed_ms: start.elapsed().as_millis(),
    })
}

fn inspect_file_path(path: &Path) -> Option<AssetUpsert> {
    let format = classify_path(path)?;
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    Some(inspect_discovered(&DiscoveredFile {
        path: path.to_path_buf(),
        format,
        size_bytes: meta.len(),
        mtime_ms,
    }))
}

fn inspect_discovered(file: &DiscoveredFile) -> AssetUpsert {
    if file.size_bytes == 0 {
        return AssetUpsert {
            path: file.path.clone(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
            kind: file.format.kind,
            mime_type: file.format.mime_type.to_string(),
            size_bytes: 0,
            mtime_ms: file.mtime_ms,
            metadata: MediaMetadata::default(),
            is_corrupt: true,
            last_error: Some("0-byte file".into()),
        };
    }

    let sha256 = match sha256_file(&file.path) {
        Ok(h) => h,
        Err(err) => {
            return AssetUpsert {
                path: file.path.clone(),
                sha256: String::new(),
                kind: file.format.kind,
                mime_type: file.format.mime_type.to_string(),
                size_bytes: file.size_bytes,
                mtime_ms: file.mtime_ms,
                metadata: MediaMetadata::default(),
                is_corrupt: true,
                last_error: Some(err.to_string()),
            };
        }
    };

    let (metadata, is_corrupt, last_error) = match file.format.kind {
        AssetKind::Image => {
            let mut m = read_exif_metadata(&file.path);
            let mut corrupt = false;
            let mut err_msg = None;
            if m.width.is_none() || m.height.is_none() {
                match probe_image_dimensions(&file.path) {
                    Ok((w, h)) => {
                        m.width = Some(w);
                        m.height = Some(h);
                    }
                    Err(err) => {
                        corrupt = true;
                        err_msg = Some(err.to_string());
                    }
                }
            }
            if m.captured_at.is_none() {
                m.captured_at = Some(file.mtime_ms / 1000);
            }
            (m, corrupt, err_msg)
        }
        AssetKind::Video => match probe_video(&file.path) {
            Ok(mut m) => {
                if m.captured_at.is_none() {
                    m.captured_at = Some(file.mtime_ms / 1000);
                }
                (m, false, None)
            }
            Err(err) => (MediaMetadata::default(), true, Some(err.to_string())),
        },
    };

    AssetUpsert {
        path: file.path.clone(),
        sha256,
        kind: file.format.kind,
        mime_type: file.format.mime_type.to_string(),
        size_bytes: file.size_bytes,
        mtime_ms: file.mtime_ms,
        metadata,
        is_corrupt,
        last_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, RgbImage};
    use tempfile::tempdir;

    #[test]
    fn corrupt_media_suite_and_resume_and_duplicates() {
        let dir = tempdir().unwrap();
        let media = dir.path().join("media");
        std::fs::create_dir_all(&media).unwrap();

        // Valid PNG + byte-identical duplicate.
        let img = RgbImage::from_fn(32, 24, |x, y| image::Rgb([(x * 8) as u8, (y * 10) as u8, 128]));
        let p1 = media.join("photo1.png");
        let p2 = media.join("photo1_copy.png");
        img.save_with_format(&p1, ImageFormat::Png).unwrap();
        std::fs::copy(&p1, &p2).unwrap();

        // Valid JPEG.
        let p3 = media.join("photo2.jpg");
        img.save_with_format(&p3, ImageFormat::Jpeg).unwrap();

        // Valid WebP.
        let p4 = media.join("photo3.webp");
        img.save_with_format(&p4, ImageFormat::WebP).unwrap();

        // Corrupt 0-byte file & truncated JPEG (must not panic or abort scan).
        std::fs::write(media.join("empty.jpg"), b"").unwrap();
        std::fs::write(media.join("truncated.jpg"), b"\xFF\xD8\xFF\xE0broken").unwrap();

        // Ignored hidden file.
        std::fs::write(media.join(".hidden.jpg"), b"ignored").unwrap();

        let db_path = dir.path().join("lumen.db");
        let cache_dir = dir.path().join("cache");
        let store = LumenStore::open(&db_path).unwrap();
        let ignore: Vec<String> = lumen_core::DEFAULT_IGNORE_GLOBS
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        // First scan indexes all 6 non-hidden files (4 valid, 2 corrupt).
        let s1 = run_scan(&store, &[media.clone()], &ignore, true, 128, &cache_dir, false).unwrap();
        assert_eq!(s1.discovered, 6);
        assert_eq!(s1.indexed, 6);
        assert_eq!(s1.corrupt, 2);
        assert!(s1.thumbnails_generated >= 3); // photo1 & copy share sha256 thumbnail!

        // Second scan skips all unchanged files (resume semantics).
        let s2 = run_scan(&store, &[media.clone()], &ignore, false, 128, &cache_dir, false).unwrap();
        assert_eq!(s2.discovered, 6);
        assert_eq!(s2.indexed, 0);
        assert_eq!(s2.skipped_unchanged, 6);

        // Exact duplicate detection finds photo1.png + photo1_copy.png.
        let dupes = store.find_exact_duplicates().unwrap();
        assert_eq!(dupes.len(), 1);
        assert_eq!(dupes[0].assets.len(), 2);

        // Pruning removes deleted files cleanly.
        std::fs::remove_file(&p2).unwrap();
        let s3 = run_scan(&store, &[media], &ignore, false, 128, &cache_dir, true).unwrap();
        assert_eq!(s3.pruned, 1);
        assert_eq!(store.find_exact_duplicates().unwrap().len(), 0);
    }
}
