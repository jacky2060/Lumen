use anyhow::Result;
use lumen_core::{AssetKind, HandoverAuthMode, HandoverConfig, LumenConfig};
use lumen_indexer::HandoverClient;
use lumen_media::{decode_image, scan_barcodes};
use lumen_ml_ort::{open_embedding_engine, ModelManager};
use lumen_store::{LumenStore, SearchFilters};
use std::path::Path;
use std::path::PathBuf;

use crate::ml_cli::{EngineArg, EpArg, MrlArg};

pub fn handle_scan_qr(path: &Path, json: bool) -> Result<()> {
    let dec = decode_image(path, None)?;
    let codes = scan_barcodes(&dec.image, 1280);
    if json {
        println!("{}", serde_json::to_string_pretty(&codes)?);
    } else if codes.is_empty() {
        println!("No QR/barcodes detected in {}.", path.display());
    } else {
        for c in codes {
            println!("[{}] {}", c.format, c.payload);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn handle_hybrid_search(
    store: &LumenStore,
    config: &LumenConfig,
    models_dir: PathBuf,
    query: &str,
    engine_arg: Option<EngineArg>,
    mrl_arg: Option<MrlArg>,
    ep_arg: Option<EpArg>,
    favorites_only: bool,
    has_text_only: bool,
    videos_only: bool,
    limit: usize,
    json: bool,
) -> Result<()> {
    let kind = engine_arg
        .map(|e| e.into_kind())
        .unwrap_or(config.active_search_engine);
    let ep = ep_arg
        .map(|e| e.into_pref())
        .unwrap_or(config.default_execution_provider);

    let mgr = ModelManager::new(models_dir)?;
    let engine_opt = open_embedding_engine(&mgr, kind, ep, &config.model_ep_overrides, false).ok();
    let (index_opt, qvec_opt, min_sem) = if let Some(ref eng) = engine_opt {
        let desc = eng.descriptor();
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
        let idx = store.load_vector_index(&desc.id.0, &desc.revision_tag.0, mrl_dim)?;
        let qv = eng.embed_text(query)?;
        // Rank all indexed items from most to least relevant with no hard cutoff.
        (Some(idx), Some(qv), f32::NEG_INFINITY)
    } else {
        (None, None, f32::NEG_INFINITY)
    };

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

    let hits = store.hybrid_search_rrf(
        query,
        index_opt.as_ref(),
        qvec_opt.as_deref(),
        min_sem,
        &filters,
        limit,
    )?;

    if json {
        println!("{}", serde_json::to_string_pretty(&hits)?);
    } else if hits.is_empty() {
        println!("No hybrid search matches for \"{query}\".");
    } else {
        for h in hits {
            let mut tags = Vec::new();
            if let Some(s) = h.semantic_score {
                tags.push(format!("sem={s:.3}"));
            }
            if h.ocr_match {
                tags.push("ocr".into());
            }
            if h.metadata_match {
                tags.push("meta".into());
            }
            println!(
                "  {:.5}  [{}]  #{}  {}",
                h.rrf_score,
                tags.join(","),
                h.asset.id,
                h.asset.path.display()
            );
        }
    }
    Ok(())
}

pub fn handle_handover_test(url: String, secret: String, hmac: bool) -> Result<()> {
    let cfg = HandoverConfig {
        enabled: true,
        server_url: url,
        local_url: None,
        access_secret: secret,
        auth_mode: if hmac {
            HandoverAuthMode::Hmac
        } else {
            HandoverAuthMode::Bearer
        },
        ..Default::default()
    };
    let client = HandoverClient::new(cfg)?;
    if client.is_plain_http() {
        eprintln!("warning: Handover URL uses unencrypted http://");
    }
    let health = client.test_connection()?;
    println!("Handover OK: status={:?} engines={:?}", health.status, health.engines);
    Ok(())
}
