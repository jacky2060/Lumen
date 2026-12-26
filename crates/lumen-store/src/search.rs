use crate::db::LumenStore;
use crate::vector::VectorIndex;
use chrono::Utc;
use lumen_core::{Asset, AssetId, AssetKind, LumenError, Result};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const RRF_K: f32 = 60.0;

#[derive(Debug, Clone, Default)]
pub struct SearchFilters {
    pub kind: Option<AssetKind>,
    pub favorites_only: bool,
    pub has_text_only: bool,
    pub min_captured_at: Option<i64>,
    pub max_captured_at: Option<i64>,
    pub camera_substr: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSearchHit {
    pub asset: Asset,
    pub rrf_score: f32,
    pub semantic_score: Option<f32>,
    pub ocr_match: bool,
    pub metadata_match: bool,
}

impl LumenStore {
    /// Stores OCR text + normalized line JSON for an asset and updates SQLite FTS5 via triggers.
    pub fn upsert_ocr_document(
        &self,
        asset_id: AssetId,
        revision_tag: &str,
        packs_used: &str,
        plain_text: &str,
        lines_json: &str,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.conn_ref()
            .execute(
                r#"
                INSERT INTO ocr_documents(asset_id, revision_tag, packs_used, plain_text, lines_json, indexed_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(asset_id) DO UPDATE SET
                    revision_tag = excluded.revision_tag,
                    packs_used = excluded.packs_used,
                    plain_text = excluded.plain_text,
                    lines_json = excluded.lines_json,
                    indexed_at = excluded.indexed_at
                "#,
                params![asset_id.0, revision_tag, packs_used, plain_text, lines_json, now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Searches OCR documents via SQLite FTS5 BM25 ranking.
    pub fn search_ocr_fts(&self, raw_query: &str, limit: usize) -> Result<Vec<AssetId>> {
        let Some(fts_query) = sanitize_fts_query(raw_query) else {
            return Ok(Vec::new());
        };
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT rowid FROM ocr_fts
                 WHERE ocr_fts MATCH ?1
                 ORDER BY bm25(ocr_fts)
                 LIMIT ?2",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![fts_query, limit as i64], |r| Ok(AssetId(r.get(0)?)))
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Matches filename, camera model, album name, or smart category name.
    pub fn search_metadata(&self, raw_query: &str, limit: usize) -> Result<Vec<AssetId>> {
        let needle = raw_query.trim();
        if needle.is_empty() {
            return Ok(Vec::new());
        }
        let like = format!("%{needle}%");
        let mut stmt = self
            .conn_ref()
            .prepare(
                r#"
                SELECT DISTINCT a.id
                FROM assets a
                LEFT JOIN album_assets aa ON aa.asset_id = a.id
                LEFT JOIN albums al ON al.id = aa.album_id
                LEFT JOIN asset_categories ac ON ac.asset_id = a.id
                LEFT JOIN categories c ON c.id = ac.category_id
                WHERE a.is_corrupt = 0 AND (
                    a.path LIKE ?1
                    OR a.camera_make LIKE ?1
                    OR a.camera_model LIKE ?1
                    OR al.name LIKE ?1
                    OR c.name LIKE ?1
                )
                LIMIT ?2
                "#,
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![like, limit as i64], |r| Ok(AssetId(r.get(0)?)))
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn has_ocr_text(&self, asset_id: AssetId) -> Result<bool> {
        let count: i64 = self
            .conn_ref()
            .query_row(
                "SELECT COUNT(*) FROM ocr_documents WHERE asset_id = ?1 AND LENGTH(TRIM(plain_text)) > 0",
                params![asset_id.0],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(count > 0)
    }

    /// Unified hybrid search fusing Semantic + OCR FTS5 + Metadata channels via Reciprocal Rank Fusion.
    pub fn hybrid_search_rrf(
        &self,
        raw_query: &str,
        vector_index: Option<&VectorIndex>,
        query_embedding: Option<&[f32]>,
        min_semantic_score: f32,
        filters: &SearchFilters,
        limit: usize,
    ) -> Result<Vec<HybridSearchHit>> {
        let pool = (limit * 4).max(100);
        let mut rrf: HashMap<AssetId, (f32, Option<f32>, bool, bool)> = HashMap::new();

        // Channel 1: Semantic embeddings (weight 1.0)
        if let (Some(idx), Some(qvec)) = (vector_index, query_embedding) {
            let sem_hits = idx.search(qvec, pool, min_semantic_score);
            for (rank, h) in sem_hits.into_iter().enumerate() {
                let entry = rrf.entry(h.asset_id).or_insert((0.0, None, false, false));
                entry.0 += 1.0 / (RRF_K + (rank + 1) as f32);
                entry.1 = Some(h.score);
            }
        }

        // Channel 2: OCR FTS5 (weight 1.15 — exact text hits are high signal)
        let ocr_hits = self.search_ocr_fts(raw_query, pool)?;
        for (rank, id) in ocr_hits.into_iter().enumerate() {
            let entry = rrf.entry(id).or_insert((0.0, None, false, false));
            entry.0 += 1.15 / (RRF_K + (rank + 1) as f32);
            entry.2 = true;
        }

        // Channel 3: Metadata / filename / album / category (weight 0.85)
        let meta_hits = self.search_metadata(raw_query, pool)?;
        for (rank, id) in meta_hits.into_iter().enumerate() {
            let entry = rrf.entry(id).or_insert((0.0, None, false, false));
            entry.0 += 0.85 / (RRF_K + (rank + 1) as f32);
            entry.3 = true;
        }

        let mut ranked: Vec<(AssetId, f32, Option<f32>, bool, bool)> = rrf
            .into_iter()
            .map(|(id, (score, sem, ocr, meta))| (id, score, sem, ocr, meta))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut out = Vec::with_capacity(limit);
        for (id, score, sem, ocr, meta) in ranked {
            if out.len() >= limit {
                break;
            }
            let Some(asset) = self.get_asset(id)? else {
                continue;
            };
            if !matches_filters(self, &asset, filters)? {
                continue;
            }
            out.push(HybridSearchHit {
                asset,
                rrf_score: score,
                semantic_score: sem,
                ocr_match: ocr,
                metadata_match: meta,
            });
        }
        Ok(out)
    }
}

fn matches_filters(store: &LumenStore, asset: &Asset, f: &SearchFilters) -> Result<bool> {
    if let Some(kind) = f.kind {
        if asset.kind != kind {
            return Ok(false);
        }
    }
    if f.favorites_only && !asset.is_favorite {
        return Ok(false);
    }
    if let Some(min_ts) = f.min_captured_at {
        if asset.captured_at.unwrap_or(0) < min_ts {
            return Ok(false);
        }
    }
    if let Some(max_ts) = f.max_captured_at {
        if asset.captured_at.unwrap_or(i64::MAX) > max_ts {
            return Ok(false);
        }
    }
    if let Some(cam) = &f.camera_substr {
        let needle = cam.to_ascii_lowercase();
        let make = asset.camera_make.as_deref().unwrap_or("").to_ascii_lowercase();
        let model = asset.camera_model.as_deref().unwrap_or("").to_ascii_lowercase();
        if !make.contains(&needle) && !model.contains(&needle) {
            return Ok(false);
        }
    }
    if f.has_text_only && !store.has_ocr_text(asset.id)? {
        return Ok(false);
    }
    Ok(true)
}

/// Converts arbitrary user text into a safe FTS5 prefix-AND query.
pub fn sanitize_fts_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"*", t.replace('"', "")))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" AND "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::AssetUpsert;
    use lumen_core::MediaMetadata;
    use lumen_ml_preprocess::l2_normalize;
    use std::path::PathBuf;

    #[test]
    fn ocr_fts5_and_rrf_hybrid_search() {
        let store = LumenStore::open_in_memory().unwrap();
        let a1 = store
            .upsert_asset(&AssetUpsert {
                path: PathBuf::from("/photos/receipt_coffee.jpg"),
                sha256: "h1".into(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 100,
                mtime_ms: 1,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();
        let a2 = store
            .upsert_asset(&AssetUpsert {
                path: PathBuf::from("/photos/beach_sunset.jpg"),
                sha256: "h2".into(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 100,
                mtime_ms: 1,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();

        // Store Cyrillic + English OCR text.
        store
            .upsert_ocr_document(a1, "ocr-v1", "primary,cyrillic", "Espresso Latte Привіт Київ", "[]")
            .unwrap();

        let hits_en = store.search_ocr_fts("espresso", 10).unwrap();
        assert_eq!(hits_en, vec![a1]);
        let hits_cyr = store.search_ocr_fts("Привіт", 10).unwrap();
        assert_eq!(hits_cyr, vec![a1]);

        let v1 = l2_normalize(&[1.0, 0.0, 0.0, 0.0]);
        let v2 = l2_normalize(&[0.9, 0.1, 0.0, 0.0]);
        store.upsert_embedding(a1, "test", "v1", &v1).unwrap();
        store.upsert_embedding(a2, "test", "v1", &v2).unwrap();
        let idx = store.load_vector_index("test", "v1", None).unwrap();

        // Query hits semantic + OCR + filename on a1, beating semantic-only a2.
        let fused = store
            .hybrid_search_rrf("coffee", Some(&idx), Some(&v2), 0.1, &SearchFilters::default(), 10)
            .unwrap();
        assert_eq!(fused[0].asset.id, a1);
        assert!(fused[0].metadata_match);

        let text_only = store
            .hybrid_search_rrf(
                "espresso",
                None,
                None,
                0.0,
                &SearchFilters {
                    has_text_only: true,
                    ..Default::default()
                },
                10,
            )
            .unwrap();
        assert_eq!(text_only.len(), 1);
        assert!(text_only[0].ocr_match);

        // Special FTS5 syntax characters must not trigger SQLite syntax errors.
        for tricky in ["\"hello*\"", "foo-bar", "OR NOT", "***", ""] {
            let _ = store
                .hybrid_search_rrf(tricky, None, None, 0.0, &SearchFilters::default(), 10)
                .unwrap();
        }
    }
}
