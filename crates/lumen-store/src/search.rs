use crate::db::LumenStore;
use crate::vector::VectorIndex;
use chrono::Utc;
use lumen_core::{Asset, AssetId, AssetKind, LumenError, Result};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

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
        self.search_ocr_fts_filtered(raw_query, None, limit)
    }

    fn search_ocr_fts_filtered(
        &self,
        raw_query: &str,
        allowed: Option<&HashSet<AssetId>>,
        limit: usize,
    ) -> Result<Vec<AssetId>> {
        let Some(fts_query) = sanitize_fts_query(raw_query) else {
            return Ok(Vec::new());
        };
        let fetch_limit = if allowed.is_some() {
            usize::MAX as i64
        } else {
            limit as i64
        };
        let sql = if allowed.is_some() {
            "SELECT rowid FROM ocr_fts WHERE ocr_fts MATCH ?1 ORDER BY bm25(ocr_fts)"
        } else {
            "SELECT rowid FROM ocr_fts WHERE ocr_fts MATCH ?1 ORDER BY bm25(ocr_fts) LIMIT ?2"
        };
        let mut stmt = self
            .conn_ref()
            .prepare(sql)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let map_fn = |r: &rusqlite::Row<'_>| Ok(AssetId(r.get(0)?));
        let mut out = Vec::new();
        if allowed.is_some() {
            let rows = stmt
                .query_map(params![fts_query], map_fn)
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for row in rows {
                let id = row.map_err(|e| LumenError::Database(e.to_string()))?;
                if allowed.is_some_and(|set| set.contains(&id)) {
                    out.push(id);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        } else {
            let _ = fetch_limit;
            let rows = stmt
                .query_map(params![fts_query, limit as i64], map_fn)
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for row in rows {
                out.push(row.map_err(|e| LumenError::Database(e.to_string()))?);
            }
        }
        Ok(out)
    }

    /// Matches filename, camera model, album name, or smart category name (escaping SQL wildcards).
    pub fn search_metadata(&self, raw_query: &str, limit: usize) -> Result<Vec<AssetId>> {
        self.search_metadata_filtered(raw_query, None, limit)
    }

    fn search_metadata_filtered(
        &self,
        raw_query: &str,
        allowed: Option<&HashSet<AssetId>>,
        limit: usize,
    ) -> Result<Vec<AssetId>> {
        let needle = raw_query.trim();
        if needle.is_empty() {
            return Ok(Vec::new());
        }
        let like = format!("%{}%", escape_like(needle));
        let sql = if allowed.is_some() {
            r#"
            SELECT DISTINCT a.id
            FROM assets a
            LEFT JOIN album_assets aa ON aa.asset_id = a.id
            LEFT JOIN albums al ON al.id = aa.album_id
            LEFT JOIN asset_categories ac ON ac.asset_id = a.id
            LEFT JOIN categories c ON c.id = ac.category_id
            WHERE a.is_corrupt = 0 AND (
                a.path LIKE ?1 ESCAPE '\'
                OR a.camera_make LIKE ?1 ESCAPE '\'
                OR a.camera_model LIKE ?1 ESCAPE '\'
                OR al.name LIKE ?1 ESCAPE '\'
                OR c.name LIKE ?1 ESCAPE '\'
            )
            "#
        } else {
            r#"
            SELECT DISTINCT a.id
            FROM assets a
            LEFT JOIN album_assets aa ON aa.asset_id = a.id
            LEFT JOIN albums al ON al.id = aa.album_id
            LEFT JOIN asset_categories ac ON ac.asset_id = a.id
            LEFT JOIN categories c ON c.id = ac.category_id
            WHERE a.is_corrupt = 0 AND (
                a.path LIKE ?1 ESCAPE '\'
                OR a.camera_make LIKE ?1 ESCAPE '\'
                OR a.camera_model LIKE ?1 ESCAPE '\'
                OR al.name LIKE ?1 ESCAPE '\'
                OR c.name LIKE ?1 ESCAPE '\'
            )
            LIMIT ?2
            "#
        };
        let mut stmt = self
            .conn_ref()
            .prepare(sql)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let map_fn = |r: &rusqlite::Row<'_>| Ok(AssetId(r.get(0)?));
        let mut out = Vec::new();
        if let Some(set) = allowed {
            let rows = stmt
                .query_map(params![like], map_fn)
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for row in rows {
                let id = row.map_err(|e| LumenError::Database(e.to_string()))?;
                if set.contains(&id) {
                    out.push(id);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        } else {
            let rows = stmt
                .query_map(params![like, limit as i64], map_fn)
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for row in rows {
                out.push(row.map_err(|e| LumenError::Database(e.to_string()))?);
            }
        }
        Ok(out)
    }

    /// Returns `Some(set)` of asset IDs matching `filters` when any filter is active, or `None`
    /// when unfiltered (avoiding full table scans for the common unfiltered path).
    pub fn filtered_asset_id_set(&self, f: &SearchFilters) -> Result<Option<HashSet<AssetId>>> {
        if !filters_active(f) {
            return Ok(None);
        }
        let kind_str = f.kind.map(|k| k.as_str());
        let fav_int = i64::from(f.favorites_only);
        let has_text_int = i64::from(f.has_text_only);
        let cam_like = f
            .camera_substr
            .as_ref()
            .map(|c| format!("%{}%", escape_like(c.trim())));
        let mut stmt = self
            .conn_ref()
            .prepare(
                r#"
                SELECT a.id FROM assets a
                WHERE a.is_corrupt = 0
                  AND (?1 IS NULL OR a.kind = ?1)
                  AND (?2 = 0 OR a.is_favorite = 1)
                  AND (?3 IS NULL OR COALESCE(a.captured_at, 0) >= ?3)
                  AND (?4 IS NULL OR COALESCE(a.captured_at, 9223372036854775807) <= ?4)
                  AND (?5 IS NULL OR a.camera_make LIKE ?5 ESCAPE '\' OR a.camera_model LIKE ?5 ESCAPE '\')
                  AND (?6 = 0 OR EXISTS (
                      SELECT 1 FROM ocr_documents o
                      WHERE o.asset_id = a.id AND LENGTH(TRIM(o.plain_text)) > 0
                  ))
                "#,
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(
                params![
                    kind_str,
                    fav_int,
                    f.min_captured_at,
                    f.max_captured_at,
                    cam_like,
                    has_text_int
                ],
                |r| Ok(AssetId(r.get(0)?)),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut set = HashSet::new();
        for row in rows {
            set.insert(row.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(Some(set))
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

    /// Unified hybrid search fusing pre-filtered Semantic + OCR FTS5 + Metadata via RRF.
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
        let allowed = self.filtered_asset_id_set(filters)?;
        let sem_hits: Vec<(AssetId, f32)> = match (vector_index, query_embedding) {
            (Some(idx), Some(qvec)) => {
                if let Some(ref set) = allowed {
                    // Search broadly before applying selective filter set so valid matches
                    // ranked outside top `pool` are preserved.
                    idx.search(qvec, idx.len().max(pool), min_semantic_score)
                        .into_iter()
                        .filter(|h| set.contains(&h.asset_id))
                        .take(pool)
                        .map(|h| (h.asset_id, h.score))
                        .collect()
                } else {
                    idx.search(qvec, pool, min_semantic_score)
                        .into_iter()
                        .map(|h| (h.asset_id, h.score))
                        .collect()
                }
            }
            _ => Vec::new(),
        };
        self.fuse_hybrid_rrf_with_allowed(raw_query, sem_hits, allowed.as_ref(), filters, limit)
    }

    /// Fuses externally computed semantic hits (e.g. ColQwen3.5 MaxSim) with OCR FTS5 and
    /// Metadata channels using identical RRF weighting.
    pub fn fuse_hybrid_rrf(
        &self,
        raw_query: &str,
        sem_hits: Vec<(AssetId, f32)>,
        filters: &SearchFilters,
        limit: usize,
    ) -> Result<Vec<HybridSearchHit>> {
        let allowed = self.filtered_asset_id_set(filters)?;
        let pool = (limit * 4).max(100);
        let filtered_sem: Vec<(AssetId, f32)> = if let Some(ref set) = allowed {
            sem_hits
                .into_iter()
                .filter(|(id, _)| set.contains(id))
                .take(pool)
                .collect()
        } else {
            sem_hits.into_iter().take(pool).collect()
        };
        self.fuse_hybrid_rrf_with_allowed(raw_query, filtered_sem, allowed.as_ref(), filters, limit)
    }

    fn fuse_hybrid_rrf_with_allowed(
        &self,
        raw_query: &str,
        sem_hits: Vec<(AssetId, f32)>,
        allowed: Option<&HashSet<AssetId>>,
        _filters: &SearchFilters,
        limit: usize,
    ) -> Result<Vec<HybridSearchHit>> {
        let pool = (limit * 4).max(100);
        let mut rrf: HashMap<AssetId, (f32, Option<f32>, bool, bool)> = HashMap::new();

        // Channel 1: Semantic embeddings (weight 1.0)
        for (rank, (asset_id, score)) in sem_hits.into_iter().enumerate() {
            let entry = rrf.entry(asset_id).or_insert((0.0, None, false, false));
            entry.0 += 1.0 / (RRF_K + (rank + 1) as f32);
            entry.1 = Some(score);
        }

        // Channel 2: OCR FTS5 (weight 1.15 — exact text hits are high signal)
        let ocr_hits = self.search_ocr_fts_filtered(raw_query, allowed, pool)?;
        for (rank, id) in ocr_hits.into_iter().enumerate() {
            let entry = rrf.entry(id).or_insert((0.0, None, false, false));
            entry.0 += 1.15 / (RRF_K + (rank + 1) as f32);
            entry.2 = true;
        }

        // Channel 3: Metadata / filename / album / category (weight 0.85)
        let meta_hits = self.search_metadata_filtered(raw_query, allowed, pool)?;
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

fn filters_active(f: &SearchFilters) -> bool {
    f.kind.is_some()
        || f.favorites_only
        || f.has_text_only
        || f.min_captured_at.is_some()
        || f.max_captured_at.is_some()
        || f.camera_substr.as_ref().is_some_and(|s| !s.trim().is_empty())
}

/// Escapes SQL `LIKE` wildcard characters (`\`, `%`, `_`).
pub fn escape_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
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

    #[test]
    fn like_escaping_and_selective_prefilter_preserve_matches() {
        let store = LumenStore::open_in_memory().unwrap();
        let pct = store
            .upsert_asset(&AssetUpsert {
                path: PathBuf::from("/photos/sale_100%_final.jpg"),
                sha256: "hp".into(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 10,
                mtime_ms: 1,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();
        let plain = store
            .upsert_asset(&AssetUpsert {
                path: PathBuf::from("/photos/saleX1000Xfinal.jpg"),
                sha256: "hq".into(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 10,
                mtime_ms: 2,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();
        // Wildcard characters must be matched literally.
        assert_eq!(store.search_metadata("100%", 10).unwrap(), vec![pct]);
        assert_eq!(store.search_metadata("sale_", 10).unwrap(), vec![pct]);

        // Even with 150 higher-scoring non-favorites, filtering favorites_only must still find `pct`.
        store.set_favorite(pct, true).unwrap();
        let v_hi = l2_normalize(&[1.0, 0.0, 0.0, 0.0]);
        let v_lo = l2_normalize(&[0.5, 0.866, 0.0, 0.0]);
        store.upsert_embedding(pct, "t", "v1", &v_lo).unwrap();
        store.upsert_embedding(plain, "t", "v1", &v_hi).unwrap();
        for i in 0..150 {
            let id = store
                .upsert_asset(&AssetUpsert {
                    path: PathBuf::from(format!("/photos/filler_{i}.jpg")),
                    sha256: format!("hf{i}"),
                    kind: AssetKind::Image,
                    mime_type: "image/jpeg".into(),
                    size_bytes: 10,
                    mtime_ms: 10 + i,
                    metadata: MediaMetadata::default(),
                    is_corrupt: false,
                    last_error: None,
                })
                .unwrap();
            store.upsert_embedding(id, "t", "v1", &v_hi).unwrap();
        }
        let idx = store.load_vector_index("t", "v1", None).unwrap();
        let fav_hits = store
            .hybrid_search_rrf(
                "anything",
                Some(&idx),
                Some(&v_hi),
                0.0,
                &SearchFilters {
                    favorites_only: true,
                    ..Default::default()
                },
                10,
            )
            .unwrap();
        assert_eq!(fav_hits.len(), 1);
        assert_eq!(fav_hits[0].asset.id, pct);
    }
}
