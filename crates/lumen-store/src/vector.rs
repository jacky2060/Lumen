use crate::db::LumenStore;
use chrono::Utc;
use lumen_core::{Asset, AssetId, LumenError, Result};
use lumen_ml_preprocess::{
    dot_product, f16_bytes_to_f32, f32_to_f16_bytes, l2_normalize, truncate_and_normalize_mrl,
};
use rayon::prelude::*;
use rusqlite::params;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorSearchHit {
    pub asset_id: AssetId,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NearDuplicateGroup {
    pub assets: Vec<Asset>,
    pub min_pair_similarity: f32,
}

/// Contiguous in-memory embedding matrix loaded from SQLite `f16` blobs.
/// Supports RAM-only Matryoshka (MRL) truncation + re-L2-normalization for EmbeddingGemma 2.
pub struct VectorIndex {
    pub model_id: String,
    pub dim: usize,
    pub asset_ids: Vec<AssetId>,
    /// Flat row-major `[asset_ids.len() * dim]` L2-normalized floats.
    vectors: Vec<f32>,
}

impl VectorIndex {
    pub fn len(&self) -> usize {
        self.asset_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.asset_ids.is_empty()
    }

    /// Parallel cosine dot-product scan over all indexed vectors.
    /// If `mrl_dim` is set and smaller than `self.dim`, truncates and re-normalizes `query`
    /// (assuming the index itself was loaded at `mrl_dim`).
    pub fn search(&self, query: &[f32], limit: usize, min_score: f32) -> Vec<VectorSearchHit> {
        if self.asset_ids.is_empty() || query.is_empty() || limit == 0 {
            return Vec::new();
        }
        let q = if query.len() != self.dim {
            truncate_and_normalize_mrl(query, self.dim)
        } else {
            query.to_vec()
        };

        let dim = self.dim;
        let mut hits: Vec<VectorSearchHit> = self
            .asset_ids
            .par_iter()
            .enumerate()
            .filter_map(|(i, &asset_id)| {
                let slice = &self.vectors[i * dim..(i + 1) * dim];
                let score = dot_product(&q, slice);
                if score >= min_score {
                    Some(VectorSearchHit { asset_id, score })
                } else {
                    None
                }
            })
            .collect();

        hits.sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        hits
    }

    /// Scores every vector in the index against an unnormalized relative `target` direction,
    /// subtracting `confuser_lambda * max(dot(v, confuser))` when confusers are provided.
    /// Returns hits with `score >= min_score` sorted descending by `score`.
    pub fn score_with_confusers(
        &self,
        target: &[f32],
        confusers: &[Vec<f32>],
        confuser_lambda: f32,
        min_score: f32,
    ) -> Vec<VectorSearchHit> {
        if self.asset_ids.is_empty() || target.len() != self.dim || self.dim == 0 {
            return Vec::new();
        }
        let dim = self.dim;
        let mut hits: Vec<VectorSearchHit> = self
            .asset_ids
            .par_iter()
            .enumerate()
            .filter_map(|(i, &asset_id)| {
                let slice = &self.vectors[i * dim..(i + 1) * dim];
                let mut score = dot_product(target, slice);
                if !confusers.is_empty() && confuser_lambda != 0.0 {
                    let mut max_conf = f32::NEG_INFINITY;
                    for c in confusers {
                        if c.len() == dim {
                            let cs = dot_product(c, slice);
                            if cs > max_conf {
                                max_conf = cs;
                            }
                        }
                    }
                    if max_conf.is_finite() {
                        score -= confuser_lambda * max_conf;
                    }
                }
                if score >= min_score {
                    Some(VectorSearchHit { asset_id, score })
                } else {
                    None
                }
            })
            .collect();

        hits.sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits
    }

    /// Finds near-duplicate groups using cache-tiled upper-triangle pair discovery
    /// followed by strict complete-linkage (clique) clustering so dissimilar items
    /// can never chain transitively into mega-groups.
    /// Returns `(asset_ids, exact_min_all_pairs_similarity)` sorted by size desc, then sim desc.
    pub fn find_near_duplicate_ids(&self, threshold: f32) -> Vec<(Vec<AssetId>, f32)> {
        let n = self.asset_ids.len();
        if n < 2 || self.dim == 0 {
            return Vec::new();
        }
        let dim = self.dim;
        const TILE: usize = 16;

        // Parallel cache-tiled upper-triangle pair discovery:
        // keeps up to TILE query rows hot in L1 while streaming each candidate row once.
        let num_tiles = (n + TILE - 1) / TILE;
        let edges: Vec<(usize, usize, f32)> = (0..num_tiles)
            .into_par_iter()
            .flat_map(|tile_idx| {
                let i_start = tile_idx * TILE;
                let i_end = (i_start + TILE).min(n);
                let rows = i_end - i_start;
                let mut local = Vec::new();

                // Pairs inside the same tile (upper triangle).
                for i in i_start..i_end {
                    let vi = &self.vectors[i * dim..(i + 1) * dim];
                    for j in (i + 1)..i_end {
                        let vj = &self.vectors[j * dim..(j + 1) * dim];
                        let sim = dot_product(vi, vj);
                        if sim >= threshold {
                            local.push((i, j, sim));
                        }
                    }
                }

                // Pairs between this tile and all later rows `j >= i_end`.
                if i_end < n {
                    let mut acc = [0.0f32; TILE];
                    for j in i_end..n {
                        let vj = &self.vectors[j * dim..(j + 1) * dim];
                        for r in 0..rows {
                            let i = i_start + r;
                            let vi = &self.vectors[i * dim..(i + 1) * dim];
                            acc[r] = dot_product(vi, vj);
                        }
                        for r in 0..rows {
                            let sim = acc[r];
                            if sim >= threshold {
                                local.push((i_start + r, j, sim));
                            }
                        }
                    }
                }
                local
            })
            .collect();

        if edges.is_empty() {
            return Vec::new();
        }

        // Sort candidate edges descending by similarity so strongest pairs seed clusters first.
        let mut sorted_edges = edges;
        sorted_edges.sort_unstable_by(|a, b| {
            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Build sparse adjacency lookup only for nodes that have at least one edge >= threshold.
        let mut adj: std::collections::HashMap<usize, Vec<(usize, f32)>> =
            std::collections::HashMap::new();
        for &(i, j, sim) in &sorted_edges {
            adj.entry(i).or_default().push((j, sim));
            adj.entry(j).or_default().push((i, sim));
        }

        let mut assigned = vec![false; n];
        let mut groups: Vec<(Vec<AssetId>, f32)> = Vec::new();

        let edge_sim = |adj: &std::collections::HashMap<usize, Vec<(usize, f32)>>,
                        u: usize,
                        v: usize|
         -> Option<f32> {
            adj.get(&u)?
                .iter()
                .find(|&&(nbr, _)| nbr == v)
                .map(|&(_, s)| s)
        };

        for &(seed_i, seed_j, seed_sim) in &sorted_edges {
            if assigned[seed_i] || assigned[seed_j] {
                continue;
            }
            assigned[seed_i] = true;
            assigned[seed_j] = true;
            let mut members = vec![seed_i, seed_j];
            let mut min_sim = seed_sim;

            // Collect candidate neighbors connected to seed_i (already sorted desc by sim).
            if let Some(nbrs) = adj.get(&seed_i) {
                for &(cand, sim_i) in nbrs {
                    if assigned[cand] || sim_i < threshold {
                        continue;
                    }
                    // Strict clique check: `cand` must be >= threshold with EVERY member in group.
                    let mut all_ok = true;
                    let mut cand_min = sim_i;
                    for &m in &members[1..] {
                        match edge_sim(&adj, cand, m) {
                            Some(s) if s >= threshold => {
                                if s < cand_min {
                                    cand_min = s;
                                }
                            }
                            _ => {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if all_ok {
                        assigned[cand] = true;
                        members.push(cand);
                        if cand_min < min_sim {
                            min_sim = cand_min;
                        }
                    }
                }
            }

            let ids = members.into_iter().map(|idx| self.asset_ids[idx]).collect();
            groups.push((ids, min_sim));
        }

        groups.sort_unstable_by(|a, b| {
            b.0.len()
                .cmp(&a.0.len())
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        groups
    }
}

impl LumenStore {
    /// Persists an embedding as IEEE-754 `f16` bytes tagged with `model_id` and `revision_tag`.
    pub fn upsert_embedding(
        &self,
        asset_id: AssetId,
        model_id: &str,
        revision_tag: &str,
        vector: &[f32],
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        let blob = f32_to_f16_bytes(vector);
        self.conn_ref()
            .execute(
                r#"
                INSERT INTO embeddings(asset_id, model_id, revision_tag, dim, vector_f16, indexed_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(asset_id, model_id) DO UPDATE SET
                    revision_tag = excluded.revision_tag,
                    dim = excluded.dim,
                    vector_f16 = excluded.vector_f16,
                    indexed_at = excluded.indexed_at
                "#,
                params![asset_id.0, model_id, revision_tag, vector.len() as i64, blob, now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Returns asset IDs needing embedding for `(model_id, revision_tag)`.
    pub fn assets_needing_embedding(
        &self,
        model_id: &str,
        revision_tag: &str,
    ) -> Result<Vec<Asset>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                r#"
                SELECT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                       a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                       a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                       a.is_favorite, a.is_corrupt, a.last_error
                FROM assets a
                LEFT JOIN embeddings e
                  ON e.asset_id = a.id AND e.model_id = ?1 AND e.revision_tag = ?2
                WHERE a.is_corrupt = 0 AND e.asset_id IS NULL
                ORDER BY a.id ASC
                "#,
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let rows = stmt
            .query_map(params![model_id, revision_tag], crate::db::row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Returns `(indexed_count, total_non_corrupt_assets)` for `(model_id, revision_tag)`.
    pub fn embedding_coverage(&self, model_id: &str, revision_tag: &str) -> Result<(usize, usize)> {
        let total: i64 = self
            .conn_ref()
            .query_row(
                "SELECT COUNT(*) FROM assets WHERE is_corrupt = 0",
                [],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let indexed: i64 = self
            .conn_ref()
            .query_row(
                "SELECT COUNT(*) FROM embeddings e
                 JOIN assets a ON a.id = e.asset_id
                 WHERE a.is_corrupt = 0 AND e.model_id = ?1 AND e.revision_tag = ?2",
                params![model_id, revision_tag],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((indexed as usize, total as usize))
    }

    /// Deletes all stored dense embeddings for `model_id` and returns the number of removed rows.
    pub fn delete_embeddings_for_model(&self, model_id: &str) -> Result<usize> {
        self.conn_ref()
            .execute("DELETE FROM embeddings WHERE model_id = ?1", params![model_id])
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Deletes all stored dense embeddings across all models and returns the number of removed rows.
    pub fn delete_all_embeddings(&self) -> Result<usize> {
        self.conn_ref()
            .execute("DELETE FROM embeddings", [])
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Lightweight fingerprint `(row_count, max_indexed_at)` for invalidating cached near-dupe results.
    pub fn embedding_fingerprint(
        &self,
        model_id: &str,
        revision_tag: &str,
    ) -> Result<(usize, i64)> {
        let (cnt, max_ts): (i64, i64) = self
            .conn_ref()
            .query_row(
                "SELECT COUNT(*), COALESCE(MAX(indexed_at), 0)
                 FROM embeddings
                 WHERE model_id = ?1 AND revision_tag = ?2",
                params![model_id, revision_tag],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((cnt as usize, max_ts))
    }

    /// Loads embeddings for `model_id` into RAM, optionally truncating/renormalizing MRL dimensions.
    pub fn load_vector_index(
        &self,
        model_id: &str,
        revision_tag: &str,
        mrl_dim: Option<usize>,
    ) -> Result<VectorIndex> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT asset_id, dim, vector_f16 FROM embeddings
                 WHERE model_id = ?1 AND revision_tag = ?2
                 ORDER BY asset_id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let rows = stmt
            .query_map(params![model_id, revision_tag], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut asset_ids = Vec::new();
        let mut vectors = Vec::new();
        let mut effective_dim = 0usize;

        for row in rows {
            let (id, stored_dim, blob) = row.map_err(|e| LumenError::Database(e.to_string()))?;
            let decoded = f16_bytes_to_f32(&blob);
            if decoded.len() != stored_dim || stored_dim == 0 {
                continue;
            }
            let target_dim = mrl_dim.map(|m| m.min(stored_dim)).unwrap_or(stored_dim);
            if effective_dim == 0 {
                effective_dim = target_dim;
            } else if effective_dim != target_dim {
                // Skip mismatched-dimension rows safely.
                continue;
            }
            let vec_norm = if target_dim < stored_dim {
                truncate_and_normalize_mrl(&decoded, target_dim)
            } else {
                l2_normalize(&decoded)
            };
            asset_ids.push(AssetId(id));
            vectors.extend_from_slice(&vec_norm);
        }

        Ok(VectorIndex {
            model_id: model_id.to_string(),
            dim: effective_dim,
            asset_ids,
            vectors,
        })
    }

    pub fn resolve_near_duplicates(
        &self,
        index: &VectorIndex,
        threshold: f32,
    ) -> Result<Vec<NearDuplicateGroup>> {
        let groups = index.find_near_duplicate_ids(threshold);
        let mut out = Vec::with_capacity(groups.len());
        for (ids, min_sim) in groups {
            let mut assets = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(a) = self.get_asset(id)? {
                    assets.push(a);
                }
            }
            if assets.len() > 1 {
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
                out.push(NearDuplicateGroup {
                    assets,
                    min_pair_similarity: min_sim,
                });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::AssetUpsert;
    use lumen_core::{AssetKind, MediaMetadata};
    use lumen_ml_preprocess::l2_normalize;
    use std::path::PathBuf;

    fn upsert(store: &LumenStore, name: &str) -> AssetId {
        store
            .upsert_asset(&AssetUpsert {
                path: PathBuf::from(name),
                sha256: name.to_string(),
                kind: AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 1000,
                mtime_ms: 1,
                metadata: MediaMetadata::default(),
                is_corrupt: false,
                last_error: None,
            })
            .unwrap()
    }

    #[test]
    fn f16_vector_index_mrl_and_near_dupes() {
        let store = LumenStore::open_in_memory().unwrap();
        let a = upsert(&store, "/tmp/1.jpg");
        let b = upsert(&store, "/tmp/2.jpg");
        let c = upsert(&store, "/tmp/3.jpg");

        let mut va = vec![0.0f32; 768];
        va[0] = 1.0;
        va[1] = 0.05;
        let va = l2_normalize(&va);

        let mut vb = vec![0.0f32; 768];
        vb[0] = 1.0;
        vb[1] = 0.06;
        let vb = l2_normalize(&vb);

        let mut vc = vec![0.0f32; 768];
        vc[100] = 1.0;
        let vc = l2_normalize(&vc);

        store.upsert_embedding(a, "eg2-q4", "eg2-v1", &va).unwrap();
        store.upsert_embedding(b, "eg2-q4", "eg2-v1", &vb).unwrap();
        store.upsert_embedding(c, "eg2-q4", "eg2-v1", &vc).unwrap();

        // Revision change invalidates stale rows cleanly without deleting them.
        assert_eq!(store.assets_needing_embedding("eg2-q4", "eg2-v1").unwrap().len(), 0);
        assert_eq!(store.assets_needing_embedding("eg2-q4", "eg2-v2").unwrap().len(), 3);

        // Full 768-d search and RAM-only 256-d MRL search both work without re-indexing.
        let idx768 = store.load_vector_index("eg2-q4", "eg2-v1", None).unwrap();
        assert_eq!(idx768.dim, 768);
        let hits = idx768.search(&va, 2, 0.5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].asset_id, a);

        let idx256 = store.load_vector_index("eg2-q4", "eg2-v1", Some(256)).unwrap();
        assert_eq!(idx256.dim, 256);
        assert_eq!(idx256.search(&vc, 1, 0.5)[0].asset_id, c);

        let near = store.resolve_near_duplicates(&idx768, 0.95).unwrap();
        assert_eq!(near.len(), 1);
        assert_eq!(near[0].assets.len(), 2);
    }

    #[test]
    fn near_duplicates_reject_transitive_chains_and_span_tiles_cleanly() {
        let store = LumenStore::open_in_memory().unwrap();
        // Build a 3-node transitive chain: sim(a,b) >= 0.95, sim(b,c) >= 0.95, sim(a,c) < 0.95.
        let a = upsert(&store, "/tmp/chain_a.jpg");
        let b = upsert(&store, "/tmp/chain_b.jpg");
        let c = upsert(&store, "/tmp/chain_c.jpg");

        let mk_vec = |angle_deg: f32| {
            let rad = angle_deg.to_radians();
            let mut v = vec![0.0f32; 16];
            v[0] = rad.cos();
            v[1] = rad.sin();
            l2_normalize(&v)
        };
        // Adjacent angle 14 deg -> cos(14°) ≈ 0.970 >= 0.95
        // End-to-end 28 deg -> cos(28°) ≈ 0.883 < 0.95
        store.upsert_embedding(a, "m", "r", &mk_vec(0.0)).unwrap();
        store.upsert_embedding(b, "m", "r", &mk_vec(14.0)).unwrap();
        store.upsert_embedding(c, "m", "r", &mk_vec(28.0)).unwrap();

        let idx = store.load_vector_index("m", "r", None).unwrap();
        let groups = idx.find_near_duplicate_ids(0.95);
        assert_eq!(groups.len(), 1, "chain must not merge all 3 into one group");
        assert_eq!(groups[0].0.len(), 2);

        // Build a 40-vector index spanning multiple TILE=16 blocks with one true 3-way clique
        // placed across tile boundaries (indices 0, 17, 35).
        let store2 = LumenStore::open_in_memory().unwrap();
        let mut clique_ids = Vec::new();
        for i in 0..40usize {
            let id = upsert(&store2, &format!("/tmp/t_{i}.jpg"));
            let mut v = vec![0.0f32; 64];
            if i == 0 || i == 17 || i == 35 {
                v[0] = 1.0;
                v[1] = (i as f32) * 0.001;
                clique_ids.push(id);
            } else {
                v[1 + (i % 63)] = 1.0;
            }
            store2
                .upsert_embedding(id, "m", "r", &l2_normalize(&v))
                .unwrap();
        }
        let idx2 = store2.load_vector_index("m", "r", None).unwrap();
        let (cnt, max_ts) = store2.embedding_fingerprint("m", "r").unwrap();
        assert_eq!(cnt, 40);
        assert!(max_ts > 0);
        let g2 = idx2.find_near_duplicate_ids(0.985);
        assert_eq!(g2.len(), 1);
        assert_eq!(g2[0].0.len(), 3);
        for cid in clique_ids {
            assert!(g2[0].0.contains(&cid));
        }
        assert!(g2[0].1 >= 0.985);
    }

    #[test]
    fn score_with_confusers_penalizes_stronger_confuser() {
        let store = LumenStore::open_in_memory().unwrap();
        let clean = upsert(&store, "/tmp/clean.jpg");
        let mixed = upsert(&store, "/tmp/mixed.jpg");

        let mut v_clean = vec![0.0f32; 8];
        v_clean[0] = 1.0;
        let mut v_mixed = vec![0.0f32; 8];
        v_mixed[0] = 0.75;
        v_mixed[1] = 0.66;
        store
            .upsert_embedding(clean, "m", "r", &l2_normalize(&v_clean))
            .unwrap();
        store
            .upsert_embedding(mixed, "m", "r", &l2_normalize(&v_mixed))
            .unwrap();

        let idx = store.load_vector_index("m", "r", None).unwrap();
        let mut target = vec![0.0f32; 8];
        target[0] = 0.5;
        let mut confuser = vec![0.0f32; 8];
        confuser[1] = 1.0;

        let hits = idx.score_with_confusers(&target, &[confuser], 0.25, 0.30);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].asset_id, clean);
        assert!((hits[0].score - 0.5).abs() < 1e-3);
    }
}
