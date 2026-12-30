use crate::db::{row_to_asset, LumenStore};
use chrono::Utc;
use lumen_core::{Asset, AssetId, LumenError, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredCategory {
    pub id: String,
    pub name: String,
    pub prompt_terms: String,
    pub sensitivity: f32,
    pub is_custom: bool,
    pub asset_count: usize,
}

impl LumenStore {
    pub fn upsert_category(
        &self,
        id: Option<&str>,
        name: &str,
        prompt_terms: &str,
        sensitivity: f32,
        is_custom: bool,
    ) -> Result<StoredCategory> {
        let now = Utc::now().timestamp();
        let sens = sensitivity.clamp(0.0, 1.0);
        let cat_id = id
            .map(|s| s.to_string())
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        self.conn_ref()
            .execute(
                r#"
                INSERT INTO categories(id, name, prompt_terms, sensitivity, is_custom, created_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                ON CONFLICT(name) DO UPDATE SET
                    prompt_terms = excluded.prompt_terms,
                    sensitivity = excluded.sensitivity,
                    is_custom = excluded.is_custom
                "#,
                params![cat_id, name, prompt_terms, sens, i64::from(is_custom), now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let actual_id: String = self
            .conn_ref()
            .query_row(
                "SELECT id FROM categories WHERE name = ?1",
                params![name],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        Ok(StoredCategory {
            id: actual_id,
            name: name.to_string(),
            prompt_terms: prompt_terms.to_string(),
            sensitivity: sens,
            is_custom,
            asset_count: 0,
        })
    }

    pub fn update_category_sensitivity(&self, id_or_name: &str, sensitivity: f32) -> Result<bool> {
        let updated = self
            .conn_ref()
            .execute(
                "UPDATE categories SET sensitivity = ?1 WHERE id = ?2 OR name = ?2",
                params![sensitivity.clamp(0.0, 1.0), id_or_name],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(updated > 0)
    }

    pub fn delete_category(&self, id_or_name: &str) -> Result<bool> {
        let deleted = self
            .conn_ref()
            .execute(
                "DELETE FROM categories WHERE id = ?1 OR name = ?1",
                params![id_or_name],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(deleted > 0)
    }

    pub fn list_categories(&self) -> Result<Vec<StoredCategory>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT c.id, c.name, c.prompt_terms, c.sensitivity, c.is_custom, COUNT(ac.asset_id)
                 FROM categories c
                 LEFT JOIN asset_categories ac ON ac.category_id = c.id
                 GROUP BY c.id
                 ORDER BY c.is_custom DESC, c.name ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(StoredCategory {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    prompt_terms: r.get(2)?,
                    sensitivity: r.get::<_, f64>(3)? as f32,
                    is_custom: r.get::<_, i64>(4)? != 0,
                    asset_count: r.get::<_, i64>(5)? as usize,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Persists a user "Remove from category" exclusion so rescans never re-add this asset.
    pub fn exclude_asset_from_category(&self, id_or_name: &str, asset_id: AssetId) -> Result<()> {
        let category_id: String = self
            .conn_ref()
            .query_row(
                "SELECT id FROM categories WHERE id = ?1 OR name = ?1",
                params![id_or_name],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?
            .ok_or_else(|| LumenError::NotFound(format!("category '{id_or_name}'")))?;

        let now = Utc::now().timestamp();
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO category_exclusions(asset_id, category_id, excluded_at)
             VALUES (?1, ?2, ?3)",
            params![asset_id.0, category_id, now],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute(
            "DELETE FROM asset_categories WHERE asset_id = ?1 AND category_id = ?2",
            params![asset_id.0, category_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn category_exclusions(&self, category_id: &str) -> Result<HashSet<AssetId>> {
        let mut stmt = self
            .conn_ref()
            .prepare("SELECT asset_id FROM category_exclusions WHERE category_id = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![category_id], |r| Ok(AssetId(r.get(0)?)))
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<HashSet<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Replaces automatic assignments for `(category_id, model_id)` while preserving manual
    /// assignments and respecting `category_exclusions`.
    pub fn replace_category_scores(
        &self,
        category_id: &str,
        model_id: &str,
        scores: &[(AssetId, f32)],
    ) -> Result<usize> {
        let excluded = self.category_exclusions(category_id)?;
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute(
            "DELETE FROM asset_categories WHERE category_id = ?1 AND is_manual = 0",
            params![category_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut inserted = 0usize;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR IGNORE INTO asset_categories(asset_id, category_id, model_id, score, is_manual)
                     VALUES (?1, ?2, ?3, ?4, 0)",
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for &(asset_id, score) in scores {
                if excluded.contains(&asset_id) {
                    continue;
                }
                stmt.execute(params![asset_id.0, category_id, model_id, score])
                    .map_err(|e| LumenError::Database(e.to_string()))?;
                inserted += 1;
            }
        }
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(inserted)
    }

    /// Removes automatic category scores produced by `model_id`, preserving manual assignments
    /// and user exclusions.
    pub fn clear_auto_category_scores_for_model(&self, model_id: &str) -> Result<usize> {
        self.conn_ref()
            .execute(
                "DELETE FROM asset_categories WHERE model_id = ?1 AND is_manual = 0",
                params![model_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Removes all automatic category scores across all models, preserving manual assignments
    /// and user exclusions.
    pub fn clear_all_auto_category_scores(&self) -> Result<usize> {
        self.conn_ref()
            .execute("DELETE FROM asset_categories WHERE is_manual = 0", [])
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn list_category_assets(&self, id_or_name: &str) -> Result<Vec<(AssetId, f32)>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT ac.asset_id, ac.score
                 FROM asset_categories ac
                 JOIN categories c ON c.id = ac.category_id
                 WHERE c.id = ?1 OR c.name = ?1
                 ORDER BY ac.score DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![id_or_name], |r| {
                Ok((AssetId(r.get(0)?), r.get::<_, f64>(1)? as f32))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn list_category_assets_by_date(&self, id_or_name: &str) -> Result<Vec<Asset>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                        a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                        a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                        a.is_favorite, a.is_corrupt, a.last_error
                 FROM asset_categories ac
                 JOIN categories c ON c.id = ac.category_id
                 JOIN assets a ON a.id = ac.asset_id
                 WHERE c.id = ?1 OR c.name = ?1
                 ORDER BY COALESCE(a.captured_at, a.mtime_ms / 1000) DESC, a.id DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![id_or_name], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::AssetUpsert;
    use lumen_core::{AssetKind, MediaMetadata};
    use std::path::PathBuf;

    #[test]
    fn replace_category_scores_preserves_manual_and_exclusions() {
        let store = LumenStore::open_in_memory().unwrap();
        let mk = |p: &str, h: &str| AssetUpsert {
            path: PathBuf::from(p),
            sha256: h.into(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: 100,
            mtime_ms: 1,
            metadata: MediaMetadata::default(),
            is_corrupt: false,
            last_error: None,
        };
        let a_manual = store.upsert_asset(&mk("/c/manual.jpg", "cm1")).unwrap();
        let a_excl = store.upsert_asset(&mk("/c/excl.jpg", "cm2")).unwrap();
        let a_auto = store.upsert_asset(&mk("/c/auto.jpg", "cm3")).unwrap();

        let cat = store
            .upsert_category(None, "Pets", "cat, dog", 0.5, true)
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO asset_categories(asset_id, category_id, model_id, score, is_manual)
                 VALUES (?1, ?2, 'manual', 1.0, 1)",
                params![a_manual.0, cat.id],
            )
            .unwrap();
        store.exclude_asset_from_category(&cat.id, a_excl).unwrap();

        let inserted = store
            .replace_category_scores(
                &cat.id,
                "m1",
                &[(a_excl, 0.99), (a_auto, 0.80)],
            )
            .unwrap();
        assert_eq!(inserted, 1);

        let ids: HashSet<AssetId> = store
            .list_category_assets(&cat.id)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert!(ids.contains(&a_manual));
        assert!(ids.contains(&a_auto));
        assert!(!ids.contains(&a_excl));

        assert!(store
            .exclude_asset_from_category("nonexistent-category", a_auto)
            .is_err());
    }

    #[test]
    fn category_assets_sort_by_score_for_covers_and_by_date_for_listing() {
        let store = LumenStore::open_in_memory().unwrap();
        let mk = |p: &str, h: &str, captured_at: Option<i64>, mtime_ms: i64| AssetUpsert {
            path: PathBuf::from(p),
            sha256: h.into(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: 100,
            mtime_ms,
            metadata: MediaMetadata {
                captured_at,
                ..Default::default()
            },
            is_corrupt: false,
            last_error: None,
        };
        let older_best = store
            .upsert_asset(&mk("/c/old_best.jpg", "cs1", Some(1_000), 1_000_000))
            .unwrap();
        let mid_mtime = store
            .upsert_asset(&mk("/c/mid_mtime.jpg", "cs2", None, 2_000_000))
            .unwrap();
        let newest_low = store
            .upsert_asset(&mk("/c/new_low.jpg", "cs3", Some(3_000), 3_000_000))
            .unwrap();

        let cat = store
            .upsert_category(None, "Nature", "tree", 0.5, true)
            .unwrap();
        store
            .replace_category_scores(
                &cat.id,
                "m1",
                &[(older_best, 0.95), (mid_mtime, 0.70), (newest_low, 0.55)],
            )
            .unwrap();

        let by_score: Vec<AssetId> = store
            .list_category_assets(&cat.id)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(by_score, vec![older_best, mid_mtime, newest_low]);

        let by_date: Vec<AssetId> = store
            .list_category_assets_by_date(&cat.id)
            .unwrap()
            .into_iter()
            .map(|a| a.id)
            .collect();
        assert_eq!(by_date, vec![newest_low, mid_mtime, older_best]);
    }

    #[test]
    fn clear_auto_category_scores_preserves_manual_and_exclusions() {
        let store = LumenStore::open_in_memory().unwrap();
        let mk = |p: &str, h: &str| AssetUpsert {
            path: PathBuf::from(p),
            sha256: h.into(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: 100,
            mtime_ms: 1_000,
            metadata: MediaMetadata::default(),
            is_corrupt: false,
            last_error: None,
        };
        let a_m1 = store.upsert_asset(&mk("/c/m1.jpg", "cm1")).unwrap();
        let a_m2 = store.upsert_asset(&mk("/c/m2.jpg", "cm2")).unwrap();
        let a_man = store.upsert_asset(&mk("/c/man.jpg", "cman")).unwrap();
        let cat = store
            .upsert_category(None, "ClearCat", "clear", 0.5, true)
            .unwrap();
        store
            .replace_category_scores(&cat.id, "m1", &[(a_m1, 0.9)])
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO asset_categories(asset_id, category_id, model_id, score, is_manual)
                 VALUES (?1, ?2, 'm2', 0.8, 0)",
                params![a_m2.0, cat.id],
            )
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO asset_categories(asset_id, category_id, model_id, score, is_manual)
                 VALUES (?1, ?2, 'manual', 1.0, 1)",
                params![a_man.0, cat.id],
            )
            .unwrap();
        store.exclude_asset_from_category(&cat.id, a_m1).unwrap();

        assert_eq!(store.clear_auto_category_scores_for_model("m1").unwrap(), 0); // already excluded
        let by_model = store.clear_auto_category_scores_for_model("m2").unwrap();
        assert_eq!(by_model, 1);
        assert_eq!(
            store
                .list_category_assets(&cat.id)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec![a_man]
        );
        assert!(store.category_exclusions(&cat.id).unwrap().contains(&a_m1));

        store
            .conn_ref()
            .execute(
                "INSERT INTO asset_categories(asset_id, category_id, model_id, score, is_manual)
                 VALUES (?1, ?2, 'm3', 0.7, 0)",
                params![a_m2.0, cat.id],
            )
            .unwrap();
        assert_eq!(store.clear_all_auto_category_scores().unwrap(), 1);
        assert_eq!(
            store
                .list_category_assets(&cat.id)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec![a_man]
        );
    }
}
