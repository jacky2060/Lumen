use crate::db::LumenStore;
use chrono::Utc;
use lumen_core::{AssetId, LumenError, Result};
use lumen_ml_preprocess::{f16_bytes_to_f32, f32_to_f16_bytes, l2_normalize};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredFace {
    pub id: i64,
    pub asset_id: AssetId,
    pub revision_tag: String,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub confidence: f32,
    pub embedding: Vec<f32>,
    pub person_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredPerson {
    pub id: String,
    pub display_name: Option<String>,
    pub is_hidden: bool,
    pub cover_face_id: Option<i64>,
    pub face_count: usize,
}

#[derive(Debug, Clone)]
pub struct PersonCover {
    pub face_id: i64,
    pub asset_sha256: String,
    pub asset_path: String,
    pub asset_orientation: Option<u32>,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredFaceAssertion {
    pub id: i64,
    pub asset_id: AssetId,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub person_id: String,
    pub include: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredFaceSuppression {
    pub id: i64,
    pub asset_id: AssetId,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl LumenStore {
    #[allow(clippy::too_many_arguments)]
    pub fn insert_face(
        &self,
        asset_id: AssetId,
        revision_tag: &str,
        left: f32,
        top: f32,
        right: f32,
        bottom: f32,
        confidence: f32,
        embedding: &[f32],
    ) -> Result<i64> {
        let blob = f32_to_f16_bytes(embedding);
        self.conn_ref()
            .execute(
                "INSERT INTO faces(asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![asset_id.0, revision_tag, left, top, right, bottom, confidence, blob],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(self.conn_ref().last_insert_rowid())
    }

    pub fn replace_faces_for_asset(
        &self,
        asset_id: AssetId,
        revision_tag: &str,
        faces: &[(f32, f32, f32, f32, f32, Vec<f32>)],
    ) -> Result<()> {
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute("DELETE FROM faces WHERE asset_id = ?1", params![asset_id.0])
            .map_err(|e| LumenError::Database(e.to_string()))?;
        for (l, t, r, b, conf, emb) in faces {
            let blob = f32_to_f16_bytes(emb);
            tx.execute(
                "INSERT INTO faces(asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![asset_id.0, revision_tag, l, t, r, b, conf, blob],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn list_all_faces(&self) -> Result<Vec<StoredFace>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT id, asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id
                 FROM faces ORDER BY id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                let blob: Vec<u8> = r.get(8)?;
                Ok(StoredFace {
                    id: r.get(0)?,
                    asset_id: AssetId(r.get(1)?),
                    revision_tag: r.get(2)?,
                    left: r.get(3)?,
                    top: r.get(4)?,
                    right: r.get(5)?,
                    bottom: r.get(6)?,
                    confidence: r.get(7)?,
                    embedding: l2_normalize(&f16_bytes_to_f32(&blob)),
                    person_id: r.get(9)?,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn list_persons(&self) -> Result<Vec<StoredPerson>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT p.id, p.display_name, p.is_hidden, p.cover_face_id, COUNT(f.id)
                 FROM persons p
                 LEFT JOIN faces f ON f.person_id = p.id
                 GROUP BY p.id
                 ORDER BY (p.display_name IS NOT NULL) DESC, COUNT(f.id) DESC, p.id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(StoredPerson {
                    id: r.get(0)?,
                    display_name: r.get(1)?,
                    is_hidden: r.get::<_, i64>(2)? != 0,
                    cover_face_id: r.get(3)?,
                    face_count: r.get::<_, i64>(4)? as usize,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn create_person(&self, id: &str, display_name: Option<&str>) -> Result<()> {
        self.conn_ref()
            .execute(
                "INSERT OR IGNORE INTO persons(id, display_name, is_hidden) VALUES (?1, ?2, 0)",
                params![id, display_name],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn rename_person(&self, person_id: &str, name: Option<&str>) -> Result<bool> {
        let changed = self
            .conn_ref()
            .execute(
                "UPDATE persons SET display_name = ?1 WHERE id = ?2",
                params![name, person_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(changed > 0)
    }

    pub fn set_person_hidden(&self, person_id: &str, hidden: bool) -> Result<bool> {
        let changed = self
            .conn_ref()
            .execute(
                "UPDATE persons SET is_hidden = ?1 WHERE id = ?2",
                params![i64::from(hidden), person_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(changed > 0)
    }

    /// Merges `src_id` into `dst_id`, pinning all faces via `INCLUDE` assertions so rescans preserve the merge.
    pub fn merge_persons(&self, dst_id: &str, src_id: &str) -> Result<()> {
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut stmt = tx
            .prepare("SELECT asset_id, left, top, right, bottom FROM faces WHERE person_id = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let src_faces: Vec<(i64, f32, f32, f32, f32)> = stmt
            .query_map(params![src_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(stmt);

        for (asset_id, l, t, r, b) in src_faces {
            tx.execute(
                "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1)",
                params![asset_id, l, t, r, b, dst_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        tx.execute(
            "UPDATE faces SET person_id = ?1 WHERE person_id = ?2",
            params![dst_id, src_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute("DELETE FROM persons WHERE id = ?1", params![src_id])
            .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Deletes a person and writes suppression boxes for all of its faces so they aren't re-grouped.
    pub fn delete_person_with_suppressions(&self, person_id: &str) -> Result<()> {
        let now = Utc::now().timestamp();
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut stmt = tx
            .prepare("SELECT asset_id, left, top, right, bottom FROM faces WHERE person_id = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let boxes: Vec<(i64, f32, f32, f32, f32)> = stmt
            .query_map(params![person_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(stmt);

        for (asset_id, l, t, r, b) in boxes {
            tx.execute(
                "INSERT INTO face_suppressions(asset_id, left, top, right, bottom, suppressed_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![asset_id, l, t, r, b, now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        tx.execute(
            "UPDATE faces SET person_id = NULL WHERE person_id = ?1",
            params![person_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.execute("DELETE FROM persons WHERE id = ?1", params![person_id])
            .map_err(|e| LumenError::Database(e.to_string()))?;
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn list_face_assertions(&self) -> Result<Vec<StoredFaceAssertion>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT id, asset_id, left, top, right, bottom, person_id, include
                 FROM face_assertions ORDER BY id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(StoredFaceAssertion {
                    id: r.get(0)?,
                    asset_id: AssetId(r.get(1)?),
                    left: r.get(2)?,
                    top: r.get(3)?,
                    right: r.get(4)?,
                    bottom: r.get(5)?,
                    person_id: r.get(6)?,
                    include: r.get::<_, i64>(7)? != 0,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn add_face_assertion(
        &self,
        asset_id: AssetId,
        rect: (f32, f32, f32, f32),
        person_id: &str,
        include: bool,
    ) -> Result<()> {
        self.conn_ref()
            .execute(
                "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![asset_id.0, rect.0, rect.1, rect.2, rect.3, person_id, i64::from(include)],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn list_face_suppressions(&self) -> Result<Vec<StoredFaceSuppression>> {
        let mut stmt = self
            .conn_ref()
            .prepare("SELECT id, asset_id, left, top, right, bottom FROM face_suppressions")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(StoredFaceSuppression {
                    id: r.get(0)?,
                    asset_id: AssetId(r.get(1)?),
                    left: r.get(2)?,
                    top: r.get(3)?,
                    right: r.get(4)?,
                    bottom: r.get(5)?,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Transactionally applies rebuilt person clusters (resolved, fresh, unassigned).
    pub fn apply_face_clusters(
        &self,
        resolved: &[(String, Vec<i64>)],
        fresh: &[Vec<i64>],
        unassigned: &[i64],
    ) -> Result<usize> {
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        for (pid, face_ids) in resolved {
            tx.execute(
                "INSERT OR IGNORE INTO persons(id, display_name, is_hidden) VALUES (?1, NULL, 0)",
                params![pid],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
            for &fid in face_ids {
                tx.execute(
                    "UPDATE faces SET person_id = ?1 WHERE id = ?2",
                    params![pid, fid],
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            }
            if let Some(&cover) = face_ids.first() {
                tx.execute(
                    "UPDATE persons SET cover_face_id = COALESCE(cover_face_id, ?1) WHERE id = ?2",
                    params![cover, pid],
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            }
        }

        let mut created = 0usize;
        for face_ids in fresh {
            if face_ids.is_empty() {
                continue;
            }
            let pid = format!("person-{}", Uuid::new_v4());
            tx.execute(
                "INSERT INTO persons(id, display_name, is_hidden, cover_face_id) VALUES (?1, NULL, 0, ?2)",
                params![pid, face_ids[0]],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
            for &fid in face_ids {
                tx.execute(
                    "UPDATE faces SET person_id = ?1 WHERE id = ?2",
                    params![pid, fid],
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            }
            created += 1;
        }

        for &fid in unassigned {
            tx.execute("UPDATE faces SET person_id = NULL WHERE id = ?1", params![fid])
                .map_err(|e| LumenError::Database(e.to_string()))?;
        }

        // Remove empty un-curated persons left over after merges/resizing.
        tx.execute(
            "DELETE FROM persons
             WHERE display_name IS NULL AND is_hidden = 0
               AND id NOT IN (SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)",
            [],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(created)
    }

    pub fn list_person_assets(&self, person_id: &str) -> Result<Vec<lumen_core::Asset>> {
        let mut stmt = self
            .conn_ref()
            .prepare(
                "SELECT DISTINCT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                        a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                        a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                        a.is_favorite, a.is_corrupt, a.last_error
                 FROM faces f
                 JOIN assets a ON a.id = f.asset_id
                 WHERE f.person_id = ?1
                 ORDER BY COALESCE(a.captured_at, a.mtime_ms / 1000) DESC, a.id DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![person_id], crate::db::row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Returns the cover face crop metadata for a person, preferring `persons.cover_face_id`
    /// and falling back to the highest-confidence face assigned to that person.
    pub fn get_person_cover(&self, person_id: &str) -> Result<Option<PersonCover>> {
        use rusqlite::OptionalExtension;
        let row = self
            .conn_ref()
            .query_row(
                "SELECT f.id, a.sha256, a.path, a.orientation, f.left, f.top, f.right, f.bottom
                 FROM persons p
                 JOIN faces f ON f.person_id = p.id
                 JOIN assets a ON a.id = f.asset_id
                 WHERE p.id = ?1
                 ORDER BY (f.id = p.cover_face_id) DESC, f.confidence DESC, f.id ASC
                 LIMIT 1",
                params![person_id],
                |r| {
                    Ok(PersonCover {
                        face_id: r.get(0)?,
                        asset_sha256: r.get(1)?,
                        asset_path: r.get(2)?,
                        asset_orientation: r.get::<_, Option<i64>>(3)?.map(|v| v as u32),
                        left: r.get(4)?,
                        top: r.get(5)?,
                        right: r.get(6)?,
                        bottom: r.get(7)?,
                    })
                },
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::AssetUpsert;
    use lumen_core::{AssetKind, MediaMetadata};
    use std::path::PathBuf;

    #[test]
    fn list_person_assets_returns_distinct_assets_newest_first() {
        let store = LumenStore::open_in_memory().unwrap();
        let make = |p: &str, h: &str, mtime: i64| AssetUpsert {
            path: PathBuf::from(p),
            sha256: h.into(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: 123,
            mtime_ms: mtime,
            metadata: MediaMetadata::default(),
            is_corrupt: false,
            last_error: None,
        };
        let a1 = store.upsert_asset(&make("/tmp/p1.jpg", "h1", 1_000_000)).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/p2.jpg", "h2", 2_000_000)).unwrap();
        store.create_person("p-alice", Some("Alice")).unwrap();
        let f1 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.3, 0.3, 0.9, &[1.0, 0.0]).unwrap();
        let f2 = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.3, 0.3, 0.9, &[1.0, 0.0]).unwrap();
        let f3 = store.insert_face(a2, "face-v1", 0.5, 0.1, 0.7, 0.3, 0.85, &[1.0, 0.0]).unwrap();
        store.apply_face_clusters(&[("p-alice".into(), vec![f1, f2, f3])], &[], &[]).unwrap();

        let assets = store.list_person_assets("p-alice").unwrap();
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].id, a2);
        assert_eq!(assets[1].id, a1);
    }

    #[test]
    fn get_person_cover_prefers_cover_face_id_then_highest_confidence() {
        let store = LumenStore::open_in_memory().unwrap();
        let make = |p: &str, h: &str| AssetUpsert {
            path: PathBuf::from(p),
            sha256: h.into(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: 100,
            mtime_ms: 1_000_000,
            metadata: MediaMetadata::default(),
            is_corrupt: false,
            last_error: None,
        };
        let a1 = store.upsert_asset(&make("/tmp/c1.jpg", "hc1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/c2.jpg", "hc2")).unwrap();
        store.create_person("p-bob", Some("Bob")).unwrap();
        let f_low = store.insert_face(a1, "face-v1", 0.1, 0.2, 0.4, 0.5, 0.75, &[1.0, 0.0]).unwrap();
        let f_high = store.insert_face(a2, "face-v1", 0.2, 0.2, 0.6, 0.6, 0.98, &[1.0, 0.0]).unwrap();
        store.apply_face_clusters(&[("p-bob".into(), vec![f_low, f_high])], &[], &[]).unwrap();

        // apply_face_clusters sets cover_face_id = COALESCE(cover_face_id, face_ids[0]) => f_low.
        let cover = store.get_person_cover("p-bob").unwrap().unwrap();
        assert_eq!(cover.face_id, f_low);
        assert_eq!(cover.asset_sha256, "hc1");

        // When cover_face_id is NULL, falls back to highest confidence (f_high).
        store
            .conn_ref()
            .execute("UPDATE persons SET cover_face_id = NULL WHERE id = 'p-bob'", [])
            .unwrap();
        let fallback = store.get_person_cover("p-bob").unwrap().unwrap();
        assert_eq!(fallback.face_id, f_high);
        assert_eq!(fallback.asset_sha256, "hc2");

        assert!(store.get_person_cover("p-missing").unwrap().is_none());
    }
}
