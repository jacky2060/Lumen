use crate::db::LumenStore;
use chrono::Utc;
use lumen_core::{AssetId, LumenError, Result};
use lumen_ml_preprocess::{box_iou, dot_product, f16_bytes_to_f32, f32_to_f16_bytes, l2_normalize};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

const MERGE_MATCH_IOU: f32 = 0.50;
const MERGE_SUGGESTION_MIN_COHESION: f32 = 0.45;
const MERGE_SUGGESTION_MIN_COHESION_FACES: usize = 6;
const MERGE_SUGGESTION_MAX_PER_PERSON: usize = 3;

#[derive(Debug, Clone)]
pub struct MergeUndoPerson {
    pub id: String,
    pub display_name: Option<String>,
    pub is_hidden: bool,
    pub cover_face_id: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct MergeUndoSnapshot {
    pub involved_person_ids: Vec<String>,
    pub persons: Vec<MergeUndoPerson>,
    pub face_assignments: Vec<(i64, String)>,
    pub assertions: Vec<(i64, f32, f32, f32, f32, String, bool)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMergeSuggestion {
    pub first_id: String,
    pub second_id: String,
    pub similarity: f32,
}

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
        let mut stmt = tx
            .prepare("SELECT id FROM faces WHERE asset_id = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let old_face_ids: Vec<i64> = stmt
            .query_map(params![asset_id.0], |r| r.get(0))
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(stmt);
        for fid in old_face_ids {
            tx.execute(
                "UPDATE persons SET cover_face_id = NULL WHERE cover_face_id = ?1",
                params![fid],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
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

    /// Merges `src_id` into `dst_id` transactionally.
    pub fn merge_persons(&self, dst_id: &str, src_id: &str) -> Result<()> {
        let _ = self.merge_persons_batch(dst_id, &[src_id.to_string()], None)?;
        Ok(())
    }

    /// Atomically merges one or more `src_ids` into `dst_id` inside a single SQLite transaction:
    /// - Retracts pairwise & self `EXCLUDE` assertions between merged sides.
    /// - Carries remaining third-party assertions onto `dst_id`, resolving conflicts (`INCLUDE` wins
    ///   over `EXCLUDE` on the same face) and deduplicating exact rows.
    /// - Pins **both** `dst_faces` and `src_faces` with `INCLUDE(dst_id)` assertions so even
    ///   `[0.45, 0.50)` merge suggestions stay merged across `cluster_faces`.
    /// - Preserves `dst_name` (or first named `src`) unless `new_name` is explicitly provided.
    /// - Ensures `cover_face_id` points to a face belonging to the merged group.
    /// Returns the number of source groups actually merged.
    pub fn merge_persons_batch(
        &self,
        dst_id: &str,
        src_ids: &[String],
        new_name: Option<&str>,
    ) -> Result<usize> {
        let (merged, _) = self.merge_persons_batch_with_undo(dst_id, src_ids, new_name)?;
        Ok(merged)
    }

    pub fn merge_persons_batch_with_undo(
        &self,
        dst_id: &str,
        src_ids: &[String],
        new_name: Option<&str>,
    ) -> Result<(usize, Option<MergeUndoSnapshot>)> {
        let unique_srcs: Vec<&str> = {
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for s in src_ids {
                if s != dst_id && seen.insert(s.as_str()) {
                    out.push(s.as_str());
                }
            }
            out
        };
        if unique_srcs.is_empty() && new_name.is_none() {
            return Ok((0, None));
        }

        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let dst_meta: Option<(Option<String>, bool, Option<i64>)> = tx
            .query_row(
                "SELECT display_name, is_hidden, cover_face_id FROM persons WHERE id = ?1",
                params![dst_id],
                |r| Ok((r.get(0)?, r.get::<_, i64>(1)? != 0, r.get(2)?)),
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let Some((mut keep_name, dst_hidden, mut keep_cover)) = dst_meta else {
            return Err(LumenError::Database(format!("Target person not found: {dst_id}")));
        };

        let load_boxes = |pid: &str| -> Result<Vec<(i64, i64, f32, f32, f32, f32)>> {
            let mut stmt = tx
                .prepare("SELECT id, asset_id, left, top, right, bottom FROM faces WHERE person_id = ?1")
                .map_err(|e| LumenError::Database(e.to_string()))?;
            let rows = stmt
                .query_map(params![pid], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
                })
                .map_err(|e| LumenError::Database(e.to_string()))?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            Ok(rows)
        };

        let mut undo_persons: Vec<MergeUndoPerson> = vec![MergeUndoPerson {
            id: dst_id.to_string(),
            display_name: keep_name.clone(),
            is_hidden: dst_hidden,
            cover_face_id: keep_cover,
        }];
        let mut undo_face_assignments: Vec<(i64, String)> = Vec::new();
        let mut involved_ids: Vec<String> = vec![dst_id.to_string()];

        let mut all_valid_face_ids: HashSet<i64> = HashSet::new();
        let mut all_merged_boxes: Vec<(i64, f32, f32, f32, f32)> = Vec::new();
        let dst_faces = load_boxes(dst_id)?;
        for &(fid, aid, l, t, r, b) in &dst_faces {
            all_valid_face_ids.insert(fid);
            all_merged_boxes.push((aid, l, t, r, b));
            undo_face_assignments.push((fid, dst_id.to_string()));
        }

        let mut merged_count = 0usize;
        let mut actual_srcs: Vec<&str> = Vec::new();
        for &src_id in &unique_srcs {
            let src_meta: Option<(Option<String>, bool, Option<i64>)> = tx
                .query_row(
                    "SELECT display_name, is_hidden, cover_face_id FROM persons WHERE id = ?1",
                    params![src_id],
                    |r| Ok((r.get(0)?, r.get::<_, i64>(1)? != 0, r.get(2)?)),
                )
                .optional()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            let Some((src_name, src_hidden, src_cover)) = src_meta else {
                continue;
            };
            undo_persons.push(MergeUndoPerson {
                id: src_id.to_string(),
                display_name: src_name.clone(),
                is_hidden: src_hidden,
                cover_face_id: src_cover,
            });
            involved_ids.push(src_id.to_string());
            actual_srcs.push(src_id);
            merged_count += 1;
            if keep_name.is_none() {
                keep_name = src_name;
            }
            let src_faces = load_boxes(src_id)?;
            for &(fid, aid, l, t, r, b) in &src_faces {
                all_valid_face_ids.insert(fid);
                all_merged_boxes.push((aid, l, t, r, b));
                undo_face_assignments.push((fid, src_id.to_string()));
            }
            if keep_cover.is_none() || keep_cover.is_some_and(|cid| !all_valid_face_ids.contains(&cid)) {
                keep_cover = src_cover.filter(|cid| all_valid_face_ids.contains(cid));
            }
        }
        if keep_cover.is_some_and(|cid| !all_valid_face_ids.contains(&cid)) {
            keep_cover = all_valid_face_ids.iter().copied().min();
        }

        let mut undo_assertions: Vec<(i64, f32, f32, f32, f32, String, bool)> = Vec::new();
        if merged_count > 0 {
            let matches_any =
                |asset_id: i64, rect: (f32, f32, f32, f32), faces: &[(i64, f32, f32, f32, f32)]| {
                    faces.iter().any(|&(aid, l, t, r, b)| {
                        aid == asset_id && box_iou(rect, (l, t, r, b)) >= MERGE_MATCH_IOU
                    })
                };

            let src_set: HashSet<&str> = actual_srcs.iter().copied().collect();
            let mut stmt = tx
                .prepare(
                    "SELECT id, asset_id, left, top, right, bottom, person_id, include
                     FROM face_assertions",
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            let existing: Vec<(i64, i64, f32, f32, f32, f32, String, bool)> = stmt
                .query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get::<_, i64>(7)? != 0,
                    ))
                })
                .map_err(|e| LumenError::Database(e.to_string()))?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            drop(stmt);

            for &(_, asset_id, l, t, r, b, ref pid, include) in &existing {
                if pid == dst_id || src_set.contains(pid.as_str()) {
                    undo_assertions.push((asset_id, l, t, r, b, pid.clone(), include));
                }
            }

            let mut delete_ids: HashSet<i64> = HashSet::new();
            let mut dst_includes: Vec<(i64, f32, f32, f32, f32)> = Vec::new();
            let mut dst_keys: HashSet<(i64, u32, u32, u32, u32, bool)> = HashSet::new();
            let key_of = |asset_id: i64, l: f32, t: f32, r: f32, b: f32, include: bool| {
                (asset_id, l.to_bits(), t.to_bits(), r.to_bits(), b.to_bits(), include)
            };

            // Pass 1: retract pairwise/self EXCLUDE assertions and index existing dst INCLUDEs.
            for &(id, asset_id, l, t, r, b, ref pid, include) in &existing {
                if pid != dst_id && !src_set.contains(pid.as_str()) {
                    continue;
                }
                let rect = (l, t, r, b);
                if !include && matches_any(asset_id, rect, &all_merged_boxes) {
                    delete_ids.insert(id);
                    continue;
                }
                if pid == dst_id {
                    dst_keys.insert(key_of(asset_id, l, t, r, b, include));
                    if include {
                        dst_includes.push((asset_id, l, t, r, b));
                    }
                }
            }

            // Pass 2: collect incoming INCLUDEs from srcs for conflict resolution.
            for &(id, asset_id, l, t, r, b, ref pid, include) in &existing {
                if !delete_ids.contains(&id) && src_set.contains(pid.as_str()) && include {
                    dst_includes.push((asset_id, l, t, r, b));
                }
            }

            // Pass 3: drop any EXCLUDE conflicting with an INCLUDE on the same face.
            for &(id, asset_id, l, t, r, b, ref pid, include) in &existing {
                if (pid == dst_id || src_set.contains(pid.as_str()))
                    && !delete_ids.contains(&id)
                    && !include
                    && matches_any(asset_id, (l, t, r, b), &dst_includes)
                {
                    delete_ids.insert(id);
                }
            }

            for &id in &delete_ids {
                tx.execute("DELETE FROM face_assertions WHERE id = ?1", params![id])
                    .map_err(|e| LumenError::Database(e.to_string()))?;
            }

            // Carry remaining src assertions onto dst, deduplicating exact rows.
            for &(id, asset_id, l, t, r, b, ref pid, include) in &existing {
                if !src_set.contains(pid.as_str()) || delete_ids.contains(&id) {
                    continue;
                }
                let k = key_of(asset_id, l, t, r, b, include);
                if dst_keys.insert(k) {
                    tx.execute(
                        "UPDATE face_assertions SET person_id = ?1 WHERE id = ?2",
                        params![dst_id, id],
                    )
                    .map_err(|e| LumenError::Database(e.to_string()))?;
                } else {
                    tx.execute("DELETE FROM face_assertions WHERE id = ?1", params![id])
                        .map_err(|e| LumenError::Database(e.to_string()))?;
                }
            }

            // Pin BOTH dst and src faces as INCLUDE assertions so [0.45, 0.50) merges stay glued on recluster.
            for &(asset_id, l, t, r, b) in &all_merged_boxes {
                let k = key_of(asset_id, l, t, r, b, true);
                if dst_keys.insert(k) {
                    tx.execute(
                        "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1)",
                        params![asset_id, l, t, r, b, dst_id],
                    )
                    .map_err(|e| LumenError::Database(e.to_string()))?;
                }
            }

            for &src_id in &actual_srcs {
                tx.execute(
                    "UPDATE faces SET person_id = ?1 WHERE person_id = ?2",
                    params![dst_id, src_id],
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
                tx.execute("DELETE FROM persons WHERE id = ?1", params![src_id])
                    .map_err(|e| LumenError::Database(e.to_string()))?;
            }
        }

        if let Some(name) = new_name {
            let trimmed = name.trim();
            keep_name = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }

        tx.execute(
            "UPDATE persons SET display_name = ?1, cover_face_id = ?2 WHERE id = ?3",
            params![keep_name, keep_cover, dst_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        let undo = if merged_count > 0 {
            Some(MergeUndoSnapshot {
                involved_person_ids: involved_ids,
                persons: undo_persons,
                face_assignments: undo_face_assignments,
                assertions: undo_assertions,
            })
        } else {
            None
        };
        Ok((merged_count, undo))
    }

    /// Atomically reverts a previous `merge_persons_batch_with_undo` call.
    pub fn restore_merge_snapshot(&self, snap: &MergeUndoSnapshot) -> Result<()> {
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        for p in &snap.persons {
            tx.execute(
                "INSERT INTO persons(id, display_name, is_hidden, cover_face_id)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(id) DO UPDATE SET
                     display_name = excluded.display_name,
                     is_hidden = excluded.is_hidden,
                     cover_face_id = excluded.cover_face_id",
                params![p.id, p.display_name, i64::from(p.is_hidden), p.cover_face_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        for (fid, old_pid) in &snap.face_assignments {
            tx.execute(
                "UPDATE faces SET person_id = ?1 WHERE id = ?2",
                params![old_pid, fid],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        for pid in &snap.involved_person_ids {
            tx.execute(
                "DELETE FROM face_assertions WHERE person_id = ?1",
                params![pid],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        for &(aid, l, t, r, b, ref pid, include) in &snap.assertions {
            tx.execute(
                "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![aid, l, t, r, b, pid, i64::from(include)],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        }
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Removes faces on `asset_ids` from `person_id`, replacing matching `INCLUDE` assertions
    /// with `EXCLUDE(person_id)` so rescans never re-attach them to the wrong person.
    pub fn exclude_assets_from_person(&self, person_id: &str, asset_ids: &[i64]) -> Result<usize> {
        if asset_ids.is_empty() {
            return Ok(0);
        }
        let target_assets: HashSet<i64> = asset_ids.iter().copied().collect();
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut stmt = tx
            .prepare("SELECT id, asset_id, left, top, right, bottom FROM faces WHERE person_id = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let faces_to_remove: Vec<(i64, i64, f32, f32, f32, f32)> = stmt
            .query_map(params![person_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?
            .into_iter()
            .filter(|(_, aid, ..)| target_assets.contains(aid))
            .collect();
        drop(stmt);

        if faces_to_remove.is_empty() {
            return Ok(0);
        }

        let mut a_stmt = tx
            .prepare(
                "SELECT id, asset_id, left, top, right, bottom, include
                 FROM face_assertions WHERE person_id = ?1",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let existing_assertions: Vec<(i64, i64, f32, f32, f32, f32, bool)> = a_stmt
            .query_map(params![person_id], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get::<_, i64>(6)? != 0,
                ))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(a_stmt);

        let mut seen_excludes: HashSet<(i64, u32, u32, u32, u32)> = existing_assertions
            .iter()
            .filter(|(_, _, _, _, _, _, inc)| !*inc)
            .map(|&(_, aid, l, t, r, b, _)| (aid, l.to_bits(), t.to_bits(), r.to_bits(), b.to_bits()))
            .collect();

        for &(id, aid, l, t, r, b, inc) in &existing_assertions {
            if inc
                && faces_to_remove.iter().any(|&(_, fa, fl, ft, fr, fb)| {
                    fa == aid && box_iou((l, t, r, b), (fl, ft, fr, fb)) >= MERGE_MATCH_IOU
                })
            {
                tx.execute("DELETE FROM face_assertions WHERE id = ?1", params![id])
                    .map_err(|e| LumenError::Database(e.to_string()))?;
            }
        }

        for &(fid, aid, l, t, r, b) in &faces_to_remove {
            let k = (aid, l.to_bits(), t.to_bits(), r.to_bits(), b.to_bits());
            if seen_excludes.insert(k) {
                tx.execute(
                    "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
                    params![aid, l, t, r, b, person_id],
                )
                .map_err(|e| LumenError::Database(e.to_string()))?;
            }
            tx.execute("UPDATE faces SET person_id = NULL WHERE id = ?1", params![fid])
                .map_err(|e| LumenError::Database(e.to_string()))?;
        }

        tx.execute(
            "UPDATE persons SET cover_face_id = NULL
             WHERE id = ?1
               AND cover_face_id IS NOT NULL
               AND NOT EXISTS (
                   SELECT 1 FROM faces f
                   WHERE f.id = persons.cover_face_id AND f.person_id = persons.id
               )",
            params![person_id],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(faces_to_remove.len())
    }

    /// Writes bidirectional `EXCLUDE` assertions between two people so they won't auto-merge
    /// or resurface in merge suggestions.
    pub fn reject_person_pair(&self, first_id: &str, second_id: &str) -> Result<()> {
        if first_id == second_id {
            return Ok(());
        }
        let tx = self
            .conn_ref()
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        for pid in [first_id, second_id] {
            let exists: Option<i64> = tx
                .query_row("SELECT 1 FROM persons WHERE id = ?1", params![pid], |r| r.get(0))
                .optional()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            if exists.is_none() {
                return Err(LumenError::Database(format!("Person not found: {pid}")));
            }
        }
        let load_boxes = |pid: &str| -> Result<Vec<(i64, f32, f32, f32, f32)>> {
            let mut stmt = tx
                .prepare("SELECT asset_id, left, top, right, bottom FROM faces WHERE person_id = ?1")
                .map_err(|e| LumenError::Database(e.to_string()))?;
            let rows = stmt
                .query_map(params![pid], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })
                .map_err(|e| LumenError::Database(e.to_string()))?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            Ok(rows)
        };
        let first_faces = load_boxes(first_id)?;
        let second_faces = load_boxes(second_id)?;

        let mut stmt = tx
            .prepare(
                "SELECT asset_id, left, top, right, bottom, person_id
                 FROM face_assertions WHERE include = 0 AND (person_id = ?1 OR person_id = ?2)",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut seen: HashSet<(String, i64, u32, u32, u32, u32)> = stmt
            .query_map(params![first_id, second_id], |r| {
                let asset_id: i64 = r.get(0)?;
                let l: f32 = r.get(1)?;
                let t: f32 = r.get(2)?;
                let ri: f32 = r.get(3)?;
                let b: f32 = r.get(4)?;
                let pid: String = r.get(5)?;
                Ok((pid, asset_id, l.to_bits(), t.to_bits(), ri.to_bits(), b.to_bits()))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<HashSet<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(stmt);

        for (target_pid, boxes) in [(second_id, &first_faces), (first_id, &second_faces)] {
            for &(asset_id, l, t, r, b) in boxes {
                let k = (target_pid.to_string(), asset_id, l.to_bits(), t.to_bits(), r.to_bits(), b.to_bits());
                if seen.insert(k) {
                    tx.execute(
                        "INSERT INTO face_assertions(asset_id, left, top, right, bottom, person_id, include)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
                        params![asset_id, l, t, r, b, target_pid],
                    )
                    .map_err(|e| LumenError::Database(e.to_string()))?;
                }
            }
        }
        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Returns visible person pairs whose L2-normalized centroids are similar (`>= min_similarity`)
    /// and have not been rejected by `EXCLUDE` assertions.
    pub fn list_merge_suggestions(
        &self,
        min_similarity: f32,
        max_scanned: usize,
        max_results: usize,
    ) -> Result<Vec<StoredMergeSuggestion>> {
        let persons: Vec<StoredPerson> = self
            .list_persons()?
            .into_iter()
            .filter(|p| !p.is_hidden && p.face_count > 0)
            .collect();
        if persons.len() < 2 {
            return Ok(Vec::new());
        }

        let visible_ids: HashSet<&str> = persons.iter().map(|p| p.id.as_str()).collect();
        let all_faces = self.list_all_faces()?;
        let mut faces_by_person: HashMap<String, Vec<&StoredFace>> = HashMap::new();
        for f in &all_faces {
            if let Some(pid) = &f.person_id
                && visible_ids.contains(pid.as_str())
            {
                faces_by_person.entry(pid.clone()).or_default().push(f);
            }
        }

        let mut centroids: Vec<(&str, Vec<f32>)> = Vec::with_capacity(persons.len());
        for p in &persons {
            let Some(pfaces) = faces_by_person.get(&p.id) else {
                continue;
            };
            let Some(dim) = pfaces.first().map(|f| f.embedding.len()).filter(|&d| d > 0) else {
                continue;
            };
            let mut sum = vec![0.0f32; dim];
            let mut used = 0usize;
            for f in pfaces {
                if f.embedding.len() == dim {
                    for (acc, v) in sum.iter_mut().zip(&f.embedding) {
                        *acc += *v;
                    }
                    used += 1;
                }
            }
            if used > 0 {
                let centroid = l2_normalize(&sum);
                // Skip low-cohesion junk clusters so a broad hub never floods suggestions.
                if used >= MERGE_SUGGESTION_MIN_COHESION_FACES {
                    let mut sim_sum = 0.0f32;
                    let mut sim_cnt = 0usize;
                    for f in pfaces {
                        if f.embedding.len() == dim {
                            sim_sum += dot_product(&f.embedding, &centroid);
                            sim_cnt += 1;
                        }
                    }
                    let mean_cohesion = if sim_cnt > 0 {
                        sim_sum / sim_cnt as f32
                    } else {
                        0.0
                    };
                    if mean_cohesion < MERGE_SUGGESTION_MIN_COHESION {
                        continue;
                    }
                }
                centroids.push((p.id.as_str(), centroid));
            }
        }

        let mut candidates: Vec<(&str, &str, f32)> = Vec::new();
        for i in 0..centroids.len() {
            for j in (i + 1)..centroids.len() {
                if centroids[i].1.len() != centroids[j].1.len() {
                    continue;
                }
                let sim = dot_product(&centroids[i].1, &centroids[j].1);
                if sim >= min_similarity {
                    candidates.push((centroids[i].0, centroids[j].0, sim));
                }
            }
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2));

        let excludes: Vec<StoredFaceAssertion> = self
            .list_face_assertions()?
            .into_iter()
            .filter(|a| !a.include)
            .collect();
        let mut excludes_by_person: HashMap<&str, Vec<&StoredFaceAssertion>> = HashMap::new();
        for ex in &excludes {
            excludes_by_person.entry(ex.person_id.as_str()).or_default().push(ex);
        }

        let is_excluded_against = |target_pid: &str, other_faces: &[&StoredFace]| {
            excludes_by_person
                .get(target_pid)
                .map(|list| {
                    list.iter().any(|ex| {
                        other_faces.iter().any(|f| {
                            f.asset_id == ex.asset_id
                                && box_iou(
                                    (f.left, f.top, f.right, f.bottom),
                                    (ex.left, ex.top, ex.right, ex.bottom),
                                ) >= MERGE_MATCH_IOU
                        })
                    })
                })
                .unwrap_or(false)
        };

        let mut out = Vec::new();
        let mut per_person: HashMap<&str, usize> = HashMap::new();
        let scan_budget = max_scanned.max(max_results);
        let mut scanned = 0usize;
        for (a_id, b_id, sim) in candidates {
            if per_person.get(a_id).copied().unwrap_or(0) >= MERGE_SUGGESTION_MAX_PER_PERSON
                || per_person.get(b_id).copied().unwrap_or(0) >= MERGE_SUGGESTION_MAX_PER_PERSON
            {
                continue;
            }
            let faces_a = faces_by_person.get(a_id).map(Vec::as_slice).unwrap_or(&[]);
            let faces_b = faces_by_person.get(b_id).map(Vec::as_slice).unwrap_or(&[]);
            if is_excluded_against(a_id, faces_b) || is_excluded_against(b_id, faces_a) {
                continue;
            }
            scanned += 1;
            *per_person.entry(a_id).or_insert(0) += 1;
            *per_person.entry(b_id).or_insert(0) += 1;
            out.push(StoredMergeSuggestion {
                first_id: a_id.to_string(),
                second_id: b_id.to_string(),
                similarity: sim,
            });
            if out.len() >= max_results || scanned >= scan_budget {
                break;
            }
        }
        Ok(out)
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

        // Reset stale cover_face_id pointers that no longer belong to the person.
        tx.execute(
            "UPDATE persons SET cover_face_id = NULL
             WHERE cover_face_id IS NOT NULL
               AND NOT EXISTS (
                   SELECT 1 FROM faces f
                   WHERE f.id = persons.cover_face_id AND f.person_id = persons.id
               )",
            [],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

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

    #[test]
    fn merge_persons_retracts_pairwise_excludes_dedups_and_preserves_metadata() {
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
        let a1 = store.upsert_asset(&make("/tmp/m1.jpg", "hm1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/m2.jpg", "hm2")).unwrap();
        let a3 = store.upsert_asset(&make("/tmp/m3.jpg", "hm3")).unwrap();

        store.create_person("p-dst", None).unwrap();
        store.create_person("p-src", Some("Alice")).unwrap();
        let f_dst = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0]).unwrap();
        let f_src = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.9, 0.1]).unwrap();
        store.apply_face_clusters(&[("p-dst".into(), vec![f_dst]), ("p-src".into(), vec![f_src])], &[], &[]).unwrap();

        // Pairwise rejection between src and dst + shared third-party exclusion against a3.
        store.reject_person_pair("p-dst", "p-src").unwrap();
        store.add_face_assertion(a3, (0.2, 0.2, 0.5, 0.5), "p-dst", false).unwrap();
        store.add_face_assertion(a3, (0.2, 0.2, 0.5, 0.5), "p-src", false).unwrap();

        store.merge_persons("p-dst", "p-src").unwrap();

        let persons = store.list_persons().unwrap();
        assert_eq!(persons.len(), 1);
        assert_eq!(persons[0].id, "p-dst");
        assert_eq!(persons[0].display_name.as_deref(), Some("Alice"));
        assert_eq!(persons[0].face_count, 2);

        let assertions = store.list_face_assertions().unwrap();
        // Pairwise EXCLUDEs retracted, shared third-party EXCLUDE deduplicated to 1, moved face pinned as INCLUDE.
        assert_eq!(assertions.iter().filter(|a| !a.include && a.asset_id == a3).count(), 1);
        assert_eq!(assertions.iter().filter(|a| !a.include && (a.asset_id == a1 || a.asset_id == a2)).count(), 0);
        assert_eq!(assertions.iter().filter(|a| a.include && a.asset_id == a2 && a.person_id == "p-dst").count(), 1);
    }

    #[test]
    fn list_merge_suggestions_respects_threshold_and_rejections() {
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
        let a1 = store.upsert_asset(&make("/tmp/s1.jpg", "hs1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/s2.jpg", "hs2")).unwrap();
        let a3 = store.upsert_asset(&make("/tmp/s3.jpg", "hs3")).unwrap();

        store.create_person("p-a", Some("Ana")).unwrap();
        store.create_person("p-b", None).unwrap();
        store.create_person("p-c", None).unwrap();
        // cos(a, b) = 0.48 (in [0.45, 0.50)), c is orthogonal to both a and b.
        let f_a = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0, 0.0]).unwrap();
        let f_b = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.48, 0.8772685, 0.0]).unwrap();
        let f_c = store.insert_face(a3, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.0, 0.0, 1.0]).unwrap();
        store
            .apply_face_clusters(
                &[
                    ("p-a".into(), vec![f_a]),
                    ("p-b".into(), vec![f_b]),
                    ("p-c".into(), vec![f_c]),
                ],
                &[],
                &[],
            )
            .unwrap();

        let sug = store.list_merge_suggestions(0.45, 50, 20).unwrap();
        assert_eq!(sug.len(), 1);
        assert_eq!(sug[0].first_id, "p-a");
        assert_eq!(sug[0].second_id, "p-b");

        store.reject_person_pair("p-a", "p-b").unwrap();
        assert!(store.list_merge_suggestions(0.45, 50, 20).unwrap().is_empty());
    }

    #[test]
    fn merge_persons_batch_pins_both_sides_and_resolves_conflicts() {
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
        let a1 = store.upsert_asset(&make("/tmp/b1.jpg", "hb1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/b2.jpg", "hb2")).unwrap();
        let a3 = store.upsert_asset(&make("/tmp/b3.jpg", "hb3")).unwrap();
        let a4 = store.upsert_asset(&make("/tmp/b4.jpg", "hb4")).unwrap();

        store.create_person("p-dst", Some("Alice")).unwrap();
        store.create_person("p-s1", None).unwrap();
        store.create_person("p-s2", Some("Other")).unwrap();
        let f1 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0, 0.0]).unwrap();
        let f2 = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.48, 0.8772685, 0.0]).unwrap();
        let f3 = store.insert_face(a3, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.47, 0.0, 0.8826664]).unwrap();
        store
            .apply_face_clusters(
                &[
                    ("p-dst".into(), vec![f1]),
                    ("p-s1".into(), vec![f2]),
                    ("p-s2".into(), vec![f3]),
                ],
                &[],
                &[],
            )
            .unwrap();

        // Conflicting assertion on a4: p-dst INCLUDE vs p-s1 EXCLUDE -> INCLUDE must win.
        store.add_face_assertion(a4, (0.1, 0.1, 0.5, 0.5), "p-dst", true).unwrap();
        store.add_face_assertion(a4, (0.1, 0.1, 0.5, 0.5), "p-s1", false).unwrap();

        // Passing new_name = None must preserve dst's existing name "Alice".
        let merged = store
            .merge_persons_batch("p-dst", &["p-s1".into(), "p-s2".into()], None)
            .unwrap();
        assert_eq!(merged, 2);

        let persons = store.list_persons().unwrap();
        assert_eq!(persons.len(), 1);
        assert_eq!(persons[0].id, "p-dst");
        assert_eq!(persons[0].display_name.as_deref(), Some("Alice"));
        assert_eq!(persons[0].face_count, 3);

        let assertions = store.list_face_assertions().unwrap();
        // Both dst (a1) and src (a2, a3) faces pinned with INCLUDE(p-dst) so [0.45, 0.50) stays merged.
        for aid in [a1, a2, a3] {
            assert_eq!(
                assertions
                    .iter()
                    .filter(|a| a.include && a.asset_id == aid && a.person_id == "p-dst")
                    .count(),
                1
            );
        }
        // On a4, conflicting EXCLUDE was dropped in favor of INCLUDE.
        assert_eq!(assertions.iter().filter(|a| a.asset_id == a4 && a.include).count(), 1);
        assert_eq!(assertions.iter().filter(|a| a.asset_id == a4 && !a.include).count(), 0);
        // Rejecting a missing person must error cleanly instead of raw FK failure.
        assert!(store.reject_person_pair("p-dst", "p-nonexistent").is_err());
    }

    #[test]
    fn list_merge_suggestions_skips_rejected_candidates_before_capping() {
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
        let a1 = store.upsert_asset(&make("/tmp/r1.jpg", "hr1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/r2.jpg", "hr2")).unwrap();
        let a3 = store.upsert_asset(&make("/tmp/r3.jpg", "hr3")).unwrap();

        store.create_person("p-1", None).unwrap();
        store.create_person("p-2", None).unwrap();
        store.create_person("p-3", None).unwrap();
        let f1 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0, 0.0]).unwrap();
        let f2 = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.99, 0.14106736, 0.0]).unwrap();
        let f3 = store.insert_face(a3, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.50, 0.0, 0.8660254]).unwrap();
        store
            .apply_face_clusters(
                &[
                    ("p-1".into(), vec![f1]),
                    ("p-2".into(), vec![f2]),
                    ("p-3".into(), vec![f3]),
                ],
                &[],
                &[],
            )
            .unwrap();

        // Top pair (p-1, p-2) is rejected; with max_results=1 we must still receive (p-1, p-3).
        store.reject_person_pair("p-1", "p-2").unwrap();
        let sug = store.list_merge_suggestions(0.45, 5, 1).unwrap();
        assert_eq!(sug.len(), 1);
        assert_eq!(sug[0].first_id, "p-1");
        assert_eq!(sug[0].second_id, "p-3");
    }

    #[test]
    fn face_cover_cleanup_hidden_filter_and_merge_edge_cases() {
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
        let a1 = store.upsert_asset(&make("/tmp/e1.jpg", "he1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/e2.jpg", "he2")).unwrap();

        store.create_person("p-vis", Some("Vis")).unwrap();
        store.create_person("p-hid", Some("Hid")).unwrap();
        let f1 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0]).unwrap();
        let f2 = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.99, 0.141]).unwrap();
        store
            .apply_face_clusters(
                &[("p-vis".into(), vec![f1]), ("p-hid".into(), vec![f2])],
                &[],
                &[],
            )
            .unwrap();

        // Hidden person must not appear in merge suggestions.
        store.set_person_hidden("p-hid", true).unwrap();
        assert!(store.list_merge_suggestions(0.45, 50, 20).unwrap().is_empty());

        // replace_faces_for_asset must clear dangling cover_face_id pointers.
        store.replace_faces_for_asset(a1, "face-v1", &[]).unwrap();
        let cover_after: Option<i64> = store
            .conn_ref()
            .query_row("SELECT cover_face_id FROM persons WHERE id = 'p-vis'", [], |r| r.get(0))
            .unwrap();
        assert!(cover_after.is_none());

        // apply_face_clusters resets cover_face_id when the face moves to another person.
        let f3 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0]).unwrap();
        store.apply_face_clusters(&[("p-vis".into(), vec![f3])], &[], &[]).unwrap();
        store.apply_face_clusters(&[("p-hid".into(), vec![f3, f2])], &[], &[]).unwrap();
        let stale_cover: Option<i64> = store
            .conn_ref()
            .query_row("SELECT cover_face_id FROM persons WHERE id = 'p-vis'", [], |r| r.get(0))
            .unwrap();
        assert!(stale_cover.is_none());

        // merge_persons_batch edge cases: missing dst_id errors; self/dup src_ids ignored; whitespace name clears.
        assert!(store.merge_persons_batch("p-missing", &["p-hid".into()], None).is_err());
        let renamed_only = store
            .merge_persons_batch("p-vis", &["p-vis".into()], Some("   "))
            .unwrap();
        assert_eq!(renamed_only, 0);
        let vis_name: Option<String> = store
            .conn_ref()
            .query_row("SELECT display_name FROM persons WHERE id = 'p-vis'", [], |r| r.get(0))
            .unwrap();
        assert!(vis_name.is_none());
    }

    #[test]
    fn list_merge_suggestions_skips_low_cohesion_and_caps_per_person() {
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

        // Create a 12-face chaotic blob with low internal cohesion (spread across 12 orthogonal dims
        // with a small bias on dim 0 so its centroid STILL points near dim 0 with sim ~0.57 >= 0.52,
        // while its internal cohesion stays ~0.35 < 0.45).
        store.create_person("p-blob", None).unwrap();
        let mut blob_fids = Vec::new();
        for i in 0..12usize {
            let a = store.upsert_asset(&make(&format!("/tmp/blob{i}.jpg"), &format!("hbl{i}"))).unwrap();
            let mut v = vec![0.0f32; 13];
            v[0] = 0.20;
            v[i + 1] = 1.0;
            let fid = store
                .insert_face(a, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &l2_normalize(&v))
                .unwrap();
            blob_fids.push(fid);
        }
        store
            .apply_face_clusters(&[("p-blob".into(), blob_fids)], &[], &[])
            .unwrap();

        // Create 5 coherent single-face people all aligned with dim 0 (hub cap test).
        let mut hub_assign = Vec::new();
        for i in 0..5usize {
            let pid = format!("p-h{i}");
            store.create_person(&pid, None).unwrap();
            let a = store.upsert_asset(&make(&format!("/tmp/h{i}.jpg"), &format!("hh{i}"))).unwrap();
            let mut v = vec![0.0f32; 13];
            v[0] = 1.0;
            let fid = store.insert_face(a, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &v).unwrap();
            hub_assign.push((pid, vec![fid]));
        }
        store.apply_face_clusters(&hub_assign, &[], &[]).unwrap();

        let sugs = store.list_merge_suggestions(0.52, 80, 20).unwrap();
        // Low-cohesion blob must be excluded completely.
        assert!(sugs.iter().all(|s| s.first_id != "p-blob" && s.second_id != "p-blob"));
        // Every remaining person may appear at most MERGE_SUGGESTION_MAX_PER_PERSON (3) times.
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for s in &sugs {
            *counts.entry(s.first_id.as_str()).or_insert(0) += 1;
            *counts.entry(s.second_id.as_str()).or_insert(0) += 1;
        }
        assert!(counts.values().all(|&c| c <= MERGE_SUGGESTION_MAX_PER_PERSON));
    }

    #[test]
    fn merge_undo_and_exclude_assets_from_person_roundtrip() {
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
        let a1 = store.upsert_asset(&make("/tmp/u1.jpg", "hu1")).unwrap();
        let a2 = store.upsert_asset(&make("/tmp/u2.jpg", "hu2")).unwrap();
        store.create_person("p-a", Some("Alice")).unwrap();
        store.create_person("p-b", Some("Bob")).unwrap();
        let f1 = store.insert_face(a1, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[1.0, 0.0]).unwrap();
        let f2 = store.insert_face(a2, "face-v1", 0.1, 0.1, 0.4, 0.4, 0.9, &[0.9, 0.4358]).unwrap();
        store
            .apply_face_clusters(&[("p-a".into(), vec![f1]), ("p-b".into(), vec![f2])], &[], &[])
            .unwrap();
        store.reject_person_pair("p-a", "p-b").unwrap();
        let orig_assertions = store.list_face_assertions().unwrap().len();

        let (merged, snap) = store
            .merge_persons_batch_with_undo("p-a", &["p-b".into()], Some("Renamed"))
            .unwrap();
        assert_eq!(merged, 1);
        assert_eq!(store.list_persons().unwrap().len(), 1);
        assert_eq!(store.list_persons().unwrap()[0].display_name.as_deref(), Some("Renamed"));

        // Undo restores both people, names, face assignments, and exact assertion count.
        store.restore_merge_snapshot(&snap.unwrap()).unwrap();
        let restored = store.list_persons().unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(
            restored.iter().find(|p| p.id == "p-a").unwrap().display_name.as_deref(),
            Some("Alice")
        );
        assert_eq!(
            restored.iter().find(|p| p.id == "p-b").unwrap().display_name.as_deref(),
            Some("Bob")
        );
        assert_eq!(store.list_face_assertions().unwrap().len(), orig_assertions);

        // Exclude asset a1 from p-a: unassigns f1, clears cover_face_id, writes EXCLUDE(p-a).
        store.add_face_assertion(a1, (0.1, 0.1, 0.4, 0.4), "p-a", true).unwrap();
        let removed = store.exclude_assets_from_person("p-a", &[a1.0]).unwrap();
        assert_eq!(removed, 1);
        assert!(store.list_person_assets("p-a").unwrap().is_empty());
        let a_cover: Option<i64> = store
            .conn_ref()
            .query_row("SELECT cover_face_id FROM persons WHERE id = 'p-a'", [], |r| r.get(0))
            .unwrap();
        assert!(a_cover.is_none());
        let assertions = store.list_face_assertions().unwrap();
        assert!(assertions.iter().any(|a| !a.include && a.asset_id == a1 && a.person_id == "p-a"));
        assert!(!assertions.iter().any(|a| a.include && a.asset_id == a1 && a.person_id == "p-a"));
    }
}
