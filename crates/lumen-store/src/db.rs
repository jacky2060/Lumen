use crate::schema::migrate;
use chrono::Utc;
use lumen_core::{
    Album, AlbumId, Asset, AssetId, AssetKind, DuplicateGroup, LumenError, MediaMetadata, Result,
    ScanPhase, ScanStatus,
};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct AssetUpsert {
    pub path: PathBuf,
    pub sha256: String,
    pub kind: AssetKind,
    pub mime_type: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub metadata: MediaMetadata,
    pub is_corrupt: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FolderAlbum {
    pub dir_path: String,
    pub display_name: String,
    pub asset_count: usize,
    pub cover_asset: Asset,
    pub latest_ts: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LibraryStats {
    pub total_assets: usize,
    pub images: usize,
    pub videos: usize,
    pub favorites: usize,
    pub corrupt: usize,
    pub exact_duplicate_groups: usize,
    pub albums: usize,
    pub total_bytes: u64,
}

pub struct LumenStore {
    pub(crate) conn: Connection,
}

impl LumenStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| LumenError::io_path(parent, e))?;
        }
        let conn = Connection::open(path).map_err(|e| LumenError::Database(e.to_string()))?;
        migrate(&conn)?;
        Ok(Self { conn })
    }

    pub(crate) fn conn_ref(&self) -> &Connection {
        &self.conn
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().map_err(|e| LumenError::Database(e.to_string()))?;
        migrate(&conn)?;
        Ok(Self { conn })
    }

    /// Returns true if the path is unknown or its `(size_bytes, mtime_sec)` changed since last sync.
    /// Compares timestamps at whole-second precision so Android `MediaStore.DATE_MODIFIED`
    /// (`sec * 1000`) matches filesystem `mtime_ms` without spurious full rescans.
    pub fn needs_source_sync(&self, path: &Path, size_bytes: u64, mtime_ms: i64) -> Result<bool> {
        let path_str = path.to_string_lossy();
        let row: Option<(i64, i64)> = self
            .conn
            .query_row(
                "SELECT size_bytes, mtime_ms FROM assets WHERE path = ?1",
                params![path_str],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        match row {
            Some((prev_size, prev_mtime)) => {
                Ok(prev_size != size_bytes as i64 || (prev_mtime / 1000) != (mtime_ms / 1000))
            }
            None => Ok(true),
        }
    }

    /// Loads `path -> (size_bytes, mtime_sec)` for fast in-memory incremental sync checks.
    pub fn load_sync_fingerprints(
        &self,
    ) -> Result<std::collections::HashMap<String, (i64, i64)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, size_bytes, mtime_ms FROM assets")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)? / 1000,
                ))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = std::collections::HashMap::new();
        for r in rows {
            let (p, sz, mt_sec) = r.map_err(|e| LumenError::Database(e.to_string()))?;
            out.insert(p, (sz, mt_sec));
        }
        Ok(out)
    }

    pub fn upsert_asset(&self, input: &AssetUpsert) -> Result<AssetId> {
        let now = Utc::now().timestamp();
        let path_str = input.path.to_string_lossy();
        let m = &input.metadata;

        self.conn
            .execute(
                r#"
                INSERT INTO assets (
                    path, sha256, kind, mime_type, size_bytes, mtime_ms,
                    width, height, duration_ms, orientation, captured_at,
                    camera_make, camera_model, gps_lat, gps_lon,
                    is_corrupt, last_error, indexed_at
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15,
                    ?16, ?17, ?18
                )
                ON CONFLICT(path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    kind = excluded.kind,
                    mime_type = excluded.mime_type,
                    size_bytes = excluded.size_bytes,
                    mtime_ms = excluded.mtime_ms,
                    width = excluded.width,
                    height = excluded.height,
                    duration_ms = excluded.duration_ms,
                    orientation = excluded.orientation,
                    captured_at = excluded.captured_at,
                    camera_make = excluded.camera_make,
                    camera_model = excluded.camera_model,
                    gps_lat = excluded.gps_lat,
                    gps_lon = excluded.gps_lon,
                    is_corrupt = excluded.is_corrupt,
                    last_error = excluded.last_error,
                    indexed_at = excluded.indexed_at
                "#,
                params![
                    path_str,
                    input.sha256,
                    input.kind.as_str(),
                    input.mime_type,
                    input.size_bytes as i64,
                    input.mtime_ms,
                    m.width.map(|v| v as i64),
                    m.height.map(|v| v as i64),
                    m.duration_ms.map(|v| v as i64),
                    m.orientation.map(|v| v as i64),
                    m.captured_at,
                    m.camera_make,
                    m.camera_model,
                    m.gps_lat,
                    m.gps_lon,
                    i64::from(input.is_corrupt),
                    input.last_error,
                    now,
                ],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let id: i64 = self
            .conn
            .query_row(
                "SELECT id FROM assets WHERE path = ?1",
                params![path_str],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        Ok(AssetId(id))
    }

    /// Upserts a batch of assets inside a single SQLite transaction (orders of magnitude faster
    /// than individual autocommit writes during initial discovery).
    pub fn upsert_assets_batch(&self, items: &[AssetUpsert]) -> Result<(usize, usize)> {
        if items.is_empty() {
            return Ok((0, 0));
        }
        self.conn
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let now = Utc::now().timestamp();
        let mut synced = 0usize;
        let mut failed = 0usize;
        {
            let mut stmt = match self.conn.prepare_cached(
                r#"
                INSERT INTO assets (
                    path, sha256, kind, mime_type, size_bytes, mtime_ms,
                    width, height, duration_ms, orientation, captured_at,
                    camera_make, camera_model, gps_lat, gps_lon,
                    is_corrupt, last_error, indexed_at
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15,
                    ?16, ?17, ?18
                )
                ON CONFLICT(path) DO UPDATE SET
                    sha256 = CASE WHEN excluded.sha256 != '' THEN excluded.sha256
                                  WHEN assets.size_bytes = excluded.size_bytes AND assets.mtime_ms = excluded.mtime_ms THEN assets.sha256
                                  ELSE '' END,
                    kind = excluded.kind,
                    mime_type = excluded.mime_type,
                    size_bytes = excluded.size_bytes,
                    mtime_ms = excluded.mtime_ms,
                    width = COALESCE(excluded.width, assets.width),
                    height = COALESCE(excluded.height, assets.height),
                    duration_ms = COALESCE(excluded.duration_ms, assets.duration_ms),
                    orientation = COALESCE(excluded.orientation, assets.orientation),
                    captured_at = COALESCE(excluded.captured_at, assets.captured_at),
                    camera_make = COALESCE(excluded.camera_make, assets.camera_make),
                    camera_model = COALESCE(excluded.camera_model, assets.camera_model),
                    gps_lat = COALESCE(excluded.gps_lat, assets.gps_lat),
                    gps_lon = COALESCE(excluded.gps_lon, assets.gps_lon),
                    is_corrupt = excluded.is_corrupt,
                    last_error = excluded.last_error,
                    indexed_at = excluded.indexed_at
                "#,
            ) {
                Ok(s) => s,
                Err(e) => {
                    let _ = self.conn.execute_batch("ROLLBACK");
                    return Err(LumenError::Database(e.to_string()));
                }
            };

            for input in items {
                let path_str = input.path.to_string_lossy();
                let m = &input.metadata;
                match stmt.execute(params![
                    path_str,
                    input.sha256,
                    input.kind.as_str(),
                    input.mime_type,
                    input.size_bytes as i64,
                    input.mtime_ms,
                    m.width.map(|v| v as i64),
                    m.height.map(|v| v as i64),
                    m.duration_ms.map(|v| v as i64),
                    m.orientation.map(|v| v as i64),
                    m.captured_at,
                    m.camera_make,
                    m.camera_model,
                    m.gps_lat,
                    m.gps_lon,
                    i64::from(input.is_corrupt),
                    input.last_error,
                    now,
                ]) {
                    Ok(_) => synced += 1,
                    Err(e) => {
                        failed += 1;
                        let _ = e;
                    }
                }
            }
        }
        self.conn
            .execute_batch("COMMIT")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((synced, failed))
    }

    /// Returns non-corrupt assets whose full-file SHA-256 hash has not been computed yet.
    pub fn assets_needing_sha256(&self, limit: usize) -> Result<Vec<Asset>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets
                 WHERE sha256 = '' AND is_corrupt = 0 AND size_bytes > 0
                 ORDER BY captured_at DESC, id DESC
                 LIMIT ?1",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![limit as i64], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Updates an asset's computed SHA-256 hash after background hashing finishes.
    pub fn update_asset_sha256(&self, id: AssetId, sha256: &str) -> Result<()> {
        self.conn
            .execute(
                "UPDATE assets SET sha256 = ?2 WHERE id = ?1",
                params![id.0, sha256],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Updates an asset's path on rename/move without losing favorites, albums, or ML rows.
    pub fn update_asset_path(&self, old_path: &Path, new_path: &Path) -> Result<bool> {
        let changed = self
            .conn
            .execute(
                "UPDATE assets SET path = ?1 WHERE path = ?2",
                params![new_path.to_string_lossy(), old_path.to_string_lossy()],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(changed > 0)
    }

    fn delete_assets_and_cleanup(&self, ids: &[i64]) -> Result<(usize, Vec<i64>)> {
        if ids.is_empty() {
            return Ok((0, Vec::new()));
        }

        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut deleted_face_ids = Vec::new();
        {
            let mut face_stmt = tx
                .prepare("SELECT id FROM faces WHERE asset_id = ?1")
                .map_err(|e| LumenError::Database(e.to_string()))?;
            for id in ids {
                let faces = face_stmt
                    .query_map(params![id], |r| r.get::<_, i64>(0))
                    .map_err(|e| LumenError::Database(e.to_string()))?;
                for fid in faces {
                    deleted_face_ids.push(fid.map_err(|e| LumenError::Database(e.to_string()))?);
                }
            }
        }

        let mut deleted = 0usize;
        for id in ids {
            deleted += tx
                .execute("DELETE FROM assets WHERE id = ?1", params![id])
                .map_err(|e| LumenError::Database(e.to_string()))?;
        }

        tx.execute(
            "UPDATE persons
             SET cover_face_id = NULL
             WHERE cover_face_id IS NOT NULL
               AND cover_face_id NOT IN (SELECT id FROM faces)",
            [],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        tx.execute(
            "DELETE FROM persons
             WHERE display_name IS NULL AND is_hidden = 0
               AND id NOT IN (SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)",
            [],
        )
        .map_err(|e| LumenError::Database(e.to_string()))?;

        tx.commit().map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((deleted, deleted_face_ids))
    }

    pub fn remove_asset_by_path(&self, path: &Path) -> Result<bool> {
        let (deleted, _) = self.remove_asset_by_path_with_faces(path)?;
        Ok(deleted)
    }

    pub fn remove_asset_by_path_with_faces(&self, path: &Path) -> Result<(bool, Vec<i64>)> {
        let (deleted, faces) = self.remove_assets_by_paths_with_faces(&[path.to_path_buf()])?;
        Ok((deleted > 0, faces))
    }

    pub fn remove_assets_by_paths_with_faces(
        &self,
        paths: &[PathBuf],
    ) -> Result<(usize, Vec<i64>)> {
        if paths.is_empty() {
            return Ok((0, Vec::new()));
        }
        let mut ids = Vec::new();
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM assets WHERE path = ?1")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        for path in paths {
            if let Some(id) = stmt
                .query_row(params![path.to_string_lossy()], |r| r.get::<_, i64>(0))
                .optional()
                .map_err(|e| LumenError::Database(e.to_string()))?
            {
                ids.push(id);
            }
        }
        drop(stmt);
        if ids.is_empty() {
            return Ok((0, Vec::new()));
        }
        self.delete_assets_and_cleanup(&ids)
    }

    pub fn get_asset(&self, id: AssetId) -> Result<Option<Asset>> {
        self.conn
            .query_row(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets WHERE id = ?1",
                params![id.0],
                row_to_asset,
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn list_assets(&self, limit: usize, offset: usize) -> Result<Vec<Asset>> {
        let (rows, _) = self.list_assets_filtered(None, false, limit, offset)?;
        Ok(rows)
    }

    /// Queries assets with SQL filtering applied *before* `LIMIT`/`OFFSET`.
    /// Returns `(page, total_matching_count)`.
    pub fn list_assets_filtered(
        &self,
        kind: Option<AssetKind>,
        favorites_only: bool,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Asset>, usize)> {
        let kind_str = kind.map(|k| k.as_str());
        let fav_int = i64::from(favorites_only);

        let total: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM assets
                 WHERE (?1 IS NULL OR kind = ?1)
                   AND (?2 = 0 OR is_favorite = 1)",
                params![kind_str, fav_int],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets
                 WHERE (?1 IS NULL OR kind = ?1)
                   AND (?2 = 0 OR is_favorite = 1)
                 ORDER BY COALESCE(captured_at, mtime_ms / 1000) DESC, id DESC
                 LIMIT ?3 OFFSET ?4",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let rows = stmt
            .query_map(params![kind_str, fav_int, limit as i64, offset as i64], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok((out, total as usize))
    }

    /// Removes DB rows under any of `roots` whose files no longer exist on disk.
    pub fn prune_missing_under(&self, roots: &[PathBuf]) -> Result<usize> {
        let (deleted, _) = self.prune_missing_under_with_faces(roots)?;
        Ok(deleted)
    }

    /// Like `prune_missing_under`, returning deleted face IDs for cover cache cleanup.
    pub fn prune_missing_under_with_faces(&self, roots: &[PathBuf]) -> Result<(usize, Vec<i64>)> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, path FROM assets")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut to_delete = Vec::new();
        for row in rows {
            let (id, path_str) = row.map_err(|e| LumenError::Database(e.to_string()))?;
            let path = PathBuf::from(&path_str);
            if roots.iter().any(|root| path.starts_with(root)) && !path.exists() {
                to_delete.push(id);
            }
        }
        drop(stmt);

        self.delete_assets_and_cleanup(&to_delete)
    }

    /// Removes all DB rows whose `path` is not present in `present_paths`, gated per media kind.
    /// Returns `(0, [])` when `present_paths` is empty to guard against failed/overlapping queries.
    pub fn prune_assets_not_in(
        &self,
        present_paths: &std::collections::HashSet<String>,
        prune_images: bool,
        prune_videos: bool,
    ) -> Result<(usize, Vec<i64>)> {
        if present_paths.is_empty() || (!prune_images && !prune_videos) {
            return Ok((0, Vec::new()));
        }

        let mut stmt = self
            .conn
            .prepare("SELECT id, path, kind FROM assets")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut to_delete = Vec::new();
        for row in rows {
            let (id, path_str, kind) = row.map_err(|e| LumenError::Database(e.to_string()))?;
            let kind_allowed = (kind == "image" && prune_images) || (kind == "video" && prune_videos);
            if kind_allowed && !present_paths.contains(&path_str) {
                to_delete.push(id);
            }
        }
        drop(stmt);

        self.delete_assets_and_cleanup(&to_delete)
    }

    /// Removes all DB rows under any of `removed_roots` unless covered by a still-watched
    /// path in `keep_roots`. Cascades child tables (embeddings, OCR/FTS5, faces, album links,
    /// categories, duplicates, scan phases), clears dangling `persons.cover_face_id` pointers,
    /// and deletes empty un-curated persons. Returns `(deleted_assets, deleted_face_ids)`.
    pub fn remove_assets_under(
        &self,
        removed_roots: &[PathBuf],
        keep_roots: &[PathBuf],
    ) -> Result<(usize, Vec<i64>)> {
        if removed_roots.is_empty() {
            return Ok((0, Vec::new()));
        }

        let mut stmt = self
            .conn
            .prepare("SELECT id, path FROM assets")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut to_delete = Vec::new();
        for row in rows {
            let (id, path_str) = row.map_err(|e| LumenError::Database(e.to_string()))?;
            let path = PathBuf::from(&path_str);
            if removed_roots.iter().any(|root| path.starts_with(root))
                && !keep_roots.iter().any(|keep| path.starts_with(keep))
            {
                to_delete.push(id);
            }
        }
        drop(stmt);

        self.delete_assets_and_cleanup(&to_delete)
    }

    pub fn set_favorite(&self, asset_id: AssetId, favorite: bool) -> Result<bool> {
        let updated = self
            .conn
            .execute(
                "UPDATE assets SET is_favorite = ?1 WHERE id = ?2",
                params![i64::from(favorite), asset_id.0],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(updated > 0)
    }

    pub fn create_album(&self, name: &str) -> Result<Album> {
        let id = AlbumId(Uuid::new_v4().to_string());
        let now = Utc::now().timestamp();
        self.conn
            .execute(
                "INSERT INTO albums(id, name, created_at, sort_order) VALUES (?1, ?2, ?3, 0)",
                params![id.0, name, now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(Album {
            id,
            name: name.to_string(),
            cover_asset_id: None,
            created_at: now,
            sort_order: 0,
            asset_count: 0,
        })
    }

    pub fn list_albums(&self) -> Result<Vec<Album>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT a.id, a.name, a.cover_asset_id, a.created_at, a.sort_order,
                        COUNT(aa.asset_id) as cnt
                 FROM albums a
                 LEFT JOIN album_assets aa ON aa.album_id = a.id
                 GROUP BY a.id
                 ORDER BY a.sort_order ASC, a.name ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(Album {
                    id: AlbumId(r.get(0)?),
                    name: r.get(1)?,
                    cover_asset_id: r.get::<_, Option<i64>>(2)?.map(AssetId),
                    created_at: r.get(3)?,
                    sort_order: r.get(4)?,
                    asset_count: r.get::<_, i64>(5)? as usize,
                })
            })
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn add_asset_to_album(&self, album_name_or_id: &str, asset_id: AssetId) -> Result<()> {
        let album_id: String = self
            .conn
            .query_row(
                "SELECT id FROM albums WHERE id = ?1 OR name = ?1",
                params![album_name_or_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?
            .ok_or_else(|| LumenError::NotFound(format!("album '{album_name_or_id}'")))?;

        let now = Utc::now().timestamp();
        self.conn
            .execute(
                "INSERT OR IGNORE INTO album_assets(album_id, asset_id, added_at) VALUES (?1, ?2, ?3)",
                params![album_id, asset_id.0, now],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn remove_asset_from_album(&self, album_name_or_id: &str, asset_id: AssetId) -> Result<()> {
        let album_id: String = self
            .conn
            .query_row(
                "SELECT id FROM albums WHERE id = ?1 OR name = ?1",
                params![album_name_or_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| LumenError::Database(e.to_string()))?
            .ok_or_else(|| LumenError::NotFound(format!("album '{album_name_or_id}'")))?;

        self.conn
            .execute(
                "DELETE FROM album_assets WHERE album_id = ?1 AND asset_id = ?2",
                params![album_id, asset_id.0],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    pub fn list_folder_albums(&self) -> Result<Vec<FolderAlbum>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets
                 ORDER BY COALESCE(captured_at, mtime_ms / 1000) DESC, id DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut by_dir: std::collections::HashMap<String, FolderAlbum> =
            std::collections::HashMap::new();
        for r in rows {
            let asset = r.map_err(|e| LumenError::Database(e.to_string()))?;
            let Some(parent) = asset.path.parent() else {
                continue;
            };
            let dir_path = parent.to_string_lossy().into_owned();
            let ts = asset.captured_at.unwrap_or(asset.mtime_ms / 1000);
            if let Some(entry) = by_dir.get_mut(&dir_path) {
                entry.asset_count += 1;
                if ts > entry.latest_ts {
                    entry.latest_ts = ts;
                    entry.cover_asset = asset;
                }
            } else {
                let display_name = parent
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| dir_path.clone());
                by_dir.insert(
                    dir_path.clone(),
                    FolderAlbum {
                        dir_path,
                        display_name,
                        asset_count: 1,
                        cover_asset: asset,
                        latest_ts: ts,
                    },
                );
            }
        }
        let mut albums: Vec<FolderAlbum> = by_dir.into_values().collect();
        albums.sort_by(|a, b| {
            b.latest_ts
                .cmp(&a.latest_ts)
                .then_with(|| a.display_name.cmp(&b.display_name))
                .then_with(|| a.dir_path.cmp(&b.dir_path))
        });
        Ok(albums)
    }

    pub fn list_assets_in_dir(&self, dir_path: &str) -> Result<Vec<Asset>> {
        let target = Path::new(dir_path);
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets
                 ORDER BY COALESCE(captured_at, mtime_ms / 1000) DESC, id DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map([], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            let asset = r.map_err(|e| LumenError::Database(e.to_string()))?;
            if asset.path.parent() == Some(target) {
                out.push(asset);
            }
        }
        Ok(out)
    }

    pub fn list_album_assets(&self, album_name_or_id: &str) -> Result<Vec<Asset>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                        a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                        a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                        a.is_favorite, a.is_corrupt, a.last_error
                 FROM album_assets aa
                 JOIN albums al ON al.id = aa.album_id
                 JOIN assets a ON a.id = aa.asset_id
                 WHERE al.id = ?1 OR al.name = ?1
                 ORDER BY aa.added_at DESC, a.id DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![album_name_or_id], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    pub fn set_scan_phase(
        &self,
        asset_id: AssetId,
        phase: ScanPhase,
        revision_tag: &str,
        status: ScanStatus,
        last_error: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.conn
            .execute(
                r#"
                INSERT INTO scan_phases(asset_id, phase, revision_tag, status, attempts, last_error, updated_at)
                VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6)
                ON CONFLICT(asset_id, phase) DO UPDATE SET
                    revision_tag = excluded.revision_tag,
                    status = excluded.status,
                    attempts = scan_phases.attempts + 1,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                "#,
                params![
                    asset_id.0,
                    phase.as_str(),
                    revision_tag,
                    status.as_str(),
                    last_error,
                    now
                ],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Returns non-corrupt assets that have not completed `(phase, revision_tag)`.
    pub fn assets_needing_scan_phase(
        &self,
        phase: ScanPhase,
        revision_tag: &str,
        images_only: bool,
    ) -> Result<Vec<Asset>> {
        let sql = if images_only {
            "SELECT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                    a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                    a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                    a.is_favorite, a.is_corrupt, a.last_error
             FROM assets a
             LEFT JOIN scan_phases sp
               ON sp.asset_id = a.id AND sp.phase = ?1 AND sp.revision_tag = ?2 AND sp.status = 'done'
             WHERE a.is_corrupt = 0 AND a.kind = 'image' AND sp.asset_id IS NULL
             ORDER BY a.id ASC"
        } else {
            "SELECT a.id, a.path, a.sha256, a.kind, a.mime_type, a.size_bytes, a.mtime_ms,
                    a.width, a.height, a.duration_ms, a.orientation, a.captured_at,
                    a.camera_make, a.camera_model, a.gps_lat, a.gps_lon,
                    a.is_favorite, a.is_corrupt, a.last_error
             FROM assets a
             LEFT JOIN scan_phases sp
               ON sp.asset_id = a.id AND sp.phase = ?1 AND sp.revision_tag = ?2 AND sp.status = 'done'
             WHERE a.is_corrupt = 0 AND sp.asset_id IS NULL
             ORDER BY a.id ASC"
        };
        let mut stmt = self
            .conn
            .prepare(sql)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(params![phase.as_str(), revision_tag], row_to_asset)
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Returns `(done_count, total_non_corrupt)` for `(phase, revision_tag)`.
    pub fn scan_phase_coverage(
        &self,
        phase: ScanPhase,
        revision_tag: &str,
        images_only: bool,
    ) -> Result<(usize, usize)> {
        let total_sql = if images_only {
            "SELECT COUNT(*) FROM assets WHERE is_corrupt = 0 AND kind = 'image'"
        } else {
            "SELECT COUNT(*) FROM assets WHERE is_corrupt = 0"
        };
        let done_sql = if images_only {
            "SELECT COUNT(*) FROM scan_phases sp
             JOIN assets a ON a.id = sp.asset_id
             WHERE a.is_corrupt = 0 AND a.kind = 'image'
               AND sp.phase = ?1 AND sp.revision_tag = ?2 AND sp.status = 'done'"
        } else {
            "SELECT COUNT(*) FROM scan_phases sp
             JOIN assets a ON a.id = sp.asset_id
             WHERE a.is_corrupt = 0
               AND sp.phase = ?1 AND sp.revision_tag = ?2 AND sp.status = 'done'"
        };
        let total: i64 = self
            .conn
            .query_row(total_sql, [], |r| r.get(0))
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let done: i64 = self
            .conn
            .query_row(done_sql, params![phase.as_str(), revision_tag], |r| r.get(0))
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((done as usize, total as usize))
    }

    /// Returns exact duplicate groups based on identical SHA-256 hashes (ignoring 0-byte corrupt rows).
    pub fn find_exact_duplicates(&self) -> Result<Vec<DuplicateGroup>> {
        let mut hash_stmt = self
            .conn
            .prepare(
                "SELECT sha256 FROM assets
                 WHERE is_corrupt = 0 AND size_bytes > 0 AND sha256 != ''
                 GROUP BY sha256
                 HAVING COUNT(*) > 1
                 ORDER BY SUM(size_bytes) DESC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let hashes: Vec<String> = hash_stmt
            .query_map([], |r| r.get(0))
            .map_err(|e| LumenError::Database(e.to_string()))?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| LumenError::Database(e.to_string()))?;
        drop(hash_stmt);

        let mut asset_stmt = self
            .conn
            .prepare(
                "SELECT id, path, sha256, kind, mime_type, size_bytes, mtime_ms,
                        width, height, duration_ms, orientation, captured_at,
                        camera_make, camera_model, gps_lat, gps_lon,
                        is_favorite, is_corrupt, last_error
                 FROM assets
                 WHERE sha256 = ?1 AND is_corrupt = 0
                 ORDER BY is_favorite DESC, id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        let mut groups = Vec::with_capacity(hashes.len());
        for sha256 in hashes {
            let assets: Vec<Asset> = asset_stmt
                .query_map(params![&sha256], row_to_asset)
                .map_err(|e| LumenError::Database(e.to_string()))?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| LumenError::Database(e.to_string()))?;
            let total_bytes: u64 = assets.iter().map(|a| a.size_bytes).sum();
            let keeper_bytes = assets.first().map(|a| a.size_bytes).unwrap_or(0);
            groups.push(DuplicateGroup {
                sha256,
                total_bytes,
                reclaimable_bytes: total_bytes.saturating_sub(keeper_bytes),
                assets,
            });
        }

        Ok(groups)
    }

    pub fn stats(&self) -> Result<LibraryStats> {
        let mut s = LibraryStats::default();
        self.conn
            .query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(CASE WHEN kind = 'image' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN kind = 'video' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN is_favorite = 1 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN is_corrupt = 1 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(size_bytes), 0)
                 FROM assets",
                [],
                |r| {
                    s.total_assets = r.get::<_, i64>(0)? as usize;
                    s.images = r.get::<_, i64>(1)? as usize;
                    s.videos = r.get::<_, i64>(2)? as usize;
                    s.favorites = r.get::<_, i64>(3)? as usize;
                    s.corrupt = r.get::<_, i64>(4)? as usize;
                    s.total_bytes = r.get::<_, i64>(5)? as u64;
                    Ok(())
                },
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;

        s.exact_duplicate_groups = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM (
                    SELECT sha256 FROM assets
                    WHERE is_corrupt = 0 AND size_bytes > 0
                    GROUP BY sha256 HAVING COUNT(*) > 1
                )",
                [],
                |r| r.get::<_, i64>(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))? as usize;

        s.albums = self
            .conn
            .query_row("SELECT COUNT(*) FROM albums", [], |r| r.get::<_, i64>(0))
            .map_err(|e| LumenError::Database(e.to_string()))? as usize;

        Ok(s)
    }
}

pub(crate) fn row_to_asset(r: &Row<'_>) -> rusqlite::Result<Asset> {
    Ok(Asset {
        id: AssetId(r.get(0)?),
        path: PathBuf::from(r.get::<_, String>(1)?),
        sha256: r.get(2)?,
        kind: AssetKind::from_db(&r.get::<_, String>(3)?),
        mime_type: r.get(4)?,
        size_bytes: r.get::<_, i64>(5)? as u64,
        mtime_ms: r.get(6)?,
        width: r.get::<_, Option<i64>>(7)?.map(|v| v as u32),
        height: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
        duration_ms: r.get::<_, Option<i64>>(9)?.map(|v| v as u64),
        orientation: r.get::<_, Option<i64>>(10)?.map(|v| v as u32),
        captured_at: r.get(11)?,
        camera_make: r.get(12)?,
        camera_model: r.get(13)?,
        gps_lat: r.get(14)?,
        gps_lon: r.get(15)?,
        is_favorite: r.get::<_, i64>(16)? != 0,
        is_corrupt: r.get::<_, i64>(17)? != 0,
        last_error: r.get(18)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_upsert(path: &str, sha: &str, size: u64) -> AssetUpsert {
        AssetUpsert {
            path: PathBuf::from(path),
            sha256: sha.to_string(),
            kind: AssetKind::Image,
            mime_type: "image/jpeg".into(),
            size_bytes: size,
            mtime_ms: 1_700_000_000_000,
            metadata: MediaMetadata {
                width: Some(100),
                height: Some(80),
                ..Default::default()
            },
            is_corrupt: false,
            last_error: None,
        }
    }

    #[test]
    fn exact_duplicates_favorites_and_albums() {
        let store = LumenStore::open_in_memory().unwrap();
        let a1 = store
            .upsert_asset(&sample_upsert("/tmp/a.jpg", "deadbeef", 1234))
            .unwrap();
        let a2 = store
            .upsert_asset(&sample_upsert("/tmp/b.jpg", "deadbeef", 1234))
            .unwrap();
        let _a3 = store
            .upsert_asset(&sample_upsert("/tmp/c.jpg", "cafebabe", 500))
            .unwrap();

        store.set_favorite(a2, true).unwrap();
        let dupes = store.find_exact_duplicates().unwrap();
        assert_eq!(dupes.len(), 1);
        assert_eq!(dupes[0].assets.len(), 2);
        // Favorite should sort first as keeper.
        assert_eq!(dupes[0].assets[0].id, a2);
        assert_eq!(dupes[0].reclaimable_bytes, 1234);

        let album = store.create_album("Trips").unwrap();
        store.add_asset_to_album(&album.name, a1).unwrap();
        store.add_asset_to_album(&album.id.0, a2).unwrap();
        let albums = store.list_albums().unwrap();
        assert_eq!(albums[0].asset_count, 2);

        store.remove_asset_from_album("Trips", a1).unwrap();
        assert_eq!(store.list_albums().unwrap()[0].asset_count, 1);

        assert!(!store.needs_source_sync(Path::new("/tmp/a.jpg"), 1234, 1_700_000_000_000).unwrap());
        assert!(store.needs_source_sync(Path::new("/tmp/a.jpg"), 1235, 1_700_000_000_000).unwrap());
    }

    #[test]
    fn list_assets_filtered_applies_filters_before_limit() {
        let store = LumenStore::open_in_memory().unwrap();
        let mut fav_id = AssetId(0);
        for i in 0..5 {
            let mut u = sample_upsert(&format!("/tmp/img_{i}.jpg"), &format!("h{i}"), 100);
            u.mtime_ms = 1_700_000_000_000 + i * 1000;
            let id = store.upsert_asset(&u).unwrap();
            if i == 0 {
                fav_id = id;
                store.set_favorite(id, true).unwrap();
            }
        }
        let mut vid = sample_upsert("/tmp/clip.mp4", "hv", 200);
        vid.kind = AssetKind::Video;
        vid.mtime_ms = 1_700_000_000_000 - 1000;
        let vid_id = store.upsert_asset(&vid).unwrap();

        // Even with limit=1, the oldest favorite and video are still found.
        let (favs, fav_total) = store.list_assets_filtered(None, true, 1, 0).unwrap();
        assert_eq!(fav_total, 1);
        assert_eq!(favs[0].id, fav_id);

        let (vids, vid_total) = store
            .list_assets_filtered(Some(AssetKind::Video), false, 1, 0)
            .unwrap();
        assert_eq!(vid_total, 1);
        assert_eq!(vids[0].id, vid_id);

        let (imgs, img_total) = store
            .list_assets_filtered(Some(AssetKind::Image), false, 2, 0)
            .unwrap();
        assert_eq!(img_total, 5);
        assert_eq!(imgs.len(), 2);
    }

    #[test]
    fn folder_albums_group_by_parent_dir_and_keep_same_names_separate() {
        let store = LumenStore::open_in_memory().unwrap();
        let mut a1 = sample_upsert("/home/u/A/Telegram/1.jpg", "h1", 100);
        a1.mtime_ms = 1_700_000_000_000;
        let mut a2 = sample_upsert("/home/u/A/Telegram/2.jpg", "h2", 100);
        a2.mtime_ms = 1_700_000_050_000;
        let mut b1 = sample_upsert("/home/u/B/Telegram/3.jpg", "h3", 100);
        b1.mtime_ms = 1_700_000_100_000;
        let mut c1 = sample_upsert("/home/u/Pics/Nested/Sub/4.jpg", "h4", 100);
        c1.mtime_ms = 1_700_000_010_000;

        store.upsert_asset(&a1).unwrap();
        store.upsert_asset(&a2).unwrap();
        store.upsert_asset(&b1).unwrap();
        store.upsert_asset(&c1).unwrap();

        let albums = store.list_folder_albums().unwrap();
        assert_eq!(albums.len(), 3);
        // Most recently modified first: B/Telegram, A/Telegram, Nested/Sub.
        assert_eq!(albums[0].dir_path, "/home/u/B/Telegram");
        assert_eq!(albums[0].display_name, "Telegram");
        assert_eq!(albums[0].asset_count, 1);
        assert_eq!(albums[1].dir_path, "/home/u/A/Telegram");
        assert_eq!(albums[1].display_name, "Telegram");
        assert_eq!(albums[1].asset_count, 2);
        assert_eq!(albums[1].cover_asset.path, PathBuf::from("/home/u/A/Telegram/2.jpg"));
        assert_eq!(albums[2].display_name, "Sub");

        assert_eq!(store.list_assets_in_dir("/home/u/A/Telegram").unwrap().len(), 2);
        assert_eq!(store.list_assets_in_dir("/home/u/A").unwrap().len(), 0);
    }

    #[test]
    fn assets_needing_scan_phase_tracks_completion_and_revision() {
        let store = LumenStore::open_in_memory().unwrap();
        let img = sample_upsert("/home/u/a.jpg", "ha", 100);
        let mut vid = sample_upsert("/home/u/b.mp4", "hb", 200);
        vid.kind = AssetKind::Video;
        let mut corrupt = sample_upsert("/home/u/bad.jpg", "hc", 300);
        corrupt.is_corrupt = true;
        let img_id = store.upsert_asset(&img).unwrap();
        let vid_id = store.upsert_asset(&vid).unwrap();
        let _corrupt_id = store.upsert_asset(&corrupt).unwrap();

        assert_eq!(
            store
                .scan_phase_coverage(ScanPhase::OcrIndex, "ocr-v1", true)
                .unwrap(),
            (0, 1)
        );
        let pending_img = store
            .assets_needing_scan_phase(ScanPhase::OcrIndex, "ocr-v1", true)
            .unwrap();
        assert_eq!(pending_img.len(), 1);
        assert_eq!(pending_img[0].id, img_id);

        store
            .set_scan_phase(img_id, ScanPhase::OcrIndex, "ocr-v1", ScanStatus::Done, None)
            .unwrap();
        store
            .set_scan_phase(vid_id, ScanPhase::OcrIndex, "ocr-v1", ScanStatus::Done, None)
            .unwrap();
        assert_eq!(
            store
                .scan_phase_coverage(ScanPhase::OcrIndex, "ocr-v1", true)
                .unwrap(),
            (1, 1)
        );
        assert_eq!(
            store
                .scan_phase_coverage(ScanPhase::OcrIndex, "ocr-v1", false)
                .unwrap(),
            (2, 2)
        );
        assert!(store
            .assets_needing_scan_phase(ScanPhase::OcrIndex, "ocr-v1", true)
            .unwrap()
            .is_empty());
        // Revision bump invalidates completed marker automatically.
        assert_eq!(
            store
                .scan_phase_coverage(ScanPhase::OcrIndex, "ocr-v2", true)
                .unwrap(),
            (0, 1)
        );
        assert_eq!(
            store
                .assets_needing_scan_phase(ScanPhase::OcrIndex, "ocr-v2", true)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn batch_upsert_and_duplicates_ignore_empty_sha256() {
        let store = LumenStore::open_in_memory().unwrap();
        let items = vec![
            sample_upsert("/tmp/unhashed1.jpg", "", 500),
            sample_upsert("/tmp/unhashed2.jpg", "", 500),
            sample_upsert("/tmp/hashed1.jpg", "abc123", 500),
            sample_upsert("/tmp/hashed2.jpg", "abc123", 500),
        ];
        let (synced, failed) = store.upsert_assets_batch(&items).unwrap();
        assert_eq!((synced, failed), (4, 0));

        // Unhashed rows must not be grouped as false exact duplicates.
        let dupes = store.find_exact_duplicates().unwrap();
        assert_eq!(dupes.len(), 1);
        assert_eq!(dupes[0].sha256, "abc123");

        let pending = store.assets_needing_sha256(10).unwrap();
        assert_eq!(pending.len(), 2);
        store.update_asset_sha256(pending[0].id, "deadbeef").unwrap();
        assert_eq!(store.assets_needing_sha256(10).unwrap().len(), 1);
    }

    #[test]
    fn remove_assets_under_respects_boundaries_keep_roots_and_orphans() {
        let store = LumenStore::open_in_memory().unwrap();
        let a_drop = store.upsert_asset(&sample_upsert("/a/foo/1.jpg", "h1", 10)).unwrap();
        let a_keep = store.upsert_asset(&sample_upsert("/a/foo/keep/2.jpg", "h2", 10)).unwrap();
        let a_sibling = store.upsert_asset(&sample_upsert("/a/foobar/3.jpg", "h3", 10)).unwrap();

        // Populate OCR FTS5 row for dropped asset.
        store
            .conn_ref()
            .execute(
                "INSERT INTO ocr_documents (asset_id, revision_tag, packs_used, plain_text, lines_json, indexed_at)
                 VALUES (?1, 'v1', 'ocr-core', 'hello world receipt', '[]', 100)",
                params![a_drop.0],
            )
            .unwrap();

        // Unnamed orphan person + named person whose cover face is on the dropped asset.
        store
            .conn_ref()
            .execute(
                "INSERT INTO persons (id, display_name, is_hidden, cover_face_id) VALUES ('p_unnamed', NULL, 0, NULL)",
                [],
            )
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO persons (id, display_name, is_hidden, cover_face_id) VALUES ('p_named', 'Alex', 0, NULL)",
                [],
            )
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO faces (asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id)
                 VALUES (?1, 'f1', 0, 0, 1, 1, 0.9, X'0000', 'p_unnamed')",
                params![a_drop.0],
            )
            .unwrap();
        let f_unnamed = store.conn_ref().last_insert_rowid();
        store
            .conn_ref()
            .execute(
                "INSERT INTO faces (asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id)
                 VALUES (?1, 'f1', 0, 0, 1, 1, 0.9, X'0000', 'p_named')",
                params![a_drop.0],
            )
            .unwrap();
        let f_named = store.conn_ref().last_insert_rowid();
        store
            .conn_ref()
            .execute(
                "UPDATE persons SET cover_face_id = ?1 WHERE id = 'p_unnamed'",
                params![f_unnamed],
            )
            .unwrap();
        store
            .conn_ref()
            .execute(
                "UPDATE persons SET cover_face_id = ?1 WHERE id = 'p_named'",
                params![f_named],
            )
            .unwrap();

        let (deleted, face_ids) = store
            .remove_assets_under(&[PathBuf::from("/a/foo")], &[PathBuf::from("/a/foo/keep")])
            .unwrap();
        assert_eq!(deleted, 1);
        assert_eq!(face_ids.len(), 2);
        assert!(face_ids.contains(&f_unnamed));
        assert!(face_ids.contains(&f_named));

        assert!(store.get_asset(a_drop).unwrap().is_none());
        assert!(store.get_asset(a_keep).unwrap().is_some());
        assert!(store.get_asset(a_sibling).unwrap().is_some());

        let fts_hits: i64 = store
            .conn_ref()
            .query_row(
                "SELECT COUNT(*) FROM ocr_fts WHERE ocr_fts MATCH 'receipt'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fts_hits, 0);

        let unnamed_exists: i64 = store
            .conn_ref()
            .query_row("SELECT COUNT(*) FROM persons WHERE id = 'p_unnamed'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(unnamed_exists, 0);

        let named_cover: Option<i64> = store
            .conn_ref()
            .query_row("SELECT cover_face_id FROM persons WHERE id = 'p_named'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(named_cover, None);
    }

    #[test]
    fn prune_assets_not_in_and_single_delete_cleanup_orphans() {
        let store = LumenStore::open_in_memory().unwrap();
        let img_keep = store.upsert_asset(&sample_upsert("/m/keep.jpg", "h1", 10)).unwrap();
        let img_drop = store.upsert_asset(&sample_upsert("/m/drop.jpg", "h2", 10)).unwrap();
        let mut vid_drop = sample_upsert("/m/drop.mp4", "h3", 10);
        vid_drop.kind = AssetKind::Video;
        let vid_drop = store.upsert_asset(&vid_drop).unwrap();

        // Empty present_paths must never wipe DB.
        let (empty_del, _) = store
            .prune_assets_not_in(&std::collections::HashSet::new(), true, true)
            .unwrap();
        assert_eq!(empty_del, 0);

        store
            .conn_ref()
            .execute(
                "INSERT INTO persons (id, display_name, is_hidden, cover_face_id) VALUES ('p_drop', NULL, 0, NULL)",
                [],
            )
            .unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO faces (asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id)
                 VALUES (?1, 'f1', 0, 0, 1, 1, 0.9, X'0000', 'p_drop')",
                params![img_drop.0],
            )
            .unwrap();
        let face_id = store.conn_ref().last_insert_rowid();

        let present: std::collections::HashSet<String> =
            ["/m/keep.jpg".to_string()].into_iter().collect();

        // Photo-only grant prunes missing images while preserving videos.
        let (deleted_imgs, face_ids) = store.prune_assets_not_in(&present, true, false).unwrap();
        assert_eq!(deleted_imgs, 1);
        assert_eq!(face_ids, vec![face_id]);
        assert!(store.get_asset(img_keep).unwrap().is_some());
        assert!(store.get_asset(img_drop).unwrap().is_none());
        assert!(store.get_asset(vid_drop).unwrap().is_some());

        let orphan_left: i64 = store
            .conn_ref()
            .query_row("SELECT COUNT(*) FROM persons WHERE id = 'p_drop'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(orphan_left, 0);

        // Single-path removal also returns deleted face IDs cleanly.
        store
            .conn_ref()
            .execute(
                "INSERT INTO faces (asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id)
                 VALUES (?1, 'f1', 0, 0, 1, 1, 0.9, X'0000', NULL)",
                params![vid_drop.0],
            )
            .unwrap();
        let vid_face_id = store.conn_ref().last_insert_rowid();
        let (removed, removed_faces) = store
            .remove_asset_by_path_with_faces(Path::new("/m/drop.mp4"))
            .unwrap();
        assert!(removed);
        assert_eq!(removed_faces, vec![vid_face_id]);
    }

    #[test]
    fn remove_assets_by_paths_with_faces_handles_mixed_existing_and_missing() {
        let store = LumenStore::open_in_memory().unwrap();
        let a1 = store.upsert_asset(&sample_upsert("/b/one.jpg", "hb1", 10)).unwrap();
        let a2 = store.upsert_asset(&sample_upsert("/b/two.jpg", "hb2", 10)).unwrap();
        store
            .conn_ref()
            .execute(
                "INSERT INTO faces (asset_id, revision_tag, left, top, right, bottom, confidence, embedding_f16, person_id)
                 VALUES (?1, 'f1', 0, 0, 1, 1, 0.9, X'0000', NULL)",
                params![a1.0],
            )
            .unwrap();
        let fid1 = store.conn_ref().last_insert_rowid();

        let (deleted, faces) = store
            .remove_assets_by_paths_with_faces(&[
                PathBuf::from("/b/missing.jpg"),
                PathBuf::from("/b/one.jpg"),
            ])
            .unwrap();
        assert_eq!(deleted, 1);
        assert_eq!(faces, vec![fid1]);
        assert!(store.get_asset(a1).unwrap().is_none());
        assert!(store.get_asset(a2).unwrap().is_some());
    }
}
