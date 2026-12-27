use lumen_core::{LumenError, Result};
use rusqlite::Connection;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

pub const SCHEMA_VERSION: i64 = 2;

fn migrate_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn is_sqlite_busy(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase();
    m.contains("database is locked") || m.contains("busy")
}

const SCHEMA_V1: &str = r#"
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    sha256 TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('image', 'video')),
    mime_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ms INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    duration_ms INTEGER,
    orientation INTEGER,
    captured_at INTEGER,
    camera_make TEXT,
    camera_model TEXT,
    gps_lat REAL,
    gps_lon REAL,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    is_corrupt INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    indexed_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assets_sha256 ON assets(sha256);
CREATE INDEX IF NOT EXISTS idx_assets_captured_at ON assets(captured_at DESC);
CREATE INDEX IF NOT EXISTS idx_assets_favorite ON assets(is_favorite) WHERE is_favorite = 1;

CREATE TABLE IF NOT EXISTS albums (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    cover_asset_id INTEGER REFERENCES assets(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS album_assets (
    album_id TEXT NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    added_at INTEGER NOT NULL,
    PRIMARY KEY (album_id, asset_id)
);

CREATE TABLE IF NOT EXISTS embeddings (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    revision_tag TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_f16 BLOB NOT NULL,
    indexed_at INTEGER NOT NULL,
    PRIMARY KEY (asset_id, model_id)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_model_rev ON embeddings(model_id, revision_tag);

CREATE TABLE IF NOT EXISTS categories (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    prompt_terms TEXT NOT NULL,
    sensitivity REAL NOT NULL DEFAULT 0.5,
    is_custom INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS asset_categories (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    category_id TEXT NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    score REAL NOT NULL,
    is_manual INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (asset_id, category_id)
);

CREATE TABLE IF NOT EXISTS category_exclusions (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    category_id TEXT NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    excluded_at INTEGER NOT NULL,
    PRIMARY KEY (asset_id, category_id)
);

CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    display_name TEXT,
    is_hidden INTEGER NOT NULL DEFAULT 0,
    cover_face_id INTEGER
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    revision_tag TEXT NOT NULL,
    left REAL NOT NULL,
    top REAL NOT NULL,
    right REAL NOT NULL,
    bottom REAL NOT NULL,
    confidence REAL NOT NULL,
    landmarks_blob BLOB,
    embedding_f16 BLOB NOT NULL,
    person_id TEXT REFERENCES persons(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_faces_asset ON faces(asset_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);

CREATE TABLE IF NOT EXISTS face_assertions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    left REAL NOT NULL,
    top REAL NOT NULL,
    right REAL NOT NULL,
    bottom REAL NOT NULL,
    person_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    include INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_face_assertions_person ON face_assertions(person_id);

CREATE TABLE IF NOT EXISTS face_suppressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    left REAL NOT NULL,
    top REAL NOT NULL,
    right REAL NOT NULL,
    bottom REAL NOT NULL,
    suppressed_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ocr_documents (
    asset_id INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    revision_tag TEXT NOT NULL,
    packs_used TEXT NOT NULL,
    plain_text TEXT NOT NULL,
    lines_json TEXT NOT NULL,
    indexed_at INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS ocr_fts USING fts5(
    plain_text,
    content='ocr_documents',
    content_rowid='asset_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS ocr_ai AFTER INSERT ON ocr_documents BEGIN
    INSERT INTO ocr_fts(rowid, plain_text) VALUES (new.asset_id, new.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS ocr_ad AFTER DELETE ON ocr_documents BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, plain_text) VALUES ('delete', old.asset_id, old.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS ocr_au AFTER UPDATE ON ocr_documents BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, plain_text) VALUES ('delete', old.asset_id, old.plain_text);
    INSERT INTO ocr_fts(rowid, plain_text) VALUES (new.asset_id, new.plain_text);
END;

CREATE TABLE IF NOT EXISTS scan_phases (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    phase TEXT NOT NULL,
    revision_tag TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (asset_id, phase)
);

CREATE INDEX IF NOT EXISTS idx_scan_phases_status ON scan_phases(phase, status);

CREATE TABLE IF NOT EXISTS duplicate_dismissals (
    asset_a INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    asset_b INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('exact', 'near')),
    dismissed_at INTEGER NOT NULL,
    PRIMARY KEY (asset_a, asset_b, kind)
);

CREATE TABLE IF NOT EXISTS multivector_embeddings (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    revision_tag TEXT NOT NULL,
    quant_format TEXT NOT NULL,
    rotation_seed INTEGER NOT NULL,
    grid_h INTEGER NOT NULL,
    grid_w INTEGER NOT NULL,
    n_tokens INTEGER NOT NULL,
    dim INTEGER NOT NULL,
    packed_blob BLOB NOT NULL,
    indexed_at INTEGER NOT NULL,
    PRIMARY KEY (asset_id, model_id)
);

CREATE INDEX IF NOT EXISTS idx_mv_model_rev ON multivector_embeddings(model_id, revision_tag);
"#;

pub fn migrate(conn: &Connection) -> Result<()> {
    // Always set busy_timeout FIRST so connections wait on normal lock contention.
    conn.pragma_update(None, "busy_timeout", 5000)
        .map_err(|e| LumenError::Database(e.to_string()))?;
    conn.pragma_update(None, "foreign_keys", "ON")
        .map_err(|e| LumenError::Database(e.to_string()))?;

    // Fast path: if already in WAL mode and migrated to SCHEMA_VERSION, skip locks
    // and DDL completely so concurrent readers never contend for a write lock.
    let current_journal: String = conn
        .pragma_query_value(None, "journal_mode", |r| r.get(0))
        .unwrap_or_default();
    let existing_version: Option<i64> = conn
        .query_row(
            "SELECT CAST(value AS INTEGER) FROM schema_meta WHERE key = 'schema_version'",
            [],
            |r| r.get(0),
        )
        .ok();
    if current_journal.eq_ignore_ascii_case("wal") && existing_version == Some(SCHEMA_VERSION) {
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(|e| LumenError::Database(e.to_string()))?;
        return Ok(());
    }

    // Serialize journal_mode=WAL + DDL within this process and retry SQLITE_BUSY
    // across processes (SQLite's journal_mode transition can return SQLITE_BUSY
    // immediately without invoking busy_timeout).
    let _guard = migrate_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut last_err = None;
    for attempt in 0..10u32 {
        let res = (|| -> Result<()> {
            let j: String = conn
                .pragma_query_value(None, "journal_mode", |r| r.get(0))
                .unwrap_or_default();
            if !j.eq_ignore_ascii_case("wal") {
                conn.pragma_update(None, "journal_mode", "WAL")
                    .map_err(|e| LumenError::Database(e.to_string()))?;
            }
            conn.pragma_update(None, "synchronous", "NORMAL")
                .map_err(|e| LumenError::Database(e.to_string()))?;

            let ver: Option<i64> = conn
                .query_row(
                    "SELECT CAST(value AS INTEGER) FROM schema_meta WHERE key = 'schema_version'",
                    [],
                    |r| r.get(0),
                )
                .ok();
            if ver == Some(SCHEMA_VERSION) {
                return Ok(());
            }

            conn.execute_batch(SCHEMA_V1)
                .map_err(|e| LumenError::Database(format!("schema migration failed: {e}")))?;

            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?1)",
                [SCHEMA_VERSION.to_string()],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
            Ok(())
        })();

        match res {
            Ok(()) => return Ok(()),
            Err(LumenError::Database(ref msg)) if is_sqlite_busy(msg) && attempt < 9 => {
                last_err = Some(LumenError::Database(msg.clone()));
                std::thread::sleep(Duration::from_millis(10 * u64::from(attempt + 1)));
            }
            Err(e) => return Err(e),
        }
    }
    Err(last_err.unwrap_or_else(|| LumenError::Database("schema migration failed".into())))
}

#[cfg(test)]
mod tests {
    use crate::LumenStore;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn concurrent_fresh_open_succeeds_without_sqlite_busy() {
        for _ in 0..10 {
            let dir = tempfile::tempdir().unwrap();
            let db_path = Arc::new(dir.path().join("fresh.db"));
            let barrier = Arc::new(std::sync::Barrier::new(8));

            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let p = db_path.clone();
                    let b = barrier.clone();
                    thread::spawn(move || {
                        b.wait();
                        let store = LumenStore::open(&p).expect("concurrent open should succeed");
                        store.list_albums().expect("query after open should succeed");
                    })
                })
                .collect();

            let h_test = handles;
            for h in h_test {
                h.join().unwrap();
            }
        }
    }

    #[test]
    fn schema_v1_to_v2_migration_preserves_data() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("v1.db");
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(super::SCHEMA_V1).unwrap();
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', '1')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO assets(path, sha256, kind, mime_type, size_bytes, mtime_ms, indexed_at)
                 VALUES ('/tmp/a.jpg', 'deadbeef', 'image', 'image/jpeg', 123, 1, 1)",
                [],
            )
            .unwrap();
        }
        let store = LumenStore::open(&db_path).unwrap();
        assert_eq!(store.list_albums().unwrap().len(), 0);
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let ver: i64 = conn
            .query_row(
                "SELECT CAST(value AS INTEGER) FROM schema_meta WHERE key = 'schema_version'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(ver, super::SCHEMA_VERSION);
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM assets", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
        let mv_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM multivector_embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mv_count, 0);
    }
}
