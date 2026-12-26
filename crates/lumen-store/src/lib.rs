pub mod categories;
pub mod db;
pub mod faces;
pub mod schema;
pub mod search;
pub mod vector;

pub use categories::StoredCategory;
pub use db::{AssetUpsert, FolderAlbum, LibraryStats, LumenStore};
pub use faces::{
    MergeUndoPerson, MergeUndoSnapshot, PersonCover, StoredFace, StoredFaceAssertion,
    StoredFaceSuppression, StoredMergeSuggestion, StoredPerson,
};
pub use schema::SCHEMA_VERSION;
pub use search::{sanitize_fts_query, HybridSearchHit, SearchFilters, RRF_K};
pub use vector::{NearDuplicateGroup, VectorIndex, VectorSearchHit};
