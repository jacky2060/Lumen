pub mod categories;
pub mod db;
pub mod faces;
pub mod multivector;
pub mod schema;
pub mod search;
pub mod vector;

pub use categories::StoredCategory;
pub use db::{AssetUpsert, FolderAlbum, LibraryStats, LumenStore};
pub use faces::{
    MergeUndoPerson, MergeUndoSnapshot, PersonCover, StoredFace, StoredFaceAssertion,
    StoredFaceSuppression, StoredMergeSuggestion, StoredPerson,
};
pub use multivector::{
    compute_patch_heatmap, make_ortho_matrix, pack_rot_2bit_lloyd, rotation_matrix_320,
    unpack_rot_2bit_lloyd_rotated, HeatmapData, MultiVectorEntry, MultiVectorIndex,
    COLQWEN35_DIM, MULTIVECTOR_QUANT_FORMAT, MULTIVECTOR_ROTATION_SEED,
};
pub use schema::SCHEMA_VERSION;
pub use search::{sanitize_fts_query, HybridSearchHit, SearchFilters, RRF_K};
pub use vector::{NearDuplicateGroup, VectorIndex, VectorSearchHit};
