pub mod categories;
pub mod dag;
pub mod face_clusterer;
pub mod handover;

pub use categories::{
    calibration_threshold, ensure_builtin_categories, rescore_categories, BUILTIN_CATEGORIES,
};
pub use dag::{DagBranchResult, DagReport, SmartScanDag};
pub use face_clusterer::{
    cluster_faces, ClusterComponent, ClusterResult, FaceAssertionInput, FaceInput,
    FaceSuppressionInput, MediaAssertionInput, PersonSeed, COHESION_MIN, LINK_MATCH_IOU,
    LINK_THRESHOLD, MIN_FACE_QUALITY, MUTUAL_K, STRONG_LINK_THRESHOLD,
};
pub use handover::{
    chunk_wire_items, encode_hpkg_envelope, hmac_signature, sink_as_str, HandoverClient,
    HandoverHealth, WireItem, HPKG_MAGIC, HPKG_MAX_CHUNK_BYTES, HPKG_VERSION,
};
