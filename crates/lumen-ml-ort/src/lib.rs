pub mod colqwen35;
pub mod d1;
pub mod engines;
pub mod face;
pub mod gguf_strip;
pub mod model_manager;
pub mod ocr;
pub mod sam;
pub mod session;

pub use colqwen35::ColQwen35Engine;
pub use d1::D1Verifier;
pub use engines::{
    default_near_duplicate_threshold, engine_descriptor, engine_group_id, open_embedding_engine,
    ClipEngine, EmbeddingGemma2Engine, Siglip2NaflexEngine, Siglip2Patch32Engine,
};
pub use face::{FaceTier, SFaceEmbedder, YuNetFaceDetector};
pub use gguf_strip::{gguf_is_vision_only_mmproj, strip_gguf_audio_encoder_in_place, GgufStripStats};
pub use model_manager::{default_manifest, sha256_file, ModelManager};
pub use ocr::PpOcrEngine;
pub use sam::MobileSamCutoutEngine;
pub use session::{
    create_session, encoder_thread_count, lightweight_thread_count, resolve_intra_threads,
};
