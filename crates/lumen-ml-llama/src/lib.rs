pub mod colqwen35;
pub mod d1_omni;
pub mod eg2;
pub mod ffi;
pub mod pplx_late;

pub use colqwen35::LlamaColQwen35Engine;
pub use d1_omni::LlamaD1OmniVerifier;
pub use eg2::LlamaEmbeddingGemma2Engine;
pub use ffi::has_gpu_backend;
pub use pplx_late::LlamaPplxLateEngine;

pub const COLQWEN35_GGUF_GROUP_ID: &str = "colqwen3.5-4.5b-v3-gguf";
pub const COLQWEN35_GGUF_REVISION_TAG: &str = "colqwen35-gguf-v1";
pub const PPLX_LATE_GGUF_GROUP_ID: &str = "pplx-embed-v2-late-0.6b-gguf";
pub const PPLX_LATE_GGUF_REVISION_TAG: &str = "pplx-late-0.6b-gguf-v1";
pub const EG2_GGUF_GROUP_ID: &str = "embeddinggemma-2-gguf";
pub const EG2_GGUF_REVISION_TAG: &str = "eg2-gguf-v2";
pub const D1_OMNI_GGUF_GROUP_ID: &str = "d1-omni-2b-gguf";
pub const D1_OMNI_GGUF_REVISION_TAG: &str = "d1-omni-2b-gguf-v1";

pub fn default_thread_count() -> i32 {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(1, 8) as i32)
        .unwrap_or(4)
}
