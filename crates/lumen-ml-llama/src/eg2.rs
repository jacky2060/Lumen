use crate::ffi::{resolve_use_gpu, EngineConfig, LlamaEngine};
use crate::{default_thread_count, EG2_GGUF_GROUP_ID, EG2_GGUF_REVISION_TAG};
use lumen_core::{ExecutionPreference, ModelId, RevisionTag, SearchEngineKind};
use lumen_ml_api::{EmbeddingEngine, MlError, ModelDescriptor, RgbFrame};
use lumen_ml_preprocess::{l2_normalize_in_place, EG2_QUERY_PROMPT};
use std::path::Path;

/// Native `llama.cpp` + `libmtmd` `EmbeddingGemma 2` GGUF engine.
pub struct LlamaEmbeddingGemma2Engine {
    engine: LlamaEngine,
    descriptor: ModelDescriptor,
}

impl LlamaEmbeddingGemma2Engine {
    pub fn load_from_paths(
        model_path: &Path,
        mmproj_path: &Path,
        ep: ExecutionPreference,
    ) -> Result<Self, MlError> {
        let use_gpu = resolve_use_gpu(ep);
        let engine = LlamaEngine::load(EngineConfig {
            model_path,
            mmproj_path: Some(mmproj_path),
            use_gpu,
            n_ctx: 2048,
            n_batch: 2048,
            n_ubatch: 2048,
            n_threads: default_thread_count(),
            embeddings: true,
            pooling_type: 1, // LLAMA_POOLING_TYPE_MEAN
            image_max_tokens: 0,
        })?;
        let dim = engine.n_embd_out();
        let descriptor = ModelDescriptor {
            id: ModelId(EG2_GGUF_GROUP_ID.into()),
            revision_tag: RevisionTag(EG2_GGUF_REVISION_TAG.into()),
            engine_kind: SearchEngineKind::EmbeddingGemma2Gguf,
            stored_dim: dim,
            supports_video: true,
            supports_mrl: true,
            default_threshold: 0.55,
            active_ep: engine.active_ep().to_string(),
        };
        Ok(Self { engine, descriptor })
    }
}

impl EmbeddingEngine for LlamaEmbeddingGemma2Engine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError> {
        let mut out = self.engine.embed_image("", "", rgb)?;
        l2_normalize_in_place(&mut out.data);
        Ok(out.data)
    }

    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError> {
        if frames.is_empty() {
            return Err(MlError::InvalidInput("empty video frame slice".into()));
        }
        let dim = self.descriptor.stored_dim;
        let mut sum = vec![0.0f32; dim];
        for frame in frames {
            let v = self.embed_image(frame)?;
            for (s, x) in sum.iter_mut().zip(v.iter()) {
                *s += *x;
            }
        }
        l2_normalize_in_place(&mut sum);
        Ok(sum)
    }

    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError> {
        let prompt = format!("{EG2_QUERY_PROMPT}{query}");
        let mut out = self.engine.embed_text(&prompt)?;
        l2_normalize_in_place(&mut out.data);
        Ok(out.data)
    }
}
