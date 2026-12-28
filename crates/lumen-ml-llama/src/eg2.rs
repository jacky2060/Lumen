use crate::ffi::{resolve_use_gpu, EmbedImagesError, EngineConfig, LlamaEngine};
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
        // llama.cpp quirk: gemma-embedding2 is non-causal, so n_ubatch must hold the entire
        // sequence in one pass. At gemma4v's default 280 soft tokens/frame, 12 video frames
        // total 3,386 tokens — so use 4096 across all platforms (larger frame counts window safely).
        let engine = LlamaEngine::load(EngineConfig {
            model_path,
            mmproj_path: Some(mmproj_path),
            use_gpu,
            n_ctx: 4096,
            n_batch: 4096,
            n_ubatch: 4096,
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
        if frames.len() == 1 {
            return self.embed_image(&frames[0]);
        }
        // Encode all frames jointly in one bidirectional pass (<bos> (<|image> <frame> <image|>)+ <eos>).
        match self.engine.embed_images("", "", frames, true) {
            Ok(mut out) => {
                l2_normalize_in_place(&mut out.data);
                return Ok(out.data);
            }
            Err(EmbedImagesError::TooManyTokens) => {}
            Err(EmbedImagesError::Other(e)) => return Err(e),
        }
        // Fallback when frame count exceeds n_ubatch: split into largest fitting windows and average.
        let mut sum = vec![0.0f32; self.descriptor.stored_dim];
        let mut stack: Vec<&[RgbFrame]> = vec![frames];
        while let Some(chunk) = stack.pop() {
            if chunk.len() == 1 {
                let v = self.embed_image(&chunk[0])?;
                for (s, x) in sum.iter_mut().zip(v.iter()) {
                    *s += *x;
                }
                continue;
            }
            match self.engine.embed_images("", "", chunk, true) {
                Ok(mut out) => {
                    l2_normalize_in_place(&mut out.data);
                    for (s, x) in sum.iter_mut().zip(out.data.iter()) {
                        *s += *x;
                    }
                }
                Err(EmbedImagesError::TooManyTokens) => {
                    let mid = chunk.len() / 2;
                    stack.push(&chunk[mid..]);
                    stack.push(&chunk[..mid]);
                }
                Err(EmbedImagesError::Other(e)) => return Err(e),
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
