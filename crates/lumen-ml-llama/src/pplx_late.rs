use crate::ffi::{resolve_use_gpu, EngineConfig, LlamaEngine};
use crate::{default_thread_count, PPLX_LATE_GGUF_GROUP_ID, PPLX_LATE_GGUF_REVISION_TAG};
use lumen_core::{ExecutionPreference, ModelId, RevisionTag, SearchEngineKind};
use lumen_ml_api::{
    MlError, ModelDescriptor, MultiVectorEmbeddingEngine, MultiVectorImageOutput, RgbFrame,
};
use lumen_ml_preprocess::l2_normalize_in_place;
use std::path::Path;

const DOC_PREFIX: &str = "[D] ";
const QUERY_PREFIX: &str = "[Q] ";

/// Native `llama.cpp` + `libmtmd` late-interaction `pplx-embed-v2-late-0.6b` GGUF engine.
///
/// Built on a 12-layer bidirectional `Qwen3_5Model` with a `1024 -> 128` projection head
/// (`~652 MB` total Q8_0 + mmproj Q8_0, `128`-d per patch token, MaxSim scoring).
pub struct LlamaPplxLateEngine {
    engine: LlamaEngine,
    descriptor: ModelDescriptor,
}

impl LlamaPplxLateEngine {
    pub fn load_from_paths(
        model_path: &Path,
        mmproj_path: &Path,
        ep: ExecutionPreference,
        image_max_tokens: u32,
    ) -> Result<Self, MlError> {
        let clamped_tokens = image_max_tokens.clamp(128, 1024) as i32;
        let use_gpu = resolve_use_gpu(ep);
        // Non-causal Qwen3.5 encoder requires n_ubatch >= total_tokens.
        let n_ctx = (clamped_tokens + 256).max(2048);
        let engine = LlamaEngine::load(EngineConfig {
            model_path,
            mmproj_path: Some(mmproj_path),
            use_gpu,
            n_ctx,
            n_batch: n_ctx,
            n_ubatch: n_ctx,
            n_threads: default_thread_count(),
            embeddings: true,
            pooling_type: 0, // LLAMA_POOLING_TYPE_NONE
            image_max_tokens: clamped_tokens,
        })?;
        let dim = engine.n_embd_out();
        let descriptor = ModelDescriptor {
            id: ModelId(PPLX_LATE_GGUF_GROUP_ID.into()),
            revision_tag: RevisionTag(PPLX_LATE_GGUF_REVISION_TAG.into()),
            engine_kind: SearchEngineKind::PplxEmbedV2LateGguf,
            stored_dim: dim,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.0,
            active_ep: engine.active_ep().to_string(),
        };
        Ok(Self { engine, descriptor })
    }
}

impl MultiVectorEmbeddingEngine for LlamaPplxLateEngine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn query_pad_tokens(&self) -> usize {
        0
    }

    fn embed_image_tokens(&self, rgb: &RgbFrame) -> Result<MultiVectorImageOutput, MlError> {
        let out = self.engine.embed_image(DOC_PREFIX, "", rgb)?;
        let dim = out.n_embd_out;
        let vis_start = out.vis_start.ok_or_else(|| {
            MlError::Runtime("pplx-embed-v2-late GGUF returned no image tokens".into())
        })?;
        let vis_count = out.vis_count;
        if vis_count == 0 || vis_start + vis_count > out.n_tokens {
            return Err(MlError::Runtime(format!(
                "invalid image token span [{vis_start}..+{vis_count}] in seq_len {}",
                out.n_tokens
            )));
        }

        let start = vis_start * dim;
        let end = (vis_start + vis_count) * dim;
        let mut tokens = out.data[start..end].to_vec();
        for row in tokens.chunks_exact_mut(dim) {
            l2_normalize_in_place(row);
        }

        let (grid_w, grid_h) = if out.grid_w > 0
            && out.grid_h > 0
            && (out.grid_w as usize) * (out.grid_h as usize) == vis_count
        {
            (out.grid_w, out.grid_h)
        } else {
            infer_grid(vis_count, rgb.width, rgb.height)
        };

        Ok(MultiVectorImageOutput {
            grid_h,
            grid_w,
            dim,
            tokens,
        })
    }

    fn embed_query_tokens(&self, query: &str) -> Result<(usize, Vec<f32>), MlError> {
        let rendered = format!("{QUERY_PREFIX}{query}");
        let mut out = self.engine.embed_text(&rendered)?;
        let dim = out.n_embd_out;
        for row in out.data.chunks_exact_mut(dim) {
            l2_normalize_in_place(row);
        }
        Ok((dim, out.data))
    }
}

fn infer_grid(vis_count: usize, img_w: u32, img_h: u32) -> (u32, u32) {
    let target_aspect = img_w.max(1) as f32 / img_h.max(1) as f32;
    let mut best = (vis_count as u32, 1u32);
    let mut best_err = f32::MAX;
    for h in 1..=vis_count {
        if vis_count % h == 0 {
            let w = vis_count / h;
            let err = ((w as f32 / h as f32) - target_aspect).abs();
            if err < best_err {
                best_err = err;
                best = (w as u32, h as u32);
            }
        }
    }
    best
}
