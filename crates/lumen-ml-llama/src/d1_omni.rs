use crate::ffi::{resolve_use_gpu, EngineConfig, LlamaEngine};
use crate::default_thread_count;
use lumen_core::ExecutionPreference;
use lumen_ml_api::{MlError, RgbFrame, SearchVerifier, VerifyScore};
use std::path::Path;

/// Native `llama.cpp` + `libmtmd` Stage-2 visual search verifier backed by `LiquidAI/d1-Omni-2B-GGUF`.
///
/// Mirrors `llama-server`'s `lfm3-d1-omni` calibrated `noul` readout (`max` over `yes`/`Yes`/`YES`
/// vs `no`/`No`/`NO` scaled by `lfm3.decision.temperature.noul`).
pub struct LlamaD1OmniVerifier {
    engine: LlamaEngine,
}

impl LlamaD1OmniVerifier {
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
            n_ctx: 4096,
            n_batch: 4096,
            n_ubatch: 2048,
            n_threads: default_thread_count(),
            embeddings: false,
            pooling_type: -1,
            image_max_tokens: 0,
        })?;
        Ok(Self { engine })
    }
}

impl SearchVerifier for LlamaD1OmniVerifier {
    fn active_ep(&self) -> &str {
        self.engine.active_ep()
    }

    fn verify_candidate(
        &self,
        rgb: &RgbFrame,
        query: &str,
        _cache_key: Option<(i64, i64)>,
    ) -> Result<VerifyScore, MlError> {
        let raw = self.engine.verify_lfm3_d1(query, rgb)?;
        Ok(VerifyScore {
            p_yes: raw.p_noul,
            u_wt: 1.0,
            score: raw.p_noul,
        })
    }
}
