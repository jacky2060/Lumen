use crate::model_manager::ModelManager;
use crate::session::{create_session, encoder_thread_count, webgpu_supports_f16};
use lru::LruCache;
use lumen_core::ExecutionPreference;
use lumen_ml_api::{MlError, RgbFrame, SearchVerifier, VerifyScore};
use lumen_ml_preprocess::{preprocess_d1_image, D1Tokenizer, D1_IMAGE_HIDDEN_DIM};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::num::NonZeroUsize;
use std::path::Path;

const VISION_LRU_CAP: usize = 64;

#[derive(Clone)]
struct CachedVisionFeatures {
    n_tokens: usize,
    features: Vec<f32>,
}

/// Opt-in Stage-2 visual search verifier backed by `LiquidAI/d1-2B-ONNX`.
///
/// Always uses `vision_encoder_fp16.onnx` + `decoder_q4.onnx` (NOT `decoder_q4f16.onnx`,
/// which silently corrupts logits on Intel Arc WebGPU).
pub struct D1Verifier {
    tokenizer: D1Tokenizer,
    vision: Mutex<Session>,
    decoder: Mutex<Session>,
    cache: Mutex<LruCache<(i64, i64), CachedVisionFeatures>>,
    active_ep: String,
}

impl D1Verifier {
    pub fn load_from_models(
        models: &ModelManager,
        ep: ExecutionPreference,
    ) -> Result<Self, MlError> {
        let group = "d1-2b-verifier";
        if !models.is_group_ready(group) {
            return Err(MlError::ModelNotAvailable(format!(
                "'{group}' is not installed. Download or import it in Settings."
            )));
        }
        let dir = models.group_dir(group);
        let decoder_name = models
            .manifest()
            .find_group(group)
            .and_then(|g| g.decoder_file.as_deref())
            .unwrap_or("decoder_q4.onnx");
        Self::load_from_paths(
            &dir.join("vision_encoder_fp16.onnx"),
            &dir.join(decoder_name),
            &dir.join("tokenizer.json"),
            Some(&dir.join("calibration.json")),
            ep,
        )
    }

    /// Loads directly from an unpacked Hugging Face `LiquidAI/d1-2B-ONNX` directory (`onnx/` subdir).
    pub fn load_from_hf_dir(dir: &Path, ep: ExecutionPreference) -> Result<Self, MlError> {
        Self::load_from_paths(
            &dir.join("onnx").join("vision_encoder_fp16.onnx"),
            &dir.join("onnx").join("decoder_q4.onnx"),
            &dir.join("tokenizer.json"),
            Some(&dir.join("calibration.json")),
            ep,
        )
    }

    pub fn load_from_paths(
        vision_path: &Path,
        decoder_path: &Path,
        tokenizer_path: &Path,
        calibration_path: Option<&Path>,
        ep: ExecutionPreference,
    ) -> Result<Self, MlError> {
        let threads = encoder_thread_count();
        let tokenizer = D1Tokenizer::from_files(tokenizer_path, calibration_path)?;
        // vision_encoder_fp16.onnx requires WebGPU shader-f16; keep decoder_q4.onnx (fp32 act) on GPU.
        let vision_ep = if ep != ExecutionPreference::CpuOnly && !webgpu_supports_f16() {
            ExecutionPreference::CpuOnly
        } else {
            ep
        };
        let (vision, v_ep) = create_session(vision_path, vision_ep, threads)?;
        let (decoder, d_ep) = create_session(decoder_path, ep, threads)?;
        let active_ep = if v_ep == d_ep {
            v_ep.to_string()
        } else {
            format!("{v_ep}+{d_ep}")
        };
        Ok(Self {
            tokenizer,
            vision: Mutex::new(vision),
            decoder: Mutex::new(decoder),
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(VISION_LRU_CAP).unwrap())),
            active_ep,
        })
    }

    fn encode_or_get_cached(
        &self,
        rgb: &RgbFrame,
        cache_key: Option<(i64, i64)>,
    ) -> Result<CachedVisionFeatures, MlError> {
        if let Some(key) = cache_key {
            if let Some(hit) = self.cache.lock().get(&key).cloned() {
                return Ok(hit);
            }
        }
        let pre = preprocess_d1_image(rgb)?;
        let pv_t = Tensor::from_array((
            [pre.gh_b, pre.gw_b, 2usize, 2usize, 1536usize],
            pre.pixel_values,
        ))
        .map_err(|e| MlError::Runtime(e.to_string()))?;

        let features: Vec<f32> = {
            let mut vs = self.vision.lock();
            let outs = vs
                .run(ort::inputs!["pixel_values" => pv_t])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let (_, slice) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            slice.to_vec()
        };
        let entry = CachedVisionFeatures {
            n_tokens: pre.num_image_tokens,
            features,
        };
        if let Some(key) = cache_key {
            self.cache.lock().put(key, entry.clone());
        }
        Ok(entry)
    }
}

impl SearchVerifier for D1Verifier {
    fn active_ep(&self) -> &str {
        &self.active_ep
    }

    fn verify_candidate(
        &self,
        rgb: &RgbFrame,
        query: &str,
        cache_key: Option<(i64, i64)>,
    ) -> Result<VerifyScore, MlError> {
        let vis = self.encode_or_get_cached(rgb, cache_key)?;
        let prompt = self.tokenizer.pack_verify_query(vis.n_tokens, query)?;
        let seq_len = prompt.input_ids.len();

        let ids_t = Tensor::from_array(([1usize, seq_len], prompt.input_ids.clone()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_t = Tensor::from_array(([1usize, seq_len], vec![1i64; seq_len]))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let pos_t = Tensor::from_array(([1usize, seq_len], (0..seq_len as i64).collect::<Vec<_>>()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let img_t = Tensor::from_array(([vis.n_tokens, D1_IMAGE_HIDDEN_DIM], vis.features))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let vid_t = Tensor::from_array(([0usize, D1_IMAGE_HIDDEN_DIM], Vec::<f32>::new()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let qids_t = Tensor::from_array(([1usize, seq_len], prompt.question_ids.clone()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let slots_t = Tensor::from_array(([2usize], prompt.slot_positions.to_vec()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let (vocab, logits) = {
            let mut dec = self.decoder.lock();
            let outs = dec
                .run(ort::inputs![
                    "input_ids" => ids_t,
                    "attention_mask" => mask_t,
                    "position_ids" => pos_t,
                    "image_features" => img_t,
                    "video_features" => vid_t,
                    "question_ids" => qids_t,
                    "slot_positions" => slots_t,
                ])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let (shape, slice) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let vocab = *shape.get(1).unwrap_or(&0) as usize;
            (vocab, slice.to_vec())
        };
        if vocab == 0 || logits.len() < vocab * 2 {
            return Err(MlError::Runtime(format!(
                "d1 decoder returned invalid logits shape len={} vocab={vocab}",
                logits.len()
            )));
        }
        let s = self
            .tokenizer
            .score_logits(&logits[..vocab], &logits[vocab..vocab * 2], &prompt);
        Ok(VerifyScore {
            p_yes: s.p_yes,
            u_wt: s.u_wt,
            score: s.geo_u,
        })
    }
}
