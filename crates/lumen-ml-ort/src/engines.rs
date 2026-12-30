use crate::model_manager::ModelManager;
use crate::session::{create_session, encoder_thread_count};
use lumen_core::{ExecutionPreference, ModelId, RevisionTag, SearchEngineKind};
use lumen_ml_api::{EmbeddingEngine, MlError, ModelDescriptor, RgbFrame};
use lumen_ml_preprocess::{
    l2_normalize, media_token_ids, patchify_eg2, patchify_siglip2_naflex, preprocess_clip_image,
    preprocess_siglip2_fixed, video_token_ids, ClipTokenizer, GemmaTextTokenizer,
    Siglip2TextTokenizer, CLIP_INPUT_SIZE, CLIP_MAX_LEN, EG2_AUDIO_FEATURE_DIM, EG2_BOI_ID,
    EG2_EOI_ID, EG2_IMAGE_MAX_SOFT_TOKENS, EG2_IMAGE_TOKEN_ID, EG2_PATCH_DIM,
    EG2_VIDEO_MAX_SOFT_TOKENS, SIGLIP2_P32_256_INPUT_SIZE, SIGLIP2_PATCH_DIM, SIGLIP2_TEXT_MAX_LEN,
};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::collections::BTreeMap;

pub fn engine_group_id(kind: SearchEngineKind) -> &'static str {
    match kind {
        SearchEngineKind::Siglip2NaflexBaseInt8 => "siglip2-naflex-base-int8",
        SearchEngineKind::Siglip2Patch32W8A8 => "siglip2-patch32-256-w8a8",
        SearchEngineKind::EmbeddingGemma2 => "embeddinggemma-2",
        SearchEngineKind::EmbeddingGemma2Gguf => "embeddinggemma-2-gguf",
        SearchEngineKind::ClipVitB32 => "clip-vit-b32",
        SearchEngineKind::ColQwen35 => "colqwen3.5-4.5b-v3",
        SearchEngineKind::ColQwen35Gguf => "colqwen3.5-4.5b-v3-gguf",
        SearchEngineKind::PplxEmbedV2LateGguf => "pplx-embed-v2-late-0.6b-gguf",
    }
}

/// Model-calibrated default cosine similarity threshold for near-duplicate detection.
/// CLIP ViT-B/32 operates in a narrow cone where same-subject photos often score 0.90-0.96,
/// so it requires a tighter threshold than EmbeddingGemma 2 or SigLIP 2.
pub fn default_near_duplicate_threshold(kind: SearchEngineKind) -> f32 {
    match kind {
        SearchEngineKind::ClipVitB32 => 0.985,
        SearchEngineKind::EmbeddingGemma2 | SearchEngineKind::EmbeddingGemma2Gguf => 0.965,
        SearchEngineKind::Siglip2NaflexBaseInt8 | SearchEngineKind::Siglip2Patch32W8A8 => 0.970,
        SearchEngineKind::ColQwen35
        | SearchEngineKind::ColQwen35Gguf
        | SearchEngineKind::PplxEmbedV2LateGguf => 0.965,
    }
}

pub fn engine_descriptor(kind: SearchEngineKind, active_ep: &str) -> ModelDescriptor {
    match kind {
        SearchEngineKind::Siglip2NaflexBaseInt8 => ModelDescriptor {
            id: ModelId("siglip2-naflex-base-int8".into()),
            revision_tag: RevisionTag("siglip2-naflex-base-int8-v1".into()),
            engine_kind: kind,
            stored_dim: 768,
            supports_video: true,
            supports_mrl: false,
            default_threshold: 0.04,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::Siglip2Patch32W8A8 => ModelDescriptor {
            id: ModelId("siglip2-patch32-256-w8a8".into()),
            revision_tag: RevisionTag("siglip2-patch32-256-w8a8-v1".into()),
            engine_kind: kind,
            stored_dim: 768,
            supports_video: true,
            supports_mrl: false,
            default_threshold: 0.04,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::EmbeddingGemma2 => ModelDescriptor {
            id: ModelId("embeddinggemma-2".into()),
            revision_tag: RevisionTag("eg2-v1".into()),
            engine_kind: kind,
            stored_dim: 768,
            supports_video: true,
            supports_mrl: true,
            default_threshold: 0.55,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::EmbeddingGemma2Gguf => ModelDescriptor {
            id: ModelId("embeddinggemma-2-gguf".into()),
            revision_tag: RevisionTag("eg2-gguf-v2".into()),
            engine_kind: kind,
            stored_dim: 768,
            supports_video: true,
            supports_mrl: true,
            default_threshold: 0.55,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::ClipVitB32 => ModelDescriptor {
            id: ModelId("clip-vit-b32".into()),
            revision_tag: RevisionTag("clip-vit-b32-v2".into()),
            engine_kind: kind,
            stored_dim: 512,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.20,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::ColQwen35 => ModelDescriptor {
            id: ModelId("colqwen3.5-4.5b-v3".into()),
            revision_tag: RevisionTag("colqwen35-v1".into()),
            engine_kind: kind,
            stored_dim: 320,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.0,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::ColQwen35Gguf => ModelDescriptor {
            id: ModelId("colqwen3.5-4.5b-v3-gguf".into()),
            revision_tag: RevisionTag("colqwen35-gguf-v1".into()),
            engine_kind: kind,
            stored_dim: 320,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.0,
            active_ep: active_ep.to_string(),
        },
        SearchEngineKind::PplxEmbedV2LateGguf => ModelDescriptor {
            id: ModelId("pplx-embed-v2-late-0.6b-gguf".into()),
            revision_tag: RevisionTag("pplx-late-0.6b-gguf-v1".into()),
            engine_kind: kind,
            stored_dim: 128,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.0,
            active_ep: active_ep.to_string(),
        },
    }
}

/// Opens the requested `SearchEngineKind` with warm text session and lazy vision session.
pub fn open_embedding_engine(
    models: &ModelManager,
    kind: SearchEngineKind,
    default_ep: ExecutionPreference,
    overrides: &BTreeMap<String, ExecutionPreference>,
    need_vision: bool,
) -> Result<Box<dyn EmbeddingEngine>, MlError> {
    let group_id = engine_group_id(kind);
    if !models.is_group_ready(group_id) {
        return Err(MlError::ModelNotAvailable(format!(
            "'{group_id}' is not installed. Download or import it in Settings."
        )));
    }
    let ep = lumen_ml_api::resolve_ep(group_id, default_ep, overrides);
    let has_override = overrides.contains_key(group_id);
    let threads = encoder_thread_count();

    match kind {
        SearchEngineKind::ClipVitB32 => Ok(Box::new(ClipEngine::load(
            models,
            ep,
            has_override,
            threads,
            need_vision,
        )?)),
        SearchEngineKind::EmbeddingGemma2 => {
            Ok(Box::new(EmbeddingGemma2Engine::load(models, ep, threads, need_vision)?))
        }
        SearchEngineKind::Siglip2NaflexBaseInt8 => {
            Ok(Box::new(Siglip2NaflexEngine::load(models, kind, ep, threads, need_vision)?))
        }
        SearchEngineKind::Siglip2Patch32W8A8 => Ok(Box::new(Siglip2Patch32Engine::load(
            models,
            kind,
            ep,
            has_override,
            threads,
            need_vision,
        )?)),
        SearchEngineKind::EmbeddingGemma2Gguf => Err(MlError::InvalidInput(
            "EmbeddingGemma 2 GGUF is handled by lumen-ml-llama".into(),
        )),
        SearchEngineKind::ColQwen35
        | SearchEngineKind::ColQwen35Gguf
        | SearchEngineKind::PplxEmbedV2LateGguf => Err(MlError::InvalidInput(
            "Selected model is a multi-vector engine; use the multi-vector path instead".into(),
        )),
    }
}

// ============================================================================
// CLIP ViT-B/32 (INT8, 512-d)
// ============================================================================

pub struct ClipEngine {
    descriptor: ModelDescriptor,
    text: Mutex<Session>,
    vision: Mutex<Option<Session>>,
    tokenizer: ClipTokenizer,
    vision_path: std::path::PathBuf,
    ep: ExecutionPreference,
    threads: usize,
}

impl ClipEngine {
    pub fn load(
        models: &ModelManager,
        ep: ExecutionPreference,
        explicit_override: bool,
        threads: usize,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = "clip-vit-b32";
        let text_path = models.file_path(group, "text_model_quantized.onnx");
        let vision_path = models.file_path(group, "vision_model_quantized.onnx");
        let vocab_path = models.file_path(group, "vocab.json");
        let merges_path = models.file_path(group, "merges.txt");

        let tokenizer = ClipTokenizer::from_files(&vocab_path, &merges_path)?;
        // Quantized INT8 CLIP runs ~1.7-1.9x faster on CPU at B=1 (confirmed on Intel Arc and RX 570)
        // when default ep is WebGpuThenCpu, unless the user explicitly overrides this model.
        let effective_ep = if !explicit_override && ep == ExecutionPreference::WebGpuThenCpu {
            ExecutionPreference::CpuOnly
        } else {
            ep
        };
        let (text, active_ep) = create_session(&text_path, effective_ep, threads)?;
        let vision = if need_vision {
            Some(create_session(&vision_path, effective_ep, threads)?.0)
        } else {
            None
        };

        Ok(Self {
            descriptor: engine_descriptor(SearchEngineKind::ClipVitB32, active_ep),
            text: Mutex::new(text),
            vision: Mutex::new(vision),
            tokenizer,
            vision_path,
            ep: effective_ep,
            threads,
        })
    }

    fn ensure_vision(&self) -> Result<(), MlError> {
        let mut guard = self.vision.lock();
        if guard.is_none() {
            let (s, _) = create_session(&self.vision_path, self.ep, self.threads)?;
            *guard = Some(s);
        }
        Ok(())
    }
}

impl EmbeddingEngine for ClipEngine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError> {
        self.ensure_vision()?;
        let data = preprocess_clip_image(rgb);
        let tensor = Tensor::from_array((
            [1usize, 3, CLIP_INPUT_SIZE as usize, CLIP_INPUT_SIZE as usize],
            data,
        ))
        .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut guard = self.vision.lock();
        let session = guard.as_mut().unwrap();
        let outputs = session
            .run(ort::inputs!["pixel_values" => tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let out = outputs
            .get("image_embeds")
            .unwrap_or(&outputs[0]);
        let (_, slice) = out
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(l2_normalize(&slice[..slice.len().min(512)]))
    }

    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError> {
        let first = frames
            .first()
            .ok_or_else(|| MlError::InvalidInput("video has no frames".into()))?;
        self.embed_image(first)
    }

    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError> {
        let encoded = self.tokenizer.encode(query);
        // Xenova/clip-vit-base-patch32 text_model_quantized.onnx takes int64 `input_ids`
        // (no `attention_mask` input) and outputs `text_embeds` [1, 512].
        let ids_i64: Vec<i64> = encoded.input_ids.iter().map(|&id| id as i64).collect();
        let ids_tensor = Tensor::from_array(([1usize, CLIP_MAX_LEN], ids_i64))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.text.lock();
        let outputs = session
            .run(ort::inputs!["input_ids" => ids_tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let out = outputs
            .get("text_embeds")
            .unwrap_or(&outputs[0]);
        let (_, slice) = out
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(l2_normalize(&slice[..slice.len().min(512)]))
    }
}

// ============================================================================
// EmbeddingGemma 2 (q4, 768-d, native multi-frame video, MRL)
// ============================================================================

pub struct EmbeddingGemma2Engine {
    descriptor: ModelDescriptor,
    text: Mutex<Session>,
    vision: Mutex<Option<Session>>,
    tokenizer: GemmaTextTokenizer,
    vision_path: std::path::PathBuf,
    ep: ExecutionPreference,
    threads: usize,
}

impl EmbeddingGemma2Engine {
    pub fn load(
        models: &ModelManager,
        ep: ExecutionPreference,
        threads: usize,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = "embeddinggemma-2";
        let text_path = models.file_path(group, "model_q4.onnx");
        let vision_path = models.file_path(group, "vision_encoder_q4.onnx");
        let tok_path = models.file_path(group, "tokenizer.json");

        let tokenizer = GemmaTextTokenizer::from_file(&tok_path)?;
        let (text, active_ep) = create_session(&text_path, ep, threads)?;
        let vision = if need_vision {
            Some(create_session(&vision_path, ep, threads)?.0)
        } else {
            None
        };

        Ok(Self {
            descriptor: engine_descriptor(SearchEngineKind::EmbeddingGemma2, active_ep),
            text: Mutex::new(text),
            vision: Mutex::new(vision),
            tokenizer,
            vision_path,
            ep,
            threads,
        })
    }

    fn ensure_vision(&self) -> Result<(), MlError> {
        let mut guard = self.vision.lock();
        if guard.is_none() {
            let (s, _) = create_session(&self.vision_path, self.ep, self.threads)?;
            *guard = Some(s);
        }
        Ok(())
    }

    fn run_vision(&self, frames: &[RgbFrame], max_soft_tokens: usize) -> Result<(Vec<f32>, Vec<usize>), MlError> {
        self.ensure_vision()?;
        let patchified: Vec<_> = frames
            .iter()
            .map(|f| patchify_eg2(f, max_soft_tokens))
            .collect();
        let batch = patchified.len();
        let max_patches = patchified[0].max_patches;
        let soft_counts: Vec<usize> = patchified.iter().map(|p| p.num_soft_tokens).collect();

        let mut pixels = Vec::with_capacity(batch * max_patches * EG2_PATCH_DIM);
        let mut positions = Vec::with_capacity(batch * max_patches * 2);
        for p in &patchified {
            pixels.extend_from_slice(&p.pixel_values);
            positions.extend_from_slice(&p.position_ids);
        }

        let pixel_tensor = Tensor::from_array(([batch, max_patches, EG2_PATCH_DIM], pixels))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let pos_tensor = Tensor::from_array(([batch, max_patches, 2], positions))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut guard = self.vision.lock();
        let vision = guard.as_mut().unwrap();
        let outputs = vision
            .run(ort::inputs![
                "pixel_values" => pixel_tensor,
                "pixel_position_ids" => pos_tensor
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, features) = outputs["image_features"]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok((features.to_vec(), soft_counts))
    }

    fn run_backbone(
        &self,
        input_ids: Vec<i64>,
        image_features: Vec<f32>,
        video_features: Vec<f32>,
    ) -> Result<Vec<f32>, MlError> {
        let seq = input_ids.len();
        let mask = vec![1i64; seq];
        let img_rows = image_features.len() / EG2_AUDIO_FEATURE_DIM;
        let vid_rows = video_features.len() / EG2_AUDIO_FEATURE_DIM;

        let id_t = Tensor::from_array(([1usize, seq], input_ids))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_t = Tensor::from_array(([1usize, seq], mask))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let img_t = Tensor::from_array(([img_rows, EG2_AUDIO_FEATURE_DIM], image_features))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let vid_t = Tensor::from_array(([vid_rows, EG2_AUDIO_FEATURE_DIM], video_features))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let aud_t = Tensor::from_array(([0usize, EG2_AUDIO_FEATURE_DIM], Vec::<f32>::new()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.text.lock();
        let outputs = session
            .run(ort::inputs![
                "input_ids" => id_t,
                "attention_mask" => mask_t,
                "image_features" => img_t,
                "video_features" => vid_t,
                "audio_features" => aud_t
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, slice) = outputs["sentence_embedding"]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(l2_normalize(&slice[..slice.len().min(768)]))
    }
}

impl EmbeddingEngine for EmbeddingGemma2Engine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError> {
        let (features, soft_counts) = self.run_vision(std::slice::from_ref(rgb), EG2_IMAGE_MAX_SOFT_TOKENS)?;
        let ids = media_token_ids(EG2_BOI_ID, EG2_IMAGE_TOKEN_ID, soft_counts[0], EG2_EOI_ID);
        self.run_backbone(ids, features, Vec::new())
    }

    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError> {
        if frames.is_empty() {
            return Err(MlError::InvalidInput("video has no frames".into()));
        }
        let (features, soft_counts) = self.run_vision(frames, EG2_VIDEO_MAX_SOFT_TOKENS)?;
        let ids = video_token_ids(&soft_counts);
        self.run_backbone(ids, Vec::new(), features)
    }

    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError> {
        let ids = self.tokenizer.encode_query(query)?;
        self.run_backbone(ids, Vec::new(), Vec::new())
    }
}

// ============================================================================
// SigLIP 2 NaFlex (Base 768-d)
// ============================================================================

pub struct Siglip2NaflexEngine {
    descriptor: ModelDescriptor,
    text: Mutex<Session>,
    vision: Mutex<Option<Session>>,
    tokenizer: Siglip2TextTokenizer,
    vision_path: std::path::PathBuf,
    ep: ExecutionPreference,
    threads: usize,
    max_num_patches: usize,
}

impl Siglip2NaflexEngine {
    pub fn load(
        models: &ModelManager,
        kind: SearchEngineKind,
        ep: ExecutionPreference,
        threads: usize,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = engine_group_id(kind);
        let max_num_patches = 576usize;
        let text_path = models.file_path(group, "text_model_int8.onnx");
        let vision_path = models.file_path(group, "vision_model_int8.onnx");
        let tok_path = models.file_path(group, "tokenizer.json");

        // SigLIP 2 vision uses Resize(antialias=true), which ORT WebGPU EP does not implement.
        // Keep vision on CPU under WebGpuThenCpu while letting text_model_int8.onnx run on WebGPU.
        let text_ep = ep;
        let vision_ep = if ep == ExecutionPreference::WebGpuThenCpu {
            ExecutionPreference::CpuOnly
        } else {
            ep
        };

        let tokenizer = Siglip2TextTokenizer::from_file(&tok_path)?;
        let (text, t_ep) = create_session(&text_path, text_ep, threads)?;
        let (vision, active_ep) = if need_vision {
            let (v, v_ep) = create_session(&vision_path, vision_ep, threads)?;
            let label = if t_ep == v_ep {
                t_ep.to_string()
            } else {
                format!("{t_ep}+{v_ep}")
            };
            (Some(v), label)
        } else {
            (None, t_ep.to_string())
        };

        let mut desc = engine_descriptor(kind, t_ep);
        desc.active_ep = active_ep;

        Ok(Self {
            descriptor: desc,
            text: Mutex::new(text),
            vision: Mutex::new(vision),
            tokenizer,
            vision_path,
            ep: vision_ep,
            threads,
            max_num_patches,
        })
    }

    fn ensure_vision(&self) -> Result<(), MlError> {
        let mut guard = self.vision.lock();
        if guard.is_none() {
            let (s, _) = create_session(&self.vision_path, self.ep, self.threads)?;
            *guard = Some(s);
        }
        Ok(())
    }
}

impl EmbeddingEngine for Siglip2NaflexEngine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError> {
        self.ensure_vision()?;
        let p = patchify_siglip2_naflex(rgb, self.max_num_patches);
        let pixel_t = Tensor::from_array(([1usize, p.max_num_patches, SIGLIP2_PATCH_DIM], p.pixel_values))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_t = Tensor::from_array(([1usize, p.max_num_patches], p.pixel_attention_mask))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let shape_t = Tensor::from_array(([1usize, 2], p.spatial_shape.to_vec()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut guard = self.vision.lock();
        let vision = guard.as_mut().unwrap();
        let outputs = vision
            .run(ort::inputs![
                "pixel_values" => pixel_t,
                "pixel_attention_mask" => mask_t,
                "spatial_shapes" => shape_t
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let val = outputs
            .get("embeddings")
            .or_else(|| outputs.get("image_embeds"))
            .or_else(|| outputs.get("pooler_output"))
            .unwrap_or(&outputs[0]);
        let (_, slice) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let dim = self.descriptor.stored_dim.min(slice.len());
        Ok(l2_normalize(&slice[..dim]))
    }

    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError> {
        if frames.is_empty() {
            return Err(MlError::InvalidInput("video has no frames".into()));
        }
        let dim = self.descriptor.stored_dim;
        let mut acc = vec![0.0f32; dim];
        for frame in frames {
            let v = self.embed_image(frame)?;
            for (a, &b) in acc.iter_mut().zip(v.iter()) {
                *a += b;
            }
        }
        Ok(l2_normalize(&acc))
    }

    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError> {
        let mut rows = self.embed_text_batch(&[query])?;
        Ok(rows.pop().unwrap_or_default())
    }

    fn embed_text_batch(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>, MlError> {
        run_siglip2_text_batch(
            &self.text,
            &self.tokenizer,
            self.descriptor.stored_dim,
            queries,
        )
    }
}

// ============================================================================
// SigLIP 2 Fast (patch32-256 static W8A8, 768-d)
// ============================================================================

pub struct Siglip2Patch32Engine {
    descriptor: ModelDescriptor,
    text: Mutex<Session>,
    vision: Mutex<Option<Session>>,
    tokenizer: Siglip2TextTokenizer,
    vision_path: std::path::PathBuf,
    ep: ExecutionPreference,
    threads: usize,
}

impl Siglip2Patch32Engine {
    pub fn load(
        models: &ModelManager,
        kind: SearchEngineKind,
        ep: ExecutionPreference,
        explicit_override: bool,
        threads: usize,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = engine_group_id(kind);
        let text_path = models.file_path(group, "text_model_static.onnx");
        let vision_path = models.file_path(group, "vision_model_static.onnx");
        let tok_path = models.file_path(group, "tokenizer.json");

        // Static QDQ W8A8 runs fastest on CPU at B=1 on both desktop and ARMv8.0-A Android
        // unless the user explicitly overrides this model's execution preference.
        let effective_ep = if !explicit_override && ep == ExecutionPreference::WebGpuThenCpu {
            ExecutionPreference::CpuOnly
        } else {
            ep
        };

        let tokenizer = Siglip2TextTokenizer::from_file(&tok_path)?;
        let (text, active_ep) = create_session(&text_path, effective_ep, threads)?;
        let vision = if need_vision {
            Some(create_session(&vision_path, effective_ep, threads)?.0)
        } else {
            None
        };

        Ok(Self {
            descriptor: engine_descriptor(kind, active_ep),
            text: Mutex::new(text),
            vision: Mutex::new(vision),
            tokenizer,
            vision_path,
            ep: effective_ep,
            threads,
        })
    }

    fn ensure_vision(&self) -> Result<(), MlError> {
        let mut guard = self.vision.lock();
        if guard.is_none() {
            let (s, _) = create_session(&self.vision_path, self.ep, self.threads)?;
            *guard = Some(s);
        }
        Ok(())
    }
}

impl EmbeddingEngine for Siglip2Patch32Engine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError> {
        self.ensure_vision()?;
        let data = preprocess_siglip2_fixed(rgb, SIGLIP2_P32_256_INPUT_SIZE);
        let size = SIGLIP2_P32_256_INPUT_SIZE as usize;
        let pixel_t = Tensor::from_array(([1usize, 3, size, size], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut guard = self.vision.lock();
        let vision = guard.as_mut().unwrap();
        let outputs = vision
            .run(ort::inputs!["pixel_values" => pixel_t])
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let val = outputs
            .get("embeddings")
            .or_else(|| outputs.get("image_embeds"))
            .or_else(|| outputs.get("pooler_output"))
            .unwrap_or(&outputs[0]);
        let (_, slice) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let dim = self.descriptor.stored_dim.min(slice.len());
        Ok(l2_normalize(&slice[..dim]))
    }

    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError> {
        if frames.is_empty() {
            return Err(MlError::InvalidInput("video has no frames".into()));
        }
        let dim = self.descriptor.stored_dim;
        let mut acc = vec![0.0f32; dim];
        for frame in frames {
            let v = self.embed_image(frame)?;
            for (a, &b) in acc.iter_mut().zip(v.iter()) {
                *a += b;
            }
        }
        Ok(l2_normalize(&acc))
    }

    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError> {
        let mut rows = self.embed_text_batch(&[query])?;
        Ok(rows.pop().unwrap_or_default())
    }

    fn embed_text_batch(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>, MlError> {
        run_siglip2_text_batch(
            &self.text,
            &self.tokenizer,
            self.descriptor.stored_dim,
            queries,
        )
    }
}

/// Runs a batch of SigLIP 2 text queries (`[B, 64]`), chunked to keep mobile memory flat.
/// Falls back to sequential `B=1` calls if an ONNX graph rejects `B > 1`.
fn run_siglip2_text_batch(
    text_session: &Mutex<Session>,
    tokenizer: &Siglip2TextTokenizer,
    stored_dim: usize,
    queries: &[&str],
) -> Result<Vec<Vec<f32>>, MlError> {
    const MAX_BATCH: usize = 16;
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    let mut results = Vec::with_capacity(queries.len());
    for chunk in queries.chunks(MAX_BATCH) {
        let b = chunk.len();
        if b == 1 {
            let ids = tokenizer.encode(chunk[0], SIGLIP2_TEXT_MAX_LEN)?;
            let id_t = Tensor::from_array(([1usize, SIGLIP2_TEXT_MAX_LEN], ids))
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let mut session = text_session.lock();
            let outputs = session
                .run(ort::inputs!["input_ids" => id_t])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let val = outputs
                .get("embeddings")
                .or_else(|| outputs.get("text_embeds"))
                .or_else(|| outputs.get("pooler_output"))
                .unwrap_or(&outputs[0]);
            let (_, slice) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let dim = stored_dim.min(slice.len());
            results.push(l2_normalize(&slice[..dim]));
            continue;
        }

        let mut flat_ids = Vec::with_capacity(b * SIGLIP2_TEXT_MAX_LEN);
        for &q in chunk {
            flat_ids.extend_from_slice(&tokenizer.encode(q, SIGLIP2_TEXT_MAX_LEN)?);
        }
        let id_t = Tensor::from_array(([b, SIGLIP2_TEXT_MAX_LEN], flat_ids))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let batch_res: Result<Vec<Vec<f32>>, MlError> = (|| {
            let mut session = text_session.lock();
            let outputs = session
                .run(ort::inputs!["input_ids" => id_t])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let val = outputs
                .get("embeddings")
                .or_else(|| outputs.get("text_embeds"))
                .or_else(|| outputs.get("pooler_output"))
                .unwrap_or(&outputs[0]);
            let (shape, slice) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let row_len = if shape.len() >= 2 && shape[0] == b as i64 {
                shape[1] as usize
            } else if slice.len() % b == 0 {
                slice.len() / b
            } else {
                return Err(MlError::Runtime(format!(
                    "unexpected batched text output shape: {shape:?}"
                )));
            };
            let dim = stored_dim.min(row_len);
            let mut out = Vec::with_capacity(b);
            for i in 0..b {
                let start = i * row_len;
                out.push(l2_normalize(&slice[start..start + dim]));
            }
            Ok(out)
        })();

        match batch_res {
            Ok(rows) => results.extend(rows),
            Err(batch_err) => {
                tracing::debug!(error = %batch_err, "batched SigLIP 2 text failed; falling back to B=1");
                for &q in chunk {
                    let ids = tokenizer.encode(q, SIGLIP2_TEXT_MAX_LEN)?;
                    let id_t = Tensor::from_array(([1usize, SIGLIP2_TEXT_MAX_LEN], ids))
                        .map_err(|e| MlError::Runtime(e.to_string()))?;
                    let mut session = text_session.lock();
                    let outputs = session
                        .run(ort::inputs!["input_ids" => id_t])
                        .map_err(|e| MlError::Runtime(e.to_string()))?;
                    let val = outputs
                        .get("embeddings")
                        .or_else(|| outputs.get("text_embeds"))
                        .or_else(|| outputs.get("pooler_output"))
                        .unwrap_or(&outputs[0]);
                    let (_, slice) = val
                        .try_extract_tensor::<f32>()
                        .map_err(|e| MlError::Runtime(e.to_string()))?;
                    let dim = stored_dim.min(slice.len());
                    results.push(l2_normalize(&slice[..dim]));
                }
            }
        }
    }
    Ok(results)
}
