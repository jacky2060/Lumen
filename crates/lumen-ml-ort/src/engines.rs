use crate::model_manager::ModelManager;
use crate::session::{create_session, encoder_thread_count};
use lumen_core::{ExecutionPreference, ModelId, RevisionTag, SearchEngineKind};
use lumen_ml_api::{EmbeddingEngine, MlError, ModelDescriptor, RgbFrame};
use lumen_ml_preprocess::{
    l2_normalize, media_token_ids, patchify_eg2, patchify_siglip2_naflex, preprocess_clip_image,
    video_token_ids, ClipTokenizer, GemmaTextTokenizer, Siglip2TextTokenizer, CLIP_INPUT_SIZE,
    CLIP_MAX_LEN, EG2_AUDIO_FEATURE_DIM, EG2_BOI_ID, EG2_EOI_ID, EG2_IMAGE_MAX_SOFT_TOKENS,
    EG2_IMAGE_TOKEN_ID, EG2_PATCH_DIM, EG2_VIDEO_MAX_SOFT_TOKENS, SIGLIP2_DEFAULT_MAX_PATCHES,
    SIGLIP2_PATCH_DIM, SIGLIP2_TEXT_MAX_LEN,
};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::collections::BTreeMap;

pub fn engine_group_id(kind: SearchEngineKind) -> &'static str {
    match kind {
        SearchEngineKind::Siglip2NaflexBase => "siglip2-naflex-base",
        SearchEngineKind::Siglip2NaflexBaseInt8 => "siglip2-naflex-base-int8",
        SearchEngineKind::Siglip2NaflexSo400m => "siglip2-naflex-so400m",
        SearchEngineKind::EmbeddingGemma2 => "embeddinggemma-2",
        SearchEngineKind::ClipVitB32 => "clip-vit-b32",
    }
}

pub fn engine_descriptor(kind: SearchEngineKind, active_ep: &str) -> ModelDescriptor {
    match kind {
        SearchEngineKind::Siglip2NaflexBase => ModelDescriptor {
            id: ModelId("siglip2-naflex-base".into()),
            revision_tag: RevisionTag("siglip2-naflex-base-v1".into()),
            engine_kind: kind,
            stored_dim: 768,
            supports_video: true,
            supports_mrl: false,
            default_threshold: 0.04,
            active_ep: active_ep.to_string(),
        },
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
        SearchEngineKind::Siglip2NaflexSo400m => ModelDescriptor {
            id: ModelId("siglip2-naflex-so400m".into()),
            revision_tag: RevisionTag("siglip2-naflex-so400m-v1".into()),
            engine_kind: kind,
            stored_dim: 1152,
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
        SearchEngineKind::ClipVitB32 => ModelDescriptor {
            id: ModelId("clip-vit-b32".into()),
            revision_tag: RevisionTag("clip-vit-b32-v1".into()),
            engine_kind: kind,
            stored_dim: 512,
            supports_video: false,
            supports_mrl: false,
            default_threshold: 0.20,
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
            "model group '{group_id}' is not installed (run `lumen models download {group_id}` or `lumen models import {group_id} <dir>`)"
        )));
    }
    let ep = lumen_ml_api::resolve_ep(group_id, default_ep, overrides);
    let threads = encoder_thread_count();

    match kind {
        SearchEngineKind::ClipVitB32 => Ok(Box::new(ClipEngine::load(models, ep, threads, need_vision)?)),
        SearchEngineKind::EmbeddingGemma2 => {
            Ok(Box::new(EmbeddingGemma2Engine::load(models, ep, threads, need_vision)?))
        }
        SearchEngineKind::Siglip2NaflexBase
        | SearchEngineKind::Siglip2NaflexBaseInt8
        | SearchEngineKind::Siglip2NaflexSo400m => {
            Ok(Box::new(Siglip2NaflexEngine::load(models, kind, ep, threads, need_vision)?))
        }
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
        threads: usize,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = "clip-vit-b32";
        let text_path = models.file_path(group, "textual_quant.onnx");
        let vision_path = models.file_path(group, "visual_quant.onnx");
        let vocab_path = models.file_path(group, "vocab.json");
        let merges_path = models.file_path(group, "merges.txt");

        let tokenizer = ClipTokenizer::from_files(&vocab_path, &merges_path)?;
        // Quantized INT8 CLIP runs fastest on CPU when default ep is WebGpuThenCpu unless overridden.
        let effective_ep = if ep == ExecutionPreference::WebGpuThenCpu {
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
        let (_, slice) = outputs[0]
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
        let ids_tensor = Tensor::from_array(([1usize, CLIP_MAX_LEN], encoded.input_ids.to_vec()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_tensor =
            Tensor::from_array(([1usize, CLIP_MAX_LEN], encoded.attention_mask.to_vec()))
                .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.text.lock();
        let outputs = session
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, slice) = outputs[0]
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
// SigLIP 2 NaFlex (Base 768-d / SO400M 1152-d)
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
        let is_int8 = kind == SearchEngineKind::Siglip2NaflexBaseInt8;
        let (text_file, vision_file, max_num_patches) = if is_int8 {
            ("text_model_int8.onnx", "vision_model_int8.onnx", 576)
        } else {
            ("text_model.onnx", "vision_model.onnx", SIGLIP2_DEFAULT_MAX_PATCHES)
        };
        let text_path = models.file_path(group, text_file);
        let vision_path = models.file_path(group, vision_file);
        let tok_path = models.file_path(group, "tokenizer.json");

        // Weight-only INT8 (com.microsoft::MatMulNBits) runs fastest and most reliably on CPU
        // unless the user explicitly overrides the execution provider.
        let effective_ep = if is_int8 && ep == ExecutionPreference::WebGpuThenCpu {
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
        let ids = self.tokenizer.encode(query, SIGLIP2_TEXT_MAX_LEN)?;
        let id_t = Tensor::from_array(([1usize, SIGLIP2_TEXT_MAX_LEN], ids))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.text.lock();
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
        let dim = self.descriptor.stored_dim.min(slice.len());
        Ok(l2_normalize(&slice[..dim]))
    }
}
