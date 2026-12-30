use lumen_core::{ExecutionPreference, ModelId, RevisionTag, SearchEngineKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error type shared across all ML inference backends and preprocessors.
#[derive(Debug, Error)]
pub enum MlError {
    #[error("Model not installed: {0}")]
    ModelNotAvailable(String),

    #[error("Model manifest error: {0}")]
    Manifest(String),

    #[error("Model download/import error: {0}")]
    Download(String),

    #[error("Checksum mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },

    #[error("Preprocessing error: {0}")]
    Preprocess(String),

    #[error("Inference runtime error: {0}")]
    Runtime(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Operation cancelled")]
    Cancelled,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Tightly-packed 8-bit RGB image frame passed across the inference boundary.
#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// Row-major `R, G, B` bytes (`len == width * height * 3`).
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, MlError> {
        let expected = width as usize * height as usize * 3;
        if data.len() != expected {
            return Err(MlError::InvalidInput(format!(
                "RgbFrame size mismatch: expected {expected} bytes for {width}x{height}, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}

/// Static description of an active embedding model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: ModelId,
    pub revision_tag: RevisionTag,
    pub engine_kind: SearchEngineKind,
    /// Stored embedding dimension (512 CLIP | 768 SigLIP2 Base / EG2).
    pub stored_dim: usize,
    pub supports_video: bool,
    pub supports_mrl: bool,
    pub default_threshold: f32,
    /// Active execution provider reported by the backend (e.g., "webgpu", "cpu", "handover").
    pub active_ep: String,
}

/// Pure trait implemented by `lumen-ml-ort`, `Handover`, or any future inference engine.
pub trait EmbeddingEngine: Send + Sync {
    fn descriptor(&self) -> &ModelDescriptor;
    fn embed_image(&self, rgb: &RgbFrame) -> Result<Vec<f32>, MlError>;
    fn embed_video(&self, frames: &[RgbFrame]) -> Result<Vec<f32>, MlError>;
    fn embed_text(&self, query: &str) -> Result<Vec<f32>, MlError>;

    /// Encodes multiple queries, allowing engines with dynamic batch dims to amortize weight reads.
    fn embed_text_batch(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>, MlError> {
        queries.iter().map(|q| self.embed_text(q)).collect()
    }
}

/// Multi-vector output for a single image (image patch tokens only, row-major `[grid_h * grid_w, dim]`).
#[derive(Debug, Clone)]
pub struct MultiVectorImageOutput {
    pub grid_h: u32,
    pub grid_w: u32,
    pub dim: usize,
    pub tokens: Vec<f32>,
}

/// Pure trait implemented by late-interaction multi-vector engines such as `ColQwen3.5` and `pplx-embed-v2-late`.
pub trait MultiVectorEmbeddingEngine: Send + Sync {
    fn descriptor(&self) -> &ModelDescriptor;
    fn embed_image_tokens(&self, rgb: &RgbFrame) -> Result<MultiVectorImageOutput, MlError>;
    fn embed_query_tokens(&self, query: &str) -> Result<(usize, Vec<f32>), MlError>;

    /// Number of trailing query padding tokens appended by `embed_query_tokens`
    /// (`10` for `ColQwen3.5`, `0` for `pplx-embed-v2-late`).
    fn query_pad_tokens(&self) -> usize {
        0
    }
}

/// Score returned by a Stage-2 search verifier such as `LiquidAI/d1-2B-ONNX`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VerifyScore {
    pub p_yes: f32,
    pub u_wt: f32,
    /// Composite score used for filtering (`sqrt(p_yes * u_wt)` for `d1-2B` 2Q packed).
    pub score: f32,
}

/// Pure trait implemented by Stage-2 visual search verifiers.
pub trait SearchVerifier: Send + Sync {
    fn active_ep(&self) -> &str;
    /// Verifies whether `rgb` matches `query`. When `cache_key` (`(asset_id, mtime_ms)`) is
    /// provided, implementations may reuse cached vision encoder features across queries.
    fn verify_candidate(
        &self,
        rgb: &RgbFrame,
        query: &str,
        cache_key: Option<(i64, i64)>,
    ) -> Result<VerifyScore, MlError>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedFace {
    /// Normalized bounding box `[0.0, 1.0]`.
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub confidence: f32,
    /// Five facial landmarks in normalized `[0.0, 1.0]` coordinates:
    /// right eye, left eye, nose tip, right mouth corner, left mouth corner.
    pub landmarks: [(f32, f32); 5],
}

pub trait FaceDetector: Send + Sync {
    fn detect(&self, rgb: &RgbFrame, score_threshold: f32) -> Result<Vec<DetectedFace>, MlError>;
}

pub trait FaceEmbedder: Send + Sync {
    fn embed_aligned(&self, aligned_112x112: &RgbFrame) -> Result<Vec<f32>, MlError>;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScriptPack(pub String);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub quad: [(f32, f32); 4],
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrLine {
    pub text: String,
    pub quad: [(f32, f32); 4],
    pub confidence: f32,
    pub words: Vec<OcrWord>,
    pub script: ScriptPack,
}

pub trait OcrEngine: Send + Sync {
    fn recognize_tile(
        &self,
        tile: &RgbFrame,
        active_scripts: &[ScriptPack],
    ) -> Result<Vec<OcrLine>, MlError>;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PromptPoint {
    pub x: f32,
    pub y: f32,
    pub is_positive: bool,
}

#[derive(Debug, Clone)]
pub struct EncodedImageHandle {
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    /// Backend-opaque cached embedding tensor.
    pub embedding: Vec<f32>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct MaskBitmap {
    pub width: u32,
    pub height: u32,
    /// Single-channel alpha mask `0..=255`.
    pub alpha: Vec<u8>,
}

pub trait CutoutEngine: Send + Sync {
    fn encode_image(&mut self, rgb: &RgbFrame) -> Result<EncodedImageHandle, MlError>;
    fn decode_mask(
        &self,
        handle: &EncodedImageHandle,
        prompts: &[PromptPoint],
    ) -> Result<MaskBitmap, MlError>;
}

/// Downloadable/importable artifact entry in `models-manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArtifactSpec {
    pub file_name: String,
    pub url: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub optional: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGroupSpec {
    pub id: String,
    pub display_name: String,
    pub category: String,
    pub revision_tag: String,
    pub license: String,
    pub description: String,
    #[serde(default)]
    pub is_desktop_heavy: bool,
    #[serde(default)]
    pub deprecated: bool,
    #[serde(default = "default_model_backend")]
    pub backend: String,
    #[serde(default)]
    pub image_max_tokens: Option<u32>,
    #[serde(default)]
    pub unrolled_pad_len: Option<usize>,
    #[serde(default)]
    pub decoder_file: Option<String>,
    pub artifacts: Vec<ModelArtifactSpec>,
}

fn default_model_backend() -> String {
    "ort".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub groups: Vec<ModelGroupSpec>,
}

impl ModelManifest {
    pub fn find_group(&self, id: &str) -> Option<&ModelGroupSpec> {
        self.groups.iter().find(|g| g.id == id)
    }
}

/// Effective execution preference helper for a model group.
pub fn resolve_ep(
    model_id: &str,
    default_ep: ExecutionPreference,
    overrides: &std::collections::BTreeMap<String, ExecutionPreference>,
) -> ExecutionPreference {
    overrides.get(model_id).copied().unwrap_or(default_ep)
}
