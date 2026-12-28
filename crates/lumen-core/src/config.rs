use crate::error::{LumenError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const DEFAULT_IGNORE_GLOBS: &[&str] = &[
    ".*",
    "**/.*",
    "**/.git/**",
    "**/node_modules/**",
    "*.tmp",
    "*.part",
    "*.crdownload",
    "*.swp",
    "*~",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionPreference {
    #[default]
    WebGpuThenCpu,
    CpuOnly,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SearchEngineKind {
    #[default]
    EmbeddingGemma2,
    #[serde(rename = "embeddinggemma2-gguf")]
    EmbeddingGemma2Gguf,
    Siglip2NaflexBaseInt8,
    #[serde(rename = "siglip2-patch32-w8a8")]
    Siglip2Patch32W8A8,
    ClipVitB32,
    #[serde(rename = "colqwen35")]
    ColQwen35,
    #[serde(rename = "colqwen35-gguf")]
    ColQwen35Gguf,
    #[serde(rename = "pplx-embed-v2-late-gguf")]
    PplxEmbedV2LateGguf,
}

/// EmbeddingGemma 2 Matryoshka (MRL) dimension used in RAM for search.
/// SQLite always persists the full 768-d f16 vector so switching requires zero re-indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MrlDim {
    #[serde(rename = "768")]
    #[default]
    Full768,
    #[serde(rename = "512")]
    Dim512,
    #[serde(rename = "256")]
    Dim256,
}

impl MrlDim {
    pub fn as_usize(self) -> usize {
        match self {
            Self::Full768 => 768,
            Self::Dim512 => 512,
            Self::Dim256 => 256,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum HandoverAuthMode {
    #[default]
    Bearer,
    Hmac,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum HandoverSinkMode {
    #[default]
    Local,
    Server,
    Both,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HandoverConfig {
    pub enabled: bool,
    pub server_url: String,
    pub local_url: Option<String>,
    pub access_secret: String,
    pub auth_mode: HandoverAuthMode,
    pub sink_mode: HandoverSinkMode,
    pub remote_search: bool,
    pub pinned_engine: Option<String>,
}

impl Default for HandoverConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            server_url: String::new(),
            local_url: None,
            access_secret: String::new(),
            auth_mode: HandoverAuthMode::Bearer,
            sink_mode: HandoverSinkMode::Local,
            remote_search: false,
            pinned_engine: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeMode {
    #[default]
    System,
    Dark,
    Light,
    Amoled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoScanConfig {
    /// Run enabled & installed AI pipelines automatically after startup SourceSync.
    pub run_on_startup: bool,
    /// Include Smart Search embeddings (+ category rescore) in startup & Scan All.
    pub embed_enabled: bool,
    /// Include Face detection & clustering in startup & Scan All.
    pub face_enabled: bool,
    /// Include OCR text extraction (FTS5) in startup & Scan All.
    pub ocr_enabled: bool,
    /// Skip auto-running a pipeline on startup when pending count exceeds this (0 = unlimited).
    pub max_auto_pending: usize,
    /// Paused flags set ONLY on explicit user Stop/Cancel or fatal error (never on app exit).
    pub embed_paused: bool,
    pub face_paused: bool,
    pub ocr_paused: bool,
}

impl Default for AutoScanConfig {
    fn default() -> Self {
        Self {
            run_on_startup: true,
            embed_enabled: true,
            face_enabled: true,
            ocr_enabled: true,
            max_auto_pending: 0,
            embed_paused: false,
            face_paused: false,
            ocr_paused: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LumenConfig {
    pub watched_dirs: Vec<PathBuf>,
    pub ignore_globs: Vec<String>,
    pub thumbnail_max_edge: u32,
    pub video_max_frames: usize,
    pub active_search_engine: SearchEngineKind,
    pub eg2_mrl_dim: MrlDim,
    pub default_execution_provider: ExecutionPreference,
    pub model_ep_overrides: BTreeMap<String, ExecutionPreference>,
    #[serde(default)]
    pub intra_op_threads: Option<usize>,
    #[serde(default)]
    pub near_duplicate_threshold_override: Option<f32>,
    #[serde(default)]
    pub d1_verify_enabled: bool,
    #[serde(default = "default_d1_threshold")]
    pub d1_threshold: f32,
    #[serde(default = "default_d1_max_candidates")]
    pub d1_max_candidates: usize,
    #[serde(default = "default_colqwen_max_tokens")]
    pub colqwen_image_max_tokens: u32,
    #[serde(default)]
    pub active_verifier_model: String,
    pub theme_mode: ThemeMode,
    pub active_face_model: String,
    pub auto_scan: AutoScanConfig,
    pub handover: HandoverConfig,
}

fn default_d1_threshold() -> f32 {
    0.30
}

fn default_d1_max_candidates() -> usize {
    40
}

fn default_colqwen_max_tokens() -> u32 {
    384
}

impl Default for LumenConfig {
    fn default() -> Self {
        Self {
            watched_dirs: Vec::new(),
            ignore_globs: DEFAULT_IGNORE_GLOBS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            thumbnail_max_edge: 512,
            video_max_frames: 12,
            active_search_engine: SearchEngineKind::EmbeddingGemma2,
            eg2_mrl_dim: MrlDim::Full768,
            default_execution_provider: if cfg!(target_os = "android") {
                ExecutionPreference::Auto
            } else {
                ExecutionPreference::WebGpuThenCpu
            },
            model_ep_overrides: BTreeMap::new(),
            intra_op_threads: None,
            near_duplicate_threshold_override: None,
            d1_verify_enabled: false,
            d1_threshold: default_d1_threshold(),
            d1_max_candidates: default_d1_max_candidates(),
            colqwen_image_max_tokens: default_colqwen_max_tokens(),
            active_verifier_model: String::new(),
            theme_mode: ThemeMode::System,
            active_face_model: "face-balanced".to_string(),
            auto_scan: AutoScanConfig::default(),
            handover: HandoverConfig::default(),
        }
    }
}

impl LumenConfig {
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path).map_err(|e| LumenError::io_path(path, e))?;
        toml::from_str(&raw).map_err(|e| LumenError::Config(format!("{}: {e}", path.display())))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| LumenError::io_path(parent, e))?;
        }
        let serialized =
            toml::to_string_pretty(self).map_err(|e| LumenError::Serialization(e.to_string()))?;
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, serialized).map_err(|e| LumenError::io_path(&tmp, e))?;
        std::fs::rename(&tmp, path).map_err(|e| LumenError::io_path(path, e))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theme_mode_defaults_to_system_and_roundtrips() {
        let legacy: LumenConfig = toml::from_str("thumbnail_max_edge = 512\n").unwrap();
        assert_eq!(legacy.theme_mode, ThemeMode::System);
        assert_eq!(legacy.active_face_model, "face-balanced");
        assert_eq!(legacy.active_search_engine, SearchEngineKind::EmbeddingGemma2);

        for mode in [
            ThemeMode::System,
            ThemeMode::Dark,
            ThemeMode::Light,
            ThemeMode::Amoled,
        ] {
            let mut cfg = LumenConfig::default();
            cfg.theme_mode = mode;
            let raw = toml::to_string_pretty(&cfg).unwrap();
            let parsed: LumenConfig = toml::from_str(&raw).unwrap();
            assert_eq!(parsed.theme_mode, mode);
        }
    }

    #[test]
    fn auto_scan_config_defaults_and_roundtrips() {
        let legacy: LumenConfig = toml::from_str("thumbnail_max_edge = 512\n").unwrap();
        assert!(legacy.auto_scan.run_on_startup);
        assert!(legacy.auto_scan.embed_enabled);
        assert!(legacy.auto_scan.face_enabled);
        assert!(legacy.auto_scan.ocr_enabled);
        assert_eq!(legacy.auto_scan.max_auto_pending, 0);
        assert!(!legacy.auto_scan.embed_paused);
        assert!(!legacy.auto_scan.face_paused);
        assert!(!legacy.auto_scan.ocr_paused);

        let mut cfg = LumenConfig::default();
        cfg.auto_scan.ocr_enabled = false;
        cfg.auto_scan.face_paused = true;
        cfg.auto_scan.max_auto_pending = 250;
        let raw = toml::to_string_pretty(&cfg).unwrap();
        let parsed: LumenConfig = toml::from_str(&raw).unwrap();
        assert!(!parsed.auto_scan.ocr_enabled);
        assert!(parsed.auto_scan.face_paused);
        assert_eq!(parsed.auto_scan.max_auto_pending, 250);
    }
}
