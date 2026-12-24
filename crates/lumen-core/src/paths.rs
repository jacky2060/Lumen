use crate::error::{LumenError, Result};
#[cfg(not(target_os = "android"))]
use directories::ProjectDirs;
use std::path::{Path, PathBuf};

/// Standard XDG locations for Lumen state, config, models, and thumbnails.
#[derive(Debug, Clone)]
pub struct LumenPaths {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
}

impl LumenPaths {
    #[cfg(not(target_os = "android"))]
    pub fn xdg() -> Result<Self> {
        let proj = ProjectDirs::from("io", "lumen", "lumen")
            .ok_or_else(|| LumenError::Config("Could not determine XDG directories".into()))?;
        Ok(Self {
            config_dir: proj.config_dir().to_path_buf(),
            data_dir: proj.data_dir().to_path_buf(),
            cache_dir: proj.cache_dir().to_path_buf(),
        })
    }

    /// Creates an isolated root (useful for tests or portable invocations).
    pub fn from_root(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        Self {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        }
    }

    pub fn config_file(&self) -> PathBuf {
        self.config_dir.join("config.toml")
    }

    pub fn db_file(&self) -> PathBuf {
        self.data_dir.join("lumen.db")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.cache_dir.join("models")
    }

    pub fn thumbs_dir(&self) -> PathBuf {
        self.cache_dir.join("thumbs")
    }

    pub fn model_group_dir(&self, group: &str) -> PathBuf {
        self.models_dir().join(group)
    }

    /// Ensures all base directories exist on disk.
    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            &self.config_dir,
            &self.data_dir,
            &self.cache_dir,
            &self.models_dir(),
            &self.thumbs_dir(),
        ] {
            std::fs::create_dir_all(dir).map_err(|e| LumenError::io_path(dir, e))?;
        }
        Ok(())
    }
}
