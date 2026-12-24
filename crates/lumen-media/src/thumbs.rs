use crate::decode::decode_image;
use crate::video::extract_video_poster;
use image::{DynamicImage, ImageFormat};
use lru::LruCache;
use lumen_core::{AssetKind, LumenError, Result};
use parking_lot::Mutex;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ThumbnailKey {
    pub sha256: String,
    pub max_edge: u32,
}

/// Persistent disk thumbnail cache (`$XDG_CACHE_HOME/lumen/thumbs/<ab>/<sha>_<edge>.jpg`)
/// paired with a bounded in-memory LRU cache.
pub struct ThumbnailCache {
    root: PathBuf,
    memory: Mutex<LruCache<ThumbnailKey, DynamicImage>>,
}

impl ThumbnailCache {
    pub fn new(root: PathBuf, memory_capacity: usize) -> Result<Self> {
        std::fs::create_dir_all(&root).map_err(|e| LumenError::io_path(&root, e))?;
        let cap = NonZeroUsize::new(memory_capacity.max(1)).unwrap();
        Ok(Self {
            root,
            memory: Mutex::new(LruCache::new(cap)),
        })
    }

    pub fn disk_path(&self, key: &ThumbnailKey) -> PathBuf {
        let prefix = if key.sha256.len() >= 2 {
            &key.sha256[..2]
        } else {
            "00"
        };
        self.root
            .join(prefix)
            .join(format!("{}_{}.jpg", key.sha256, key.max_edge))
    }

    pub fn exists_on_disk(&self, key: &ThumbnailKey) -> bool {
        self.disk_path(key).exists()
    }

    /// Generates and caches a JPEG thumbnail atomically if not already present.
    pub fn get_or_generate(
        &self,
        key: &ThumbnailKey,
        source_path: &Path,
        kind: AssetKind,
        orientation: Option<u32>,
    ) -> Result<PathBuf> {
        let dest = self.disk_path(key);
        if dest.exists() {
            return Ok(dest);
        }

        let thumb = match kind {
            AssetKind::Image => decode_image(source_path, orientation)?.into_thumbnail(key.max_edge),
            AssetKind::Video => extract_video_poster(source_path, key.max_edge)?,
        };

        self.write_atomic(&dest, &thumb)?;
        self.memory.lock().put(key.clone(), thumb);
        Ok(dest)
    }

    /// Saves an already-decoded image as a cached JPEG thumbnail (avoids double-decoding).
    pub fn store_decoded(&self, key: &ThumbnailKey, image: crate::decode::DecodedImage) -> Result<PathBuf> {
        let dest = self.disk_path(key);
        if dest.exists() {
            return Ok(dest);
        }
        let thumb = image.into_thumbnail(key.max_edge);
        self.write_atomic(&dest, &thumb)?;
        self.memory.lock().put(key.clone(), thumb);
        Ok(dest)
    }

    pub fn get_memory(&self, key: &ThumbnailKey) -> Option<DynamicImage> {
        self.memory.lock().get(key).cloned()
    }

    fn write_atomic(&self, dest: &Path, image: &DynamicImage) -> Result<()> {
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| LumenError::io_path(parent, e))?;
        }
        let rgb = image.to_rgb8();
        let tmp = dest.with_extension(format!("jpg.{}.tmp", std::process::id()));
        {
            let mut file = std::fs::File::create(&tmp).map_err(|e| LumenError::io_path(&tmp, e))?;
            rgb.write_to(&mut file, ImageFormat::Jpeg)
                .map_err(|e| LumenError::MediaDecode {
                    path: tmp.clone(),
                    message: format!("failed to encode thumbnail: {e}"),
                })?;
        }
        std::fs::rename(&tmp, dest).map_err(|e| LumenError::io_path(dest, e))?;
        Ok(())
    }
}
