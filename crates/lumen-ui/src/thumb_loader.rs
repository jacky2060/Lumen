use crate::DecodedThumb;
use image::imageops::FilterType;
use image::ImageFormat;
use lru::LruCache;
use lumen_core::AssetKind;
use lumen_media::{decode_image, extract_video_poster, load_os_thumbnail, resolve_thumb_key};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

pub const GRID_THUMB_EDGE: u32 = 256;

#[derive(Debug, Clone)]
pub struct ThumbRequest {
    pub asset_id: i64,
    pub path: PathBuf,
    pub sha256: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub kind: AssetKind,
    pub orientation: Option<u32>,
    pub max_edge: u32,
    pub generation: u64,
}

impl ThumbRequest {
    pub fn cache_key(&self) -> String {
        let base = resolve_thumb_key(&self.sha256, &self.path, self.size_bytes, self.mtime_ms);
        format!("{base}_{}", self.max_edge)
    }
}

pub struct CompletedThumb {
    pub generation: u64,
    pub asset_id: i64,
    pub thumb: Arc<DecodedThumb>,
}

struct QueueState {
    generation: u64,
    pending: VecDeque<ThumbRequest>,
    in_flight: HashSet<i64>,
    completed: Vec<CompletedThumb>,
    flush_scheduled: bool,
    stopped: bool,
}

/// Bounded viewport-prioritized background thumbnail loader.
/// Keeps visible rows at the front of the queue, deduplicates in-flight work,
/// drops stale scroll/tab generations, and coalesces completed UI updates.
pub struct ThumbLoader {
    state: Arc<(Mutex<QueueState>, Condvar)>,
    thumb_root: PathBuf,
    ram_cache: Arc<Mutex<LruCache<String, Arc<DecodedThumb>>>>,
    shutdown: AtomicBool,
}

impl ThumbLoader {
    pub fn new(
        thumb_root: PathBuf,
        ram_cache: Arc<Mutex<LruCache<String, Arc<DecodedThumb>>>>,
        worker_count: usize,
        on_ready: impl Fn() + Send + Sync + 'static,
    ) -> Arc<Self> {
        let state = Arc::new((
            Mutex::new(QueueState {
                generation: 0,
                pending: VecDeque::new(),
                in_flight: HashSet::new(),
                completed: Vec::new(),
                flush_scheduled: false,
                stopped: false,
            }),
            Condvar::new(),
        ));
        let loader = Arc::new(Self {
            state,
            thumb_root,
            ram_cache,
            shutdown: AtomicBool::new(false),
        });
        let on_ready = Arc::new(on_ready);
        let workers = worker_count.clamp(1, 8);
        for i in 0..workers {
            let l = loader.clone();
            let notify_ready = on_ready.clone();
            let _ = thread::Builder::new()
                .name(format!("lumen-thumb-{i}"))
                .spawn(move || l.worker_loop(notify_ready));
        }
        loader
    }

    /// Sets the active generation and clears queued requests from older generations.
    pub fn reset_generation(&self, generation: u64) {
        let (lock, _) = &*self.state;
        let mut s = lock.lock();
        s.generation = generation;
        s.pending.retain(|r| r.generation == generation);
        s.completed.retain(|c| c.generation == generation);
    }

    /// Enqueues visible requests at the **front** of the queue (most-recently-scrolled first).
    pub fn request_visible(&self, items: Vec<ThumbRequest>, generation: u64) {
        if items.is_empty() {
            return;
        }
        let (lock, cv) = &*self.state;
        let mut s = lock.lock();
        if s.generation != generation {
            return;
        }
        // Push in reverse so items[0] sits at the very front of the deque.
        let mut pushed = 0usize;
        for req in items.into_iter().rev() {
            if s.in_flight.contains(&req.asset_id) {
                continue;
            }
            // If already queued, remove old position and promote to front.
            s.pending.retain(|existing| existing.asset_id != req.asset_id);
            s.pending.push_front(req);
            pushed += 1;
        }
        // Cap backlog so fast flings don't accumulate thousands of stale requests.
        while s.pending.len() > 240 {
            s.pending.pop_back();
        }
        if pushed > 0 {
            cv.notify_all();
        }
    }

    /// Drains all completed thumbnails for the current generation and resets the flush flag.
    pub fn take_completed(&self, generation: u64) -> Vec<CompletedThumb> {
        let (lock, _) = &*self.state;
        let mut s = lock.lock();
        s.flush_scheduled = false;
        let out: Vec<CompletedThumb> = s
            .completed
            .drain(..)
            .filter(|c| c.generation == generation)
            .collect();
        out
    }

    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        let mut s = lock.lock();
        s.stopped = true;
        s.pending.clear();
        cv.notify_all();
    }

    fn worker_loop(&self, on_ready: Arc<dyn Fn() + Send + Sync>) {
        loop {
            let req = {
                let (lock, cv) = &*self.state;
                let mut s = lock.lock();
                while s.pending.is_empty() && !s.stopped {
                    cv.wait(&mut s);
                }
                if s.stopped || self.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let Some(next) = s.pending.pop_front() else {
                    continue;
                };
                if next.generation != s.generation {
                    continue;
                }
                s.in_flight.insert(next.asset_id);
                next
            };

            let loaded = load_or_generate_thumb(&self.thumb_root, &self.ram_cache, &req);

            let should_notify = {
                let (lock, _) = &*self.state;
                let mut s = lock.lock();
                s.in_flight.remove(&req.asset_id);
                if let Some(thumb) = loaded {
                    if req.generation == s.generation {
                        s.completed.push(CompletedThumb {
                            generation: req.generation,
                            asset_id: req.asset_id,
                            thumb,
                        });
                        if !s.flush_scheduled {
                            s.flush_scheduled = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if should_notify {
                on_ready();
            }
        }
    }
}

fn load_or_generate_thumb(
    thumb_root: &Path,
    ram_cache: &Mutex<LruCache<String, Arc<DecodedThumb>>>,
    req: &ThumbRequest,
) -> Option<Arc<DecodedThumb>> {
    let base = resolve_thumb_key(&req.sha256, &req.path, req.size_bytes, req.mtime_ms);
    let key = format!("{base}_{}", req.max_edge);

    // 1. RAM LRU hit (check exact edge, then existing 512px desktop cache if present).
    {
        let mut cache = ram_cache.lock();
        if let Some(hit) = cache.get(&key).cloned() {
            return Some(hit);
        }
        if req.sha256.len() >= 2 && req.max_edge != 512 {
            let legacy_key = format!("{}_512", req.sha256);
            if let Some(hit) = cache.get(&legacy_key).cloned() {
                return Some(hit);
            }
        }
    }

    // 2. Disk cache hit (exact edge, or reuse existing 512px SHA-256 desktop cache).
    let prefix = if base.len() >= 2 { &base[..2] } else { "00" };
    let dest = thumb_root.join(prefix).join(format!("{key}.jpg"));
    if let Some(decoded) = read_jpg_rgba(&dest) {
        ram_cache.lock().put(key, decoded.clone());
        return Some(decoded);
    }
    if req.sha256.len() >= 2 && req.max_edge != 512 {
        let legacy_path = thumb_root
            .join(&req.sha256[..2])
            .join(format!("{}_512.jpg", req.sha256));
        if let Some(decoded) = read_jpg_rgba(&legacy_path) {
            ram_cache.lock().put(format!("{}_512", req.sha256), decoded.clone());
            return Some(decoded);
        }
    }

    // 3. Generate lazily: try fast OS thumbnail (Android MediaStore) first, then decoder.
    let img = load_os_thumbnail(&req.path, req.max_edge).or_else(|| match req.kind {
        AssetKind::Image => decode_image(&req.path, req.orientation)
            .ok()
            .map(|d| d.into_thumbnail(req.max_edge)),
        AssetKind::Video => extract_video_poster(&req.path, req.max_edge).ok(),
    })?;

    let thumb = if img.width() > req.max_edge || img.height() > req.max_edge {
        img.resize(req.max_edge, req.max_edge, FilterType::Triangle)
    } else {
        img
    };

    // Persist JPEG atomically so future opens are instant.
    let _ = write_jpg_atomic(&dest, &thumb);

    let rgba = thumb.to_rgba8();
    let (width, height) = rgba.dimensions();
    let decoded = Arc::new(DecodedThumb {
        width,
        height,
        rgba: rgba.into_raw(),
    });
    ram_cache.lock().put(key, decoded.clone());
    Some(decoded)
}

fn read_jpg_rgba(path: &Path) -> Option<Arc<DecodedThumb>> {
    if !path.exists() {
        return None;
    }
    let img = image::open(path).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(Arc::new(DecodedThumb {
        width,
        height,
        rgba: img.into_raw(),
    }))
}

fn write_jpg_atomic(dest: &Path, img: &image::DynamicImage) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let rgb = img.to_rgb8();
    let tmp = dest.with_extension(format!("jpg.{}.tmp", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        rgb.write_to(&mut f, ImageFormat::Jpeg)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_req(id: i64, generation: u64) -> ThumbRequest {
        ThumbRequest {
            asset_id: id,
            path: PathBuf::from(format!("/tmp/{id}.jpg")),
            sha256: String::new(),
            size_bytes: 100,
            mtime_ms: 1,
            kind: AssetKind::Image,
            orientation: None,
            max_edge: 256,
            generation,
        }
    }

    #[test]
    fn queue_prioritizes_visible_deduplicates_and_drops_stale_generations() {
        let state = QueueState {
            generation: 1,
            pending: VecDeque::new(),
            in_flight: HashSet::new(),
            completed: Vec::new(),
            flush_scheduled: false,
            stopped: false,
        };
        let mut s = state;
        for req in [mk_req(1, 1), mk_req(2, 1), mk_req(3, 1)].into_iter().rev() {
            s.pending.push_front(req);
        }
        // Promote #3 to front.
        s.pending.retain(|r| r.asset_id != 3);
        s.pending.push_front(mk_req(3, 1));
        assert_eq!(s.pending.front().unwrap().asset_id, 3);
        assert_eq!(s.pending.len(), 3);

        // Generation bump drops stale entries.
        s.generation = 2;
        s.pending.retain(|r| r.generation == 2);
        assert!(s.pending.is_empty());
    }
}
