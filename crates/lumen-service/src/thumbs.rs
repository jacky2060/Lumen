use image::imageops::FilterType;
use image::ImageFormat;
use lumen_core::AssetKind;
use lumen_media::{decode_image, extract_video_poster, load_os_thumbnail, resolve_thumb_key};
use lumen_store::PersonCover;
use parking_lot::{Condvar, Mutex};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

pub const GRID_THUMB_EDGE: u32 = 256;

#[derive(Debug, Clone)]
pub struct ThumbJob {
    pub asset_id: i64,
    pub path: PathBuf,
    pub sha256: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub kind: AssetKind,
    pub orientation: Option<u32>,
    pub max_edge: u32,
}

impl ThumbJob {
    pub fn dest_path(&self, thumb_root: &Path) -> PathBuf {
        let base = resolve_thumb_key(&self.sha256, &self.path, self.size_bytes, self.mtime_ms);
        let prefix = if base.len() >= 2 { &base[..2] } else { "00" };
        thumb_root
            .join(prefix)
            .join(format!("{base}_{}.jpg", self.max_edge))
    }
}

/// Fast synchronous check for an already-cached JPEG on disk (reuses legacy 512px SHA-256 cache).
pub fn find_existing_thumb_path(
    thumb_root: &Path,
    sha256: &str,
    path: &Path,
    size_bytes: u64,
    mtime_ms: i64,
    max_edge: u32,
) -> Option<PathBuf> {
    let base = resolve_thumb_key(sha256, path, size_bytes, mtime_ms);
    let prefix = if base.len() >= 2 { &base[..2] } else { "00" };
    let exact = thumb_root.join(prefix).join(format!("{base}_{max_edge}.jpg"));
    if exact.exists() {
        return Some(exact);
    }
    if sha256.len() >= 2 && max_edge != 512 {
        let legacy = thumb_root
            .join(&sha256[..2])
            .join(format!("{sha256}_512.jpg"));
        if legacy.exists() {
            return Some(legacy);
        }
    }
    None
}

/// Generates (or returns cached) padded square JPEG crop for a person cluster avatar.
pub fn ensure_face_cover_path(thumb_root: &Path, cover: &PersonCover) -> Option<PathBuf> {
    let faces_dir = thumb_root.join("faces");
    let dest = faces_dir.join(format!("{}.jpg", cover.face_id));
    if dest.exists() {
        return Some(dest);
    }
    if cover.asset_sha256.len() < 2 {
        return None;
    }
    let src_path = thumb_root
        .join(&cover.asset_sha256[..2])
        .join(format!("{}_512.jpg", cover.asset_sha256));
    let fallback_path = thumb_root
        .join(&cover.asset_sha256[..2])
        .join(format!("{}_256.jpg", cover.asset_sha256));
    let open_path = if src_path.exists() {
        src_path
    } else if fallback_path.exists() {
        fallback_path
    } else {
        return None;
    };
    let img = image::open(open_path).ok()?;
    let (x, y, side) = crate::helpers::compute_padded_square_crop(
        img.width(),
        img.height(),
        cover.left,
        cover.top,
        cover.right,
        cover.bottom,
        1.45,
    )?;
    let cropped = img.crop_imm(x, y, side, side);
    let _ = write_jpg_atomic(&dest, &cropped);
    dest.exists().then_some(dest)
}

struct QueueState {
    pending: VecDeque<ThumbJob>,
    in_flight: HashSet<i64>,
    stopped: bool,
}

/// Bounded viewport-prioritized background thumbnail generator that persists JPEGs to disk
/// and emits their paths (zero pixel buffers cross FFI).
pub struct DiskThumbLoader {
    state: Arc<(Mutex<QueueState>, Condvar)>,
    thumb_root: PathBuf,
    shutdown: AtomicBool,
}

impl DiskThumbLoader {
    pub fn new(
        thumb_root: PathBuf,
        worker_count: usize,
        on_ready: impl Fn(i64, String) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let state = Arc::new((
            Mutex::new(QueueState {
                pending: VecDeque::new(),
                in_flight: HashSet::new(),
                stopped: false,
            }),
            Condvar::new(),
        ));
        let loader = Arc::new(Self {
            state,
            thumb_root,
            shutdown: AtomicBool::new(false),
        });
        let on_ready = Arc::new(on_ready);
        let workers = worker_count.clamp(1, 8);
        for i in 0..workers {
            let l = loader.clone();
            let cb = on_ready.clone();
            let _ = thread::Builder::new()
                .name(format!("lumen-svc-thumb-{i}"))
                .spawn(move || l.worker_loop(cb));
        }
        loader
    }

    pub fn request_visible(&self, items: Vec<ThumbJob>) {
        if items.is_empty() {
            return;
        }
        let (lock, cv) = &*self.state;
        let mut s = lock.lock();
        let mut pushed = 0usize;
        for req in items.into_iter().rev() {
            if s.in_flight.contains(&req.asset_id) {
                continue;
            }
            s.pending.retain(|e| e.asset_id != req.asset_id);
            s.pending.push_front(req);
            pushed += 1;
        }
        while s.pending.len() > 260 {
            s.pending.pop_back();
        }
        if pushed > 0 {
            cv.notify_all();
        }
    }

    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        let mut s = lock.lock();
        s.stopped = true;
        s.pending.clear();
        cv.notify_all();
    }

    fn worker_loop(&self, on_ready: Arc<dyn Fn(i64, String) + Send + Sync>) {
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
                s.in_flight.insert(next.asset_id);
                next
            };

            let path_opt = ensure_thumb_file(&self.thumb_root, &req);

            {
                let (lock, _) = &*self.state;
                let mut s = lock.lock();
                s.in_flight.remove(&req.asset_id);
            }

            if let Some(path) = path_opt {
                on_ready(req.asset_id, path.to_string_lossy().into_owned());
            }
        }
    }
}

pub fn ensure_thumb_file(thumb_root: &Path, req: &ThumbJob) -> Option<PathBuf> {
    if let Some(hit) = find_existing_thumb_path(
        thumb_root,
        &req.sha256,
        &req.path,
        req.size_bytes,
        req.mtime_ms,
        req.max_edge,
    ) {
        return Some(hit);
    }

    let dest = req.dest_path(thumb_root);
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

    write_jpg_atomic(&dest, &thumb).ok()?;
    Some(dest)
}

pub fn write_jpg_atomic(dest: &Path, img: &image::DynamicImage) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let rgb = img.to_rgb8();
    let tmp = dest.with_extension(format!(
        "jpg.{}.tmp",
        std::thread::current().name().unwrap_or("w")
    ));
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

    #[test]
    fn thumb_queue_prioritizes_front_and_dedups() {
        let mut pending: VecDeque<ThumbJob> = VecDeque::new();
        let mk = |id| ThumbJob {
            asset_id: id,
            path: PathBuf::from(format!("/tmp/{id}.jpg")),
            sha256: String::new(),
            size_bytes: 10,
            mtime_ms: 1,
            kind: AssetKind::Image,
            orientation: None,
            max_edge: 256,
        };
        for req in [mk(1), mk(2), mk(3)].into_iter().rev() {
            pending.push_front(req);
        }
        pending.retain(|e| e.asset_id != 3);
        pending.push_front(mk(3));
        assert_eq!(pending.front().unwrap().asset_id, 3);
        assert_eq!(pending.len(), 3);
    }
}
