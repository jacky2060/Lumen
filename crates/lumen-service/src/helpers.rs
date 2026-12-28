use chrono::{Datelike, Local, NaiveDate, TimeZone};
use lumen_core::{AutoScanConfig, ExecutionPreference, MrlDim, SearchEngineKind, ThemeMode};
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic generation tracker preventing stale async completions from overwriting newer UI state.
#[derive(Default)]
pub struct GenerationGate {
    counter: AtomicU64,
}

impl GenerationGate {
    pub fn next(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn current(&self) -> u64 {
        self.counter.load(Ordering::Acquire)
    }

    pub fn is_current(&self, token: u64) -> bool {
        self.counter.load(Ordering::Acquire) == token
    }
}

pub fn format_date_key(ts_secs: i64) -> String {
    Local
        .timestamp_opt(ts_secs, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_default()
}

pub fn format_month_header(year: i32, month: u32) -> String {
    NaiveDate::from_ymd_opt(year, month, 1)
        .map(|d| d.format("%B %Y").to_string())
        .unwrap_or_else(|| "Unknown date".into())
}

pub fn format_day_header(date: NaiveDate, today: NaiveDate) -> String {
    let days_ago = today.signed_duration_since(date).num_days();
    match days_ago {
        0 => "Today".into(),
        1 => "Yesterday".into(),
        2 => "2 days ago".into(),
        _ => date.format("%a, %-d %b %Y").to_string(),
    }
}

pub fn format_face_count(count: usize) -> String {
    if count == 1 {
        "1 face".into()
    } else {
        format!("{count} faces")
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Maps a normalized `[0, 1]` face bounding box into a padded square pixel crop `(x, y, side)`
/// clamped cleanly inside `[0, img_w] x [0, img_h]`.
pub fn compute_padded_square_crop(
    img_w: u32,
    img_h: u32,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    pad_factor: f32,
) -> Option<(u32, u32, u32)> {
    if img_w == 0 || img_h == 0 || right <= left || bottom <= top {
        return None;
    }
    let fw = (right - left) * img_w as f32;
    let fh = (bottom - top) * img_h as f32;
    let cx = (left + right) * 0.5 * img_w as f32;
    let cy = (top + bottom) * 0.5 * img_h as f32;
    let max_side = img_w.min(img_h) as f32;
    let side = (fw.max(fh) * pad_factor.max(1.0)).clamp(1.0, max_side);
    let x0 = (cx - side * 0.5).clamp(0.0, (img_w as f32 - side).max(0.0));
    let y0 = (cy - side * 0.5).clamp(0.0, (img_h as f32 - side).max(0.0));
    let side_u = (side.round() as u32).clamp(1, img_w.min(img_h));
    let x = (x0.round() as u32).min(img_w - side_u);
    let y = (y0.round() as u32).min(img_h - side_u);
    Some((x, y, side_u))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupedGridRow<T> {
    MajorHeader { title: String, count: usize },
    DayHeader { title: String, count: usize },
    Tiles(Vec<T>),
}

fn parse_date_key(date_key: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(date_key, "%Y-%m-%d").ok()
}

pub fn group_tiles_by_date<T: Clone>(
    tiles: &[T],
    cols: usize,
    group_mode: usize,
    today: NaiveDate,
    date_key_of: impl Fn(&T) -> &str,
) -> Vec<GroupedGridRow<T>> {
    if tiles.is_empty() {
        return Vec::new();
    }
    if group_mode == 2 {
        return tiles
            .chunks(cols.max(1))
            .map(|ch| GroupedGridRow::Tiles(ch.to_vec()))
            .collect();
    }

    let mut out = Vec::new();
    let mut i = 0;
    while i < tiles.len() {
        let month_key = parse_date_key(date_key_of(&tiles[i])).map(|d| (d.year(), d.month()));
        let mut month_end = i + 1;
        while month_end < tiles.len()
            && parse_date_key(date_key_of(&tiles[month_end])).map(|d| (d.year(), d.month()))
                == month_key
        {
            month_end += 1;
        }
        let month_slice = &tiles[i..month_end];
        let month_title = match month_key {
            Some((y, m)) => format_month_header(y, m),
            None => "Unknown date".into(),
        };
        out.push(GroupedGridRow::MajorHeader {
            title: month_title,
            count: month_slice.len(),
        });

        if group_mode == 1 {
            for row in month_slice.chunks(cols.max(1)) {
                out.push(GroupedGridRow::Tiles(row.to_vec()));
            }
        } else {
            let mut j = 0;
            while j < month_slice.len() {
                let day_date = parse_date_key(date_key_of(&month_slice[j]));
                let mut day_end = j + 1;
                while day_end < month_slice.len()
                    && parse_date_key(date_key_of(&month_slice[day_end])) == day_date
                {
                    day_end += 1;
                }
                let day_slice = &month_slice[j..day_end];
                if let Some(d) = day_date {
                    out.push(GroupedGridRow::DayHeader {
                        title: format_day_header(d, today),
                        count: day_slice.len(),
                    });
                }
                for row in day_slice.chunks(cols.max(1)) {
                    out.push(GroupedGridRow::Tiles(row.to_vec()));
                }
                j = day_end;
            }
        }
        i = month_end;
    }
    out
}

pub fn scan_progress_fraction(done: usize, total: usize) -> f32 {
    if total == 0 {
        0.0
    } else {
        (done as f32 / total as f32).clamp(0.0, 1.0)
    }
}

pub const MAX_CONSECUTIVE_FAILURES: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineSkipReason {
    Disabled,
    ModelMissing,
    Paused,
    NothingPending,
    TooManyPending { pending: usize, cap: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineDecision {
    Run { pending: usize },
    Skip(PipelineSkipReason),
}

pub fn decide_pipeline_run(
    is_manual_all: bool,
    enabled: bool,
    model_installed: bool,
    paused: bool,
    pending: usize,
    max_auto_pending: usize,
) -> PipelineDecision {
    if !enabled {
        return PipelineDecision::Skip(PipelineSkipReason::Disabled);
    }
    if !model_installed {
        return PipelineDecision::Skip(PipelineSkipReason::ModelMissing);
    }
    if pending == 0 {
        return PipelineDecision::Skip(PipelineSkipReason::NothingPending);
    }
    if !is_manual_all && paused {
        return PipelineDecision::Skip(PipelineSkipReason::Paused);
    }
    if !is_manual_all && max_auto_pending > 0 && pending > max_auto_pending {
        return PipelineDecision::Skip(PipelineSkipReason::TooManyPending {
            pending,
            cap: max_auto_pending,
        });
    }
    PipelineDecision::Run { pending }
}

pub fn format_paused_summary(auto: &AutoScanConfig) -> String {
    let mut paused = Vec::new();
    if auto.embed_enabled && auto.embed_paused {
        paused.push("Embeddings");
    }
    if auto.face_enabled && auto.face_paused {
        paused.push("Faces");
    }
    if auto.ocr_enabled && auto.ocr_paused {
        paused.push("OCR");
    }
    if paused.is_empty() {
        String::new()
    } else {
        format!(
            "Auto-scan paused after error: {} — tap Scan All to resume",
            paused.join(", ")
        )
    }
}

pub fn is_fatal_inference_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    const FATAL_SUBSTRINGS: &[&str] = &[
        "device is lost",
        "device lost",
        "vk_error_device_lost",
        "context lost",
        "engine reset",
        "gpu reset",
        "out of memory",
        "invalid session",
        "ort session",
        "command buffer failed",
        "failed to map buffer",
        "timed out",
        "timedout",
    ];
    FATAL_SUBSTRINGS.iter().any(|s| lower.contains(s))
}

pub fn should_abort_after_error(err: &str, consecutive_failures: usize) -> bool {
    is_fatal_inference_error(err) || consecutive_failures >= MAX_CONSECUTIVE_FAILURES
}

pub fn theme_to_idx(t: ThemeMode) -> i32 {
    match t {
        ThemeMode::System => 0,
        ThemeMode::Dark => 1,
        ThemeMode::Light => 2,
        ThemeMode::Amoled => 3,
    }
}

pub fn idx_to_theme(i: i32) -> ThemeMode {
    match i {
        1 => ThemeMode::Dark,
        2 => ThemeMode::Light,
        3 => ThemeMode::Amoled,
        _ => ThemeMode::System,
    }
}

pub fn engine_to_idx(k: SearchEngineKind) -> i32 {
    match k {
        SearchEngineKind::EmbeddingGemma2 => 2,
        SearchEngineKind::ClipVitB32 => 3,
        SearchEngineKind::Siglip2NaflexBaseInt8 => 4,
        SearchEngineKind::ColQwen35 => 5,
        SearchEngineKind::EmbeddingGemma2Gguf => 6,
        SearchEngineKind::ColQwen35Gguf => 7,
        SearchEngineKind::PplxEmbedV2LateGguf => 8,
        SearchEngineKind::Siglip2Patch32W8A8 => 9,
    }
}

pub fn idx_to_engine(i: i32) -> SearchEngineKind {
    match i {
        3 => SearchEngineKind::ClipVitB32,
        4 => SearchEngineKind::Siglip2NaflexBaseInt8,
        5 => SearchEngineKind::ColQwen35,
        6 => SearchEngineKind::EmbeddingGemma2Gguf,
        7 => SearchEngineKind::ColQwen35Gguf,
        8 => SearchEngineKind::PplxEmbedV2LateGguf,
        9 => SearchEngineKind::Siglip2Patch32W8A8,
        _ => SearchEngineKind::EmbeddingGemma2,
    }
}

pub fn is_multivector_engine(k: SearchEngineKind) -> bool {
    matches!(
        k,
        SearchEngineKind::ColQwen35
            | SearchEngineKind::ColQwen35Gguf
            | SearchEngineKind::PplxEmbedV2LateGguf
    )
}

pub fn mrl_to_idx(m: MrlDim) -> i32 {
    match m {
        MrlDim::Full768 => 0,
        MrlDim::Dim512 => 1,
        MrlDim::Dim256 => 2,
    }
}

pub fn idx_to_mrl(i: i32) -> MrlDim {
    match i {
        1 => MrlDim::Dim512,
        2 => MrlDim::Dim256,
        _ => MrlDim::Full768,
    }
}

pub fn ep_to_idx(e: ExecutionPreference) -> i32 {
    if cfg!(target_os = "android") {
        match e {
            ExecutionPreference::Auto => 0,
            ExecutionPreference::CpuOnly => 1,
            ExecutionPreference::WebGpuThenCpu => 2,
        }
    } else {
        match e {
            ExecutionPreference::Auto | ExecutionPreference::WebGpuThenCpu => 0,
            ExecutionPreference::CpuOnly => 1,
        }
    }
}

pub fn idx_to_ep(i: i32) -> ExecutionPreference {
    match i {
        1 => ExecutionPreference::CpuOnly,
        2 => ExecutionPreference::WebGpuThenCpu,
        _ if cfg!(target_os = "android") => ExecutionPreference::Auto,
        _ => ExecutionPreference::WebGpuThenCpu,
    }
}

/// Maximum Hamming distance (out of 64 bits) for two cached thumbnails' 9×8 dHashes
/// to still be considered visual near-duplicates after passing embedding similarity.
pub const DHASH_MAX_HAMMING: u32 = 12;

/// Computes a 64-bit horizontal difference hash (dHash) from an image by resizing to 9×8 luma.
pub fn compute_dhash_from_image(img: &image::DynamicImage) -> u64 {
    let gray = img
        .resize_exact(9, 8, image::imageops::FilterType::Triangle)
        .to_luma8();
    let mut hash = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            if left > right {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Computes a 64-bit dHash from an existing cached thumbnail file on disk.
pub fn compute_dhash_from_thumb(path: &std::path::Path) -> Option<u64> {
    if path.as_os_str().is_empty() || !path.is_file() {
        return None;
    }
    let img = image::open(path).ok()?;
    Some(compute_dhash_from_image(&img))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_gate_invalidates_stale_tokens() {
        let gate = GenerationGate::default();
        let t1 = gate.next();
        assert!(gate.is_current(t1));
        let t2 = gate.next();
        assert!(!gate.is_current(t1));
        assert!(gate.is_current(t2));
    }

    #[test]
    fn decide_pipeline_run_respects_manual_vs_startup_gates() {
        assert_eq!(
            decide_pipeline_run(false, false, true, false, 10, 0),
            PipelineDecision::Skip(PipelineSkipReason::Disabled)
        );
        assert_eq!(
            decide_pipeline_run(false, true, true, true, 10, 0),
            PipelineDecision::Skip(PipelineSkipReason::Paused)
        );
        assert_eq!(
            decide_pipeline_run(true, true, true, true, 10, 0),
            PipelineDecision::Run { pending: 10 }
        );
        assert_eq!(
            decide_pipeline_run(false, true, true, false, 100, 50),
            PipelineDecision::Skip(PipelineSkipReason::TooManyPending {
                pending: 100,
                cap: 50
            })
        );
    }

    #[test]
    fn padded_square_crop_clamps_inside_image() {
        let (x, y, side) = compute_padded_square_crop(100, 100, 0.0, 0.0, 0.2, 0.2, 2.0).unwrap();
        assert_eq!((x, y, side), (0, 0, 40));
        assert!(compute_padded_square_crop(0, 100, 0.1, 0.1, 0.5, 0.5, 1.4).is_none());
    }

    #[test]
    fn dhash_matches_resized_gradient_and_rejects_inverted_layout() {
        let make = |invert: bool, w: u32, h: u32| {
            let buf = image::RgbImage::from_fn(w, h, |x, y| {
                let mut v = ((x * 255) / w.max(1)) as i32;
                v = (v + ((y * 40) / h.max(1)) as i32).clamp(0, 255);
                if invert {
                    v = 255 - v;
                }
                image::Rgb([v as u8, v as u8, v as u8])
            });
            image::DynamicImage::ImageRgb8(buf)
        };
        let h_orig = compute_dhash_from_image(&make(false, 256, 256));
        let h_small = compute_dhash_from_image(&make(false, 64, 64));
        let h_inv = compute_dhash_from_image(&make(true, 256, 256));
        assert!((h_orig ^ h_small).count_ones() <= DHASH_MAX_HAMMING);
        assert!((h_orig ^ h_inv).count_ones() > DHASH_MAX_HAMMING);
    }

    #[test]
    fn fatal_inference_error_ignores_transient_backend_mentions() {
        assert!(!is_fatal_inference_error(
            "WebGPU unsupported op on single image, retrying on CPU"
        ));
        assert!(!is_fatal_inference_error("corrupt jpeg header in dawn_photo.jpg"));
        assert!(!is_fatal_inference_error("wgpu buffer too small for thumbnail"));
        assert!(!is_fatal_inference_error("image hung off edge? no, decode error"));
        assert!(is_fatal_inference_error("vk_error_device_lost during dispatch"));
        assert!(is_fatal_inference_error("ORT session invalidated"));
        assert!(is_fatal_inference_error("CUDA out of memory"));
        assert!(is_fatal_inference_error("inference timed out after 30s"));
    }
}
