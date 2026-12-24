use crate::image_ops::resize_bilinear;
use lumen_ml_api::RgbFrame;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const OCR_OVERVIEW_MAX_DIM: u32 = 1280;
pub const OCR_MAX_SOURCE_DIM: u32 = 16_384;
pub const OCR_MAX_TILES: usize = 17; // 1 overview + up to 16 fine tiles
pub const OCR_DET_LONG_EDGE: u32 = 960;
pub const OCR_ORI_W: u32 = 160;
pub const OCR_ORI_H: u32 = 80;
pub const OCR_DB_THRESHOLD: f32 = 0.20;
pub const OCR_BOX_THRESHOLD: f32 = 0.45;
pub const OCR_UNCLIP_RATIO: f32 = 1.4;
pub const OCR_ORI_FLIP_THRESHOLD: f32 = 0.90;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrSourceRect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl OcrSourceRect {
    pub fn width(self) -> u32 {
        self.right.saturating_sub(self.left)
    }
    pub fn height(self) -> u32 {
        self.bottom.saturating_sub(self.top)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OcrTileKind {
    Overview,
    Fine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrTile {
    pub id: String,
    pub kind: OcrTileKind,
    pub source: OcrSourceRect,
    pub decode_width: u32,
    pub decode_height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrTilePlan {
    pub source_width: u32,
    pub source_height: u32,
    pub tiles: Vec<OcrTile>,
}

/// Deterministic port of ReFra's `OcrTilePlanner.kt`: overview pass plus adaptive fine tiles.
pub fn plan_ocr_tiles(
    source_width: u32,
    source_height: u32,
    request_fine_detail: bool,
    detail_threshold: u32,
) -> Option<OcrTilePlan> {
    if source_width == 0
        || source_height == 0
        || source_width > OCR_MAX_SOURCE_DIM
        || source_height > OCR_MAX_SOURCE_DIM
    {
        return None;
    }

    let full = OcrSourceRect {
        left: 0,
        top: 0,
        right: source_width,
        bottom: source_height,
    };
    let (ov_w, ov_h) = fit_within(source_width, source_height, OCR_OVERVIEW_MAX_DIM);
    let overview = OcrTile {
        id: "overview".into(),
        kind: OcrTileKind::Overview,
        source: full,
        decode_width: ov_w,
        decode_height: ov_h,
    };

    if !request_fine_detail || source_width.max(source_height) <= detail_threshold {
        return Some(OcrTilePlan {
            source_width,
            source_height,
            tiles: vec![overview],
        });
    }

    let max_fine = OCR_MAX_TILES - 1;
    let initial_edge = detail_threshold
        .max(OCR_OVERVIEW_MAX_DIM)
        .min(source_width.max(source_height));
    let Some(tile_edge) = adaptive_tile_edge(source_width, source_height, initial_edge, max_fine)
    else {
        return Some(OcrTilePlan {
            source_width,
            source_height,
            tiles: vec![overview],
        });
    };

    let cols = tile_count(source_width, tile_edge);
    let rows = tile_count(source_height, tile_edge);
    let xs = tile_positions(source_width, tile_edge, cols);
    let ys = tile_positions(source_height, tile_edge, rows);

    let mut tiles = vec![overview];
    for (r, &top) in ys.iter().enumerate() {
        for (c, &left) in xs.iter().enumerate() {
            let src = OcrSourceRect {
                left,
                top,
                right: (left + tile_edge).min(source_width),
                bottom: (top + tile_edge).min(source_height),
            };
            if src == full {
                continue;
            }
            let (dw, dh) = fit_within(src.width(), src.height(), OCR_OVERVIEW_MAX_DIM);
            tiles.push(OcrTile {
                id: format!("fine-{r}-{c}"),
                kind: OcrTileKind::Fine,
                source: src,
                decode_width: dw,
                decode_height: dh,
            });
        }
    }

    Some(OcrTilePlan {
        source_width,
        source_height,
        tiles,
    })
}

fn fit_within(w: u32, h: u32, max_edge: u32) -> (u32, u32) {
    let longest = w.max(h);
    if longest <= max_edge {
        return (w.max(1), h.max(1));
    }
    let scale = max_edge as f64 / longest as f64;
    (
        ((w as f64 * scale).round() as u32).max(1),
        ((h as f64 * scale).round() as u32).max(1),
    )
}

fn tile_count(len: u32, edge: u32) -> usize {
    len.div_ceil(edge.max(1)) as usize
}

fn tile_positions(len: u32, edge: u32, count: usize) -> Vec<u32> {
    if count <= 1 || len <= edge {
        return vec![0];
    }
    let max_start = len - edge;
    (0..count)
        .map(|i| ((max_start as f64 * i as f64) / (count - 1) as f64).round() as u32)
        .collect()
}

fn adaptive_tile_edge(w: u32, h: u32, initial_edge: u32, budget: usize) -> Option<u32> {
    let mut lo = initial_edge;
    let mut hi = w.max(h);
    if tile_count(w, hi) * tile_count(h, hi) > budget {
        return None;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if tile_count(w, mid) * tile_count(h, mid) <= budget {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

/// Preprocesses an `RgbFrame` into BGR ImageNet-normalized NCHW `[1, 3, H, W]` for PP-OCRv6 det.
/// Dimensions are rounded to multiples of 32 (required by DBNet FPN).
pub fn preprocess_ocr_det(rgb: &RgbFrame, long_edge: u32) -> (Vec<f32>, u32, u32) {
    let (fw, fh) = fit_within(rgb.width, rgb.height, long_edge);
    let dw = (fw.div_ceil(32) * 32).max(32);
    let dh = (fh.div_ceil(32) * 32).max(32);
    let resized = resize_bilinear(rgb, dw, dh);
    (bgr_imagenet_nchw(&resized), dw, dh)
}

/// Preprocesses a text-line crop into `[1, 3, 80, 160]` BGR ImageNet-normalized NCHW for PP-LCNet ori.
pub fn preprocess_ocr_ori(crop: &RgbFrame) -> Vec<f32> {
    let resized = resize_bilinear(crop, OCR_ORI_W, OCR_ORI_H);
    bgr_imagenet_nchw(&resized)
}

fn bgr_imagenet_nchw(rgb: &RgbFrame) -> Vec<f32> {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            let idx = y * w + x;
            let b = rgb.data[p + 2] as f32 / 255.0;
            let g = rgb.data[p + 1] as f32 / 255.0;
            let r = rgb.data[p] as f32 / 255.0;
            out[idx] = (b - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
            out[plane + idx] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
            out[2 * plane + idx] = (r - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }
    }
    out
}

/// Axis-aligned detected text box in normalized `[0.0, 1.0]` coordinates.
#[derive(Debug, Clone, Copy)]
pub struct DbTextBox {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub score: f32,
}

/// Pure-Rust DBNet post-processing: threshold probability map, extract connected components,
/// filter by mean score >= `box_threshold`, and expand using `unclip_ratio`.
pub fn extract_db_boxes(
    prob_map: &[f32],
    width: usize,
    height: usize,
    db_threshold: f32,
    box_threshold: f32,
    unclip_ratio: f32,
) -> Vec<DbTextBox> {
    if width == 0 || height == 0 || prob_map.len() < width * height {
        return Vec::new();
    }
    let mut visited = vec![false; width * height];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();

    for sy in 0..height {
        for sx in 0..width {
            let start = sy * width + sx;
            if visited[start] || prob_map[start] < db_threshold {
                continue;
            }
            visited[start] = true;
            queue.push_back((sx, sy));

            let (mut min_x, mut max_x) = (sx, sx);
            let (mut min_y, mut max_y) = (sy, sy);
            let mut sum = 0.0f32;
            let mut count = 0usize;

            while let Some((x, y)) = queue.pop_front() {
                let idx = y * width + x;
                sum += prob_map[idx];
                count += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < width && ny < height {
                        let ni = ny * width + nx;
                        if !visited[ni] && prob_map[ni] >= db_threshold {
                            visited[ni] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            if bw < 3.0 || bh < 3.0 {
                continue;
            }
            let mean_score = sum / count.max(1) as f32;
            if mean_score < box_threshold {
                continue;
            }

            // DBNet-style unclip margin: area * (unclip_ratio - 1) / perimeter.
            let pad = ((bw * bh) * (unclip_ratio - 1.0).max(0.0)) / (2.0 * (bw + bh));
            let left = ((min_x as f32 - pad) / width as f32).clamp(0.0, 1.0);
            let top = ((min_y as f32 - pad) / height as f32).clamp(0.0, 1.0);
            let right = ((max_x as f32 + 1.0 + pad) / width as f32).clamp(0.0, 1.0);
            let bottom = ((max_y as f32 + 1.0 + pad) / height as f32).clamp(0.0, 1.0);
            if right > left && bottom > top {
                boxes.push(DbTextBox {
                    left,
                    top,
                    right,
                    bottom,
                    score: mean_score,
                });
            }
        }
    }

    sort_boxes_reading_order(&mut boxes);
    boxes
}

/// Top-to-bottom line order, left-to-right within the same visual row.
/// Uses strict total-order sorts + row bucketing (never violates `slice::sort_by` transitivity).
pub fn sort_boxes_reading_order(boxes: &mut [DbTextBox]) {
    if boxes.len() <= 1 {
        return;
    }
    boxes.sort_by(|a, b| {
        let ay = (a.top + a.bottom) * 0.5;
        let by = (b.top + b.bottom) * 0.5;
        ay.total_cmp(&by).then_with(|| a.left.total_cmp(&b.left))
    });

    let mut rows: Vec<(f32, f32, Vec<DbTextBox>)> = Vec::new();
    for b in boxes.iter().copied() {
        let by = (b.top + b.bottom) * 0.5;
        let bh = (b.bottom - b.top).max(0.0);
        if let Some((row_y, row_h, items)) = rows.last_mut() {
            let tol = row_h.max(bh) * 0.5;
            if (by - *row_y).abs() <= tol {
                let n = items.len() as f32;
                *row_y = (*row_y * n + by) / (n + 1.0);
                *row_h = row_h.max(bh);
                items.push(b);
                continue;
            }
        }
        rows.push((by, bh, vec![b]));
    }

    let mut idx = 0usize;
    for (_, _, mut items) in rows {
        items.sort_by(|a, b| a.left.total_cmp(&b.left).then_with(|| a.top.total_cmp(&b.top)));
        for b in items {
            boxes[idx] = b;
            idx += 1;
        }
    }
}

/// Greedy CTC decoder returning `(text, mean_confidence)`.
/// Index 0 is reserved for CTC blank; `dict` holds characters starting at index 1.
pub fn ctc_greedy_decode(
    logits: &[f32],
    timesteps: usize,
    classes: usize,
    dict: &[String],
) -> (String, f32) {
    let mut text = String::new();
    let mut prev_idx: usize = 0;
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;

    for t in 0..timesteps {
        let row = &logits[t * classes..(t + 1) * classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = dict.get(best_idx - 1) {
                text.push_str(ch);
                conf_sum += best_val.clamp(0.0, 1.0);
                conf_count += 1;
            }
        }
        prev_idx = best_idx;
    }

    let conf = if conf_count > 0 {
        conf_sum / conf_count as f32
    } else {
        0.0
    };
    (text.trim().to_string(), conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_tile_planner_and_db_ctc_decode() {
        let small = plan_ocr_tiles(800, 600, true, OCR_OVERVIEW_MAX_DIM).unwrap();
        assert_eq!(small.tiles.len(), 1);
        assert_eq!(small.tiles[0].kind, OcrTileKind::Overview);

        let large = plan_ocr_tiles(4000, 3000, true, OCR_OVERVIEW_MAX_DIM).unwrap();
        assert!(large.tiles.len() > 1);
        assert!(large.tiles.len() <= OCR_MAX_TILES);

        let mut prob = vec![0.0f32; 40 * 40];
        for y in 10..18 {
            for x in 5..30 {
                prob[y * 40 + x] = 0.9;
            }
        }
        let boxes = extract_db_boxes(&prob, 40, 40, 0.2, 0.45, 1.4);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].score > 0.8);

        let dict = vec!["H".into(), "I".into()];
        // timesteps: [H, H, blank, I]
        let logits = vec![
            0.05, 0.9, 0.05, // H
            0.05, 0.9, 0.05, // H (collapsed)
            0.9, 0.05, 0.05, // blank
            0.05, 0.05, 0.9, // I
        ];
        let (text, conf) = ctc_greedy_decode(&logits, 4, 3, &dict);
        assert_eq!(text, "HI");
        assert!(conf > 0.85);
    }

    #[test]
    fn sort_boxes_reading_order_never_panics_on_overlapping_rows() {
        // Construct overlapping vertical bands that break naive pairwise tolerance comparators
        // (>= 20 items to trigger Rust driftsort/smallsort total-order validation).
        let mut boxes = vec![
            DbTextBox { left: 0.6, top: 0.10, right: 0.8, bottom: 0.16, score: 0.9 },
            DbTextBox { left: 0.1, top: 0.12, right: 0.3, bottom: 0.18, score: 0.9 },
            DbTextBox { left: 0.4, top: 0.15, right: 0.5, bottom: 0.21, score: 0.9 },
            DbTextBox { left: 0.2, top: 0.50, right: 0.4, bottom: 0.55, score: 0.9 },
            DbTextBox { left: 0.05, top: 0.51, right: 0.18, bottom: 0.56, score: 0.9 },
        ];
        for i in 0..24 {
            let y = 0.05 + (i as f32) * 0.015;
            boxes.push(DbTextBox {
                left: ((i * 7) % 10) as f32 * 0.08,
                top: y,
                right: ((i * 7) % 10) as f32 * 0.08 + 0.12,
                bottom: y + 0.05,
                score: 0.85,
            });
        }
        sort_boxes_reading_order(&mut boxes);
        assert_eq!(boxes.len(), 29);
    }
}
