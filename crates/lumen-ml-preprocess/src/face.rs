use crate::image_ops::resize_bilinear;
use lumen_ml_api::{DetectedFace, RgbFrame};

pub const YUNET_BALANCED_SIZE: u32 = 640;
/// Both face tiers share `face_detection_yunet_2023mar_int8.onnx`, which has a fixed 640x640 input.
/// High Accuracy improves recognition via the FP32 SFace embedder rather than a larger detector input.
pub const YUNET_ACCURATE_SIZE: u32 = 640;
pub const YUNET_DEFAULT_SCORE_THRESHOLD: f32 = 0.80;
pub const YUNET_DEFAULT_NMS_IOU: f32 = 0.30;
pub const ARCFACE_SIZE: u32 = 112;

/// Standard 112x112 ArcFace 5-point target landmarks:
/// right eye, left eye, nose tip, right mouth corner, left mouth corner.
pub const ARCFACE_TEMPLATE: [(f32, f32); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// Preprocesses an `RgbFrame` into YuNet input `[1, 3, size, size]` BGR float32 in `0..=255`.
pub fn preprocess_yunet(rgb: &RgbFrame, input_size: u32) -> Vec<f32> {
    let resized = resize_bilinear(rgb, input_size, input_size);
    let side = input_size as usize;
    let plane = side * side;
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..side {
        for x in 0..side {
            let p = (y * side + x) * 3;
            let idx = y * side + x;
            // YuNet expects BGR order without 1/255 scaling.
            out[idx] = resized.data[p + 2] as f32;
            out[plane + idx] = resized.data[p + 1] as f32;
            out[2 * plane + idx] = resized.data[p] as f32;
        }
    }
    out
}

/// Decodes OpenCV Zoo YuNet multi-stride outputs (`8, 16, 32`) into normalized `DetectedFace`s.
pub fn decode_yunet_stride(
    input_size: u32,
    stride: usize,
    cls: &[f32],
    obj: &[f32],
    bbox: &[f32],
    kps: &[f32],
    score_threshold: f32,
    out: &mut Vec<DetectedFace>,
) {
    let side = input_size as usize;
    let cols = side / stride;
    let rows = side / stride;
    let inv_size = 1.0 / input_size as f32;

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            if idx >= cls.len() || idx >= obj.len() {
                continue;
            }
            let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
            if score < score_threshold {
                continue;
            }
            let b = idx * 4;
            let k = idx * 10;
            if b + 3 >= bbox.len() || k + 9 >= kps.len() {
                continue;
            }
            let cx = (c as f32 + bbox[b]) * stride as f32;
            let cy = (r as f32 + bbox[b + 1]) * stride as f32;
            let w = bbox[b + 2].exp() * stride as f32;
            let h = bbox[b + 3].exp() * stride as f32;

            let left = ((cx - w * 0.5) * inv_size).clamp(0.0, 1.0);
            let top = ((cy - h * 0.5) * inv_size).clamp(0.0, 1.0);
            let right = ((cx + w * 0.5) * inv_size).clamp(0.0, 1.0);
            let bottom = ((cy + h * 0.5) * inv_size).clamp(0.0, 1.0);
            if right <= left || bottom <= top {
                continue;
            }

            let mut landmarks = [(0.0f32, 0.0f32); 5];
            for (li, lm) in landmarks.iter_mut().enumerate() {
                let lx = (c as f32 + kps[k + li * 2]) * stride as f32 * inv_size;
                let ly = (r as f32 + kps[k + li * 2 + 1]) * stride as f32 * inv_size;
                *lm = (lx.clamp(0.0, 1.0), ly.clamp(0.0, 1.0));
            }

            out.push(DetectedFace {
                left,
                top,
                right,
                bottom,
                confidence: score,
                landmarks,
            });
        }
    }
}

pub fn box_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let x1 = a.0.max(b.0);
    let y1 = a.1.max(b.1);
    let x2 = a.2.min(b.2);
    let y2 = a.3.min(b.3);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0);
    let area_b = (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-12 {
        0.0
    } else {
        inter / union
    }
}

/// Greedy confidence-descending NMS on normalized face detections.
pub fn nms_faces(mut faces: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    faces.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<DetectedFace> = Vec::new();
    for f in faces {
        let fb = (f.left, f.top, f.right, f.bottom);
        let suppressed = kept
            .iter()
            .any(|k| box_iou(fb, (k.left, k.top, k.right, k.bottom)) >= iou_threshold);
        if !suppressed {
            kept.push(f);
        }
    }
    kept
}

/// Estimates a 2D similarity transform (`src -> dst`) using least-squares (Umeyama 2D).
/// Returns `[a, b, tx, ty]` representing:
///   `dx = a * sx - b * sy + tx`
///   `dy = b * sx + a * sy + ty`
pub fn estimate_similarity_2d(src: &[(f32, f32); 5], dst: &[(f32, f32); 5]) -> [f32; 4] {
    let n = 5.0f64;
    let (mut mx, mut my, mut ux, mut uy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        mx += src[i].0 as f64;
        my += src[i].1 as f64;
        ux += dst[i].0 as f64;
        uy += dst[i].1 as f64;
    }
    mx /= n;
    my /= n;
    ux /= n;
    uy /= n;

    let (mut denom, mut num_a, mut num_b) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        let sx = src[i].0 as f64 - mx;
        let sy = src[i].1 as f64 - my;
        let dx = dst[i].0 as f64 - ux;
        let dy = dst[i].1 as f64 - uy;
        denom += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }

    if denom < 1e-9 {
        return [1.0, 0.0, (ux - mx) as f32, (uy - my) as f32];
    }
    let a = num_a / denom;
    let b = num_b / denom;
    let tx = ux - (a * mx - b * my);
    let ty = uy - (b * mx + a * my);
    [a as f32, b as f32, tx as f32, ty as f32]
}

/// Warps a detected face onto a 112x112 aligned `RgbFrame` via 5-point ArcFace similarity transform.
pub fn align_face_arcface(rgb: &RgbFrame, landmarks_norm: &[(f32, f32); 5]) -> RgbFrame {
    let w = rgb.width as f32;
    let h = rgb.height as f32;
    let mut src_px = [(0.0f32, 0.0f32); 5];
    for i in 0..5 {
        src_px[i] = (landmarks_norm[i].0 * w, landmarks_norm[i].1 * h);
    }
    // Fit dst -> src directly for fast inverse bilinear sampling.
    let [a, b, tx, ty] = estimate_similarity_2d(&ARCFACE_TEMPLATE, &src_px);

    let size = ARCFACE_SIZE as usize;
    let mut out = vec![0u8; size * size * 3];
    let max_x = rgb.width.saturating_sub(1) as i32;
    let max_y = rgb.height.saturating_sub(1) as i32;
    let stride = rgb.width as usize * 3;

    for dy in 0..size {
        for dx in 0..size {
            let sx = a * dx as f32 - b * dy as f32 + tx;
            let sy = b * dx as f32 + a * dy as f32 + ty;
            if sx < 0.0 || sy < 0.0 || sx > max_x as f32 || sy > max_y as f32 {
                continue;
            }
            let x0 = (sx.floor() as i32).clamp(0, max_x) as usize;
            let y0 = (sy.floor() as i32).clamp(0, max_y) as usize;
            let x1 = (x0 as i32 + 1).clamp(0, max_x) as usize;
            let y1 = (y0 as i32 + 1).clamp(0, max_y) as usize;
            let wx = sx - x0 as f32;
            let wy = sy - y0 as f32;

            let i00 = y0 * stride + x0 * 3;
            let i01 = y0 * stride + x1 * 3;
            let i10 = y1 * stride + x0 * 3;
            let i11 = y1 * stride + x1 * 3;
            let dst_i = (dy * size + dx) * 3;
            for c in 0..3 {
                let top = rgb.data[i00 + c] as f32 * (1.0 - wx) + rgb.data[i01 + c] as f32 * wx;
                let bot = rgb.data[i10 + c] as f32 * (1.0 - wx) + rgb.data[i11 + c] as f32 * wx;
                out[dst_i + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbFrame {
        width: ARCFACE_SIZE,
        height: ARCFACE_SIZE,
        data: out,
    }
}

/// Converts a 112x112 aligned `RgbFrame` into SFace BGR NCHW float32 (`0..=255`).
pub fn preprocess_sface(aligned: &RgbFrame) -> Vec<f32> {
    let side = aligned.width as usize;
    let plane = side * side;
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..side {
        for x in 0..side {
            let p = (y * side + x) * 3;
            let idx = y * side + x;
            out[idx] = aligned.data[p + 2] as f32;
            out[plane + idx] = aligned.data[p + 1] as f32;
            out[2 * plane + idx] = aligned.data[p] as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_transform_maps_template_accurately() {
        let mut shifted = [(0.0f32, 0.0f32); 5];
        for (i, &(x, y)) in ARCFACE_TEMPLATE.iter().enumerate() {
            shifted[i] = (x * 2.0 + 15.0, y * 2.0 + 25.0);
        }
        let [a, b, tx, ty] = estimate_similarity_2d(&ARCFACE_TEMPLATE, &shifted);
        assert!((a - 2.0).abs() < 1e-4);
        assert!(b.abs() < 1e-4);
        assert!((tx - 15.0).abs() < 1e-3);
        assert!((ty - 25.0).abs() < 1e-3);

        let frame = RgbFrame::new(300, 300, vec![128u8; 300 * 300 * 3]).unwrap();
        let norm_lms = shifted.map(|(x, y)| (x / 300.0, y / 300.0));
        let aligned = align_face_arcface(&frame, &norm_lms);
        assert_eq!(aligned.width, 112);
        assert_eq!(aligned.height, 112);
        assert_eq!(aligned.data[0], 128);
    }

    #[test]
    fn nms_suppresses_overlapping_lower_score_box() {
        let lms = [(0.5, 0.5); 5];
        let faces = vec![
            DetectedFace { left: 0.1, top: 0.1, right: 0.5, bottom: 0.5, confidence: 0.9, landmarks: lms },
            DetectedFace { left: 0.12, top: 0.12, right: 0.52, bottom: 0.52, confidence: 0.75, landmarks: lms },
            DetectedFace { left: 0.7, top: 0.7, right: 0.9, bottom: 0.9, confidence: 0.8, landmarks: lms },
        ];
        let kept = nms_faces(faces, 0.30);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].confidence - 0.9).abs() < 1e-6);
        assert!((kept[1].confidence - 0.8).abs() < 1e-6);
    }
}
