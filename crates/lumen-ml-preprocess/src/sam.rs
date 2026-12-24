use crate::image_ops::resize_bilinear;
use lumen_ml_api::{MaskBitmap, RgbFrame};

pub const SAM_INPUT_SIZE: u32 = 1024;
const SAM_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const SAM_STD: [f32; 3] = [58.395, 57.12, 57.375];

/// Scales `rgb` so its longest edge is 1024 px, top-left zero-pads to `[1024, 1024, 3]`,
/// and returns `(hwc_float_data, scale_factor)`.
pub fn preprocess_sam_image(rgb: &RgbFrame) -> (Vec<f32>, f32) {
    let longest = rgb.width.max(rgb.height).max(1) as f32;
    let scale = SAM_INPUT_SIZE as f32 / longest;
    let rw = ((rgb.width as f32 * scale).round() as u32).clamp(1, SAM_INPUT_SIZE);
    let rh = ((rgb.height as f32 * scale).round() as u32).clamp(1, SAM_INPUT_SIZE);
    let resized = resize_bilinear(rgb, rw, rh);

    let s = SAM_INPUT_SIZE as usize;
    let mut out = vec![0.0f32; s * s * 3];
    for y in 0..rh as usize {
        for x in 0..rw as usize {
            let src = (y * rw as usize + x) * 3;
            let dst = (y * s + x) * 3;
            out[dst] = (resized.data[src] as f32 - SAM_MEAN[0]) / SAM_STD[0];
            out[dst + 1] = (resized.data[src + 1] as f32 - SAM_MEAN[1]) / SAM_STD[1];
            out[dst + 2] = (resized.data[src + 2] as f32 - SAM_MEAN[2]) / SAM_STD[2];
        }
    }
    (out, scale)
}

/// Composites an `RgbFrame` with a `MaskBitmap` into cropped RGBA bytes around the foreground bbox.
/// Returns `None` if the mask is completely empty.
pub fn composite_cutout_rgba(rgb: &RgbFrame, mask: &MaskBitmap) -> Option<(u32, u32, Vec<u8>)> {
    if rgb.width != mask.width || rgb.height != mask.height {
        return None;
    }
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let (mut min_x, mut min_y) = (w, h);
    let (mut max_x, mut max_y) = (0usize, 0usize);

    for y in 0..h {
        for x in 0..w {
            if mask.alpha[y * w + x] > 16 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return None;
    }
    let cw = (max_x - min_x + 1) as u32;
    let ch = (max_y - min_y + 1) as u32;
    let mut rgba = Vec::with_capacity(cw as usize * ch as usize * 4);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let i = y * w + x;
            rgba.push(rgb.data[i * 3]);
            rgba.push(rgb.data[i * 3 + 1]);
            rgba.push(rgb.data[i * 3 + 2]);
            rgba.push(mask.alpha[i]);
        }
    }
    Some((cw, ch, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam_preprocess_and_cutout_crop() {
        let frame = RgbFrame::new(200, 100, vec![200u8; 200 * 100 * 3]).unwrap();
        let (buf, scale) = preprocess_sam_image(&frame);
        assert_eq!(buf.len(), 1024 * 1024 * 3);
        assert!((scale - 5.12).abs() < 1e-4);

        let mut alpha = vec![0u8; 200 * 100];
        for y in 20..50 {
            for x in 40..90 {
                alpha[y * 200 + x] = 255;
            }
        }
        let mask = MaskBitmap {
            width: 200,
            height: 100,
            alpha,
        };
        let (cw, ch, rgba) = composite_cutout_rgba(&frame, &mask).unwrap();
        assert_eq!((cw, ch), (50, 30));
        assert_eq!(rgba.len(), 50 * 30 * 4);
        assert_eq!(rgba[3], 255);
    }
}
