use crate::image_ops::resize_bilinear;
use lumen_ml_api::{MlError, RgbFrame};
use std::path::Path;
use tokenizers::{EncodeOptions, Tokenizer};

pub const SIGLIP2_PATCH_SIZE: usize = 16;
pub const SIGLIP2_PATCH_DIM: usize = SIGLIP2_PATCH_SIZE * SIGLIP2_PATCH_SIZE * 3; // 768
pub const SIGLIP2_DEFAULT_MAX_PATCHES: usize = 256;
pub const SIGLIP2_P32_256_INPUT_SIZE: u32 = 256;
pub const SIGLIP2_TEXT_MAX_LEN: usize = 64;

/// Fixed-resolution bilinear CHW preprocessor for SigLIP 2 patch32-256 (`mean=0.5, std=0.5`).
pub fn preprocess_siglip2_fixed(rgb: &RgbFrame, size: u32) -> Vec<f32> {
    let scaled = resize_bilinear(rgb, size, size);
    let n = (size * size) as usize;
    let mut chw = vec![0.0f32; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            let v = scaled.data[i * 3 + c] as f32 / 255.0;
            chw[c * n + i] = (v - 0.5) / 0.5;
        }
    }
    chw
}

/// Computes aspect-ratio-preserving patch grid `(patch_h, patch_w)` fitting `max_num_patches`.
pub fn target_size_naflex(height: u32, width: u32, max_num_patches: usize) -> (usize, usize) {
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let aspect = w / h;

    let mut patch_h = ((max_num_patches as f64 / aspect).sqrt().floor() as usize).max(1);
    let mut patch_w = ((patch_h as f64 * aspect).round() as usize).max(1);

    // Guarantee patch_h * patch_w <= max_num_patches.
    while patch_h * patch_w > max_num_patches {
        if patch_w >= patch_h && patch_w > 1 {
            patch_w -= 1;
        } else if patch_h > 1 {
            patch_h -= 1;
        } else {
            break;
        }
    }
    (patch_h, patch_w)
}

#[derive(Debug, Clone)]
pub struct Siglip2Patchified {
    /// `[max_num_patches * 768]` floats, rescaled `1/255`, normalized `mean=0.5, std=0.5`, zero-padded.
    pub pixel_values: Vec<f32>,
    /// `[max_num_patches]` binary mask (`1` for active patch, `0` for padding).
    pub pixel_attention_mask: Vec<i64>,
    /// `[patch_h, patch_w]` grid dimensions.
    pub spatial_shape: [i64; 2],
    pub num_patches: usize,
    pub max_num_patches: usize,
}

/// Native-aspect-ratio NaFlex patchifier for SigLIP 2 vision encoders.
pub fn patchify_siglip2_naflex(rgb: &RgbFrame, max_num_patches: usize) -> Siglip2Patchified {
    let (patch_h, patch_w) = target_size_naflex(rgb.height, rgb.width, max_num_patches);
    let target_w = (patch_w * SIGLIP2_PATCH_SIZE) as u32;
    let target_h = (patch_h * SIGLIP2_PATCH_SIZE) as u32;
    let scaled = resize_bilinear(rgb, target_w, target_h);

    let num_patches = patch_h * patch_w;
    let mut pixel_values = vec![0.0f32; max_num_patches * SIGLIP2_PATCH_DIM];
    let mut pixel_attention_mask = vec![0i64; max_num_patches];

    let width = scaled.width as usize;
    let mut out = 0usize;
    let mut patch_idx = 0usize;

    for ph in 0..patch_h {
        for pw in 0..patch_w {
            for dy in 0..SIGLIP2_PATCH_SIZE {
                let row_start = (ph * SIGLIP2_PATCH_SIZE + dy) * width + pw * SIGLIP2_PATCH_SIZE;
                for dx in 0..SIGLIP2_PATCH_SIZE {
                    let px = (row_start + dx) * 3;
                    for c in 0..3 {
                        let v = scaled.data[px + c] as f32 / 255.0;
                        pixel_values[out] = (v - 0.5) / 0.5;
                        out += 1;
                    }
                }
            }
            pixel_attention_mask[patch_idx] = 1;
            patch_idx += 1;
        }
    }

    Siglip2Patchified {
        pixel_values,
        pixel_attention_mask,
        spatial_shape: [patch_h as i64, patch_w as i64],
        num_patches,
        max_num_patches,
    }
}

/// SigLIP 2 `tokenizer.json` wrapper (pads/truncates to fixed `SIGLIP2_TEXT_MAX_LEN = 64`).
pub struct Siglip2TextTokenizer {
    inner: Tokenizer,
    pad_id: i64,
    eos_id: Option<i64>,
}

impl Siglip2TextTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, MlError> {
        let inner = tokenizers::from_file(path)
            .map_err(|e| MlError::Preprocess(format!("failed to load SigLIP 2 tokenizer: {e}")))?;
        let pad_id = inner.token_to_id("<pad>").or_else(|| inner.token_to_id("[PAD]")).unwrap_or(0) as i64;
        let eos_id = inner
            .token_to_id("<eos>")
            .or_else(|| inner.token_to_id("</s>"))
            .map(|v| v as i64);
        Ok(Self {
            inner,
            pad_id,
            eos_id,
        })
    }

    pub fn encode(&self, text: &str, max_len: usize) -> Result<Vec<i64>, MlError> {
        // SigLIP 2 convention uses lowercase text prompts.
        let lower = text.to_lowercase();
        let encodings = self
            .inner
            .encode(lower, &EncodeOptions::default())
            .wait()
            .map_err(|e| MlError::Preprocess(format!("SigLIP 2 encode failed: {e}")))?;
        let encoding = encodings
            .first()
            .ok_or_else(|| MlError::Preprocess("SigLIP 2 encode returned empty batch".into()))?;
        let mut ids: Vec<i64> = encoding.ids().iter().map(|&v| v as i64).collect();
        if ids.len() > max_len {
            ids.truncate(max_len);
            if let Some(eos) = self.eos_id {
                if let Some(last) = ids.last_mut() {
                    *last = eos;
                }
            }
        }
        ids.resize(max_len, self.pad_id);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naflex_preserves_aspect_ratio_and_respects_budget() {
        let (ph, pw) = target_size_naflex(1080, 1920, 256);
        assert!(ph * pw <= 256);
        assert!(pw > ph);

        let (ph_tall, pw_tall) = target_size_naflex(2400, 1080, 256);
        assert!(ph_tall * pw_tall <= 256);
        assert!(ph_tall > pw_tall);

        let frame = RgbFrame::new(320, 160, vec![0u8; 320 * 160 * 3]).unwrap();
        let p = patchify_siglip2_naflex(&frame, 256);
        assert_eq!(p.pixel_values.len(), 256 * 768);
        assert_eq!(p.pixel_attention_mask.len(), 256);
        assert_eq!(
            p.pixel_attention_mask.iter().sum::<i64>() as usize,
            p.num_patches
        );
        // 0 normalized with mean=0.5, std=0.5 => -1.0
        assert!((p.pixel_values[0] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn fixed_preprocessor_outputs_chw_normalized_bounds() {
        let mut data = vec![0u8; 4 * 4 * 3];
        // Set pixel (0,0) = black, (3,0) = white, (0,3) = mid-gray (128).
        for c in 0..3 {
            data[3 * 3 + c] = 255;
            data[(3 * 4) * 3 + c] = 128;
        }
        let frame = RgbFrame::new(4, 4, data).unwrap();
        let chw = preprocess_siglip2_fixed(&frame, SIGLIP2_P32_256_INPUT_SIZE);
        let n = (SIGLIP2_P32_256_INPUT_SIZE * SIGLIP2_P32_256_INPUT_SIZE) as usize;
        assert_eq!(chw.len(), 3 * n);
        assert!((chw[0] - (-1.0)).abs() < 1e-5);
        assert!((chw[255] - 1.0).abs() < 1e-5);
        let bot_left = (255 * 256) as usize;
        assert!((chw[bot_left] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-4);
        assert!((chw[n] - chw[0]).abs() < 1e-5);
        assert!((chw[2 * n] - chw[0]).abs() < 1e-5);
    }
}
