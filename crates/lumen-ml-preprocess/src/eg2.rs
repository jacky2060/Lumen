use crate::image_ops::resize_bilinear;
use lumen_ml_api::{MlError, RgbFrame};
use std::path::Path;
use tokenizers::{EncodeOptions, Tokenizer};

pub const EG2_PATCH_SIZE: usize = 16;
pub const EG2_POOLING_KERNEL: usize = 3;
pub const EG2_PATCH_DIM: usize = EG2_PATCH_SIZE * EG2_PATCH_SIZE * 3; // 768
pub const EG2_SIDE_MULTIPLE: usize = EG2_PATCH_SIZE * EG2_POOLING_KERNEL; // 48
pub const EG2_IMAGE_MAX_SOFT_TOKENS: usize = 140;
pub const EG2_VIDEO_MAX_SOFT_TOKENS: usize = 140;
pub const EG2_AUDIO_FEATURE_DIM: usize = 512;

pub const EG2_BOS_ID: i64 = 2;
pub const EG2_EOS_ID: i64 = 1;
pub const EG2_BOI_ID: i64 = 255_999;
pub const EG2_EOI_ID: i64 = 258_882;
pub const EG2_IMAGE_TOKEN_ID: i64 = 258_880;
pub const EG2_VIDEO_TOKEN_ID: i64 = 258_884;
pub const EG2_QUERY_PROMPT: &str = "task: search result | query: ";

pub fn max_patches_for_soft_tokens(max_soft_tokens: usize) -> usize {
    max_soft_tokens * EG2_POOLING_KERNEL * EG2_POOLING_KERNEL
}

/// Exact port of `EmbeddingGemmaImageProcessor.targetSize`:
/// fits `max_patches * patch^2` pixels while snapping each side down to a multiple of 48.
/// Returns `(target_h, target_w)`.
pub fn target_size_eg2(height: u32, width: u32, max_patches: usize) -> (u32, u32) {
    let target_px = max_patches as f64 * (EG2_PATCH_SIZE * EG2_PATCH_SIZE) as f64;
    let factor = (target_px / (height.max(1) as f64 * width.max(1) as f64)).sqrt();
    let mult = EG2_SIDE_MULTIPLE as u32;
    let mut target_h = ((factor * height as f64).floor() as u32 / mult) * mult;
    let mut target_w = ((factor * width as f64).floor() as u32 / mult) * mult;
    let max_side = (max_patches / (EG2_POOLING_KERNEL * EG2_POOLING_KERNEL)) as u32 * mult;

    if target_h == 0 && target_w == 0 {
        target_h = mult;
        target_w = mult;
    } else if target_h == 0 {
        target_h = mult;
        target_w = ((width as f64 / height.max(1) as f64).floor() as u32 * mult).min(max_side);
    } else if target_w == 0 {
        target_w = mult;
        target_h = ((height as f64 / width.max(1) as f64).floor() as u32 * mult).min(max_side);
    }
    (target_h, target_w)
}

#[derive(Debug, Clone)]
pub struct Eg2Patchified {
    /// `[max_patches * 768]` floats, rescaled `1/255` (no mean/std), zero-padded.
    pub pixel_values: Vec<f32>,
    /// `[max_patches * 2]` `(col, row)` patch grid coords, padded with `-1`.
    pub position_ids: Vec<i64>,
    pub num_patches: usize,
    pub max_patches: usize,
    pub num_soft_tokens: usize,
}

/// Resizes an `RgbFrame` to the snapped EmbeddingGemma 2 target size and patchifies it.
pub fn patchify_eg2(rgb: &RgbFrame, max_soft_tokens: usize) -> Eg2Patchified {
    let max_patches = max_patches_for_soft_tokens(max_soft_tokens);
    let (target_h, target_w) = target_size_eg2(rgb.height, rgb.width, max_patches);
    let scaled = resize_bilinear(rgb, target_w, target_h);

    let patches_h = target_h as usize / EG2_PATCH_SIZE;
    let patches_w = target_w as usize / EG2_PATCH_SIZE;
    let num_patches = patches_h * patches_w;
    debug_assert!(num_patches <= max_patches);

    let mut pixel_values = vec![0.0f32; max_patches * EG2_PATCH_DIM];
    let mut position_ids = vec![-1i64; max_patches * 2];

    let mut out = 0usize;
    let mut pos_idx = 0usize;
    let width = scaled.width as usize;

    for ph in 0..patches_h {
        for pw in 0..patches_w {
            for dy in 0..EG2_PATCH_SIZE {
                let row_start = (ph * EG2_PATCH_SIZE + dy) * width + pw * EG2_PATCH_SIZE;
                for dx in 0..EG2_PATCH_SIZE {
                    let px = (row_start + dx) * 3;
                    pixel_values[out] = scaled.data[px] as f32 / 255.0;
                    pixel_values[out + 1] = scaled.data[px + 1] as f32 / 255.0;
                    pixel_values[out + 2] = scaled.data[px + 2] as f32 / 255.0;
                    out += 3;
                }
            }
            position_ids[pos_idx] = pw as i64;
            position_ids[pos_idx + 1] = ph as i64;
            pos_idx += 2;
        }
    }

    Eg2Patchified {
        pixel_values,
        position_ids,
        num_patches,
        max_patches,
        num_soft_tokens: num_patches / (EG2_POOLING_KERNEL * EG2_POOLING_KERNEL),
    }
}

/// Builds `<bos> <boi> <image...> <eoi> <eos>` token sequence for a single still image.
pub fn media_token_ids(boi: i64, placeholder: i64, count: usize, eoi: i64) -> Vec<i64> {
    let mut ids = Vec::with_capacity(count + 4);
    ids.push(EG2_BOS_ID);
    ids.push(boi);
    ids.resize(ids.len() + count, placeholder);
    ids.push(eoi);
    ids.push(EG2_EOS_ID);
    ids
}

/// Builds `<bos> (<boi> <video...> <eoi>)+ <eos>` token sequence for multi-frame video.
pub fn video_token_ids(soft_tokens_per_frame: &[usize]) -> Vec<i64> {
    let total: usize = soft_tokens_per_frame.iter().map(|n| n + 2).sum::<usize>() + 2;
    let mut ids = Vec::with_capacity(total);
    ids.push(EG2_BOS_ID);
    for &n in soft_tokens_per_frame {
        ids.push(EG2_BOI_ID);
        ids.resize(ids.len() + n, EG2_VIDEO_TOKEN_ID);
        ids.push(EG2_EOI_ID);
    }
    ids.push(EG2_EOS_ID);
    ids
}

/// Gemma `tokenizer.json` wrapper using Hugging Face `tokenizers`.
pub struct GemmaTextTokenizer {
    inner: Tokenizer,
}

impl GemmaTextTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, MlError> {
        let inner = tokenizers::from_file(path)
            .map_err(|e| MlError::Preprocess(format!("failed to load Gemma tokenizer: {e}")))?;
        Ok(Self { inner })
    }

    pub fn encode_query(&self, query: &str) -> Result<Vec<i64>, MlError> {
        let prompted = format!("{EG2_QUERY_PROMPT}{query}");
        let encodings = self
            .inner
            .encode(prompted, &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| MlError::Preprocess(format!("Gemma encode failed: {e}")))?;
        let encoding = encodings
            .first()
            .ok_or_else(|| MlError::Preprocess("Gemma encode returned empty batch".into()))?;
        let mut ids = Vec::with_capacity(encoding.ids().len() + 2);
        ids.push(EG2_BOS_ID);
        for &id in encoding.ids() {
            ids.push(id as i64);
        }
        ids.push(EG2_EOS_ID);
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eg2_target_size_and_patchify_match_reference_contract() {
        let max_patches = max_patches_for_soft_tokens(EG2_IMAGE_MAX_SOFT_TOKENS);
        assert_eq!(max_patches, 1260);

        let (h, w) = target_size_eg2(1080, 1920, max_patches);
        assert_eq!(h % 48, 0);
        assert_eq!(w % 48, 0);
        assert!(w > h);
        let patches = (h as usize / 16) * (w as usize / 16);
        assert!(patches <= max_patches);
        assert_eq!(patches % 9, 0);

        let frame = RgbFrame::new(96, 48, vec![255u8; 96 * 48 * 3]).unwrap();
        let p = patchify_eg2(&frame, EG2_IMAGE_MAX_SOFT_TOKENS);
        assert_eq!(p.pixel_values.len(), max_patches * 768);
        assert_eq!(p.position_ids.len(), max_patches * 2);
        assert_eq!(p.num_patches % 9, 0);
        assert_eq!(p.num_soft_tokens * 9, p.num_patches);
        // Active pixels are rescaled 1/255 = 1.0, no mean/std centering.
        assert!((p.pixel_values[0] - 1.0).abs() < 1e-6);
        // Tail padding is 0.0 / -1.
        assert_eq!(*p.pixel_values.last().unwrap(), 0.0);
        assert_eq!(*p.position_ids.last().unwrap(), -1);
    }
}
