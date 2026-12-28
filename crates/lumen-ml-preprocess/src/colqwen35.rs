use crate::image_ops::resize_bicubic;
use lumen_ml_api::{MlError, RgbFrame};
use std::path::Path;
use tokenizers::{EncodeOptions, Tokenizer};

pub const COLQWEN35_PATCH_SIZE: usize = 16;
pub const COLQWEN35_MERGE_SIZE: usize = 2;
pub const COLQWEN35_TEMPORAL_PATCH_SIZE: usize = 2;
pub const COLQWEN35_MIN_PIXELS: u64 = 65_536;
pub const COLQWEN35_MAX_PIXELS: u64 = 786_432;
pub const COLQWEN35_NUM_GRID_PER_SIDE: usize = 48; // sqrt(2304)
pub const COLQWEN35_IMAGE_TOKEN_ID: i64 = 248_056;
pub const COLQWEN35_PATCH_DIM: usize = 3 * COLQWEN35_TEMPORAL_PATCH_SIZE * COLQWEN35_PATCH_SIZE * COLQWEN35_PATCH_SIZE; // 1536
pub const COLQWEN35_EMBED_DIM: usize = 320;
pub const COLQWEN35_HIDDEN_SIZE: usize = 2560;
pub const COLQWEN35_QUERY_PAD_TOKENS: usize = 10;

/// Exact Qwen2VL `smart_resize` matching `transformers`.
pub fn smart_resize_qwen2vl(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), MlError> {
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let f = factor.max(1) as f64;
    if h.max(w) / h.min(w) > 200.0 {
        return Err(MlError::InvalidInput(format!(
            "aspect ratio > 200: {width}x{height}"
        )));
    }
    let mut h_bar = ((h / f).round() * f).max(f);
    let mut w_bar = ((w / f).round() * f).max(f);
    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f).max(f);
        w_bar = ((w / beta / f).floor() * f).max(f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Output of ColQwen3.5 image preprocessing ready for `vision_encoder_fp16.onnx`.
#[derive(Debug, Clone)]
pub struct ColQwenImagePreprocessed {
    /// `[n_patches, 1536]` float32 (`n_patches = grid_h * grid_w`).
    pub pixel_values: Vec<f32>,
    pub n_patches: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Merged grid height (`grid_h / 2`).
    pub gh_m: usize,
    /// Merged grid width (`grid_w / 2`).
    pub gw_m: usize,
    /// `[n_patches, 4]` int64 bilinear interpolation gather indices into `48x48` pos_embed table.
    pub interp_indices: Vec<i64>,
    /// `[n_patches, 4]` float32 bilinear interpolation weights.
    pub interp_weights: Vec<f32>,
    /// `[n_patches, 2]` int64 2D `(row, col)` vision rotary position IDs in spatial-merge block order.
    pub position_ids: Vec<i64>,
}

/// Shared patchifier in Qwen2VL spatial-merge block order:
/// `[bh, bw, mh, mw, C=3, T=2, ph=16, pw=16] -> [n_patches, 1536]`.
pub(crate) fn patchify_qwen_rgb(
    resized: &RgbFrame,
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
) -> (Vec<f32>, usize, usize) {
    let rw = resized.width as usize;
    let rh = resized.height as usize;
    let grid_h = rh / patch_size;
    let grid_w = rw / patch_size;
    let bh = grid_h / merge_size;
    let bw = grid_w / merge_size;
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let mut out = vec![0.0f32; n_patches * patch_dim];

    // Normalized CHW image values in [-1, 1] (`(v/255 - 0.5) / 0.5`).
    let inv = 1.0f32 / 127.5;
    let mut patch_idx = 0usize;
    for by in 0..bh {
        for bx in 0..bw {
            for my in 0..merge_size {
                let y0 = (by * merge_size + my) * patch_size;
                for mx in 0..merge_size {
                    let x0 = (bx * merge_size + mx) * patch_size;
                    let dst = &mut out[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                    let mut off = 0usize;
                    for c in 0..3 {
                        for _t in 0..temporal_patch_size {
                            for py in 0..patch_size {
                                let row = (y0 + py) * rw;
                                for px in 0..patch_size {
                                    let val = resized.data[(row + x0 + px) * 3 + c] as f32;
                                    dst[off] = val * inv - 1.0;
                                    off += 1;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }
    (out, grid_h, grid_w)
}

/// Computes bilinear interpolation indices/weights (`align_corners=true`) and 2D vision `position_ids`
/// matching `transformers.vision_utils` for a single frame (`t = 1`).
pub fn build_vision_meta(
    grid_h: usize,
    grid_w: usize,
    num_grid_per_side: usize,
    merge_size: usize,
) -> (Vec<i64>, Vec<f32>, Vec<i64>) {
    let n_patches = grid_h * grid_w;
    let blocks_w = grid_w / merge_size;
    let side = num_grid_per_side as f32;
    let h_denom = (grid_h.saturating_sub(1)).max(1) as f32;
    let w_denom = (grid_w.saturating_sub(1)).max(1) as f32;
    let max_idx = (num_grid_per_side - 1) as i64;

    let mut indices = vec![0i64; n_patches * 4];
    let mut weights = vec![0.0f32; n_patches * 4];
    let mut pos_ids = vec![0i64; n_patches * 2];

    for within in 0..n_patches {
        let in_col = within % merge_size;
        let in_row = (within / merge_size) % merge_size;
        let block_col = (within / (merge_size * merge_size)) % blocks_w;
        let block_row = within / (merge_size * merge_size * blocks_w);
        let row = block_row * merge_size + in_row;
        let col = block_col * merge_size + in_col;

        pos_ids[within * 2] = row as i64;
        pos_ids[within * 2 + 1] = col as i64;

        let src_h = (row as f32) * (side - 1.0) / h_denom;
        let src_w = (col as f32) * (side - 1.0) / w_denom;
        let fh = src_h.floor();
        let fw = src_w.floor();

        let ht = [
            (fh as i64).clamp(0, max_idx),
            (fh as i64 + 1).clamp(0, max_idx),
        ];
        let wt = [
            (fw as i64).clamp(0, max_idx),
            (fw as i64 + 1).clamp(0, max_idx),
        ];
        let hw = [
            (1.0 - (src_h - fh).abs()).max(0.0),
            (1.0 - (src_h - (fh + 1.0)).abs()).max(0.0),
        ];
        let ww = [
            (1.0 - (src_w - fw).abs()).max(0.0),
            (1.0 - (src_w - (fw + 1.0)).abs()).max(0.0),
        ];

        let side_i64 = num_grid_per_side as i64;
        let mut k = 0;
        for hi in 0..2 {
            for wi in 0..2 {
                indices[within * 4 + k] = ht[hi] * side_i64 + wt[wi];
                weights[within * 4 + k] = hw[hi] * ww[wi];
                k += 1;
            }
        }
    }
    (indices, weights, pos_ids)
}

/// Preprocesses an `RgbFrame` for `ColQwen3.5-4.5B-v3-ONNX`.
pub fn preprocess_colqwen_image(rgb: &RgbFrame) -> Result<ColQwenImagePreprocessed, MlError> {
    let factor = (COLQWEN35_PATCH_SIZE * COLQWEN35_MERGE_SIZE) as u32;
    let (rh, rw) = smart_resize_qwen2vl(
        rgb.height,
        rgb.width,
        factor,
        COLQWEN35_MIN_PIXELS,
        COLQWEN35_MAX_PIXELS,
    )?;
    let resized = resize_bicubic(rgb, rw, rh);
    let (pixel_values, grid_h, grid_w) = patchify_qwen_rgb(
        &resized,
        COLQWEN35_PATCH_SIZE,
        COLQWEN35_MERGE_SIZE,
        COLQWEN35_TEMPORAL_PATCH_SIZE,
    );
    let (interp_indices, interp_weights, position_ids) = build_vision_meta(
        grid_h,
        grid_w,
        COLQWEN35_NUM_GRID_PER_SIDE,
        COLQWEN35_MERGE_SIZE,
    );
    Ok(ColQwenImagePreprocessed {
        pixel_values,
        n_patches: grid_h * grid_w,
        grid_h,
        grid_w,
        gh_m: grid_h / COLQWEN35_MERGE_SIZE,
        gw_m: grid_w / COLQWEN35_MERGE_SIZE,
        interp_indices,
        interp_weights,
        position_ids,
    })
}

/// Builds 3D MRoPE `position_ids` of flattened shape `[3, 1, seq_len]` for a text-only query.
pub fn build_query_mrope(seq_len: usize) -> Vec<i64> {
    let mut pos = vec![0i64; 3 * seq_len];
    for d in 0..3 {
        let base = d * seq_len;
        for i in 0..seq_len {
            pos[base + i] = i as i64;
        }
    }
    pos
}

/// Builds 3D MRoPE `position_ids` of flattened shape `[3, 1, prefix + gh_m*gw_m + suffix]`
/// matching Hugging Face `Qwen3_5Model.get_rope_index` exactly.
pub fn build_image_mrope(
    prefix_len: usize,
    suffix_len: usize,
    gh_m: usize,
    gw_m: usize,
) -> Vec<i64> {
    let n_vis = gh_m * gw_m;
    let total = prefix_len + n_vis + suffix_len;
    let mut pos = vec![0i64; 3 * total];

    // Prefix: sequential on all 3 axes
    for d in 0..3 {
        let base = d * total;
        for i in 0..prefix_len {
            pos[base + i] = i as i64;
        }
    }
    // Image tokens: axis 0 constant prefix_len; axis 1 = row; axis 2 = col
    for r in 0..gh_m {
        for c in 0..gw_m {
            let idx = prefix_len + r * gw_m + c;
            pos[idx] = prefix_len as i64;
            pos[total + idx] = (prefix_len + r) as i64;
            pos[2 * total + idx] = (prefix_len + c) as i64;
        }
    }
    // Suffix: starts at prefix_len + max(gh_m, gw_m) on all 3 axes
    let suf_start = (prefix_len + gh_m.max(gw_m)) as i64;
    for d in 0..3 {
        let base = d * total + prefix_len + n_vis;
        for i in 0..suffix_len {
            pos[base + i] = suf_start + i as i64;
        }
    }
    pos
}

/// Tokenizer wrapper applying the exact `sentence_transformers.jinja` templates for ColQwen3.5.
pub struct ColQwenTokenizer {
    inner: Tokenizer,
    prefix_ids: Vec<i64>,
    suffix_ids: Vec<i64>,
}

impl ColQwenTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, MlError> {
        let inner = tokenizers::from_file(path)
            .map_err(|e| MlError::Preprocess(format!("failed to load colqwen tokenizer: {e}")))?;
        let encode_one = |text: &str| -> Result<Vec<i64>, MlError> {
            let batch = inner
                .encode(text, &EncodeOptions::no_specials())
                .wait()
                .map_err(|e| MlError::Preprocess(e.to_string()))?;
            let enc = batch
                .first()
                .ok_or_else(|| MlError::Preprocess("colqwen encode returned empty batch".into()))?;
            Ok(enc.ids().iter().map(|&id| id as i64).collect())
        };
        let prefix_ids = encode_one("<|im_start|>user\n<|vision_start|>")?;
        let suffix_ids = encode_one("<|vision_end|>Describe the image.<|im_end|><|endoftext|>")?;
        Ok(Self {
            inner,
            prefix_ids,
            suffix_ids,
        })
    }

    pub fn prefix_ids(&self) -> &[i64] {
        &self.prefix_ids
    }

    pub fn suffix_ids(&self) -> &[i64] {
        &self.suffix_ids
    }

    /// Renders `query + "<|endoftext|>" * COLQWEN35_QUERY_PAD_TOKENS` per `sentence_transformers.jinja`.
    pub fn encode_query(&self, query: &str) -> Result<Vec<i64>, MlError> {
        let mut rendered = String::with_capacity(query.len() + 14 * COLQWEN35_QUERY_PAD_TOKENS);
        rendered.push_str(query);
        for _ in 0..COLQWEN35_QUERY_PAD_TOKENS {
            rendered.push_str("<|endoftext|>");
        }
        let batch = self
            .inner
            .encode(rendered, &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| MlError::Preprocess(e.to_string()))?;
        let enc = batch
            .first()
            .ok_or_else(|| MlError::Preprocess("colqwen encode returned empty batch".into()))?;
        Ok(enc.ids().iter().map(|&id| id as i64).collect())
    }

    pub fn build_image_input_ids(&self, n_vis: usize) -> Vec<i64> {
        let mut ids = Vec::with_capacity(self.prefix_ids.len() + n_vis + self.suffix_ids.len());
        ids.extend_from_slice(&self.prefix_ids);
        ids.resize(ids.len() + n_vis, COLQWEN35_IMAGE_TOKEN_ID);
        ids.extend_from_slice(&self.suffix_ids);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_bounds_and_factor() {
        let (h, w) = smart_resize_qwen2vl(1080, 1920, 32, 65_536, 786_432).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        let px = h as u64 * w as u64;
        assert!((65_536..=786_432).contains(&px), "px={px} for {w}x{h}");

        let (sh, sw) = smart_resize_qwen2vl(100, 100, 32, 65_536, 786_432).unwrap();
        assert_eq!(sh % 32, 0);
        assert_eq!(sw % 32, 0);
        assert!(sh as u64 * sw as u64 >= 65_536);
    }

    #[test]
    fn image_mrope_matches_hf_layout() {
        let pos = build_image_mrope(3, 8, 2, 3);
        let total = 3 + 6 + 8;
        assert_eq!(pos.len(), 3 * total);
        // Prefix
        assert_eq!(&pos[0..3], &[0, 1, 2]);
        assert_eq!(&pos[total..total + 3], &[0, 1, 2]);
        assert_eq!(&pos[2 * total..2 * total + 3], &[0, 1, 2]);
        // Image tokens: axis 0 constant 3; axis 1 rows; axis 2 cols
        assert_eq!(&pos[3..9], &[3, 3, 3, 3, 3, 3]);
        assert_eq!(&pos[total + 3..total + 9], &[3, 3, 3, 4, 4, 4]);
        assert_eq!(&pos[2 * total + 3..2 * total + 9], &[3, 4, 5, 3, 4, 5]);
        // Suffix starts at 3 + max(2, 3) = 6
        assert_eq!(pos[9], 6);
        assert_eq!(pos[total + 9], 6);
        assert_eq!(pos[2 * total + 9], 6);
        assert_eq!(pos[total - 1], 13);
    }

    #[test]
    fn vision_meta_shapes_and_weights_sum_to_one() {
        let (idx, wts, pid) = build_vision_meta(4, 6, 48, 2);
        assert_eq!(idx.len(), 24 * 4);
        assert_eq!(wts.len(), 24 * 4);
        assert_eq!(pid.len(), 24 * 2);
        for p in 0..24 {
            let s: f32 = wts[p * 4..(p + 1) * 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "patch {p} weight sum {s}");
        }
        // First 4 patches belong to top-left 2x2 merge block: (0,0), (0,1), (1,0), (1,1)
        assert_eq!(&pid[0..8], &[0, 0, 0, 1, 1, 0, 1, 1]);
    }

    #[test]
    fn colqwen_preprocess_produces_valid_patch_matrix() {
        let frame = RgbFrame::new(64, 64, vec![255; 64 * 64 * 3]).unwrap();
        let pre = preprocess_colqwen_image(&frame).unwrap();
        assert_eq!(pre.n_patches, pre.grid_h * pre.grid_w);
        assert_eq!(pre.pixel_values.len(), pre.n_patches * COLQWEN35_PATCH_DIM);
        assert_eq!(pre.gh_m * pre.gw_m * 4, pre.n_patches);
        assert!(pre.pixel_values.iter().all(|&v| (v - 1.0).abs() < 1e-4));
    }
}
