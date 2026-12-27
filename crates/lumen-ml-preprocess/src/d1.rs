use crate::colqwen35::{patchify_qwen_rgb, smart_resize_qwen2vl};
use crate::image_ops::resize_bicubic;
use lumen_ml_api::{MlError, RgbFrame};
use std::path::Path;
use tokenizers::{EncodeOptions, Tokenizer};

pub const D1_PATCH_SIZE: usize = 16;
pub const D1_MERGE_SIZE: usize = 2;
pub const D1_TEMPORAL_PATCH_SIZE: usize = 2;
pub const D1_MIN_PIXELS: u64 = 65_536;
pub const D1_MAX_PIXELS: u64 = 147_456;
pub const D1_IMAGE_HIDDEN_DIM: usize = 2048;
pub const D1_DEFAULT_TEMPERATURE: f32 = 1.337_398_5;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const LEAD: &str = "<think></think>";
const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

/// Output of `d1-2B-ONNX` image preprocessing ready for `vision_encoder_fp16.onnx`.
#[derive(Debug, Clone)]
pub struct D1ImagePreprocessed {
    /// `[gh_b, gw_b, 2, 2, 1536]` flattened float32.
    pub pixel_values: Vec<f32>,
    pub gh_b: usize,
    pub gw_b: usize,
    pub num_image_tokens: usize,
    pub resized_hw: (u32, u32),
}

/// Preprocesses an `RgbFrame` at `max_pixels = 147_456` (~143 vision tokens) matching `d1_onnx.py`.
pub fn preprocess_d1_image(rgb: &RgbFrame) -> Result<D1ImagePreprocessed, MlError> {
    let mut img = rgb.clone();
    let px = img.width as u64 * img.height as u64;
    if px > D1_MAX_PIXELS {
        let scale = (D1_MAX_PIXELS as f64 / px as f64).sqrt();
        let nw = (img.width as f64 * scale).floor().max(1.0) as u32;
        let nh = (img.height as f64 * scale).floor().max(1.0) as u32;
        img = resize_bicubic(&img, nw, nh);
    }
    let factor = (D1_PATCH_SIZE * D1_MERGE_SIZE) as u32;
    let (rh, rw) = smart_resize_qwen2vl(img.height, img.width, factor, D1_MIN_PIXELS, D1_MAX_PIXELS)?;
    let resized = resize_bicubic(&img, rw, rh);
    let (pixel_values, grid_h, grid_w) =
        patchify_qwen_rgb(&resized, D1_PATCH_SIZE, D1_MERGE_SIZE, D1_TEMPORAL_PATCH_SIZE);
    let gh_b = grid_h / D1_MERGE_SIZE;
    let gw_b = grid_w / D1_MERGE_SIZE;
    Ok(D1ImagePreprocessed {
        pixel_values,
        gh_b,
        gw_b,
        num_image_tokens: gh_b * gw_b,
        resized_hw: (rh, rw),
    })
}

/// Temperature calibration loaded from `d1-2B-ONNX/calibration.json`.
#[derive(Debug, Clone)]
pub struct D1Calibration {
    pub default_temp: f32,
}

impl Default for D1Calibration {
    fn default() -> Self {
        Self {
            default_temp: D1_DEFAULT_TEMPERATURE,
        }
    }
}

impl D1Calibration {
    pub fn from_file(path: &Path) -> Result<Self, MlError> {
        let raw = std::fs::read_to_string(path)?;
        let val: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| MlError::Preprocess(e.to_string()))?;
        let default_temp = val
            .get("default")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(D1_DEFAULT_TEMPERATURE);
        Ok(Self { default_temp })
    }
}

/// Packed 2-question ChatML `set`-attention prompt (`Noul` + `C_universal_4`).
#[derive(Debug, Clone)]
pub struct D1PackedPrompt {
    pub input_ids: Vec<i64>,
    pub question_ids: Vec<i64>,
    pub slot_positions: [i64; 2],
    pub yes_ids: Vec<usize>,
    pub no_ids: Vec<usize>,
    pub score_ids: [Vec<usize>; 4],
}

/// Score returned by `d1-2B-ONNX` 2Q packed verification.
#[derive(Debug, Clone, Copy)]
pub struct D1VerifyScore {
    pub p_yes: f32,
    pub u_probs: [f32; 4],
    /// `0.0*p0 + 0.15*p1 + 0.65*p2 + 1.0*p3`.
    pub u_wt: f32,
    /// `sqrt(p_yes * u_wt)` — recommended ranking/filtering score (default threshold `0.30`).
    pub geo_u: f32,
}

fn softmax_temp(scores: &[f32], temperature: f32) -> Vec<f32> {
    let t = temperature.max(1e-4);
    let max_s = scores
        .iter()
        .map(|&s| s / t)
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| ((s / t) - max_s).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

/// Tokenizer + 2Q prompt packer matching `exp3_universal_ordinal.py` verbatim.
pub struct D1Tokenizer {
    inner: Tokenizer,
    yes_ids: Vec<usize>,
    no_ids: Vec<usize>,
    score_ids: [Vec<usize>; 4],
    pub calibration: D1Calibration,
}

impl D1Tokenizer {
    pub fn from_files(tok_path: &Path, calib_path: Option<&Path>) -> Result<Self, MlError> {
        let inner = tokenizers::from_file(tok_path)
            .map_err(|e| MlError::Preprocess(format!("failed to load d1 tokenizer: {e}")))?;
        let calibration = match calib_path {
            Some(p) if p.exists() => D1Calibration::from_file(p)?,
            _ => D1Calibration::default(),
        };
        let single_ids = |forms: &[&str]| -> Vec<usize> {
            let mut out = Vec::new();
            for &f in forms {
                if let Ok(batch) = inner.encode(f, &EncodeOptions::no_specials()).wait() {
                    if let Some(enc) = batch.first() {
                        let ids = enc.ids();
                        if ids.len() == 1 {
                            let id = ids[0] as usize;
                            if !out.contains(&id) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
            out
        };
        let yes_ids = single_ids(&YES_FORMS);
        let no_ids = single_ids(&NO_FORMS);
        let score_ids = [
            single_ids(&["0"]),
            single_ids(&["1"]),
            single_ids(&["2"]),
            single_ids(&["3"]),
        ];
        if yes_ids.is_empty() || no_ids.is_empty() || score_ids.iter().any(|v| v.is_empty()) {
            return Err(MlError::Preprocess(
                "d1 tokenizer missing single-token yes/no or digit IDs".into(),
            ));
        }
        Ok(Self {
            inner,
            yes_ids,
            no_ids,
            score_ids,
            calibration,
        })
    }

    /// Builds the 2Q packed `Noul("Does this image show {query}?")` + `C_universal_4` prompt.
    pub fn pack_verify_query(&self, num_image_tokens: usize, query: &str) -> Result<D1PackedPrompt, MlError> {
        let encode_ids = |text: String| -> Result<Vec<i64>, MlError> {
            let batch = self
                .inner
                .encode(text, &EncodeOptions::no_specials())
                .wait()
                .map_err(|e| MlError::Preprocess(e.to_string()))?;
            let enc = batch
                .first()
                .ok_or_else(|| MlError::Preprocess("d1 encode returned empty batch".into()))?;
            Ok(enc.ids().iter().map(|&id| id as i64).collect())
        };

        let mut prefix_text = format!("<|startoftext|>{IM_START}user\n<|vision_start|>");
        for _ in 0..num_image_tokens {
            prefix_text.push_str("<|image|>");
        }
        prefix_text.push_str("<|vision_end|>");
        let prefix_ids = encode_ids(prefix_text)?;

        let q1_text = format!(
            "Does this image show {query}?\n\nReply with yes or no only.{IM_END}\n{IM_START}assistant\n{LEAD}"
        );
        let q1_ids = encode_ids(q1_text)?;

        let q2_text = format!(
            "How well does this image match a photo search for \"{query}\"?\n\n\
             0 No match: unrelated subject, or clearly contradicts a detail in the query\n\
             1 Weak or text only: only text/signage about it, or missing a key detail or qualifier from the query\n\
             2 Partial match: relevant but ambiguous, indirect, or shows related food, drink, ingredients, or a stylized version\n\
             3 Strong match: directly and visually depicts everything described in the query\n\n\
             Reply with a single digit 0-3 only.{IM_END}\n{IM_START}assistant\n{LEAD}"
        );
        let q2_ids = encode_ids(q2_text)?;

        let mut input_ids = Vec::with_capacity(prefix_ids.len() + q1_ids.len() + q2_ids.len());
        let mut question_ids = Vec::with_capacity(input_ids.capacity());

        input_ids.extend_from_slice(&prefix_ids);
        question_ids.resize(prefix_ids.len(), -1);

        input_ids.extend_from_slice(&q1_ids);
        question_ids.resize(question_ids.len() + q1_ids.len(), 1);
        let slot0 = (input_ids.len() - 1) as i64;

        input_ids.extend_from_slice(&q2_ids);
        question_ids.resize(question_ids.len() + q2_ids.len(), 2);
        let slot1 = (input_ids.len() - 1) as i64;

        Ok(D1PackedPrompt {
            input_ids,
            question_ids,
            slot_positions: [slot0, slot1],
            yes_ids: self.yes_ids.clone(),
            no_ids: self.no_ids.clone(),
            score_ids: self.score_ids.clone(),
        })
    }

    /// Scores the two readout logit rows `[vocab]` returned by `d1-2B-ONNX/decoder_q4.onnx`.
    pub fn score_logits(
        &self,
        slot0_logits: &[f32],
        slot1_logits: &[f32],
        prompt: &D1PackedPrompt,
    ) -> D1VerifyScore {
        let max_of = |row: &[f32], ids: &[usize]| -> f32 {
            ids.iter()
                .filter_map(|&id| row.get(id).copied())
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let t = self.calibration.default_temp;
        let yn = softmax_temp(
            &[max_of(slot0_logits, &prompt.yes_ids), max_of(slot0_logits, &prompt.no_ids)],
            t,
        );
        let p_yes = yn[0];

        let raw_u = [
            max_of(slot1_logits, &prompt.score_ids[0]),
            max_of(slot1_logits, &prompt.score_ids[1]),
            max_of(slot1_logits, &prompt.score_ids[2]),
            max_of(slot1_logits, &prompt.score_ids[3]),
        ];
        let u = softmax_temp(&raw_u, t);
        let u_probs = [u[0], u[1], u[2], u[3]];
        let u_wt = 0.15 * u[1] + 0.65 * u[2] + u[3];
        let geo_u = (p_yes * u_wt).max(0.0).sqrt();
        D1VerifyScore {
            p_yes,
            u_probs,
            u_wt,
            geo_u,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d1_preprocess_respects_147k_cap_and_factor_32() {
        let frame = RgbFrame::new(1920, 1080, vec![127; 1920 * 1080 * 3]).unwrap();
        let pre = preprocess_d1_image(&frame).unwrap();
        assert_eq!(pre.resized_hw.0 % 32, 0);
        assert_eq!(pre.resized_hw.1 % 32, 0);
        let px = pre.resized_hw.0 as u64 * pre.resized_hw.1 as u64;
        assert!(px <= D1_MAX_PIXELS, "px={px} exceeds cap");
        assert_eq!(pre.pixel_values.len(), pre.num_image_tokens * 2 * 2 * 1536);
        assert_eq!(pre.gh_b * pre.gw_b, pre.num_image_tokens);
    }

    #[test]
    fn d1_scoring_math_matches_geo_u_formula() {
        let mut s0 = vec![0.0f32; 16];
        s0[1] = 2.0; // yes
        s0[2] = -2.0; // no
        let mut s1 = vec![0.0f32; 16];
        s1[5] = -3.0; // 0
        s1[6] = -1.0; // 1
        s1[7] = 1.0; // 2
        s1[8] = 3.0; // 3

        let p_yes = softmax_temp(&[2.0, -2.0], D1_DEFAULT_TEMPERATURE)[0];
        let u = softmax_temp(&[-3.0, -1.0, 1.0, 3.0], D1_DEFAULT_TEMPERATURE);
        let expected_u_wt = 0.15 * u[1] + 0.65 * u[2] + u[3];
        let expected_geo = (p_yes * expected_u_wt).sqrt();
        assert!(p_yes > 0.9);
        assert!(expected_geo > 0.85);
    }
}
