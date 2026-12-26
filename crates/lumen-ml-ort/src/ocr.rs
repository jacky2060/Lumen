use crate::model_manager::ModelManager;
use crate::session::create_session;
use lumen_core::ExecutionPreference;
use lumen_ml_api::{MlError, OcrEngine, OcrLine, OcrWord, RgbFrame, ScriptPack};
use lumen_ml_preprocess::image_ops::resize_bilinear;
use lumen_ml_preprocess::{
    ctc_greedy_decode, extract_db_boxes, preprocess_ocr_det, preprocess_ocr_ori, OCR_BOX_THRESHOLD,
    OCR_DB_THRESHOLD, OCR_DET_LONG_EDGE, OCR_ORI_FLIP_THRESHOLD, OCR_ORI_H, OCR_ORI_W,
    OCR_UNCLIP_RATIO,
};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::Path;

pub struct PpOcrEngine {
    det: Mutex<Session>,
    ori: Mutex<Session>,
    rec: Mutex<Session>,
    dict: Vec<String>,
}

impl PpOcrEngine {
    pub fn load(models: &ModelManager, ep: ExecutionPreference) -> Result<Self, MlError> {
        let group = "ocr-core";
        if !models.is_group_ready(group) {
            return Err(MlError::ModelNotAvailable(format!(
                "model group '{group}' is not installed"
            )));
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2);
        let (det, _) = create_session(&models.file_path(group, "ppocrv6-small-det-f16w.onnx"), ep, threads)?;
        let (ori, _) = create_session(&models.file_path(group, "inference.onnx"), ep, threads)?;
        let (rec, _) = create_session(&models.file_path(group, "ppocrv6-small-rec-f16w.onnx"), ep, threads)?;
        let dict = parse_paddle_dict(&models.file_path(group, "inference.yml"))?;
        Ok(Self {
            det: Mutex::new(det),
            ori: Mutex::new(ori),
            rec: Mutex::new(rec),
            dict,
        })
    }

    fn is_upside_down(&self, crop: &RgbFrame) -> Result<bool, MlError> {
        let data = preprocess_ocr_ori(crop);
        let tensor = Tensor::from_array(([1usize, 3, OCR_ORI_H as usize, OCR_ORI_W as usize], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mut session = self.ori.lock();
        let outputs = session
            .run(ort::inputs!["x" => tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(probs.len() >= 2 && probs[1] >= OCR_ORI_FLIP_THRESHOLD)
    }

    fn recognize_crop(&self, crop: &RgbFrame) -> Result<(String, f32), MlError> {
        let rec_h = 48u32;
        let rec_w = ((crop.width as f32 * (rec_h as f32 / crop.height.max(1) as f32)).round() as u32)
            .clamp(32, 1280);
        let resized = resize_bilinear(crop, rec_w, rec_h);
        let plane = rec_w as usize * rec_h as usize;
        let mut data = vec![0.0f32; 3 * plane];
        for y in 0..rec_h as usize {
            for x in 0..rec_w as usize {
                let p = (y * rec_w as usize + x) * 3;
                let idx = y * rec_w as usize + x;
                // Paddle rec expects BGR normalized to [-1, 1].
                data[idx] = (resized.data[p + 2] as f32 / 255.0 - 0.5) / 0.5;
                data[plane + idx] = (resized.data[p + 1] as f32 / 255.0 - 0.5) / 0.5;
                data[2 * plane + idx] = (resized.data[p] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        let tensor = Tensor::from_array(([1usize, 3, rec_h as usize, rec_w as usize], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mut session = self.rec.lock();
        let outputs = session
            .run(ort::inputs!["x" => tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        if shape.len() != 3 {
            return Err(MlError::Runtime(format!("unexpected OCR rec output shape: {shape:?}")));
        }
        let timesteps = shape[1] as usize;
        let classes = shape[2] as usize;
        Ok(ctc_greedy_decode(logits, timesteps, classes, &self.dict))
    }
}

impl OcrEngine for PpOcrEngine {
    fn recognize_tile(
        &self,
        tile: &RgbFrame,
        _active_scripts: &[ScriptPack],
    ) -> Result<Vec<OcrLine>, MlError> {
        let (det_data, dw, dh) = preprocess_ocr_det(tile, OCR_DET_LONG_EDGE);
        let det_t = Tensor::from_array(([1usize, 3, dh as usize, dw as usize], det_data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let boxes = {
            let mut session = self.det.lock();
            let outputs = session
                .run(ort::inputs!["x" => det_t])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let (_, prob_map) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            extract_db_boxes(
                prob_map,
                dw as usize,
                dh as usize,
                OCR_DB_THRESHOLD,
                OCR_BOX_THRESHOLD,
                OCR_UNCLIP_RATIO,
            )
        };

        let mut lines = Vec::new();
        for b in boxes {
            let mut crop = crop_rgb_rect(tile, b.left, b.top, b.right, b.bottom);
            if crop.width < 4 || crop.height < 4 {
                continue;
            }
            if self.is_upside_down(&crop)? {
                crop = rotate_180(&crop);
            }
            let (text, conf) = self.recognize_crop(&crop)?;
            if text.is_empty() {
                continue;
            }
            let quad = [
                (b.left, b.top),
                (b.right, b.top),
                (b.right, b.bottom),
                (b.left, b.bottom),
            ];
            let words = split_words_proportional(&text, b.left, b.top, b.right, b.bottom, conf);
            lines.push(OcrLine {
                text,
                quad,
                confidence: conf,
                words,
                script: ScriptPack("primary".into()),
            });
        }
        Ok(lines)
    }
}

fn crop_rgb_rect(rgb: &RgbFrame, l: f32, t: f32, r: f32, b: f32) -> RgbFrame {
    let x0 = ((l * rgb.width as f32).floor() as u32).min(rgb.width.saturating_sub(1));
    let y0 = ((t * rgb.height as f32).floor() as u32).min(rgb.height.saturating_sub(1));
    let x1 = ((r * rgb.width as f32).ceil() as u32).clamp(x0 + 1, rgb.width);
    let y1 = ((b * rgb.height as f32).ceil() as u32).clamp(y0 + 1, rgb.height);
    let cw = (x1 - x0) as usize;
    let ch = (y1 - y0) as usize;
    let mut data = Vec::with_capacity(cw * ch * 3);
    let stride = rgb.width as usize * 3;
    for y in y0 as usize..y1 as usize {
        let start = y * stride + x0 as usize * 3;
        data.extend_from_slice(&rgb.data[start..start + cw * 3]);
    }
    RgbFrame {
        width: cw as u32,
        height: ch as u32,
        data,
    }
}

fn rotate_180(rgb: &RgbFrame) -> RgbFrame {
    let total = (rgb.width * rgb.height) as usize;
    let mut out = vec![0u8; total * 3];
    for i in 0..total {
        let src = (total - 1 - i) * 3;
        let dst = i * 3;
        out[dst] = rgb.data[src];
        out[dst + 1] = rgb.data[src + 1];
        out[dst + 2] = rgb.data[src + 2];
    }
    RgbFrame {
        width: rgb.width,
        height: rgb.height,
        data: out,
    }
}

fn split_words_proportional(text: &str, l: f32, t: f32, r: f32, b: f32, conf: f32) -> Vec<OcrWord> {
    let total_chars = text.chars().count().max(1) as f32;
    let width = r - l;
    let mut words = Vec::new();
    let mut in_word = false;
    let mut word_start_byte = 0usize;
    let mut word_start_char = 0usize;
    let mut char_idx = 0usize;

    for (byte_idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if in_word {
                let wl = l + width * (word_start_char as f32 / total_chars);
                let wr = l + width * (char_idx as f32 / total_chars);
                words.push(OcrWord {
                    text: text[word_start_byte..byte_idx].to_string(),
                    quad: [(wl, t), (wr, t), (wr, b), (wl, b)],
                    confidence: conf,
                });
                in_word = false;
            }
        } else if !in_word {
            word_start_byte = byte_idx;
            word_start_char = char_idx;
            in_word = true;
        }
        char_idx += 1;
    }

    if in_word {
        let wl = l + width * (word_start_char as f32 / total_chars);
        let wr = l + width * (char_idx as f32 / total_chars);
        words.push(OcrWord {
            text: text[word_start_byte..].to_string(),
            quad: [(wl, t), (wr, t), (wr, b), (wl, b)],
            confidence: conf,
        });
    }
    words
}

/// Parses `character_dict:` list from PaddleOCR `inference.yml`.
fn parse_paddle_dict(path: &Path) -> Result<Vec<String>, MlError> {
    let raw = std::fs::read_to_string(path)?;
    let mut dict = Vec::new();
    let mut in_dict = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("character_dict:") {
            in_dict = true;
            continue;
        }
        if in_dict {
            if let Some(rest) = trimmed.strip_prefix("- ") {
                let cleaned = rest.trim_matches('\'').trim_matches('"');
                dict.push(cleaned.to_string());
            } else if !trimmed.is_empty() && !trimmed.starts_with('#') {
                break;
            }
        }
    }
    if dict.is_empty() {
        return Err(MlError::Preprocess(format!(
            "empty character_dict in {}",
            path.display()
        )));
    }
    // PaddleOCR appends a space token at the end of character_dict.
    dict.push(" ".into());
    Ok(dict)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn split_words_proportional_handles_utf8_tabs_and_multiple_spaces() {
        for input in [
            "  hello\t\tworld",
            "Привіт  світ",
            "a   é   b",
            "single",
        ] {
            let words = split_words_proportional(input, 10.0, 20.0, 110.0, 40.0, 0.9);
            assert!(!words.is_empty());
            let mut prev_r = 10.0f32;
            for w in &words {
                let wl = w.quad[0].0;
                let wr = w.quad[1].0;
                assert!(wl >= prev_r - 1e-4 && wr > wl && wr <= 110.0 + 1e-4);
                prev_r = wr;
            }
        }
        assert!(split_words_proportional("", 0.0, 0.0, 10.0, 10.0, 1.0).is_empty());
        assert!(split_words_proportional("   \t  ", 0.0, 0.0, 10.0, 10.0, 1.0).is_empty());
    }

    #[test]
    fn parse_paddle_dict_reads_entries_and_appends_space() {
        let dir = tempdir().unwrap();
        let yml = dir.path().join("inference.yml");
        std::fs::write(
            &yml,
            "Global:\n  character_dict:\n  - a\n  # comment\n  - 'b'\n  - \"'\"\nOther:\n  x: 1\n",
        )
        .unwrap();
        let dict = parse_paddle_dict(&yml).unwrap();
        assert_eq!(dict.last().map(String::as_str), Some(" "));
        assert!(dict.len() == 4);
        assert_eq!(dict[0], "a");
        assert_eq!(dict[1], "b");
    }
}
