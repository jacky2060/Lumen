use crate::model_manager::ModelManager;
use crate::session::{create_session, lightweight_thread_count};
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

const OCR_ORI_MAX_BATCH: usize = 32;
#[cfg(target_os = "android")]
const OCR_REC_MAX_BATCH: usize = 8;
#[cfg(not(target_os = "android"))]
const OCR_REC_MAX_BATCH: usize = 16;

impl PpOcrEngine {
    pub fn load(models: &ModelManager, ep: ExecutionPreference) -> Result<Self, MlError> {
        let group = "ocr-core";
        if !models.is_group_ready(group) {
            return Err(MlError::ModelNotAvailable(format!(
                "model group '{group}' is not installed"
            )));
        }
        let threads = lightweight_thread_count();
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

    fn classify_orientations(&self, crops: &[RgbFrame]) -> Result<Vec<bool>, MlError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let h = OCR_ORI_H as usize;
        let w = OCR_ORI_W as usize;
        let sample_len = 3 * h * w;
        let mut flags = Vec::with_capacity(crops.len());

        for chunk in crops.chunks(OCR_ORI_MAX_BATCH) {
            let b_len = chunk.len();
            let mut batch = Vec::with_capacity(b_len * sample_len);
            for crop in chunk {
                batch.extend_from_slice(&preprocess_ocr_ori(crop));
            }
            let tensor = Tensor::from_array(([b_len, 3, h, w], batch))
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let mut session = self.ori.lock();
            let outputs = session
                .run(ort::inputs!["x" => tensor])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let (shape, probs) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let classes = shape.last().copied().unwrap_or(2) as usize;
            for b in 0..b_len {
                let start = b * classes;
                let flip = classes >= 2
                    && probs.get(start + 1).copied().unwrap_or(0.0) >= OCR_ORI_FLIP_THRESHOLD;
                flags.push(flip);
            }
        }
        Ok(flags)
    }

    fn recognize_crops_batch(&self, crops: &[RgbFrame]) -> Result<Vec<(String, f32)>, MlError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let rec_h = 48usize;
        let mut prepped: Vec<(usize, Vec<f32>)> = Vec::with_capacity(crops.len());
        let mut widths: Vec<u32> = Vec::with_capacity(crops.len());
        for crop in crops {
            let rec_w = ((crop.width as f32 * (rec_h as f32 / crop.height.max(1) as f32)).round() as u32)
                .clamp(32, 1280);
            let resized = resize_bilinear(crop, rec_w, rec_h as u32);
            let rw = rec_w as usize;
            let plane = rw * rec_h;
            let mut data = vec![0.0f32; 3 * plane];
            for y in 0..rec_h {
                for x in 0..rw {
                    let p = (y * rw + x) * 3;
                    let idx = y * rw + x;
                    // Paddle rec expects BGR normalized to [-1, 1].
                    data[idx] = (resized.data[p + 2] as f32 / 255.0 - 0.5) / 0.5;
                    data[plane + idx] = (resized.data[p + 1] as f32 / 255.0 - 0.5) / 0.5;
                    data[2 * plane + idx] = (resized.data[p] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
            widths.push(rec_w);
            prepped.push((rw, data));
        }

        let batches = plan_rec_batches(&widths, OCR_REC_MAX_BATCH);
        let mut results: Vec<(String, f32)> = vec![(String::new(), 0.0); crops.len()];

        for batch_idxs in batches {
            let b_len = batch_idxs.len();
            let max_w = batch_idxs.iter().map(|&i| prepped[i].0).max().unwrap_or(32);
            let batch_buf = pack_rec_batch(&prepped, &batch_idxs, rec_h, max_w);

            let tensor = Tensor::from_array(([b_len, 3, rec_h, max_w], batch_buf))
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
            let row_stride = timesteps * classes;

            for (bi, &orig_idx) in batch_idxs.iter().enumerate() {
                let w = prepped[orig_idx].0;
                let valid_t = if b_len == 1 || w == max_w {
                    timesteps
                } else {
                    ((w as f32 / max_w as f32) * timesteps as f32)
                        .ceil()
                        .clamp(1.0, timesteps as f32) as usize
                };
                let start = bi * row_stride;
                let end = start + row_stride;
                if end > logits.len() {
                    return Err(MlError::Runtime(format!(
                        "OCR rec output too short: {} < {end}",
                        logits.len()
                    )));
                }
                results[orig_idx] = ctc_greedy_decode(&logits[start..end], valid_t, classes, &self.dict);
            }
        }
        Ok(results)
    }
}

/// Groups indices into width-similar batches sorted by width ascending so short words are not
/// padded out to very wide lines.
fn plan_rec_batches(widths: &[u32], max_batch: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..widths.len()).collect();
    order.sort_by_key(|&i| (widths[i], i));

    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut min_w = 0u32;

    for idx in order {
        let w = widths[idx];
        let exceeds_width = !current.is_empty() && w > min_w.saturating_mul(2);
        if current.len() >= max_batch || exceeds_width {
            batches.push(std::mem::take(&mut current));
        }
        if current.is_empty() {
            min_w = w;
        }
        current.push(idx);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn pack_rec_batch(
    prepped: &[(usize, Vec<f32>)],
    batch_idxs: &[usize],
    rec_h: usize,
    max_w: usize,
) -> Vec<f32> {
    let dst_plane = rec_h * max_w;
    let mut buf = vec![0.0f32; batch_idxs.len() * 3 * dst_plane];
    for (bi, &orig_idx) in batch_idxs.iter().enumerate() {
        let (src_w, ref src) = prepped[orig_idx];
        let src_plane = rec_h * src_w;
        let sample_off = bi * 3 * dst_plane;
        for c in 0..3 {
            let s_chan = c * src_plane;
            let d_chan = sample_off + c * dst_plane;
            for y in 0..rec_h {
                let s_row = s_chan + y * src_w;
                let d_row = d_chan + y * max_w;
                buf[d_row..d_row + src_w].copy_from_slice(&src[s_row..s_row + src_w]);
            }
        }
    }
    buf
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

        let mut valid_boxes = Vec::with_capacity(boxes.len());
        let mut crops = Vec::with_capacity(boxes.len());
        for b in boxes {
            let crop = crop_rgb_rect(tile, b.left, b.top, b.right, b.bottom);
            if crop.width < 4 || crop.height < 4 {
                continue;
            }
            valid_boxes.push(b);
            crops.push(crop);
        }
        if crops.is_empty() {
            return Ok(Vec::new());
        }

        let flips = self.classify_orientations(&crops)?;
        for (crop, flip) in crops.iter_mut().zip(flips.into_iter()) {
            if flip {
                *crop = rotate_180(crop);
            }
        }

        let recognized = self.recognize_crops_batch(&crops)?;
        let mut lines = Vec::new();
        for (b, (text, conf)) in valid_boxes.into_iter().zip(recognized.into_iter()) {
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

fn char_visual_weight(ch: char) -> f32 {
    let cp = ch as u32;
    // Combining diacritical marks contribute zero advance width.
    if matches!(cp, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F) {
        return 0.0;
    }
    if is_cjk_or_fullwidth(ch) {
        return 1.9;
    }
    if matches!(ch, 'i' | 'l' | 'I' | 'j' | 't' | 'f' | 'r' | '.' | ',' | ':' | ';' | '!' | '|' | '\'' | '`' | '1' | ' ') {
        return 0.5;
    }
    if matches!(ch, 'm' | 'w' | 'M' | 'W' | '%' | '@' | '&') {
        return 1.35;
    }
    1.0
}

fn is_cjk_or_fullwidth(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF00..=0xFF60
    )
}

fn is_no_space_script(ch: char) -> bool {
    is_cjk_or_fullwidth(ch) || matches!(ch as u32, 0x0E00..=0x0EFF | 0x1780..=0x17FF)
}

fn split_words_proportional(text: &str, l: f32, t: f32, r: f32, b: f32, conf: f32) -> Vec<OcrWord> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // Space-less scripts (CJK, Thai, Lao, Khmer) cannot be split accurately on whitespace.
    if !trimmed.chars().any(char::is_whitespace) && trimmed.chars().any(is_no_space_script) {
        return vec![OcrWord {
            text: trimmed.to_string(),
            quad: [(l, t), (r, t), (r, b), (l, b)],
            confidence: conf,
        }];
    }

    let total_w: f32 = text.chars().map(char_visual_weight).sum::<f32>().max(1e-3);
    let width = r - l;
    let mut words = Vec::new();
    let mut in_word = false;
    let mut word_start_byte = 0usize;
    let mut word_start_w = 0.0f32;
    let mut cur_w = 0.0f32;

    for (byte_idx, ch) in text.char_indices() {
        let cw = char_visual_weight(ch);
        if ch.is_whitespace() {
            if in_word {
                let wl = l + width * (word_start_w / total_w);
                let wr = l + width * (cur_w / total_w);
                words.push(OcrWord {
                    text: text[word_start_byte..byte_idx].to_string(),
                    quad: [(wl, t), (wr, t), (wr, b), (wl, b)],
                    confidence: conf,
                });
                in_word = false;
            }
        } else if !in_word {
            word_start_byte = byte_idx;
            word_start_w = cur_w;
            in_word = true;
        }
        cur_w += cw;
    }

    if in_word {
        let wl = l + width * (word_start_w / total_w);
        let wr = l + width * (cur_w / total_w);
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
        // Narrow vs wide proportional weighting: "iii" is narrower than "WWW".
        let pw = split_words_proportional("iii WWW", 0.0, 0.0, 100.0, 10.0, 1.0);
        assert_eq!(pw.len(), 2);
        let w_narrow = pw[0].quad[1].0 - pw[0].quad[0].0;
        let w_wide = pw[1].quad[1].0 - pw[1].quad[0].0;
        assert!(w_wide > w_narrow * 2.0);
        // Combining marks stay attached and add zero width.
        let comb = split_words_proportional("e\u{0301} ok", 0.0, 0.0, 100.0, 10.0, 1.0);
        assert_eq!(comb.len(), 2);
        assert_eq!(comb[0].text, "e\u{0301}");
        // Space-less CJK stays as one line-spanning word.
        let cjk = split_words_proportional("日本語テスト", 5.0, 0.0, 105.0, 10.0, 1.0);
        assert_eq!(cjk.len(), 1);
        assert_eq!(cjk[0].quad[0].0, 5.0);
        assert_eq!(cjk[0].quad[1].0, 105.0);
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

    #[test]
    fn plan_and_pack_rec_batches_groups_widths_and_pads_right() {
        let widths = [320u32, 64, 1280, 96, 350, 70];
        let batches = plan_rec_batches(&widths, 3);
        // Sorted order: 64(1), 70(5), 96(3) | 320(0), 350(4) | 1280(2)
        assert_eq!(batches, vec![vec![1, 5, 3], vec![0, 4], vec![2]]);

        let prepped = vec![
            (2usize, vec![1.0f32; 3 * 2 * 2]),
            (4usize, vec![2.0f32; 3 * 2 * 4]),
        ];
        let buf = pack_rec_batch(&prepped, &[0, 1], 2, 4);
        assert_eq!(buf.len(), 2 * 3 * 2 * 4);
        // First sample row 0, channel 0: [1, 1, 0, 0]
        assert_eq!(&buf[0..4], &[1.0, 1.0, 0.0, 0.0]);
        // First sample row 1, channel 2: [1, 1, 0, 0]
        assert_eq!(&buf[2 * 8 + 4..2 * 8 + 8], &[1.0, 1.0, 0.0, 0.0]);
        // Second sample row 0, channel 0: [2, 2, 2, 2]
        assert_eq!(&buf[24..28], &[2.0, 2.0, 2.0, 2.0]);
    }
}
