use crate::image_ops::resize_and_center_crop;
use lumen_ml_api::{MlError, RgbFrame};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const CLIP_INPUT_SIZE: u32 = 224;
pub const CLIP_RESIZE_SHORT: u32 = 256;
pub const CLIP_MAX_LEN: usize = 77;
pub const CLIP_BOS_ID: i32 = 49406;
pub const CLIP_EOS_ID: i32 = 49407;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Produces CHW float32 tensor `[1, 3, 224, 224]` normalized with CLIP mean/std.
pub fn preprocess_clip_image(rgb: &RgbFrame) -> Vec<f32> {
    let cropped = resize_and_center_crop(rgb, CLIP_RESIZE_SHORT, CLIP_INPUT_SIZE);
    let side = CLIP_INPUT_SIZE as usize;
    let plane = side * side;
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..side {
        for x in 0..side {
            let p = (y * side + x) * 3;
            let idx = y * side + x;
            for c in 0..3 {
                let v = cropped.data[p + c] as f32 / 255.0;
                out[c * plane + idx] = (v - CLIP_MEAN[c]) / CLIP_STD[c];
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct ClipEncodedText {
    pub input_ids: [i32; CLIP_MAX_LEN],
    pub attention_mask: [i32; CLIP_MAX_LEN],
}

/// Pure-Rust CLIP BPE tokenizer loading `vocab.json` + `merges.txt`.
pub struct ClipTokenizer {
    encoder: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: HashMap<u8, char>,
    token_re: Regex,
    filter_re: Regex,
}

impl ClipTokenizer {
    pub fn from_files(vocab_path: &Path, merges_path: &Path) -> Result<Self, MlError> {
        let vocab_raw = std::fs::read_to_string(vocab_path)?;
        let vocab_json: HashMap<String, i32> = serde_json::from_str(&vocab_raw)
            .map_err(|e| MlError::Preprocess(format!("invalid CLIP vocab.json: {e}")))?;
        let encoder: HashMap<String, i32> = vocab_json
            .into_iter()
            .map(|(k, v)| (k.replace("</w>", " "), v))
            .collect();

        let merges_raw = std::fs::read_to_string(merges_path)?;
        let mut bpe_ranks = HashMap::new();
        for (i, line) in merges_raw.lines().skip(1).enumerate() {
            let mut parts = line.split(' ');
            if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                bpe_ranks.insert((a.to_string(), b.replace("</w>", " ")), i);
            }
        }

        let token_re = Regex::new(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
        )
        .map_err(|e| MlError::Preprocess(e.to_string()))?;
        let filter_re =
            Regex::new(r"[^A-Za-z0-9 ]").map_err(|e| MlError::Preprocess(e.to_string()))?;

        Ok(Self {
            encoder,
            bpe_ranks,
            byte_encoder: build_gpt2_byte_encoder(),
            token_re,
            filter_re,
        })
    }

    pub fn encode(&self, text: &str) -> ClipEncodedText {
        let cleaned = self.filter_re.replace_all(text, "").to_lowercase();
        let mut tokens = Vec::with_capacity(CLIP_MAX_LEN);
        tokens.push(CLIP_BOS_ID);

        for m in self.token_re.find_iter(&cleaned) {
            let byte_mapped: String = m
                .as_str()
                .bytes()
                .filter_map(|b| self.byte_encoder.get(&b).copied())
                .collect();
            for piece in self.bpe(&byte_mapped) {
                if let Some(&id) = self.encoder.get(&piece) {
                    if tokens.len() >= CLIP_MAX_LEN - 1 {
                        break;
                    }
                    tokens.push(id);
                }
            }
            if tokens.len() >= CLIP_MAX_LEN - 1 {
                break;
            }
        }
        tokens.push(CLIP_EOS_ID);

        let mut input_ids = [0i32; CLIP_MAX_LEN];
        let mut attention_mask = [0i32; CLIP_MAX_LEN];
        for (i, &t) in tokens.iter().take(CLIP_MAX_LEN).enumerate() {
            input_ids[i] = t;
            attention_mask[i] = 1;
        }
        ClipEncodedText {
            input_ids,
            attention_mask,
        }
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        if chars.len() == 1 {
            return vec![format!("{} ", chars[0])];
        }

        let mut word: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        if let Some(last) = word.last_mut() {
            last.push(' ');
        }

        loop {
            let pairs = get_pairs(&word);
            let best = pairs
                .into_iter()
                .filter_map(|pair| self.bpe_ranks.get(&pair).map(|&rank| (rank, pair)))
                .min_by_key(|(rank, _)| *rank);

            let Some((_, (first, second))) = best else {
                break;
            };

            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = word[i].clone();
                    merged.push_str(&word[i + 1]);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }
        word
    }
}

fn get_pairs(word: &[String]) -> HashSet<(String, String)> {
    let mut pairs = HashSet::new();
    for w in word.windows(2) {
        pairs.insert((w[0].clone(), w[1].clone()));
    }
    pairs
}

fn build_gpt2_byte_encoder() -> HashMap<u8, char> {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(b'!'..=b'~');
    bs.extend(161u8..=172u8);
    bs.extend(174u8..=255u8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs.into_iter().filter_map(char::from_u32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_tokenizer_truncates_and_handles_empty_input() {
        let dir = std::env::temp_dir().join(format!("lumen_clip_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vocab = dir.join("vocab.json");
        let merges = dir.join("merges.txt");
        std::fs::write(
            &vocab,
            r#"{"a":1,"a</w>":2,"b":3,"b</w>":4,"ab</w>":5,"cat</w>":6,"c":7,"t":8,"at</w>":9}"#,
        )
        .unwrap();
        std::fs::write(&merges, "#version: 0.2\na b</w>\na t</w>\nc at</w>\n").unwrap();

        let tok = ClipTokenizer::from_files(&vocab, &merges).unwrap();
        let empty = tok.encode("!!! ???");
        assert_eq!(empty.input_ids[0], CLIP_BOS_ID);
        assert_eq!(empty.input_ids[1], CLIP_EOS_ID);
        assert_eq!(empty.attention_mask[1], 1);
        assert_eq!(empty.attention_mask[2], 0);

        let merged = tok.encode("ab cat");
        assert_eq!(merged.input_ids[0], CLIP_BOS_ID);
        assert_eq!(merged.input_ids[1], 5);
        assert_eq!(merged.input_ids[2], 6);
        assert_eq!(merged.input_ids[3], CLIP_EOS_ID);

        let long_text = vec!["ab"; 120].join(" ");
        let long = tok.encode(&long_text);
        assert_eq!(long.input_ids[0], CLIP_BOS_ID);
        assert_eq!(long.input_ids[CLIP_MAX_LEN - 1], CLIP_EOS_ID);
        assert!(long.attention_mask.iter().all(|&m| m == 1));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
