use crate::engines::engine_descriptor;
use crate::model_manager::ModelManager;
use crate::session::{create_session, encoder_thread_count, webgpu_supports_f16};
use half::f16;
use lumen_core::{ExecutionPreference, SearchEngineKind};
use lumen_ml_api::{MlError, ModelDescriptor, MultiVectorEmbeddingEngine, MultiVectorImageOutput, RgbFrame};
use lumen_ml_preprocess::{
    build_image_mrope, build_query_mrope, preprocess_colqwen_image, ColQwenTokenizer,
    COLQWEN35_EMBED_DIM, COLQWEN35_HIDDEN_SIZE, COLQWEN35_QUERY_PAD_TOKENS,
};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Row-wise symmetric `int8` embedding table backed by file seeks (zero RAM overhead).
struct QuantizedEmbedTable {
    weights_file: Mutex<File>,
    scales_file: Mutex<File>,
    vocab_size: usize,
    hidden_size: usize,
}

impl QuantizedEmbedTable {
    fn open(dir: &Path) -> Result<Self, MlError> {
        let meta_raw = std::fs::read_to_string(dir.join("embed_tokens_meta.json"))?;
        let meta: serde_json::Value =
            serde_json::from_str(&meta_raw).map_err(|e| MlError::Preprocess(e.to_string()))?;
        let vocab_size = meta
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| MlError::Preprocess("embed_tokens_meta missing vocab_size".into()))?
            as usize;
        let hidden_size = meta
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(COLQWEN35_HIDDEN_SIZE as u64) as usize;
        let weights_name = meta
            .get("weights_file")
            .and_then(|v| v.as_str())
            .unwrap_or("embed_tokens_q8.bin");
        let scales_name = meta
            .get("scales_file")
            .and_then(|v| v.as_str())
            .unwrap_or("embed_tokens_scales_fp16.bin");

        let weights_file = File::open(dir.join(weights_name))?;
        let scales_file = File::open(dir.join(scales_name))?;
        Ok(Self {
            weights_file: Mutex::new(weights_file),
            scales_file: Mutex::new(scales_file),
            vocab_size,
            hidden_size,
        })
    }

    /// Looks up `ids` and writes dequantized `f16` rows into a flat `[ids.len() * hidden_size]` buffer.
    fn lookup_f16(&self, ids: &[i64]) -> Result<Vec<f16>, MlError> {
        let mut out = vec![f16::ZERO; ids.len() * self.hidden_size];
        let mut row_i8 = vec![0u8; self.hidden_size];
        let mut wf = self.weights_file.lock();
        let mut sf = self.scales_file.lock();
        let mut scale_buf = [0u8; 2];

        for (pos, &raw_id) in ids.iter().enumerate() {
            let id = raw_id.clamp(0, self.vocab_size.saturating_sub(1) as i64) as u64;
            sf.seek(SeekFrom::Start(id * 2))?;
            sf.read_exact(&mut scale_buf)?;
            let scale = f16::from_le_bytes(scale_buf).to_f32();

            wf.seek(SeekFrom::Start(id * self.hidden_size as u64))?;
            wf.read_exact(&mut row_i8)?;

            let dst = &mut out[pos * self.hidden_size..(pos + 1) * self.hidden_size];
            for (d, &b) in dst.iter_mut().zip(row_i8.iter()) {
                *d = f16::from_f32((b as i8 as f32) * scale);
            }
        }
        Ok(out)
    }
}

const UNROLLED13_PAD_LEN: usize = 832; // 13 chunks * 64 (covers max 768 vis + 11 wrapper = 779)

/// Late-interaction `ColQwen3.5-4.5B-v3-ONNX` engine.
///
/// Loads a single backbone session on the requested execution provider (`WebGPU` when available,
/// otherwise `CPU`) so weights are never duplicated in memory:
/// - **With vision (`need_vision = true`):** `vision_encoder_fp16.onnx` +
///   `backbone_q4f16_unrolled13.onnx` (when present on WebGPU, eliminating 24 `ai.onnx::Scan`
///   loops / 144 host↔GPU memcpys) or `backbone_q4f16.onnx`.
/// - **Query-only (`need_vision = false`):** `backbone_q4f16.onnx` (dynamic sequence length)
///   on the requested execution provider.
pub struct ColQwen35Engine {
    descriptor: ModelDescriptor,
    tokenizer: ColQwenTokenizer,
    embed_table: QuantizedEmbedTable,
    backbone: Mutex<Session>,
    backbone_padded_len: Option<usize>,
    vision: Mutex<Option<Session>>,
    vision_path: PathBuf,
    ep: ExecutionPreference,
    threads: usize,
}

impl ColQwen35Engine {
    pub fn load_from_models(
        models: &ModelManager,
        ep: ExecutionPreference,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        let group = "colqwen3.5-4.5b-v3";
        if !models.is_group_ready(group) {
            return Err(MlError::ModelNotAvailable(format!(
                "'{group}' is not installed. Download or import it in Settings."
            )));
        }
        let pad_len = models
            .manifest()
            .find_group(group)
            .and_then(|g| g.unrolled_pad_len)
            .unwrap_or(UNROLLED13_PAD_LEN);
        Self::load_from_dir_with_pad(&models.group_dir(group), ep, need_vision, pad_len)
    }

    pub fn load_from_dir(
        dir: &Path,
        ep: ExecutionPreference,
        need_vision: bool,
    ) -> Result<Self, MlError> {
        Self::load_from_dir_with_pad(dir, ep, need_vision, UNROLLED13_PAD_LEN)
    }

    fn load_from_dir_with_pad(
        dir: &Path,
        ep: ExecutionPreference,
        need_vision: bool,
        unrolled_pad_len: usize,
    ) -> Result<Self, MlError> {
        let threads = encoder_thread_count();
        let tok_path = dir.join("tokenizer.json");
        let vision_fp16 = dir.join("vision_encoder_fp16.onnx");
        let vision_q8 = dir.join("vision_encoder_q8.onnx");
        let backbone_path = dir.join("backbone_q4f16.onnx");
        let backbone_unrolled_path = dir.join("backbone_q4f16_unrolled13.onnx");

        // ColQwen backbone_q4f16 and vision_encoder_fp16 both require WebGPU shader-f16.
        let effective_ep = if ep != ExecutionPreference::CpuOnly && !webgpu_supports_f16() {
            ExecutionPreference::CpuOnly
        } else {
            ep
        };

        let vision_path = if effective_ep == ExecutionPreference::CpuOnly && vision_q8.exists() {
            vision_q8.clone()
        } else {
            vision_fp16
        };

        let tokenizer = ColQwenTokenizer::from_file(&tok_path)?;
        let embed_table = QuantizedEmbedTable::open(dir)?;

        let (vision, vision_path, backbone, backbone_padded_len, active_ep) = if need_vision {
            let (mut v, mut v_ep) = create_session(&vision_path, effective_ep, threads)?;
            let mut chosen_vis_path = vision_path;
            // If WebGPU fell back to CPU at runtime, prefer vision_encoder_q8.onnx when present.
            if v_ep == "cpu" && chosen_vis_path != vision_q8 && vision_q8.exists() {
                if let Ok((vq, vq_ep)) = create_session(&vision_q8, ExecutionPreference::CpuOnly, threads) {
                    v = vq;
                    v_ep = vq_ep;
                    chosen_vis_path = vision_q8;
                }
            }
            let use_unrolled = effective_ep != ExecutionPreference::CpuOnly
                && v_ep == "webgpu"
                && backbone_unrolled_path.exists();
            let (bb, b_ep, pad_len) = if use_unrolled {
                match create_session(&backbone_unrolled_path, effective_ep, threads) {
                    Ok((s, s_ep)) if s_ep == "webgpu" => (s, s_ep, Some(unrolled_pad_len)),
                    _ => {
                        let (s, s_ep) = create_session(&backbone_path, effective_ep, threads)?;
                        (s, s_ep, None)
                    }
                }
            } else {
                let (s, s_ep) = create_session(&backbone_path, effective_ep, threads)?;
                (s, s_ep, None)
            };
            let active = if b_ep == "webgpu" || v_ep == "webgpu" {
                "webgpu"
            } else {
                b_ep
            };
            (Some(v), chosen_vis_path, bb, pad_len, active)
        } else {
            let (bb, b_ep) = create_session(&backbone_path, effective_ep, threads)?;
            (None, vision_path, bb, None, b_ep)
        };

        Ok(Self {
            descriptor: engine_descriptor(SearchEngineKind::ColQwen35, active_ep),
            tokenizer,
            embed_table,
            backbone: Mutex::new(backbone),
            backbone_padded_len,
            vision: Mutex::new(vision),
            vision_path,
            ep: effective_ep,
            threads,
        })
    }

    fn ensure_vision(&self) -> Result<(), MlError> {
        let mut vg = self.vision.lock();
        if vg.is_none() {
            let (v, _) = create_session(&self.vision_path, self.ep, self.threads)?;
            *vg = Some(v);
        }
        Ok(())
    }

    fn run_backbone(
        &self,
        inputs_embeds: Vec<f16>,
        attn_mask: Vec<i64>,
        pos_ids: Vec<i64>,
        seq_len: usize,
    ) -> Result<Vec<f32>, MlError> {
        let hidden = COLQWEN35_HIDDEN_SIZE;
        let (run_len, emb_buf, mask_buf, pos_buf) = match self.backbone_padded_len {
            Some(tlen) if seq_len < tlen => {
                let pad = tlen - seq_len;
                let mut eb = inputs_embeds;
                eb.resize(tlen * hidden, f16::ZERO);
                let mut mb = attn_mask;
                mb.resize(tlen, 0);
                let mut pb = vec![0i64; 3 * tlen];
                for d in 0..3 {
                    let src = &pos_ids[d * seq_len..(d + 1) * seq_len];
                    let dst = &mut pb[d * tlen..d * tlen + seq_len];
                    dst.copy_from_slice(src);
                    let last = src.last().copied().unwrap_or(0);
                    pb[d * tlen + seq_len..d * tlen + seq_len + pad].fill(last);
                }
                (tlen, eb, mb, pb)
            }
            _ => (seq_len, inputs_embeds, attn_mask, pos_ids),
        };

        let emb_t = Tensor::from_array(([1usize, run_len, hidden], emb_buf))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_t = Tensor::from_array(([1usize, run_len], mask_buf))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let pos_t = Tensor::from_array(([3usize, 1, run_len], pos_buf))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut bb = self.backbone.lock();
        let outs = bb
            .run(ort::inputs![
                "inputs_embeds" => emb_t,
                "attention_mask" => mask_t,
                "position_ids" => pos_t,
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, slice) = outs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let need = seq_len * COLQWEN35_EMBED_DIM;
        if slice.len() < need {
            return Err(MlError::Runtime(format!(
                "colqwen backbone output len {} too short for {need}",
                slice.len()
            )));
        }
        Ok(slice[..need].to_vec())
    }
}

impl MultiVectorEmbeddingEngine for ColQwen35Engine {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn query_pad_tokens(&self) -> usize {
        COLQWEN35_QUERY_PAD_TOKENS
    }

    fn embed_image_tokens(&self, rgb: &RgbFrame) -> Result<MultiVectorImageOutput, MlError> {
        self.ensure_vision()?;
        let pre = preprocess_colqwen_image(rgb)?;
        let n_vis = pre.gh_m * pre.gw_m;

        // 1. Vision encoder
        let pv_t = Tensor::from_array(([pre.n_patches, 1536usize], pre.pixel_values))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let idx_t = Tensor::from_array(([pre.n_patches, 4usize], pre.interp_indices))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let wts_t = Tensor::from_array(([pre.n_patches, 4usize], pre.interp_weights))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let pid_t = Tensor::from_array(([pre.n_patches, 2usize], pre.position_ids))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let vis_embeds_f16: Vec<f16> = {
            let mut vg = self.vision.lock();
            let vs = vg.as_mut().unwrap();
            let outs = vs
                .run(ort::inputs![
                    "pixel_values" => pv_t,
                    "interp_indices" => idx_t,
                    "interp_weights" => wts_t,
                    "position_ids" => pid_t,
                ])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let (_, slice) = outs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            slice.iter().map(|&v| f16::from_f32(v)).collect()
        };

        let hidden = COLQWEN35_HIDDEN_SIZE;
        if vis_embeds_f16.len() != n_vis * hidden {
            return Err(MlError::Runtime(format!(
                "colqwen vision output len {} != expected {}",
                vis_embeds_f16.len(),
                n_vis * hidden
            )));
        }

        // 2. Build merged inputs_embeds [1, seq_len, 2560] in f16
        let prefix_len = self.tokenizer.prefix_ids().len();
        let suffix_len = self.tokenizer.suffix_ids().len();
        let input_ids = self.tokenizer.build_image_input_ids(n_vis);
        let seq_len = input_ids.len();

        let mut inputs_embeds = self.embed_table.lookup_f16(&input_ids)?;
        inputs_embeds[prefix_len * hidden..(prefix_len + n_vis) * hidden]
            .copy_from_slice(&vis_embeds_f16);

        let attn_mask = vec![1i64; seq_len];
        let pos_ids = build_image_mrope(prefix_len, suffix_len, pre.gh_m, pre.gw_m);

        // Run image backbone on the single configured session (padding to fixed chunk count
        // for the unrolled-Scan graph on WebGPU).
        let out = self.run_backbone(inputs_embeds, attn_mask, pos_ids, seq_len)?;
        let dim = COLQWEN35_EMBED_DIM;
        let start = prefix_len * dim;
        let end = (prefix_len + n_vis) * dim;
        let tokens = out[start..end].to_vec();

        Ok(MultiVectorImageOutput {
            grid_h: pre.gh_m as u32,
            grid_w: pre.gw_m as u32,
            dim: COLQWEN35_EMBED_DIM,
            tokens,
        })
    }

    fn embed_query_tokens(&self, query: &str) -> Result<(usize, Vec<f32>), MlError> {
        let input_ids = self.tokenizer.encode_query(query)?;
        let seq_len = input_ids.len();
        let inputs_embeds = self.embed_table.lookup_f16(&input_ids)?;
        let attn_mask = vec![1i64; seq_len];
        let pos_ids = build_query_mrope(seq_len);

        let out = self.run_backbone(inputs_embeds, attn_mask, pos_ids, seq_len)?;
        Ok((COLQWEN35_EMBED_DIM, out))
    }
}
