use crate::model_manager::ModelManager;
use crate::session::create_session;
use lumen_core::ExecutionPreference;
use lumen_ml_api::{CutoutEngine, EncodedImageHandle, MaskBitmap, MlError, PromptPoint, RgbFrame};
use lumen_ml_preprocess::{preprocess_sam_image, SAM_INPUT_SIZE};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;

pub struct MobileSamCutoutEngine {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
}

impl MobileSamCutoutEngine {
    pub fn load(models: &ModelManager, ep: ExecutionPreference) -> Result<Self, MlError> {
        let group = "mobilesam";
        if !models.is_group_ready(group) {
            return Err(MlError::ModelNotAvailable(format!(
                "model group '{group}' is not installed (run `lumen models download {group}`)"
            )));
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 8))
            .unwrap_or(4);
        let (encoder, _) = create_session(&models.file_path(group, "vision_encoder.onnx"), ep, threads)?;
        let (decoder, _) = create_session(&models.file_path(group, "prompt_encoder_mask_decoder.onnx"), ep, threads)?;
        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
        })
    }
}

impl CutoutEngine for MobileSamCutoutEngine {
    fn encode_image(&mut self, rgb: &RgbFrame) -> Result<EncodedImageHandle, MlError> {
        let (data, scale) = preprocess_sam_image(rgb);
        let s = SAM_INPUT_SIZE as usize;
        let tensor = Tensor::from_array(([s, s, 3usize], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut enc = self.encoder.lock();
        let outputs = enc
            .run(ort::inputs![tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (shape, emb) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(EncodedImageHandle {
            width: rgb.width,
            height: rgb.height,
            scale,
            embedding: emb.to_vec(),
            shape: shape.iter().map(|&d| d as usize).collect(),
        })
    }

    fn decode_mask(
        &self,
        handle: &EncodedImageHandle,
        prompts: &[PromptPoint],
    ) -> Result<MaskBitmap, MlError> {
        if prompts.is_empty() {
            return Err(MlError::InvalidInput("at least one prompt point required".into()));
        }
        let n_pts = prompts.len() + 1;
        let mut coords = Vec::with_capacity(n_pts * 2);
        let mut labels = Vec::with_capacity(n_pts);
        for p in prompts {
            coords.push(p.x * handle.width as f32 * handle.scale);
            coords.push(p.y * handle.height as f32 * handle.scale);
            labels.push(if p.is_positive { 1.0f32 } else { 0.0f32 });
        }
        // SAM padding point sentinel.
        coords.extend_from_slice(&[0.0, 0.0]);
        labels.push(-1.0);

        let emb_t = Tensor::from_array((handle.shape.clone(), handle.embedding.clone()))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let coord_t = Tensor::from_array(([1usize, n_pts, 2], coords))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let label_t = Tensor::from_array(([1usize, n_pts], labels))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let mask_in_t = Tensor::from_array(([1usize, 1, 256, 256], vec![0.0f32; 256 * 256]))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let has_mask_t = Tensor::from_array(([1usize], vec![0.0f32]))
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let orig_sz_t = Tensor::from_array(([2usize], vec![handle.height as f32, handle.width as f32]))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut dec = self.decoder.lock();
        let outputs = dec
            .run(ort::inputs![
                "image_embeddings" => emb_t,
                "point_coords" => coord_t,
                "point_labels" => label_t,
                "mask_input" => mask_in_t,
                "has_mask_input" => has_mask_t,
                "orig_im_size" => orig_sz_t
            ])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, mask_logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let alpha: Vec<u8> = mask_logits
            .iter()
            .take((handle.width * handle.height) as usize)
            .map(|&v| if v > 0.0 { 255u8 } else { 0u8 })
            .collect();
        Ok(MaskBitmap {
            width: handle.width,
            height: handle.height,
            alpha,
        })
    }
}
