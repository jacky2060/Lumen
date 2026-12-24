use crate::model_manager::ModelManager;
use crate::session::create_session;
use lumen_core::ExecutionPreference;
use lumen_ml_api::{DetectedFace, FaceDetector, FaceEmbedder, MlError, RgbFrame};
use lumen_ml_preprocess::{
    decode_yunet_stride, l2_normalize, nms_faces, preprocess_sface, preprocess_yunet,
    ARCFACE_SIZE, YUNET_ACCURATE_SIZE, YUNET_BALANCED_SIZE, YUNET_DEFAULT_NMS_IOU,
};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceTier {
    Balanced,
    Accurate,
}

impl FaceTier {
    pub fn group_id(self) -> &'static str {
        match self {
            Self::Balanced => "face-balanced",
            Self::Accurate => "face-accurate",
        }
    }

    pub fn revision_tag(self) -> &'static str {
        match self {
            Self::Balanced => "face-balanced-v1",
            Self::Accurate => "face-accurate-v1",
        }
    }

    pub fn yunet_size(self) -> u32 {
        match self {
            Self::Balanced => YUNET_BALANCED_SIZE,
            Self::Accurate => YUNET_ACCURATE_SIZE,
        }
    }

    pub fn sface_file(self) -> &'static str {
        match self {
            Self::Balanced => "face_recognition_sface_2021dec_int8.onnx",
            Self::Accurate => "face_recognition_sface_2021dec.onnx",
        }
    }
}

pub struct YuNetFaceDetector {
    session: Mutex<Session>,
    input_size: u32,
}

impl YuNetFaceDetector {
    pub fn load(models: &ModelManager, tier: FaceTier, ep: ExecutionPreference) -> Result<Self, MlError> {
        let group = tier.group_id();
        let path = models.file_path(group, "face_detection_yunet_2023mar_int8.onnx");
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2);
        let (session, _) = create_session(&path, ep, threads)?;
        Ok(Self {
            session: Mutex::new(session),
            input_size: tier.yunet_size(),
        })
    }
}

impl FaceDetector for YuNetFaceDetector {
    fn detect(&self, rgb: &RgbFrame, score_threshold: f32) -> Result<Vec<DetectedFace>, MlError> {
        let data = preprocess_yunet(rgb, self.input_size);
        let s = self.input_size as usize;
        let tensor = Tensor::from_array(([1usize, 3, s, s], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.session.lock();
        let outputs = session
            .run(ort::inputs!["input" => tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut candidates = Vec::new();
        for stride in [8usize, 16, 32] {
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            if let (Some(cls_v), Some(obj_v), Some(bbox_v), Some(kps_v)) = (
                outputs.get(&cls_name),
                outputs.get(&obj_name),
                outputs.get(&bbox_name),
                outputs.get(&kps_name),
            ) {
                let (_, cls) = cls_v.try_extract_tensor::<f32>().map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, obj) = obj_v.try_extract_tensor::<f32>().map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, bbox) = bbox_v.try_extract_tensor::<f32>().map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, kps) = kps_v.try_extract_tensor::<f32>().map_err(|e| MlError::Runtime(e.to_string()))?;
                decode_yunet_stride(
                    self.input_size,
                    stride,
                    cls,
                    obj,
                    bbox,
                    kps,
                    score_threshold,
                    &mut candidates,
                );
            }
        }
        Ok(nms_faces(candidates, YUNET_DEFAULT_NMS_IOU))
    }
}

pub struct SFaceEmbedder {
    session: Mutex<Session>,
}

impl SFaceEmbedder {
    pub fn load(models: &ModelManager, tier: FaceTier, ep: ExecutionPreference) -> Result<Self, MlError> {
        let group = tier.group_id();
        let path = models.file_path(group, tier.sface_file());
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2);
        let (session, _) = create_session(&path, ep, threads)?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }
}

impl FaceEmbedder for SFaceEmbedder {
    fn embed_aligned(&self, aligned_112x112: &RgbFrame) -> Result<Vec<f32>, MlError> {
        if aligned_112x112.width != ARCFACE_SIZE || aligned_112x112.height != ARCFACE_SIZE {
            return Err(MlError::InvalidInput(format!(
                "SFace expects 112x112 aligned input, got {}x{}",
                aligned_112x112.width, aligned_112x112.height
            )));
        }
        let data = preprocess_sface(aligned_112x112);
        let tensor = Tensor::from_array(([1usize, 3, ARCFACE_SIZE as usize, ARCFACE_SIZE as usize], data))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        let mut session = self.session.lock();
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(l2_normalize(&slice[..slice.len().min(128)]))
    }
}
