pub mod clip;
pub mod colqwen35;
pub mod d1;
pub mod eg2;
pub mod face;
pub mod image_ops;
pub mod math;
pub mod ocr;
pub mod sam;
pub mod siglip2;

pub use clip::{
    preprocess_clip_image, ClipEncodedText, ClipTokenizer, CLIP_BOS_ID, CLIP_EOS_ID,
    CLIP_INPUT_SIZE, CLIP_MAX_LEN,
};
pub use colqwen35::{
    build_image_mrope, build_query_mrope, build_vision_meta, preprocess_colqwen_image,
    smart_resize_qwen2vl, ColQwenImagePreprocessed, ColQwenTokenizer, COLQWEN35_EMBED_DIM,
    COLQWEN35_HIDDEN_SIZE, COLQWEN35_IMAGE_TOKEN_ID, COLQWEN35_MAX_PIXELS, COLQWEN35_MERGE_SIZE,
    COLQWEN35_MIN_PIXELS, COLQWEN35_NUM_GRID_PER_SIDE, COLQWEN35_PATCH_DIM, COLQWEN35_PATCH_SIZE,
    COLQWEN35_QUERY_PAD_TOKENS,
};
pub use d1::{
    preprocess_d1_image, D1Calibration, D1ImagePreprocessed, D1PackedPrompt, D1Tokenizer,
    D1VerifyScore, D1_DEFAULT_TEMPERATURE, D1_IMAGE_HIDDEN_DIM, D1_MAX_PIXELS, D1_MIN_PIXELS,
};
pub use eg2::{
    media_token_ids, patchify_eg2, target_size_eg2, video_token_ids, Eg2Patchified,
    GemmaTextTokenizer, EG2_AUDIO_FEATURE_DIM, EG2_BOI_ID, EG2_BOS_ID, EG2_EOI_ID, EG2_EOS_ID,
    EG2_IMAGE_MAX_SOFT_TOKENS, EG2_IMAGE_TOKEN_ID, EG2_PATCH_DIM, EG2_PATCH_SIZE,
    EG2_POOLING_KERNEL, EG2_QUERY_PROMPT, EG2_VIDEO_MAX_SOFT_TOKENS, EG2_VIDEO_TOKEN_ID,
};
pub use face::{
    align_face_arcface, box_iou, decode_yunet_stride, estimate_similarity_2d, nms_faces,
    preprocess_sface, preprocess_yunet, ARCFACE_SIZE, ARCFACE_TEMPLATE, YUNET_ACCURATE_SIZE,
    YUNET_BALANCED_SIZE, YUNET_DEFAULT_NMS_IOU, YUNET_DEFAULT_SCORE_THRESHOLD,
};
pub use math::{
    dot_product, f16_bytes_to_f32, f32_to_f16_bytes, l2_normalize, l2_normalize_in_place,
    truncate_and_normalize_mrl,
};
pub use ocr::{
    ctc_greedy_decode, extract_db_boxes, plan_ocr_tiles, preprocess_ocr_det, preprocess_ocr_ori,
    sort_boxes_reading_order, DbTextBox, OcrSourceRect, OcrTile, OcrTileKind, OcrTilePlan,
    OCR_BOX_THRESHOLD, OCR_DB_THRESHOLD, OCR_DET_LONG_EDGE, OCR_ORI_FLIP_THRESHOLD, OCR_ORI_H,
    OCR_ORI_W, OCR_OVERVIEW_MAX_DIM, OCR_UNCLIP_RATIO,
};
pub use sam::{composite_cutout_rgba, preprocess_sam_image, SAM_INPUT_SIZE};
pub use siglip2::{
    patchify_siglip2_naflex, preprocess_siglip2_fixed, target_size_naflex, Siglip2Patchified,
    Siglip2TextTokenizer, SIGLIP2_DEFAULT_MAX_PATCHES, SIGLIP2_P32_256_INPUT_SIZE,
    SIGLIP2_PATCH_DIM, SIGLIP2_PATCH_SIZE, SIGLIP2_TEXT_MAX_LEN,
};
