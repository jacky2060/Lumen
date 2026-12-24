use image::{imageops::FilterType, DynamicImage};
use rxing::{
    common::HybridBinarizer, BarcodeFormat, BinaryBitmap, DecodeHints,
    Luma8LuminanceSource, MultiFormatReader, Reader,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedBarcode {
    pub format: String,
    pub payload: String,
    /// Corner points normalized to `[0.0, 1.0]` relative to image dimensions.
    pub points: Vec<(f32, f32)>,
}

/// Scans an image for QR codes and 1D/2D barcodes using pure-Rust `rxing`.
/// Filters out noisy GS1 DataBar (`RSS_14`/`RSS_EXPANDED`) false positives on textured photos.
pub fn scan_barcodes(img: &DynamicImage, max_edge: u32) -> Vec<DecodedBarcode> {
    let scaled = if img.width().max(img.height()) > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img.clone()
    };
    let luma = scaled.to_luma8();
    let w = luma.width();
    let h = luma.height();
    let Ok(src) = Luma8LuminanceSource::new(luma.into_raw(), w, h) else {
        return Vec::new();
    };
    let mut bitmap = BinaryBitmap::new(HybridBinarizer::new(src));

    let mut allowed = HashSet::new();
    for fmt in [
        BarcodeFormat::QR_CODE,
        BarcodeFormat::DATA_MATRIX,
        BarcodeFormat::AZTEC,
        BarcodeFormat::PDF_417,
        BarcodeFormat::EAN_13,
        BarcodeFormat::EAN_8,
        BarcodeFormat::UPC_A,
        BarcodeFormat::UPC_E,
        BarcodeFormat::CODE_128,
        BarcodeFormat::CODE_39,
        BarcodeFormat::CODE_93,
        BarcodeFormat::ITF,
        BarcodeFormat::CODABAR,
    ] {
        allowed.insert(fmt);
    }

    let mut hints = DecodeHints::default();
    hints.PossibleFormats = Some(allowed);
    hints.TryHarder = Some(true);

    let mut reader = MultiFormatReader::default();
    let Ok(result) = reader.decode_with_hints(&mut bitmap, &mut hints) else {
        return Vec::new();
    };

    let points = result
        .getPoints()
        .iter()
        .map(|p| ((p.x / w.max(1) as f32).clamp(0.0, 1.0), (p.y / h.max(1) as f32).clamp(0.0, 1.0)))
        .collect();

    vec![DecodedBarcode {
        format: format!("{:?}", result.getBarcodeFormat()),
        payload: result.getText().to_string(),
        points,
    }]
}
