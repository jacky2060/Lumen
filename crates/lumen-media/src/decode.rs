use crate::formats::classify_path;
use image::{imageops::FilterType, DynamicImage, GenericImageView, ImageReader, Limits, RgbaImage};
use jxl_oxide::JxlImage;
use lumen_core::{LumenError, Result};
use std::path::Path;
use zenpixels_convert::PixelConvertExt;

/// Maximum decoded image allocation (512 MiB) to guard against malformed decompression bombs.
const MAX_DECODE_ALLOC_BYTES: u64 = 512 * 1024 * 1024;
const MAX_DECODE_DIM: u32 = 32_768;

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub image: DynamicImage,
    pub width: u32,
    pub height: u32,
}

impl DecodedImage {
    pub fn into_thumbnail(self, max_edge: u32) -> DynamicImage {
        let (w, h) = self.image.dimensions();
        if w <= max_edge && h <= max_edge {
            return self.image;
        }
        self.image.resize(max_edge, max_edge, FilterType::Triangle)
    }
}

/// Probes image dimensions without decoding full pixel buffers when supported.
pub fn probe_image_dimensions(path: &Path) -> Result<(u32, u32)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    match ext.as_deref() {
        Some("avif") => {
            let img = decode_avif(path)?;
            Ok((img.width(), img.height()))
        }
        Some("jxl") => {
            let bytes = std::fs::read(path).map_err(|e| LumenError::io_path(path, e))?;
            let image = JxlImage::builder()
                .read(std::io::Cursor::new(&bytes))
                .map_err(|e| LumenError::MediaDecode {
                    path: path.to_path_buf(),
                    message: format!("JXL header error: {e}"),
                })?;
            Ok((image.width(), image.height()))
        }
        _ => {
            let mut reader = ImageReader::open(path).map_err(|e| LumenError::io_path(path, e))?;
            reader.limits(safe_limits());
            let reader = reader
                .with_guessed_format()
                .map_err(|e| LumenError::MediaDecode {
                    path: path.to_path_buf(),
                    message: e.to_string(),
                })?;
            match reader.into_dimensions() {
                Ok(dims) => Ok(dims),
                Err(image::ImageError::Unsupported(_)) => {
                    let img = decode_via_ffmpeg_image(path)?;
                    Ok((img.width(), img.height()))
                }
                Err(e) => Err(LumenError::MediaDecode {
                    path: path.to_path_buf(),
                    message: e.to_string(),
                }),
            }
        }
    }
}

/// Decodes any supported image format into a `DynamicImage` with EXIF orientation applied.
pub fn decode_image(path: &Path, orientation: Option<u32>) -> Result<DecodedImage> {
    let meta = std::fs::metadata(path).map_err(|e| LumenError::io_path(path, e))?;
    if meta.len() == 0 {
        return Err(LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: "File is 0 bytes".into(),
        });
    }

    let fmt = classify_path(path).ok_or_else(|| {
        LumenError::UnsupportedFormat(path.to_string_lossy().into_owned())
    })?;

    let raw = match fmt.ext {
        "avif" => decode_avif(path)?,
        "jxl" => decode_jxl(path)?,
        "heic" => decode_heic_fallback(path)?,
        "dng" | "cr2" | "nef" | "arw" | "raf" | "orf" | "rw2" => decode_raw_fallback(path)?,
        _ => decode_standard(path)?,
    };

    let oriented = apply_exif_orientation(raw, orientation.unwrap_or(1));
    let (width, height) = oriented.dimensions();
    Ok(DecodedImage {
        image: oriented,
        width,
        height,
    })
}

fn safe_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIM);
    limits.max_image_height = Some(MAX_DECODE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

fn decode_standard(path: &Path) -> Result<DynamicImage> {
    let mut reader = ImageReader::open(path).map_err(|e| LumenError::io_path(path, e))?;
    reader.limits(safe_limits());
    let reader = reader
        .with_guessed_format()
        .map_err(|e| LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    match reader.decode() {
        Ok(img) => Ok(img),
        Err(image::ImageError::Unsupported(_)) => decode_via_ffmpeg_image(path),
        Err(e) => Err(LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: e.to_string(),
        }),
    }
}

fn decode_avif(path: &Path) -> Result<DynamicImage> {
    let bytes = std::fs::read(path).map_err(|e| LumenError::io_path(path, e))?;
    let decoded = zenavif::decode(&bytes).map_err(|e| LumenError::MediaDecode {
        path: path.to_path_buf(),
        message: format!("AVIF decode failed: {e}"),
    })?;
    if let Ok(rgba) = decoded.to_rgba8() {
        let width = rgba.width();
        let height = rgba.height();
        let raw_bytes = if let Some(flat) = rgba.as_contiguous_bytes() {
            flat.to_vec()
        } else {
            let row_bytes = width as usize * 4;
            let mut out = Vec::with_capacity(row_bytes * height as usize);
            for y in 0..height {
                out.extend_from_slice(&rgba.row(y)[..row_bytes]);
            }
            out
        };
        let buf = RgbaImage::from_raw(width, height, raw_bytes).ok_or_else(|| {
            LumenError::MediaDecode {
                path: path.to_path_buf(),
                message: format!("AVIF buffer shape mismatch for {width}x{height}"),
            }
        })?;
        return Ok(DynamicImage::ImageRgba8(buf));
    }

    // Handle raw 8-bit RGB/RGBA buffers when color conversion lacks an explicit CICP route
    // (e.g., encoders omitting color_space tags).
    let width = decoded.width();
    let height = decoded.height();
    let bpp = decoded.format().bytes_per_pixel();
    if width > 0 && height > 0 && (bpp == 3 || bpp == 4) {
        let mut out = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            let row = decoded.row(y);
            if row.len() >= width as usize * bpp {
                for px in row[..width as usize * bpp].chunks_exact(bpp) {
                    if bpp == 3 {
                        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                    } else {
                        out.extend_from_slice(px);
                    }
                }
            }
        }
        if out.len() == width as usize * height as usize * 4 {
            if let Some(buf) = RgbaImage::from_raw(width, height, out) {
                return Ok(DynamicImage::ImageRgba8(buf));
            }
        }
    }

    Err(LumenError::MediaDecode {
        path: path.to_path_buf(),
        message: format!(
            "AVIF conversion unsupported for pixel format {:?}",
            decoded.format()
        ),
    })
}

fn decode_jxl(path: &Path) -> Result<DynamicImage> {
    let bytes = std::fs::read(path).map_err(|e| LumenError::io_path(path, e))?;
    let image = JxlImage::builder()
        .read(std::io::Cursor::new(&bytes))
        .map_err(|e| LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!("JXL open failed: {e}"),
        })?;
    let width = image.width();
    let height = image.height();
    if width == 0 || height == 0 || width > MAX_DECODE_DIM || height > MAX_DECODE_DIM {
        return Err(LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!("Invalid JXL dimensions {width}x{height}"),
        });
    }
    let render = image.render_frame(0).map_err(|e| LumenError::MediaDecode {
        path: path.to_path_buf(),
        message: format!("JXL render failed: {e}"),
    })?;
    let mut fb = render.image_all_channels();
    let ch = fb.channels();
    let w = fb.width() as u32;
    let h = fb.height() as u32;
    let samples = fb.buf_mut();

    let rgba: Vec<u8> = match ch {
        1 => samples
            .iter()
            .flat_map(|&l| {
                let v = f32_to_u8(l);
                [v, v, v, 255]
            })
            .collect(),
        2 => samples
            .chunks_exact(2)
            .flat_map(|p| {
                let v = f32_to_u8(p[0]);
                let a = f32_to_u8(p[1]);
                [v, v, v, a]
            })
            .collect(),
        3 => samples
            .chunks_exact(3)
            .flat_map(|p| [f32_to_u8(p[0]), f32_to_u8(p[1]), f32_to_u8(p[2]), 255])
            .collect(),
        _ => samples
            .chunks_exact(ch)
            .flat_map(|p| {
                [
                    f32_to_u8(p[0]),
                    f32_to_u8(p[1]),
                    f32_to_u8(p[2]),
                    f32_to_u8(p[3]),
                ]
            })
            .collect(),
    };

    let buf = RgbaImage::from_raw(w, h, rgba).ok_or_else(|| LumenError::MediaDecode {
        path: path.to_path_buf(),
        message: format!("JXL pixel buffer mismatch for {w}x{h}"),
    })?;
    Ok(DynamicImage::ImageRgba8(buf))
}

fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn decode_heic_fallback(path: &Path) -> Result<DynamicImage> {
    #[cfg(feature = "heif")]
    {
        return decode_via_ffmpeg_image(path);
    }
    #[cfg(not(feature = "heif"))]
    {
        decode_via_ffmpeg_image(path)
    }
}

fn decode_raw_fallback(path: &Path) -> Result<DynamicImage> {
    #[cfg(feature = "raw")]
    {
        return decode_via_ffmpeg_image(path);
    }
    #[cfg(not(feature = "raw"))]
    {
        decode_via_ffmpeg_image(path)
    }
}

/// Decodes an exotic still image via registered platform hooks (Android `ImageDecoder`)
/// or `ffmpeg` stdout when available on desktop.
fn decode_via_ffmpeg_image(path: &Path) -> Result<DynamicImage> {
    if let Some(res) = crate::hooks::media_hooks().and_then(|h| h.decode_image_fallback(path)) {
        return res;
    }
    let output = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
        .output()
        .map_err(|e| LumenError::ExternalTool {
            tool: "ffmpeg",
            message: format!("failed to spawn ffmpeg for {}: {e}", path.display()),
        })?;

    if !output.status.success() || output.stdout.is_empty() {
        return Err(LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!(
                "ffmpeg decode failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }

    image::load_from_memory_with_format(&output.stdout, image::ImageFormat::Png).map_err(|e| {
        LumenError::MediaDecode {
            path: path.to_path_buf(),
            message: format!("failed to decode ffmpeg PNG output: {e}"),
        }
    })
}

/// Applies EXIF orientation tag (1..=8) to match display orientation.
pub fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}
