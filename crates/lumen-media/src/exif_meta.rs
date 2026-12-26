use chrono::{NaiveDateTime, TimeZone, Utc};
use exif::{In, Reader, Tag, Value};
use lumen_core::MediaMetadata;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Reads EXIF metadata best-effort. Never panics or fails on malformed EXIF.
pub fn read_exif_metadata(path: &Path) -> MediaMetadata {
    let mut meta = MediaMetadata::default();
    let Ok(file) = File::open(path) else {
        return meta;
    };
    let mut buf = BufReader::new(file);
    let Ok(exif) = Reader::new().read_from_container(&mut buf) else {
        return meta;
    };

    if let Some(field) = exif.get_field(Tag::Orientation, In::PRIMARY) {
        if let Some(v) = field.value.get_uint(0) {
            if (1..=8).contains(&v) {
                meta.orientation = Some(v);
            }
        }
    }

    if let Some(field) = exif.get_field(Tag::PixelXDimension, In::PRIMARY) {
        meta.width = field.value.get_uint(0);
    }
    if let Some(field) = exif.get_field(Tag::PixelYDimension, In::PRIMARY) {
        meta.height = field.value.get_uint(0);
    }

    for tag in [Tag::DateTimeOriginal, Tag::DateTimeDigitized, Tag::DateTime] {
        if let Some(field) = exif.get_field(tag, In::PRIMARY) {
            if let Some(ts) = parse_exif_datetime(&field.display_value().to_string()) {
                meta.captured_at = Some(ts);
                break;
            }
        }
    }

    if let Some(field) = exif.get_field(Tag::Make, In::PRIMARY) {
        let s = clean_ascii(&field.display_value().to_string());
        if !s.is_empty() {
            meta.camera_make = Some(s);
        }
    }
    if let Some(field) = exif.get_field(Tag::Model, In::PRIMARY) {
        let s = clean_ascii(&field.display_value().to_string());
        if !s.is_empty() {
            meta.camera_model = Some(s);
        }
    }

    if let (Some(lat), Some(lon)) = (
        read_gps_coord(&exif, Tag::GPSLatitude, Tag::GPSLatitudeRef, "S"),
        read_gps_coord(&exif, Tag::GPSLongitude, Tag::GPSLongitudeRef, "W"),
    ) {
        if lat.is_finite() && lon.is_finite() {
            meta.gps_lat = Some(lat);
            meta.gps_lon = Some(lon);
        }
    }

    meta
}

fn clean_ascii(raw: &str) -> String {
    raw.trim().trim_matches('"').trim().to_string()
}

fn parse_exif_datetime(raw: &str) -> Option<i64> {
    let cleaned = raw.trim().trim_matches('"');
    // Standard EXIF format: "YYYY:MM:DD HH:MM:SS" or ISO-like "YYYY-MM-DD HH:MM:SS"
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S"] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(cleaned, fmt) {
            return Some(Utc.from_utc_datetime(&naive).timestamp());
        }
    }
    None
}

fn read_gps_coord(exif: &exif::Exif, val_tag: Tag, ref_tag: Tag, neg_ref: &str) -> Option<f64> {
    let field = exif.get_field(val_tag, In::PRIMARY)?;
    let Value::Rational(ref rationals) = field.value else {
        return None;
    };
    if rationals.len() < 3 {
        return None;
    }
    let deg = rational_to_f64(&rationals[0])?;
    let min = rational_to_f64(&rationals[1])?;
    let sec = rational_to_f64(&rationals[2])?;
    let mut coord = deg + min / 60.0 + sec / 3600.0;

    if let Some(ref_field) = exif.get_field(ref_tag, In::PRIMARY) {
        let r = clean_ascii(&ref_field.display_value().to_string());
        if r.eq_ignore_ascii_case(neg_ref) {
            coord = -coord;
        }
    }
    Some(coord)
}

fn rational_to_f64(r: &exif::Rational) -> Option<f64> {
    if r.denom == 0 {
        return None;
    }
    Some(r.num as f64 / r.denom as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_exif_datetime_and_zero_denom_rational() {
        assert!(parse_exif_datetime("2026:12:26 15:30:00").is_some());
        assert!(parse_exif_datetime("2026-12-26 15:30:00").is_some());
        assert_eq!(
            parse_exif_datetime("2026:12:26 15:30:00"),
            parse_exif_datetime("2026-12-26 15:30:00")
        );
        assert!(parse_exif_datetime("not-a-date").is_none());
        assert!(rational_to_f64(&exif::Rational { num: 1, denom: 0 }).is_none());
        assert_eq!(rational_to_f64(&exif::Rational { num: 3, denom: 2 }), Some(1.5));
    }
}
