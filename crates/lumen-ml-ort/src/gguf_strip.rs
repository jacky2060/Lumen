use lumen_ml_api::MlError;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufStripStats {
    pub original_bytes: u64,
    pub stripped_bytes: u64,
    pub removed_tensors: usize,
    pub kept_tensors: usize,
}

struct KvEntry {
    key: String,
    vtype: u32,
    raw_value: Vec<u8>,
}

struct TensorEntry {
    name: String,
    dims: Vec<u64>,
    gtype: u32,
    offset: u64,
    byte_len: u64,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, MlError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, MlError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, MlError> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(MlError::InvalidInput(format!("GGUF string too large: {len}")));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| MlError::InvalidInput(format!("invalid GGUF UTF-8: {e}")))
}

fn scalar_size(vtype: u32) -> Result<usize, MlError> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Ok(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Ok(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Ok(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Ok(8),
        other => Err(MlError::InvalidInput(format!("unsupported GGUF scalar type {other}"))),
    }
}

fn read_raw_value<R: Read>(r: &mut R, vtype: u32, out: &mut Vec<u8>) -> Result<(), MlError> {
    match vtype {
        GGUF_TYPE_STRING => {
            let mut len_buf = [0u8; 8];
            r.read_exact(&mut len_buf)?;
            let len = u64::from_le_bytes(len_buf) as usize;
            if len > 64 * 1024 * 1024 {
                return Err(MlError::InvalidInput(format!("GGUF string value too large: {len}")));
            }
            out.extend_from_slice(&len_buf);
            let start = out.len();
            out.resize(start + len, 0);
            r.read_exact(&mut out[start..])?;
        }
        GGUF_TYPE_ARRAY => {
            let mut hdr = [0u8; 12];
            r.read_exact(&mut hdr)?;
            let elem_type = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            let elem_len = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
            out.extend_from_slice(&hdr);
            if elem_type == GGUF_TYPE_STRING || elem_type == GGUF_TYPE_ARRAY {
                for _ in 0..elem_len {
                    read_raw_value(r, elem_type, out)?;
                }
            } else {
                let total = scalar_size(elem_type)?
                    .checked_mul(elem_len as usize)
                    .ok_or_else(|| MlError::InvalidInput("GGUF array size overflow".into()))?;
                let start = out.len();
                out.resize(start + total, 0);
                r.read_exact(&mut out[start..])?;
            }
        }
        other => {
            let sz = scalar_size(other)?;
            let start = out.len();
            out.resize(start + sz, 0);
            r.read_exact(&mut out[start..])?;
        }
    }
    Ok(())
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}

fn write_string<W: Write>(w: &mut W, s: &str) -> Result<(), MlError> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn is_audio_tensor(name: &str) -> bool {
    name.starts_with("a.") || name.starts_with("mm.a.")
}

fn is_audio_kv(key: &str) -> bool {
    key.starts_with("clip.audio.")
}

fn parse_align(kvs: &[KvEntry]) -> u64 {
    for kv in kvs {
        if kv.key == "general.alignment" {
            if kv.vtype == GGUF_TYPE_UINT32 && kv.raw_value.len() == 4 {
                return u32::from_le_bytes(kv.raw_value[..4].try_into().unwrap()).max(1) as u64;
            }
            if kv.vtype == GGUF_TYPE_UINT64 && kv.raw_value.len() == 8 {
                return u64::from_le_bytes(kv.raw_value[..8].try_into().unwrap()).max(1);
            }
        }
    }
    32
}

/// Losslessly returns whether `path` is a GGUF mmproj with vision enabled and audio already stripped.
pub fn gguf_is_vision_only_mmproj(path: &Path) -> bool {
    let Ok(f) = File::open(path) else {
        return false;
    };
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != GGUF_MAGIC {
        return false;
    }
    let Ok(ver) = read_u32(&mut r) else { return false };
    if !(2..=3).contains(&ver) {
        return false;
    }
    let Ok(_n_tensors) = read_u64(&mut r) else { return false };
    let Ok(n_kv) = read_u64(&mut r) else { return false };
    let mut has_vision = false;
    let mut has_audio = false;
    for _ in 0..n_kv {
        let Ok(key) = read_string(&mut r) else { return false };
        let Ok(vtype) = read_u32(&mut r) else { return false };
        let mut raw = Vec::new();
        if read_raw_value(&mut r, vtype, &mut raw).is_err() {
            return false;
        }
        if key == "clip.has_vision_encoder" && vtype == GGUF_TYPE_BOOL && raw.len() == 1 {
            has_vision = raw[0] != 0;
        } else if key == "clip.has_audio_encoder" && vtype == GGUF_TYPE_BOOL && raw.len() == 1 {
            has_audio = raw[0] != 0;
        }
    }
    has_vision && !has_audio
}

/// Losslessly strips the unused audio encoder (`a.*`, `mm.a.*`, `clip.audio.*`) from a combined
/// vision+audio GGUF `mmproj` file in place using an atomic temp-file rename.
///
/// Returns `Ok(None)` without modifying the file if it is not a combined vision+audio mmproj.
pub fn strip_gguf_audio_encoder_in_place(path: &Path) -> Result<Option<GgufStripStats>, MlError> {
    let mut in_file = BufReader::with_capacity(256 * 1024, File::open(path)?);
    let original_bytes = in_file.get_ref().metadata()?.len();

    let mut magic = [0u8; 4];
    if in_file.read_exact(&mut magic).is_err() || &magic != GGUF_MAGIC {
        return Ok(None);
    }
    let version = read_u32(&mut in_file)?;
    if !(2..=3).contains(&version) {
        return Ok(None);
    }
    let n_tensors = read_u64(&mut in_file)?;
    let n_kv = read_u64(&mut in_file)?;

    let mut kvs = Vec::with_capacity(n_kv as usize);
    let mut has_vision = false;
    let mut has_audio = false;
    for _ in 0..n_kv {
        let key = read_string(&mut in_file)?;
        let vtype = read_u32(&mut in_file)?;
        let mut raw_value = Vec::new();
        read_raw_value(&mut in_file, vtype, &mut raw_value)?;
        if key == "clip.has_vision_encoder" && vtype == GGUF_TYPE_BOOL && raw_value.len() == 1 {
            has_vision = raw_value[0] != 0;
        } else if key == "clip.has_audio_encoder" && vtype == GGUF_TYPE_BOOL && raw_value.len() == 1 {
            has_audio = raw_value[0] != 0;
        }
        kvs.push(KvEntry {
            key,
            vtype,
            raw_value,
        });
    }

    if !has_vision || !has_audio {
        return Ok(None);
    }

    let align = parse_align(&kvs);
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_string(&mut in_file)?;
        let nd = read_u32(&mut in_file)? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(read_u64(&mut in_file)?);
        }
        let gtype = read_u32(&mut in_file)?;
        let offset = read_u64(&mut in_file)?;
        tensors.push(TensorEntry {
            name,
            dims,
            gtype,
            offset,
            byte_len: 0,
        });
    }

    let header_end = in_file.stream_position()?;
    let data_base = align_up(header_end, align);
    if data_base > original_bytes {
        return Err(MlError::InvalidInput("truncated GGUF data section".into()));
    }
    let data_len = original_bytes - data_base;

    // Sort by offset to derive exact byte size of each tensor (preserving alignment gaps).
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for idx_pos in 0..order.len() {
        let i = order[idx_pos];
        let start = tensors[i].offset;
        let end = if idx_pos + 1 < order.len() {
            tensors[order[idx_pos + 1]].offset
        } else {
            data_len
        };
        if end < start || end > data_len {
            return Err(MlError::InvalidInput(format!(
                "invalid GGUF tensor offset range [{start}..{end}] for '{}'",
                tensors[i].name
            )));
        }
        tensors[i].byte_len = end - start;
    }

    let kept_kvs: Vec<KvEntry> = kvs
        .into_iter()
        .filter(|kv| !is_audio_kv(&kv.key))
        .map(|mut kv| {
            if kv.key == "clip.has_audio_encoder" && kv.vtype == GGUF_TYPE_BOOL {
                kv.raw_value = vec![0u8];
            }
            kv
        })
        .collect();

    let kept_indices: Vec<usize> = order
        .into_iter()
        .filter(|&i| !is_audio_tensor(&tensors[i].name))
        .collect();
    let removed_tensors = tensors.len() - kept_indices.len();
    if removed_tensors == 0 {
        return Ok(None);
    }

    let mut new_offsets = Vec::with_capacity(kept_indices.len());
    let mut cursor = 0u64;
    for &i in &kept_indices {
        cursor = align_up(cursor, align);
        new_offsets.push(cursor);
        cursor += tensors[i].byte_len;
    }

    let tmp_path = path.with_extension("gguf.strip.tmp");
    let write_res = (|| -> Result<u64, MlError> {
        let mut out = BufWriter::with_capacity(256 * 1024, File::create(&tmp_path)?);
        out.write_all(GGUF_MAGIC)?;
        out.write_all(&version.to_le_bytes())?;
        out.write_all(&(kept_indices.len() as u64).to_le_bytes())?;
        out.write_all(&(kept_kvs.len() as u64).to_le_bytes())?;

        for kv in &kept_kvs {
            write_string(&mut out, &kv.key)?;
            out.write_all(&kv.vtype.to_le_bytes())?;
            out.write_all(&kv.raw_value)?;
        }

        for (&i, &new_off) in kept_indices.iter().zip(new_offsets.iter()) {
            let t = &tensors[i];
            write_string(&mut out, &t.name)?;
            out.write_all(&(t.dims.len() as u32).to_le_bytes())?;
            for &d in &t.dims {
                out.write_all(&d.to_le_bytes())?;
            }
            out.write_all(&t.gtype.to_le_bytes())?;
            out.write_all(&new_off.to_le_bytes())?;
        }

        let new_header_end = out.stream_position()?;
        let new_data_base = align_up(new_header_end, align);
        let pad = (new_data_base - new_header_end) as usize;
        if pad > 0 {
            out.write_all(&vec![0u8; pad])?;
        }

        let mut buf = vec![0u8; 256 * 1024];
        let mut out_rel = 0u64;
        for (&i, &new_off) in kept_indices.iter().zip(new_offsets.iter()) {
            if new_off > out_rel {
                let gap = (new_off - out_rel) as usize;
                out.write_all(&vec![0u8; gap])?;
                out_rel = new_off;
            }
            let t = &tensors[i];
            in_file.seek(SeekFrom::Start(data_base + t.offset))?;
            let mut rem = t.byte_len;
            while rem > 0 {
                let want = (rem as usize).min(buf.len());
                in_file.read_exact(&mut buf[..want])?;
                out.write_all(&buf[..want])?;
                rem -= want as u64;
            }
            out_rel += t.byte_len;
        }
        out.flush()?;
        Ok(new_data_base + out_rel)
    })();

    let stripped_bytes = match write_res {
        Ok(bytes) => bytes,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };
    drop(in_file);
    fs::rename(&tmp_path, path)?;

    tracing::info!(
        file = %path.display(),
        original_mb = original_bytes as f64 / 1e6,
        stripped_mb = stripped_bytes as f64 / 1e6,
        removed_tensors,
        kept_tensors = kept_indices.len(),
        "stripped unused audio encoder from GGUF mmproj"
    );

    Ok(Some(GgufStripStats {
        original_bytes,
        stripped_bytes,
        removed_tensors,
        kept_tensors: kept_indices.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_mmproj(path: &Path, with_audio: bool) {
        let mut f = File::create(path).unwrap();
        let n_tensors = if with_audio { 4u64 } else { 2u64 };
        let n_kv = if with_audio { 4u64 } else { 2u64 };
        f.write_all(GGUF_MAGIC).unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&n_tensors.to_le_bytes()).unwrap();
        f.write_all(&n_kv.to_le_bytes()).unwrap();

        let write_bool = |f: &mut File, k: &str, v: bool| {
            write_string(f, k).unwrap();
            f.write_all(&GGUF_TYPE_BOOL.to_le_bytes()).unwrap();
            f.write_all(&[u8::from(v)]).unwrap();
        };
        write_bool(&mut f, "clip.has_vision_encoder", true);
        write_bool(&mut f, "clip.has_audio_encoder", with_audio);
        if with_audio {
            write_string(&mut f, "clip.audio.block_count").unwrap();
            f.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
            f.write_all(&12u32.to_le_bytes()).unwrap();
            write_string(&mut f, "clip.audio.projector_type").unwrap();
            f.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_string(&mut f, "gemma4a").unwrap();
        }

        let tensors: Vec<(&str, u64, u64)> = if with_audio {
            vec![
                ("v.blk.0.weight", 0, 64),
                ("a.blk.0.weight", 64, 128),
                ("mm.a.input_projection.weight", 192, 64),
                ("mm.input_projection.weight", 256, 32),
            ]
        } else {
            vec![
                ("v.blk.0.weight", 0, 64),
                ("mm.input_projection.weight", 64, 32),
            ]
        };
        for (name, off, sz) in &tensors {
            write_string(&mut f, name).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&(sz / 4).to_le_bytes()).unwrap();
            f.write_all(&0u32.to_le_bytes()).unwrap(); // F32
            f.write_all(&off.to_le_bytes()).unwrap();
        }
        let pos = f.stream_position().unwrap();
        let data_base = align_up(pos, 32);
        f.write_all(&vec![0u8; (data_base - pos) as usize]).unwrap();
        for (idx, (_name, _off, sz)) in tensors.iter().enumerate() {
            f.write_all(&vec![(idx as u8) + 1; *sz as usize]).unwrap();
        }
    }

    #[test]
    fn strip_removes_audio_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mmproj-test.gguf");
        write_synthetic_mmproj(&p, true);
        assert!(!gguf_is_vision_only_mmproj(&p));

        let stats = strip_gguf_audio_encoder_in_place(&p).unwrap().unwrap();
        assert_eq!(stats.removed_tensors, 2);
        assert_eq!(stats.kept_tensors, 2);
        assert!(stats.stripped_bytes < stats.original_bytes);
        assert!(gguf_is_vision_only_mmproj(&p));

        // Second pass is a no-op.
        assert!(strip_gguf_audio_encoder_in_place(&p).unwrap().is_none());
    }

    #[test]
    fn strip_skips_vision_only_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mmproj-vision.gguf");
        write_synthetic_mmproj(&p, false);
        assert!(gguf_is_vision_only_mmproj(&p));
        assert!(strip_gguf_audio_encoder_in_place(&p).unwrap().is_none());
    }
}
