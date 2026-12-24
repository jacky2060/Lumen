use half::f16;

/// Normalizes a vector in place to unit L2 length (leaves zero vectors unchanged).
pub fn l2_normalize_in_place(v: &mut [f32]) {
    let sum_sq: f32 = v.iter().map(|&x| x * x).sum();
    let norm = sum_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Returns a new L2-normalized copy of `v`.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize_in_place(&mut out);
    out
}

/// Truncates a Matryoshka (MRL) embedding to `target_dim` and re-L2-normalizes it.
pub fn truncate_and_normalize_mrl(v: &[f32], target_dim: usize) -> Vec<f32> {
    let d = target_dim.min(v.len());
    l2_normalize(&v[..d])
}

/// Dot product over equal-length slices (auto-vectorizable chunked loop).
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut tail = 0.0f32;
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        tail += xa * xb;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Encodes `f32` embedding values into IEEE-754 little-endian `f16` bytes for SQLite storage.
pub fn f32_to_f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &v in values {
        bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    bytes
}

/// Decodes IEEE-754 little-endian `f16` bytes into `Vec<f32>`.
pub fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrl_truncation_renormalizes() {
        let full = l2_normalize(&(0..768).map(|i| (i as f32 + 1.0) * 0.01).collect::<Vec<_>>());
        let d256 = truncate_and_normalize_mrl(&full, 256);
        assert_eq!(d256.len(), 256);
        let norm: f32 = d256.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn f16_roundtrip_preserves_cosine() {
        let orig = l2_normalize(&[0.3, -0.7, 0.25, 0.88, -0.11, 0.5]);
        let bytes = f32_to_f16_bytes(&orig);
        assert_eq!(bytes.len(), orig.len() * 2);
        let back = f16_bytes_to_f32(&bytes);
        let cos = dot_product(&orig, &l2_normalize(&back));
        assert!(cos > 0.9999);
    }
}
