use crate::db::LumenStore;
use crate::vector::VectorSearchHit;
use lumen_core::{LumenError, Result};
use rayon::prelude::*;
use rusqlite::params;
use std::sync::OnceLock;

pub const MULTIVECTOR_QUANT_FORMAT: &str = "rot_2bit_lloyd_v1";
pub const MULTIVECTOR_ROTATION_SEED: u64 = 20261228;
pub const COLQWEN35_DIM: usize = 320;
pub const PPLX_LATE_DIM: usize = 128;

/// Optimal 4-level Lloyd-Max centroids (in units of `sigma = 1/sqrt(dim)`) for `N(0, sigma^2)`.
const LLOYD_C0: f32 = 0.4528;
const LLOYD_C1: f32 = 1.5104;
/// Decision boundary between inner (`+-c0`) and outer (`+-c1`) levels (in units of `sigma`).
const LLOYD_BOUNDARY: f32 = 0.9816;

/// Returns the deterministic Haar-orthogonal `320x320` row-major rotation matrix
/// generated lazily from `MULTIVECTOR_ROTATION_SEED`.
pub fn rotation_matrix_320() -> &'static [f32] {
    static R: OnceLock<Vec<f32>> = OnceLock::new();
    R.get_or_init(|| make_ortho_matrix(COLQWEN35_DIM, MULTIVECTOR_ROTATION_SEED))
        .as_slice()
}

/// Returns the deterministic Haar-orthogonal `128x128` row-major rotation matrix
/// generated lazily from `MULTIVECTOR_ROTATION_SEED`.
pub fn rotation_matrix_128() -> &'static [f32] {
    static R: OnceLock<Vec<f32>> = OnceLock::new();
    R.get_or_init(|| make_ortho_matrix(PPLX_LATE_DIM, MULTIVECTOR_ROTATION_SEED))
        .as_slice()
}

/// Dispatches to the cached Haar-orthogonal rotation matrix for a supported multi-vector dim.
pub fn rotation_matrix_for_dim(dim: usize) -> Result<&'static [f32]> {
    match dim {
        COLQWEN35_DIM => Ok(rotation_matrix_320()),
        PPLX_LATE_DIM => Ok(rotation_matrix_128()),
        other => Err(LumenError::Config(format!(
            "unsupported multi-vector embedding dimension {other} (expected 128 or 320)"
        ))),
    }
}

/// Generates a deterministic Haar-distributed orthogonal `dim x dim` matrix (row-major `f32`)
/// using SplitMix64 + Box-Muller normals + Householder QR with positive diagonal enforcement.
pub fn make_ortho_matrix(dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut next_uniform = || -> f64 {
        // Uniform in (0, 1)
        let v = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-15).min(1.0 - 1e-15)
    };

    // Fill column-major matrix A[col * dim + row] with i.i.d. N(0, 1)
    let mut a = vec![0.0f64; dim * dim];
    let mut i = 0;
    while i < dim * dim {
        let u1 = next_uniform();
        let u2 = next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        a[i] = r * theta.cos();
        if i + 1 < dim * dim {
            a[i + 1] = r * theta.sin();
        }
        i += 2;
    }

    // Store Householder vectors & diagonal signs to form Q explicitly
    let mut betas = vec![0.0f64; dim];
    let mut vs = vec![0.0f64; dim * dim];
    let mut diag_signs = vec![1.0f64; dim];

    for k in 0..dim {
        let mut norm_sq = 0.0f64;
        for row in k..dim {
            let val = a[k * dim + row];
            norm_sq += val * val;
        }
        let norm_x = norm_sq.sqrt();
        let x0 = a[k * dim + k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm_x;
        diag_signs[k] = if alpha >= 0.0 { 1.0 } else { -1.0 };

        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        vs[k * dim + k] = v0;
        for row in (k + 1)..dim {
            let vr = a[k * dim + row];
            vs[k * dim + row] = vr;
            v_norm_sq += vr * vr;
        }
        if v_norm_sq > 1e-30 {
            let beta = 2.0 / v_norm_sq;
            betas[k] = beta;
            // Apply reflector H_k to remaining columns k..dim
            for col in k..dim {
                let mut dot = 0.0f64;
                for row in k..dim {
                    dot += vs[k * dim + row] * a[col * dim + row];
                }
                let scale = beta * dot;
                for row in k..dim {
                    a[col * dim + row] -= scale * vs[k * dim + row];
                }
            }
        }
    }

    // Accumulate Q = H_0 * H_1 * ... * H_{dim-1} starting from I (column-major)
    let mut q = vec![0.0f64; dim * dim];
    for k in 0..dim {
        q[k * dim + k] = 1.0;
    }
    for k in (0..dim).rev() {
        let beta = betas[k];
        if beta == 0.0 {
            continue;
        }
        for col in k..dim {
            let mut dot = 0.0f64;
            for row in k..dim {
                dot += vs[k * dim + row] * q[col * dim + row];
            }
            let scale = beta * dot;
            for row in k..dim {
                q[col * dim + row] -= scale * vs[k * dim + row];
            }
        }
    }

    // Enforce Haar uniformity by multiplying column col by sign(R[col, col]), then store row-major f32
    let mut out = vec![0.0f32; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            out[row * dim + col] = (q[col * dim + row] * diag_signs[col]) as f32;
        }
    }
    out
}

/// Returns the 4 Lloyd-Max reconstruction levels (in `sigma` units: code 0..=3).
#[inline]
fn lloyd_levels(sigma: f32) -> [f32; 4] {
    [
        -LLOYD_C1 * sigma,
        -LLOYD_C0 * sigma,
        LLOYD_C0 * sigma,
        LLOYD_C1 * sigma,
    ]
}

/// Precomputed squared-norm contribution for each packed byte (4 coordinates of 2 bits each).
fn norm_sq_lut(dim: usize) -> [f32; 256] {
    let sigma = 1.0f32 / (dim as f32).sqrt();
    let lv = lloyd_levels(sigma);
    let sq = [
        lv[0] * lv[0],
        lv[1] * lv[1],
        lv[2] * lv[2],
        lv[3] * lv[3],
    ];
    let mut lut = [0.0f32; 256];
    for byte in 0..256usize {
        let s0 = sq[byte & 0x03];
        let s1 = sq[(byte >> 2) & 0x03];
        let s2 = sq[(byte >> 4) & 0x03];
        let s3 = sq[(byte >> 6) & 0x03];
        lut[byte] = s0 + s1 + s2 + s3;
    }
    lut
}

/// Rotates `tokens` (`[n_tokens, dim]`, row-major `f32`) by `rot` (`[dim, dim]`, row-major `f32`)
/// and packs each coordinate into 2-bit Lloyd-Max code (`4` coords per byte).
/// Output length is `n_tokens * (dim / 4)` bytes (`80` B/tok for `dim = 320`).
pub fn pack_rot_2bit_lloyd(tokens: &[f32], dim: usize, rot: &[f32]) -> Vec<u8> {
    assert_eq!(dim % 4, 0, "dim must be divisible by 4");
    assert_eq!(rot.len(), dim * dim, "rotation matrix shape mismatch");
    let n_tokens = tokens.len() / dim;
    let bytes_per_tok = dim / 4;
    let sigma = 1.0f32 / (dim as f32).sqrt();
    let b = LLOYD_BOUNDARY * sigma;

    let mut out = vec![0u8; n_tokens * bytes_per_tok];
    let mut rotated = vec![0.0f32; dim];

    for t in 0..n_tokens {
        let src = &tokens[t * dim..(t + 1) * dim];
        // Compute rotated = src @ R (where R is row-major [dim, dim])
        rotated.fill(0.0);
        for k in 0..dim {
            let xk = src[k];
            let r_row = &rot[k * dim..(k + 1) * dim];
            for j in 0..dim {
                rotated[j] += xk * r_row[j];
            }
        }
        let dst = &mut out[t * bytes_per_tok..(t + 1) * bytes_per_tok];
        for g in 0..bytes_per_tok {
            let mut byte = 0u8;
            for lane in 0..4 {
                let v = rotated[g * 4 + lane];
                let code: u8 = if v < -b {
                    0
                } else if v < 0.0 {
                    1
                } else if v < b {
                    2
                } else {
                    3
                };
                byte |= code << (lane * 2);
            }
            dst[g] = byte;
        }
    }
    out
}

/// Unpacks a `rot_2bit_lloyd_v1` blob back into L2-normalized rotated vectors `[n_tokens, dim]`
/// (useful for unit tests and parity checks).
pub fn unpack_rot_2bit_lloyd_rotated(packed: &[u8], n_tokens: usize, dim: usize) -> Vec<f32> {
    let bytes_per_tok = dim / 4;
    assert_eq!(packed.len(), n_tokens * bytes_per_tok);
    let sigma = 1.0f32 / (dim as f32).sqrt();
    let lv = lloyd_levels(sigma);
    let mut out = vec![0.0f32; n_tokens * dim];

    for t in 0..n_tokens {
        let src = &packed[t * bytes_per_tok..(t + 1) * bytes_per_tok];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mut norm_sq = 0.0f32;
        for g in 0..bytes_per_tok {
            let b = src[g] as usize;
            let v0 = lv[b & 0x03];
            let v1 = lv[(b >> 2) & 0x03];
            let v2 = lv[(b >> 4) & 0x03];
            let v3 = lv[(b >> 6) & 0x03];
            dst[g * 4] = v0;
            dst[g * 4 + 1] = v1;
            dst[g * 4 + 2] = v2;
            dst[g * 4 + 3] = v3;
            norm_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-12);
        for v in dst.iter_mut() {
            *v *= inv;
        }
    }
    out
}

/// Rotates query tokens `[q_len, dim]` and builds 256-entry 4-dim LUTs for every query token.
/// Layout: `luts[qi][group * 256 + byte]`.
fn build_query_luts(query_tokens: &[f32], dim: usize, rot: &[f32]) -> Vec<Vec<f32>> {
    let q_len = query_tokens.len() / dim;
    let groups = dim / 4;
    let sigma = 1.0f32 / (dim as f32).sqrt();
    let lv = lloyd_levels(sigma);

    let mut luts = Vec::with_capacity(q_len);
    let mut qr = vec![0.0f32; dim];

    for qi in 0..q_len {
        let src = &query_tokens[qi * dim..(qi + 1) * dim];
        qr.fill(0.0);
        for k in 0..dim {
            let xk = src[k];
            let r_row = &rot[k * dim..(k + 1) * dim];
            for j in 0..dim {
                qr[j] += xk * r_row[j];
            }
        }
        let mut q_lut = vec![0.0f32; groups * 256];
        for g in 0..groups {
            let a0 = qr[g * 4];
            let a1 = qr[g * 4 + 1];
            let a2 = qr[g * 4 + 2];
            let a3 = qr[g * 4 + 3];
            let dst = &mut q_lut[g * 256..(g + 1) * 256];
            for byte in 0..256usize {
                dst[byte] = a0 * lv[byte & 0x03]
                    + a1 * lv[(byte >> 2) & 0x03]
                    + a2 * lv[(byte >> 4) & 0x03]
                    + a3 * lv[(byte >> 6) & 0x03];
            }
        }
        luts.push(q_lut);
    }
    luts
}

/// Computes `dot_unnorm / sqrt(norm_sq)` between one query LUT and one packed image token.
#[inline]
fn lut_cos_sim(q_lut: &[f32], tok_bytes: &[u8], norm_lut: &[f32; 256]) -> f32 {
    let mut dot = 0.0f32;
    let mut nsq = 0.0f32;
    for (g, &b) in tok_bytes.iter().enumerate() {
        let idx = b as usize;
        dot += q_lut[g * 256 + idx];
        nsq += norm_lut[idx];
    }
    dot / nsq.sqrt().max(1e-12)
}

#[derive(Debug, Clone)]
pub struct MultiVectorEntry {
    pub asset_id: i64,
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_tokens: usize,
    pub dim: usize,
    pub packed_blob: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct HeatmapData {
    pub grid_h: u32,
    pub grid_w: u32,
    /// Row-major `[grid_h * grid_w]` values normalized to `[0.0, 1.0]`.
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MultiVectorIndex {
    pub model_id: String,
    pub revision_tag: String,
    pub dim: usize,
    pub entries: Vec<MultiVectorEntry>,
}

impl MultiVectorIndex {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Parallel LUT-accelerated MaxSim retrieval over all indexed images.
    pub fn score_maxsim(
        &self,
        query_tokens: &[f32],
        top_k: usize,
        rot: &[f32],
    ) -> Vec<VectorSearchHit> {
        if self.entries.is_empty() || query_tokens.is_empty() || self.dim == 0 {
            return Vec::new();
        }
        let luts = build_query_luts(query_tokens, self.dim, rot);
        let norm_lut = norm_sq_lut(self.dim);
        let bpt = self.dim / 4;

        let mut hits: Vec<VectorSearchHit> = self
            .entries
            .par_iter()
            .map(|entry| {
                let mut total = 0.0f32;
                for q_lut in &luts {
                    let mut best = f32::NEG_INFINITY;
                    for t in 0..entry.n_tokens {
                        let tok_bytes = &entry.packed_blob[t * bpt..(t + 1) * bpt];
                        let s = lut_cos_sim(q_lut, tok_bytes, &norm_lut);
                        if s > best {
                            best = s;
                        }
                    }
                    if best.is_finite() {
                        total += best;
                    }
                }
                VectorSearchHit {
                    asset_id: lumen_core::AssetId(entry.asset_id),
                    score: total,
                }
            })
            .collect();

        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        if top_k > 0 && hits.len() > top_k {
            hits.truncate(top_k);
        }
        hits
    }
}

/// Number of trailing `<|endoftext|>` padding tokens appended to ColQwen3.5 queries.
/// Shared via `lumen_ml_preprocess::COLQWEN35_QUERY_PAD_TOKENS` so query encoding and
/// heatmap sink-skipping stay aligned.
use lumen_ml_preprocess::COLQWEN35_QUERY_PAD_TOKENS;

/// Computes a normalized `[0, 1]` per-patch heatmap assuming `ColQwen3.5` query padding
/// (`COLQWEN35_QUERY_PAD_TOKENS`). Prefer `compute_patch_heatmap_with_pad` for general
/// multi-vector engines with different query padding counts.
pub fn compute_patch_heatmap(
    entry: &MultiVectorEntry,
    query_tokens: &[f32],
    rot: &[f32],
) -> Option<HeatmapData> {
    compute_patch_heatmap_with_pad(entry, query_tokens, rot, COLQWEN35_QUERY_PAD_TOKENS)
}

/// Computes a normalized `[0, 1]` per-patch heatmap from active non-sink query tokens:
/// - When `trailing_pad_tokens > 0` and `q_len > trailing_pad_tokens` (e.g. ColQwen3.5):
///   - Multi-token queries (`n_real >= 2`): averages `tok 1..n_real`.
///   - Single-token queries (`n_real == 1`, e.g. `"hammer"`): averages `tok 1..=3`
///     (first 3 augmentation tokens immediately following the `tok 0` sink).
/// - When `trailing_pad_tokens == 0` (e.g. `pplx-embed-v2-late` with leading `[Q] ` marker):
///   - Averages all real tokens `1..q_len` (skipping `tok 0`).
/// - Short synthetic queries (`q_len <= 1`): uses `0..q_len`.
///
/// Applies a 3x3 Gaussian blur on `(grid_h, grid_w)` before baseline-subtracted
/// normalization (`p25 -> max`) to suppress stray single-patch spikes.
pub fn compute_patch_heatmap_with_pad(
    entry: &MultiVectorEntry,
    query_tokens: &[f32],
    rot: &[f32],
    trailing_pad_tokens: usize,
) -> Option<HeatmapData> {
    if entry.n_tokens == 0 || query_tokens.is_empty() || entry.dim == 0 {
        return None;
    }
    let expected = entry.grid_h as usize * entry.grid_w as usize;
    if expected != entry.n_tokens {
        return None;
    }
    let q_len = query_tokens.len() / entry.dim;
    let (start_q, end_q) = if trailing_pad_tokens > 0 && q_len > trailing_pad_tokens {
        let n_real = q_len - trailing_pad_tokens;
        if n_real >= 2 {
            (1, n_real)
        } else {
            (1, q_len.min(4))
        }
    } else if q_len >= 2 {
        (1, q_len)
    } else {
        (0, q_len)
    };
    let active_query = &query_tokens[start_q * entry.dim..end_q * entry.dim];
    let luts = build_query_luts(active_query, entry.dim, rot);
    let norm_lut = norm_sq_lut(entry.dim);
    let bpt = entry.dim / 4;
    let inv_q = 1.0f32 / (luts.len().max(1) as f32);

    let mut raw = vec![0.0f32; entry.n_tokens];
    for t in 0..entry.n_tokens {
        let tok_bytes = &entry.packed_blob[t * bpt..(t + 1) * bpt];
        let mut sum = 0.0f32;
        for q_lut in &luts {
            let s = lut_cos_sim(q_lut, tok_bytes, &norm_lut);
            if s.is_finite() {
                sum += s;
            }
        }
        raw[t] = sum * inv_q;
    }

    // 3x3 Gaussian blur ([1,2,1; 2,4,2; 1,2,1] / 16) with edge clamping.
    let gh = entry.grid_h as usize;
    let gw = entry.grid_w as usize;
    let mut smoothed = vec![0.0f32; entry.n_tokens];
    for r in 0..gh {
        for c in 0..gw {
            let mut acc = 0.0f32;
            for dr in -1isize..=1 {
                let rr = (r as isize + dr).clamp(0, gh as isize - 1) as usize;
                let wy = if dr == 0 { 2.0f32 } else { 1.0f32 };
                for dc in -1isize..=1 {
                    let cc = (c as isize + dc).clamp(0, gw as isize - 1) as usize;
                    let wx = if dc == 0 { 2.0f32 } else { 1.0f32 };
                    acc += raw[rr * gw + cc] * (wy * wx);
                }
            }
            smoothed[r * gw + c] = acc / 16.0;
        }
    }

    let mut sorted = smoothed.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let base_v = sorted[sorted.len() / 4];
    let max_v = *sorted.last().unwrap_or(&base_v);
    let span = (max_v - base_v).max(1e-6);
    let values = smoothed
        .into_iter()
        .map(|v| ((v - base_v) / span).clamp(0.0, 1.0))
        .collect();

    Some(HeatmapData {
        grid_h: entry.grid_h,
        grid_w: entry.grid_w,
        values,
    })
}

impl LumenStore {
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_multivector(
        &self,
        asset_id: i64,
        model_id: &str,
        revision_tag: &str,
        grid_h: u32,
        grid_w: u32,
        n_tokens: usize,
        dim: usize,
        packed_blob: &[u8],
    ) -> Result<()> {
        let now = chrono::Utc::now().timestamp_millis();
        self.conn
            .execute(
                "INSERT OR REPLACE INTO multivector_embeddings
                 (asset_id, model_id, revision_tag, quant_format, rotation_seed, grid_h, grid_w, n_tokens, dim, packed_blob, indexed_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    asset_id,
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64,
                    grid_h as i64,
                    grid_w as i64,
                    n_tokens as i64,
                    dim as i64,
                    packed_blob,
                    now,
                ],
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(())
    }

    /// Lists image asset IDs that do not yet have a `multivector_embeddings` row for `(model_id, revision_tag)`.
    pub fn assets_needing_multivector(
        &self,
        model_id: &str,
        revision_tag: &str,
        limit: usize,
    ) -> Result<Vec<(i64, String, String)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT a.id, a.path, a.kind FROM assets a
                 LEFT JOIN multivector_embeddings m
                   ON m.asset_id = a.id
                  AND m.model_id = ?1
                  AND m.revision_tag = ?2
                  AND m.quant_format = ?3
                  AND m.rotation_seed = ?4
                 WHERE a.is_corrupt = 0 AND a.kind = 'image' AND m.asset_id IS NULL
                 ORDER BY a.id ASC
                 LIMIT ?5",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(
                params![
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64,
                    limit as i64
                ],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Counts image assets still missing a multi-vector embedding for the given model.
    pub fn count_assets_needing_multivector(
        &self,
        model_id: &str,
        revision_tag: &str,
    ) -> Result<usize> {
        let count: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM assets a
                 LEFT JOIN multivector_embeddings m
                   ON m.asset_id = a.id
                  AND m.model_id = ?1
                  AND m.revision_tag = ?2
                  AND m.quant_format = ?3
                  AND m.rotation_seed = ?4
                 WHERE a.is_corrupt = 0 AND a.kind = 'image' AND m.asset_id IS NULL",
                params![
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64
                ],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok(count.max(0) as usize)
    }

    /// Cursor-paginated batch of image assets needing a multi-vector embedding (`a.id > after_id`).
    pub fn assets_needing_multivector_after(
        &self,
        model_id: &str,
        revision_tag: &str,
        after_id: i64,
        limit: usize,
    ) -> Result<Vec<(i64, String, String)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT a.id, a.path, a.kind FROM assets a
                 LEFT JOIN multivector_embeddings m
                   ON m.asset_id = a.id
                  AND m.model_id = ?1
                  AND m.revision_tag = ?2
                  AND m.quant_format = ?3
                  AND m.rotation_seed = ?4
                 WHERE a.is_corrupt = 0 AND a.kind = 'image' AND m.asset_id IS NULL
                   AND a.id > ?5
                 ORDER BY a.id ASC
                 LIMIT ?6",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(
                params![
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64,
                    after_id,
                    limit as i64
                ],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| LumenError::Database(e.to_string()))?);
        }
        Ok(out)
    }

    /// Returns `(indexed_count, total_image_assets)` for a multi-vector model.
    pub fn multivector_coverage(&self, model_id: &str, revision_tag: &str) -> Result<(usize, usize)> {
        let indexed: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM multivector_embeddings m
                 JOIN assets a ON a.id = m.asset_id
                 WHERE a.is_corrupt = 0 AND m.model_id = ?1 AND m.revision_tag = ?2
                   AND m.quant_format = ?3 AND m.rotation_seed = ?4",
                params![
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64
                ],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let total: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM assets WHERE is_corrupt = 0 AND kind = 'image'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        Ok((indexed as usize, total as usize))
    }

    /// Loads all packed `rot_2bit_lloyd_v1` entries for `(model_id, revision_tag)` into RAM.
    pub fn load_multivector_index(
        &self,
        model_id: &str,
        revision_tag: &str,
    ) -> Result<MultiVectorIndex> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT m.asset_id, m.grid_h, m.grid_w, m.n_tokens, m.dim, m.packed_blob
                 FROM multivector_embeddings m
                 JOIN assets a ON a.id = m.asset_id
                 WHERE a.is_corrupt = 0 AND m.model_id = ?1 AND m.revision_tag = ?2
                   AND m.quant_format = ?3 AND m.rotation_seed = ?4
                 ORDER BY m.asset_id ASC",
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(
                params![
                    model_id,
                    revision_tag,
                    MULTIVECTOR_QUANT_FORMAT,
                    MULTIVECTOR_ROTATION_SEED as i64
                ],
                |r| {
                    Ok(MultiVectorEntry {
                        asset_id: r.get(0)?,
                        grid_h: r.get::<_, i64>(1)? as u32,
                        grid_w: r.get::<_, i64>(2)? as u32,
                        n_tokens: r.get::<_, i64>(3)? as usize,
                        dim: r.get::<_, i64>(4)? as usize,
                        packed_blob: r.get(5)?,
                    })
                },
            )
            .map_err(|e| LumenError::Database(e.to_string()))?;
        let mut entries = Vec::new();
        let mut dim = COLQWEN35_DIM;
        for row in rows {
            let e = row.map_err(|e| LumenError::Database(e.to_string()))?;
            if e.packed_blob.len() == e.n_tokens * (e.dim / 4) && e.dim % 4 == 0 {
                dim = e.dim;
                entries.push(e);
            }
        }
        Ok(MultiVectorIndex {
            model_id: model_id.to_string(),
            revision_tag: revision_tag.to_string(),
            dim,
            entries,
        })
    }

    /// Deletes all stored multi-vector embeddings for `model_id` and returns the number of removed rows.
    pub fn delete_multivector_for_model(&self, model_id: &str) -> Result<usize> {
        self.conn_ref()
            .execute(
                "DELETE FROM multivector_embeddings WHERE model_id = ?1",
                params![model_id],
            )
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    /// Deletes all stored multi-vector embeddings across all models and returns the number of removed rows.
    pub fn delete_all_multivector(&self) -> Result<usize> {
        self.conn_ref()
            .execute("DELETE FROM multivector_embeddings", [])
            .map_err(|e| LumenError::Database(e.to_string()))
    }

    pub fn load_multivector_entry(
        &self,
        asset_id: i64,
        model_id: &str,
        revision_tag: &str,
    ) -> Result<Option<MultiVectorEntry>> {
        let res = self.conn.query_row(
            "SELECT asset_id, grid_h, grid_w, n_tokens, dim, packed_blob
             FROM multivector_embeddings
             WHERE asset_id = ?1 AND model_id = ?2 AND revision_tag = ?3
               AND quant_format = ?4 AND rotation_seed = ?5",
            params![
                asset_id,
                model_id,
                revision_tag,
                MULTIVECTOR_QUANT_FORMAT,
                MULTIVECTOR_ROTATION_SEED as i64
            ],
            |r| {
                Ok(MultiVectorEntry {
                    asset_id: r.get(0)?,
                    grid_h: r.get::<_, i64>(1)? as u32,
                    grid_w: r.get::<_, i64>(2)? as u32,
                    n_tokens: r.get::<_, i64>(3)? as usize,
                    dim: r.get::<_, i64>(4)? as usize,
                    packed_blob: r.get(5)?,
                })
            },
        );
        match res {
            Ok(e) => Ok(Some(e)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(LumenError::Database(e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lumen_ml_preprocess::l2_normalize_in_place;

    #[test]
    fn haar_rotation_matrix_is_orthogonal() {
        let d = 32;
        let r = make_ortho_matrix(d, MULTIVECTOR_ROTATION_SEED);
        assert_eq!(r.len(), d * d);
        let mut max_err = 0.0f32;
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0f32;
                for k in 0..d {
                    dot += r[k * d + i] * r[k * d + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - expected).abs());
            }
        }
        assert!(max_err < 1e-4, "R^T R max error too large: {max_err}");
    }

    #[test]
    fn rot_2bit_lloyd_lut_maxsim_matches_unpacked_exact() {
        let dim = COLQWEN35_DIM;
        let rot = rotation_matrix_320();
        let make_vec = |seed: u64| -> Vec<f32> {
            let mut s = seed;
            let mut v = vec![0.0f32; dim];
            for x in v.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            }
            l2_normalize_in_place(&mut v);
            v
        };

        let mut d_toks = Vec::new();
        for i in 0..16 {
            d_toks.extend(make_vec(100 + i));
        }
        let mut q_toks = Vec::new();
        for i in 0..3 {
            q_toks.extend(make_vec(500 + i));
        }
        // Inject one strong match on patch 7
        d_toks[7 * dim..8 * dim].copy_from_slice(&q_toks[0..dim]);

        let packed = pack_rot_2bit_lloyd(&d_toks, dim, rot);
        assert_eq!(packed.len(), 16 * 80);

        // Compare LUT MaxSim vs explicit unpacked rotated dot product
        let unpacked_rot = unpack_rot_2bit_lloyd_rotated(&packed, 16, dim);
        let mut exact_maxsim = 0.0f32;
        for qi in 0..3 {
            let q = &q_toks[qi * dim..(qi + 1) * dim];
            let mut qr = vec![0.0f32; dim];
            for k in 0..dim {
                for j in 0..dim {
                    qr[j] += q[k] * rot[k * dim + j];
                }
            }
            let mut best = f32::NEG_INFINITY;
            for ti in 0..16 {
                let d = &unpacked_rot[ti * dim..(ti + 1) * dim];
                let dot: f32 = qr.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
                best = best.max(dot);
            }
            exact_maxsim += best;
        }

        let idx = MultiVectorIndex {
            model_id: "colqwen3.5-4.5b-v3".into(),
            revision_tag: "v1".into(),
            dim,
            entries: vec![MultiVectorEntry {
                asset_id: 42,
                grid_h: 4,
                grid_w: 4,
                n_tokens: 16,
                dim,
                packed_blob: packed,
            }],
        };
        let hits = idx.score_maxsim(&q_toks, 10, rot);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].asset_id, lumen_core::AssetId(42));
        assert!(
            (hits[0].score - exact_maxsim).abs() < 1e-4,
            "LUT {} != exact {}",
            hits[0].score,
            exact_maxsim
        );

        let heat = compute_patch_heatmap(&idx.entries[0], &q_toks, rot).unwrap();
        assert_eq!((heat.grid_h, heat.grid_w), (4, 4));
        assert_eq!(heat.values.len(), 16);
        // Verify tok 0 sink is skipped when q_len >= 2: inject tok 1 at patch 10 and tok 0 at patch 0.
        let mut q_sink = vec![0.0f32; 11 * dim];
        q_sink[0..dim].copy_from_slice(&make_vec(700));
        let target = make_vec(701);
        q_sink[dim..2 * dim].copy_from_slice(&target);
        q_sink[2 * dim..3 * dim].copy_from_slice(&target);
        q_sink[3 * dim..4 * dim].copy_from_slice(&target);
        let mut d_sink = Vec::new();
        for i in 0..16 {
            d_sink.extend(make_vec(800 + i));
        }
        d_sink[0..dim].copy_from_slice(&q_sink[0..dim]);
        d_sink[10 * dim..11 * dim].copy_from_slice(&target);
        let sink_entry = MultiVectorEntry {
            asset_id: 99,
            grid_h: 4,
            grid_w: 4,
            n_tokens: 16,
            dim,
            packed_blob: pack_rot_2bit_lloyd(&d_sink, dim, rot),
        };
        let sink_heat = compute_patch_heatmap(&sink_entry, &q_sink, rot).unwrap();
        assert!(
            sink_heat.values[10] > sink_heat.values[0] && (sink_heat.values[10] - 1.0).abs() < 1e-4,
            "patch 10 should peak over tok 0 sink patch 0 (got p10={}, p0={})",
            sink_heat.values[10],
            sink_heat.values[0]
        );
    }

    #[test]
    fn store_multivector_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = LumenStore::open(&dir.path().join("mv.db")).unwrap();
        let asset_id = store
            .upsert_asset(&crate::AssetUpsert {
                path: "/tmp/img.jpg".into(),
                sha256: "abc".into(),
                kind: lumen_core::AssetKind::Image,
                mime_type: "image/jpeg".into(),
                size_bytes: 100,
                mtime_ms: 1,
                metadata: lumen_core::MediaMetadata {
                    width: Some(640),
                    height: Some(480),
                    ..Default::default()
                },
                is_corrupt: false,
                last_error: None,
            })
            .unwrap();
        assert_eq!(store.multivector_coverage("colqwen3.5-4.5b-v3", "v1").unwrap(), (0, 1));
        assert_eq!(
            store.assets_needing_multivector("colqwen3.5-4.5b-v3", "v1", 10).unwrap().len(),
            1
        );

        let blob = vec![0x55u8; 4 * 80];
        store
            .upsert_multivector(asset_id.0, "colqwen3.5-4.5b-v3", "v1", 2, 2, 4, 320, &blob)
            .unwrap();
        assert_eq!(store.multivector_coverage("colqwen3.5-4.5b-v3", "v1").unwrap(), (1, 1));
        assert!(store
            .assets_needing_multivector("colqwen3.5-4.5b-v3", "v1", 10)
            .unwrap()
            .is_empty());
        let idx = store.load_multivector_index("colqwen3.5-4.5b-v3", "v1").unwrap();
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.dim, COLQWEN35_DIM);
        assert_eq!(idx.entries[0].packed_blob, blob);

        // 128-d pplx-late entries coexist cleanly in the same table without interfering with 320-d.
        let blob128 = vec![0xAAu8; 4 * (PPLX_LATE_DIM / 4)];
        store
            .upsert_multivector(
                asset_id.0,
                "pplx-embed-v2-late-0.6b-gguf",
                "v1",
                2,
                2,
                4,
                PPLX_LATE_DIM,
                &blob128,
            )
            .unwrap();
        let idx128 = store
            .load_multivector_index("pplx-embed-v2-late-0.6b-gguf", "v1")
            .unwrap();
        assert_eq!(idx128.len(), 1);
        assert_eq!(idx128.dim, PPLX_LATE_DIM);
        assert_eq!(idx128.entries[0].packed_blob, blob128);
        let idx320 = store.load_multivector_index("colqwen3.5-4.5b-v3", "v1").unwrap();
        assert_eq!(idx320.dim, COLQWEN35_DIM);
        assert_eq!(idx320.entries[0].packed_blob, blob);
    }

    #[test]
    fn dim128_maxsim_and_zero_pad_heatmap_work_for_short_and_long_queries() {
        let dim = PPLX_LATE_DIM;
        let rot = rotation_matrix_for_dim(dim).unwrap();
        assert_eq!(rot.len(), dim * dim);
        assert!(rotation_matrix_for_dim(256).is_err());

        let make_vec = |seed: u64| -> Vec<f32> {
            let mut s = seed;
            let mut v = vec![0.0f32; dim];
            for x in v.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            }
            l2_normalize_in_place(&mut v);
            v
        };

        let mut d_toks = Vec::new();
        for i in 0..16 {
            d_toks.extend(make_vec(1000 + i));
        }
        let target = make_vec(2000);
        let marker = make_vec(2001);
        d_toks[0..dim].copy_from_slice(&marker);
        d_toks[13 * dim..14 * dim].copy_from_slice(&target);

        let packed = pack_rot_2bit_lloyd(&d_toks, dim, rot);
        let entry = MultiVectorEntry {
            asset_id: 7,
            grid_h: 4,
            grid_w: 4,
            n_tokens: 16,
            dim,
            packed_blob: packed,
        };

        // Long 14-token query (> COLQWEN35_QUERY_PAD_TOKENS=10) with trailing_pad_tokens=0:
        // tok 0 is [Q] marker (matches patch 0), tokens 1..14 match patch 13.
        let mut q_long = Vec::with_capacity(14 * dim);
        q_long.extend_from_slice(&marker);
        for _ in 1..14 {
            q_long.extend_from_slice(&target);
        }
        let hm_long = compute_patch_heatmap_with_pad(&entry, &q_long, rot, 0).unwrap();
        assert!(
            hm_long.values[13] > hm_long.values[0] && (hm_long.values[13] - 1.0).abs() < 1e-4,
            "patch 13 should peak on 14-tok zero-pad query (p13={}, p0={})",
            hm_long.values[13],
            hm_long.values[0]
        );

        // Short 2-token query ([Q] + 1 word) with trailing_pad_tokens=0: skips tok 0.
        let mut q_short = Vec::with_capacity(2 * dim);
        q_short.extend_from_slice(&marker);
        q_short.extend_from_slice(&target);
        let hm_short = compute_patch_heatmap_with_pad(&entry, &q_short, rot, 0).unwrap();
        assert!(
            hm_short.values[13] > hm_short.values[0] && (hm_short.values[13] - 1.0).abs() < 1e-4,
            "patch 13 should peak on 2-tok zero-pad query (p13={}, p0={})",
            hm_short.values[13],
            hm_short.values[0]
        );
    }
}
