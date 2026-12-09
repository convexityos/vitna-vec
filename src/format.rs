//! Binary on-disk formats (`VVEC2`) for shared mmap serving of tens to
//! hundreds of millions of unit vectors on bounded-RAM hosts (e.g. 16 GB).
//!
//! Files in one index directory:
//! - `ivf.bin`: two-level spherical k-means centroids + 1-bit residual codes
//!   grouped by inverted list (60 bytes/vector at 384 dims -> 2.58 GB for 43M,
//!   8.58 GB for 143M).
//! - `rescore.bin`: slot-aligned int8 or sq4 quantized vectors for exact
//!   second-stage rescoring of top candidates from local NVMe.
//! - `idmap.bin`: sorted `(doc_id: u64, slot: u32)` pairs (12 bytes/vector)
//!   for O(log N) lookup in `/v1/similar`.
//! - `manifest.json`: model metadata + SHA-256 hashes verified at load time.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

pub const IVF_MAGIC: &[u8; 8] = b"VVEC2IVF";
pub const RESCORE_MAGIC: &[u8; 8] = b"VVEC2RSC";
pub const IDMAP_MAGIC: &[u8; 8] = b"VVEC2IDM";
pub const SPANS_MAGIC: &[u8; 8] = b"VVEC2SPN";
pub const SPAN_STRIDE: usize = 20;
pub const REMOTE_POINTER_FORMAT: &str = "VVEC2-REMOTE";
pub const MAX_HEADER_BYTES: usize = 65_536;
pub const MAX_DIMENSIONS: usize = 4_096;
pub const MAX_LISTS: usize = 131_072;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantMode {
    Int8,
    Sq4,
}

impl QuantMode {
    pub fn stride(self, dims: usize) -> usize {
        // 8 bytes header per slot: [min: f32, scale: f32] + quantized payload
        let payload = match self {
            QuantMode::Int8 => dims,
            QuantMode::Sq4 => dims.div_ceil(2),
        };
        let raw = 8 + payload;
        // Pad to 4-byte boundary for clean f32 header reads on every arch.
        (raw + 3) & !3
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfHeader {
    pub format: String,
    pub model: String,
    pub dimensions: usize,
    pub count: usize,
    pub top_clusters: usize,
    pub per_top: usize,
    pub lists: usize,
    pub code_bytes: usize,
    pub built_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RescoreHeader {
    pub format: String,
    pub model: String,
    pub dimensions: usize,
    pub count: usize,
    pub quant: QuantMode,
    pub stride: usize,
    pub built_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdMapHeader {
    pub format: String,
    pub count: usize,
    pub built_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpansHeader {
    pub format: String,
    pub count: usize,
    pub stride: usize,
    pub built_at: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRecord {
    pub chunk_index: u32,
    pub byte_start: u32,
    pub byte_end: u32,
    pub char_start: u32,
    pub char_end: u32,
}

impl SpanRecord {
    pub fn to_le_bytes(self) -> [u8; SPAN_STRIDE] {
        let mut out = [0u8; SPAN_STRIDE];
        out[0..4].copy_from_slice(&self.chunk_index.to_le_bytes());
        out[4..8].copy_from_slice(&self.byte_start.to_le_bytes());
        out[8..12].copy_from_slice(&self.byte_end.to_le_bytes());
        out[12..16].copy_from_slice(&self.char_start.to_le_bytes());
        out[16..20].copy_from_slice(&self.char_end.to_le_bytes());
        out
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        Self {
            chunk_index: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            byte_start: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            byte_end: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            char_start: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            char_end: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileDigest {
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexManifest {
    pub format: String,
    pub model: String,
    pub dimensions: usize,
    pub count: usize,
    pub lists: usize,
    pub quant: QuantMode,
    pub built_at: String,
    pub ivf: FileDigest,
    pub rescore: FileDigest,
    pub idmap: FileDigest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spans: Option<FileDigest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemotePointer {
    pub format: String,
    pub prefix: String,
    pub manifest: IndexManifest,
}

pub fn align8(offset: usize) -> usize {
    (offset + 7) & !7
}

pub fn write_header<T: Serialize, W: Write>(
    writer: &mut W,
    magic: &[u8; 8],
    header: &T,
) -> io::Result<usize> {
    let json = serde_json::to_vec(header)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if json.len() > MAX_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "header exceeds limit",
        ));
    }
    writer.write_all(magic)?;
    writer.write_all(&(json.len() as u32).to_le_bytes())?;
    writer.write_all(&0u32.to_le_bytes())?;
    writer.write_all(&json)?;
    let written = 16 + json.len();
    let pad = align8(written) - written;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
    }
    Ok(written + pad)
}

pub fn write_padding<W: Write>(writer: &mut W, written: &mut usize) -> io::Result<()> {
    let pad = align8(*written) - *written;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
        *written += pad;
    }
    Ok(())
}

pub fn read_header<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    expected_magic: &[u8; 8],
) -> io::Result<(T, usize)> {
    if bytes.len() < 16 || &bytes[0..8] != expected_magic {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid binary magic",
        ));
    }
    let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES || 16 + header_len > bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid header length",
        ));
    }
    let header: T = serde_json::from_slice(&bytes[16..16 + header_len])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let data_offset = align8(16 + header_len);
    if data_offset > bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated header alignment",
        ));
    }
    Ok((header, data_offset))
}

pub fn digest_file(path: &Path) -> io::Result<FileDigest> {
    let file = File::open(path)?;
    let bytes = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let hash = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in hash {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    Ok(FileDigest { bytes, sha256: hex })
}

/// Quantize a single f32 vector into int8 or sq4 in `out` (must be `stride` bytes).
pub fn quantize_vector(vec: &[f32], quant: QuantMode, out: &mut [u8]) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in vec {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let levels = match quant {
        QuantMode::Int8 => 255.0f32,
        QuantMode::Sq4 => 15.0f32,
    };
    let lo = min_v;
    let span = max_v - min_v;
    let scale = if span > 1e-12 { span / levels } else { 0.0 };
    let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

    out[0..4].copy_from_slice(&lo.to_le_bytes());
    out[4..8].copy_from_slice(&scale.to_le_bytes());
    out[8..].fill(0);

    match quant {
        QuantMode::Int8 => {
            for (i, &x) in vec.iter().enumerate() {
                let q = ((x - lo) * inv_scale).round().clamp(0.0, 255.0) as u8;
                out[8 + i] = q;
            }
        }
        QuantMode::Sq4 => {
            for (i, &x) in vec.iter().enumerate() {
                let q = ((x - lo) * inv_scale).round().clamp(0.0, 15.0) as u8;
                let byte_idx = 8 + (i >> 1);
                if (i & 1) == 0 {
                    out[byte_idx] |= q;
                } else {
                    out[byte_idx] |= q << 4;
                }
            }
        }
    }
}

#[inline]
fn dot_int8_scalar(query: &[f32], payload: &[u8]) -> f32 {
    let dims = query.len();
    let payload = &payload[..dims];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 3 < dims {
        s0 += query[i] * payload[i] as f32;
        s1 += query[i + 1] * payload[i + 1] as f32;
        s2 += query[i + 2] * payload[i + 2] as f32;
        s3 += query[i + 3] * payload[i + 3] as f32;
        i += 4;
    }
    while i < dims {
        s0 += query[i] * payload[i] as f32;
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn dot_sq4_scalar(query: &[f32], payload: &[u8]) -> f32 {
    let dims = query.len();
    let pairs = dims / 2;
    let payload_pairs = &payload[..pairs];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    for (p, &b) in payload_pairs.iter().enumerate() {
        s0 += query[p * 2] * (b & 0x0f) as f32;
        s1 += query[p * 2 + 1] * (b >> 4) as f32;
    }
    let mut total = s0 + s1;
    if dims % 2 == 1 {
        total += query[dims - 1] * (payload[pairs] & 0x0f) as f32;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_int8_avx2_fma(query: &[f32], payload: &[u8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = query.len();
    let qp = query.as_ptr();
    let pp = payload.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        let u0 = _mm_loadl_epi64(pp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u0));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), f0, acc0);

        let u1 = _mm_loadl_epi64(pp.add(i + 8) as *const __m128i);
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u1));
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), f1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let u0 = _mm_loadl_epi64(pp.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u0));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), f0, acc0);
        i += 8;
    }

    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));

    while i < n {
        total += *qp.add(i) * (*pp.add(i) as f32);
        i += 1;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_sq4_avx2_fma(query: &[f32], payload: &[u8]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = query.len();
    let qp = query.as_ptr();
    let pp = payload.as_ptr();
    let mask = _mm_set1_epi8(0x0f);
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        let packed = _mm_loadl_epi64(pp.add(i >> 1) as *const __m128i);
        let lo_nib = _mm_and_si128(packed, mask);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        let unpacked = _mm_unpacklo_epi8(lo_nib, hi_nib);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(unpacked));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), f0, acc0);

        let upper = _mm_srli_si128::<8>(unpacked);
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(upper));
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), f1, acc1);
        i += 16;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));

    let mut p = i >> 1;
    while i + 1 < n {
        let b = *pp.add(p);
        total += *qp.add(i) * (b & 0x0f) as f32 + *qp.add(i + 1) * (b >> 4) as f32;
        i += 2;
        p += 1;
    }
    if i < n {
        let b = *pp.add(p);
        total += *qp.add(i) * (b & 0x0f) as f32;
    }
    total
}

/// Exact asymmetric dot product between unit `query` (with precomputed `query_sum`)
/// and a quantized vector record (`int8` or `sq4`).
#[inline]
pub fn dot_quantized(query: &[f32], query_sum: f32, record: &[u8], quant: QuantMode) -> f32 {
    let min_v = f32::from_le_bytes(record[0..4].try_into().unwrap());
    let scale = f32::from_le_bytes(record[4..8].try_into().unwrap());
    let payload = &record[8..];
    let dims = query.len();

    let acc = match quant {
        QuantMode::Int8 => {
            assert!(payload.len() >= dims);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if dims >= 8
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                {
                    // SAFETY: AVX2+FMA verified at runtime; payload.len() >= dims checked above.
                    return min_v * query_sum
                        + scale * unsafe { dot_int8_avx2_fma(query, &payload[..dims]) };
                }
            }
            dot_int8_scalar(query, payload)
        }
        QuantMode::Sq4 => {
            assert!(payload.len() >= dims.div_ceil(2));
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if dims >= 16
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                {
                    // SAFETY: AVX2+FMA verified at runtime; payload.len() >= dims.div_ceil(2) checked above.
                    return min_v * query_sum
                        + scale * unsafe { dot_sq4_avx2_fma(query, payload) };
                }
            }
            dot_sq4_scalar(query, payload)
        }
    };
    min_v * query_sum + scale * acc
}

/// Dequantize a quantized record back into a normalized f32 unit vector (for `/v1/similar`).
pub fn dequantize_unit(record: &[u8], dims: usize, quant: QuantMode) -> Vec<f32> {
    let min_v = f32::from_le_bytes(record[0..4].try_into().unwrap());
    let scale = f32::from_le_bytes(record[4..8].try_into().unwrap());
    let payload = &record[8..];
    let mut out = vec![0.0f32; dims];
    match quant {
        QuantMode::Int8 => {
            for i in 0..dims {
                out[i] = min_v + scale * payload[i] as f32;
            }
        }
        QuantMode::Sq4 => {
            for i in 0..dims {
                let b = payload[i >> 1];
                let q = if (i & 1) == 0 { b & 0x0f } else { b >> 4 };
                out[i] = min_v + scale * q as f32;
            }
        }
    }
    let norm = out.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_quantized_simd_matches_scalar_for_int8_and_sq4() {
        for &dims in &[1usize, 2, 7, 8, 15, 16, 17, 31, 32, 33, 384, 768] {
            let mut q: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.29).sin() - 0.1) * 0.4)
                .collect();
            let q_norm = q.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut q {
                *x /= q_norm;
            }
            let q_sum: f32 = q.iter().sum();

            let mut v: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.53).cos() + 0.2) * 0.4)
                .collect();
            let v_norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= v_norm;
            }

            for quant in [QuantMode::Int8, QuantMode::Sq4] {
                let mut rec = vec![0u8; quant.stride(dims)];
                quantize_vector(&v, quant, &mut rec);
                let min_v = f32::from_le_bytes(rec[0..4].try_into().unwrap());
                let scale = f32::from_le_bytes(rec[4..8].try_into().unwrap());
                let expected = min_v * q_sum
                    + scale
                        * match quant {
                            QuantMode::Int8 => dot_int8_scalar(&q, &rec[8..]),
                            QuantMode::Sq4 => dot_sq4_scalar(&q, &rec[8..]),
                        };
                let actual = dot_quantized(&q, q_sum, &rec, quant);
                assert!(
                    (actual - expected).abs() <= 1e-4,
                    "quant={quant:?} dims={dims}: actual={actual} expected={expected}"
                );
            }
        }
    }
}
