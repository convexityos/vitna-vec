//! Two-level spherical k-means training and streaming shard builder for `VVEC2`.
//!
//! Input shards are pairs of files produced by the GPU embedder:
//! - `<prefix>.ids`: little-endian `u64` document IDs (N * 8 bytes)
//! - `<prefix>.f16` (or `.f32`): unit-normalized row-major vectors (N * dims * 2 or 4 bytes)
//!
//! Training samples evenly across all shards in bounded memory; encoding runs
//! in parallel with rayon; bucket sorting writes `ivf.bin`, `rescore.bin`,
//! `idmap.bin`, and `manifest.json` atomically via temporary files.

use crate::format::{
    align8, digest_file, quantize_vector, write_header, write_padding, IdMapHeader, IndexManifest,
    IvfHeader, QuantMode, RescoreHeader, SpanRecord, SpansHeader, IDMAP_MAGIC, IVF_MAGIC,
    MAX_DIMENSIONS, MAX_LISTS, RESCORE_MAGIC, SPANS_MAGIC, SPAN_STRIDE,
};
use half::f16;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDtype {
    F16,
    F32,
}

#[derive(Debug, Clone)]
pub struct InputShard {
    pub ids_path: PathBuf,
    pub vecs_path: PathBuf,
    pub spans_path: Option<PathBuf>,
    pub dtype: InputDtype,
    pub count: usize,
}

#[derive(Debug, Clone)]
pub struct BuildConfig {
    pub model: String,
    pub dimensions: usize,
    pub quant: QuantMode,
    pub lists_override: Option<usize>,
    pub sample_size: usize,
    pub iterations: usize,
    pub built_at: String,
}

/// Two-level list layout: scales with sqrt(N) up to MAX_LISTS (131,072).
/// At 43M vectors -> 16,384 lists (~2,600 vecs/list).
/// At 143M vectors -> 32,768 lists (~4,360 vecs/list).
pub fn list_layout(count: usize, override_lists: Option<usize>) -> (usize, usize, usize) {
    let raw = if let Some(l) = override_lists {
        l
    } else {
        let target = ((count.max(1) as f64).sqrt() * 2.0).max(16.0);
        (1usize << (target.log2().round() as u32)).clamp(16, MAX_LISTS)
    };
    let lists = raw.next_power_of_two().clamp(16, MAX_LISTS);
    let log_lists = lists.trailing_zeros();
    let top = 1usize << log_lists.div_ceil(2);
    let per_top = lists / top;
    (top, per_top, lists)
}

pub fn discover_shards(input_dir: &Path, dims: usize) -> io::Result<Vec<InputShard>> {
    if !(8..=MAX_DIMENSIONS).contains(&dims) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "dimensions out of range",
        ));
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(input_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ids"))
        .collect();
    // Order baseline shards before update shards regardless of filename punctuation
    // (e.g. `pubmed-updates__*` sorts before `pubmed__*` in ASCII because '-' < '_').
    entries.sort_by(|a, b| {
        let name_a = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let name_b = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let upd_a = name_a.contains("updates") || name_a.contains("update");
        let upd_b = name_b.contains("updates") || name_b.contains("update");
        upd_a.cmp(&upd_b).then_with(|| name_a.cmp(name_b))
    });

    let mut shards = Vec::new();
    let mut expect_spans: Option<bool> = None;
    for ids_path in entries {
        let ids_bytes = fs::metadata(&ids_path)?.len() as usize;
        if ids_bytes == 0 || !ids_bytes.is_multiple_of(8) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid .ids file size: {}", ids_path.display()),
            ));
        }
        let count = ids_bytes / 8;
        let f16_path = ids_path.with_extension("f16");
        let f32_path = ids_path.with_extension("f32");
        let (vecs_path, dtype, elem_bytes) = if f16_path.exists() {
            (f16_path, InputDtype::F16, 2usize)
        } else if f32_path.exists() {
            (f32_path, InputDtype::F32, 4usize)
        } else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing .f16 or .f32 companion for {}", ids_path.display()),
            ));
        };
        let expected_vec_bytes = count
            .checked_mul(dims)
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "shard size overflow"))?;
        let actual_vec_bytes = fs::metadata(&vecs_path)?.len() as usize;
        if actual_vec_bytes != expected_vec_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "vector file {} has {} bytes, expected {}",
                    vecs_path.display(),
                    actual_vec_bytes,
                    expected_vec_bytes
                ),
            ));
        }
        let spans_candidate = ids_path.with_extension("spans");
        let has_spans = spans_candidate.exists();
        match expect_spans {
            None => expect_spans = Some(has_spans),
            Some(prev) if prev != has_spans => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "mixed .spans and spanless shards in {} ({})",
                        input_dir.display(),
                        ids_path.display()
                    ),
                ));
            }
            _ => {}
        }
        let spans_path = if has_spans {
            let expected_spans = count
                .checked_mul(SPAN_STRIDE)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "spans size overflow"))?;
            let actual_spans = fs::metadata(&spans_candidate)?.len() as usize;
            if actual_spans != expected_spans {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "spans file {} has {} bytes, expected {}",
                        spans_candidate.display(),
                        actual_spans,
                        expected_spans
                    ),
                ));
            }
            Some(spans_candidate)
        } else {
            None
        };
        shards.push(InputShard {
            ids_path,
            vecs_path,
            spans_path,
            dtype,
            count,
        });
    }
    if shards.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no .ids/.f16/.f32 shards found in {}", input_dir.display()),
        ));
    }
    Ok(shards)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 3 < n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 16)),
            _mm256_loadu_ps(bp.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 24)),
            _mm256_loadu_ps(bp.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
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
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut total = vaddvq_f32(acc0);
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA support are verified at runtime, and a/b both have length n.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if n >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON support is verified at runtime, and a/b both have length n.
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
fn nearest_centroid(centroids: &[f32], count: usize, dims: usize, vec: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for c in 0..count {
        let score = dot_f32(&centroids[c * dims..(c + 1) * dims], vec);
        if score > best_score {
            best_score = score;
            best = c;
        }
    }
    best
}

struct XorShift32(u32);
impl XorShift32 {
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        self.0 = s;
        (s as usize) % bound.max(1)
    }
}

pub fn spherical_kmeans(
    rows: &[f32],
    count: usize,
    dims: usize,
    clusters: usize,
    iterations: usize,
    seed: u32,
) -> Vec<f32> {
    let mut centroids = vec![0.0f32; clusters * dims];
    if count == 0 {
        return centroids;
    }
    let mut rng = XorShift32::new(seed);
    for c in 0..clusters {
        let pick = rng.next_usize(count);
        centroids[c * dims..(c + 1) * dims].copy_from_slice(&rows[pick * dims..(pick + 1) * dims]);
    }
    for _ in 0..iterations {
        let assignments: Vec<usize> = (0..count)
            .into_par_iter()
            .map(|r| nearest_centroid(&centroids, clusters, dims, &rows[r * dims..(r + 1) * dims]))
            .collect();
        let mut sums = vec![0.0f64; clusters * dims];
        let mut sizes = vec![0usize; clusters];
        for (r, &c) in assignments.iter().enumerate() {
            sizes[c] += 1;
            let dst = &mut sums[c * dims..(c + 1) * dims];
            let src = &rows[r * dims..(r + 1) * dims];
            for d in 0..dims {
                dst[d] += src[d] as f64;
            }
        }
        for c in 0..clusters {
            if sizes[c] == 0 {
                let pick = rng.next_usize(count);
                centroids[c * dims..(c + 1) * dims]
                    .copy_from_slice(&rows[pick * dims..(pick + 1) * dims]);
                continue;
            }
            let src = &sums[c * dims..(c + 1) * dims];
            let norm = src.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
            let dst = &mut centroids[c * dims..(c + 1) * dims];
            for d in 0..dims {
                dst[d] = (src[d] / norm) as f32;
            }
        }
    }
    centroids
}

fn read_vector_at(
    file: &mut File,
    dtype: InputDtype,
    row_idx: usize,
    dims: usize,
    buf: &mut [u8],
    out: &mut [f32],
) -> io::Result<()> {
    let elem = match dtype {
        InputDtype::F16 => 2,
        InputDtype::F32 => 4,
    };
    let row_bytes = dims * elem;
    file.seek(SeekFrom::Start((row_idx * row_bytes) as u64))?;
    file.read_exact(&mut buf[..row_bytes])?;
    decode_vectors(&buf[..row_bytes], dtype, out);
    normalize_unit(out);
    Ok(())
}

fn decode_vectors(raw: &[u8], dtype: InputDtype, out: &mut [f32]) {
    match dtype {
        InputDtype::F16 => {
            for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*chunk).to_f32();
            }
        }
        InputDtype::F32 => {
            for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*chunk);
            }
        }
    }
}

#[inline]
fn normalize_unit(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn sample_vectors(
    shards: &[InputShard],
    total: usize,
    dims: usize,
    wanted: usize,
) -> io::Result<Vec<f32>> {
    let take = wanted.min(total);
    let mut sampled = vec![0.0f32; take * dims];
    let mut taken = 0usize;
    let mut buf = vec![0u8; dims * 4];
    for shard in shards {
        let share = ((shard.count as u128 * take as u128) / total as u128).max(1) as usize;
        let share = share.min(shard.count).min(take - taken);
        if share == 0 {
            continue;
        }
        let mut f = File::open(&shard.vecs_path)?;
        for i in 0..share {
            let row = (i as u128 * shard.count as u128 / share as u128) as usize;
            read_vector_at(
                &mut f,
                shard.dtype,
                row,
                dims,
                &mut buf,
                &mut sampled[taken * dims..(taken + 1) * dims],
            )?;
            taken += 1;
        }
        if taken >= take {
            break;
        }
    }
    sampled.truncate(taken * dims);
    Ok(sampled)
}

#[inline]
fn is_bit_set(bits: &[u8], idx: usize) -> bool {
    (bits[idx >> 3] & (1u8 << (idx & 7))) != 0
}

#[inline]
fn set_bit(bits: &mut [u8], idx: usize) {
    bits[idx >> 3] |= 1u8 << (idx & 7);
}

/// Deduplicate across all shards in parallel. Without `.spans`, keeps ONLY the
/// last (newest) occurrence of each `doc_id`. With `.spans`, keeps every unique
/// `chunk_index` from the newest shard that contains each `doc_id` (so update
/// shards atomically replace all chunks of updated documents).
fn compute_keep_bitset(
    shards: &[InputShard],
    raw_total: usize,
    has_spans: bool,
) -> io::Result<(Vec<u8>, usize)> {
    if raw_total > u32::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "total input rows exceed u32::MAX",
        ));
    }
    let mut keep = vec![0u8; raw_total.div_ceil(8)];
    let mut unique = 0usize;
    if !has_spans {
        let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(raw_total);
        let mut row = 0u32;
        let mut buf = vec![0u8; 65_536 * 8];
        for shard in shards {
            let mut id_file = File::open(&shard.ids_path)?;
            let mut remaining = shard.count;
            while remaining > 0 {
                let take = remaining.min(65_536);
                id_file.read_exact(&mut buf[..take * 8])?;
                for i in 0..take {
                    let id = u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
                    pairs.push((id, row));
                    row += 1;
                }
                remaining -= take;
            }
        }
        pairs.par_sort_unstable_by_key(|&(id, r)| (id, r));
        let len = pairs.len();
        for i in 0..len {
            if i + 1 == len || pairs[i].0 != pairs[i + 1].0 {
                set_bit(&mut keep, pairs[i].1 as usize);
                unique += 1;
            }
        }
        return Ok((keep, unique));
    }

    let mut pairs: Vec<(u64, u32, u32, u32)> = Vec::with_capacity(raw_total);
    let mut row = 0u32;
    let mut id_buf = vec![0u8; 65_536 * 8];
    let mut sp_buf = vec![0u8; 65_536 * SPAN_STRIDE];
    for (shard_idx, shard) in shards.iter().enumerate() {
        let mut id_file = File::open(&shard.ids_path)?;
        let mut sp_file = File::open(shard.spans_path.as_ref().unwrap())?;
        let mut remaining = shard.count;
        while remaining > 0 {
            let take = remaining.min(65_536);
            id_file.read_exact(&mut id_buf[..take * 8])?;
            sp_file.read_exact(&mut sp_buf[..take * SPAN_STRIDE])?;
            for i in 0..take {
                let id = u64::from_le_bytes(id_buf[i * 8..(i + 1) * 8].try_into().unwrap());
                let chunk_idx = u32::from_le_bytes(
                    sp_buf[i * SPAN_STRIDE..i * SPAN_STRIDE + 4]
                        .try_into()
                        .unwrap(),
                );
                pairs.push((id, shard_idx as u32, chunk_idx, row));
                row += 1;
            }
            remaining -= take;
        }
    }
    pairs.par_sort_unstable();
    let len = pairs.len();
    let mut group_start = 0usize;
    while group_start < len {
        let doc_id = pairs[group_start].0;
        let mut group_end = group_start + 1;
        while group_end < len && pairs[group_end].0 == doc_id {
            group_end += 1;
        }
        let target_shard = pairs[group_end - 1].1;
        let mut first_in_shard = group_end - 1;
        while first_in_shard > group_start && pairs[first_in_shard - 1].1 == target_shard {
            first_in_shard -= 1;
        }
        for j in first_in_shard..group_end {
            if j + 1 == group_end || pairs[j].2 != pairs[j + 1].2 {
                set_bit(&mut keep, pairs[j].3 as usize);
                unique += 1;
            }
        }
        group_start = group_end;
    }
    Ok((keep, unique))
}

/// Build an entire VVEC2 index (`ivf.bin`, `rescore.bin`, `idmap.bin`, and
/// optional `spans.bin` + `manifest.json`) from a directory of `.ids` + `.f16`/`.f32`
/// (and optional `.spans`) shard files.
///
/// Uses a two-pass bucketed write with last-write-wins `doc_id` deduplication
/// so tens of millions of vectors fit in bounded RAM with strictly unique entries.
pub fn build_index(
    input_dir: &Path,
    output_dir: &Path,
    config: &BuildConfig,
) -> io::Result<IndexManifest> {
    let dims = config.dimensions;
    let shards = discover_shards(input_dir, dims)?;
    let has_spans = shards.first().and_then(|s| s.spans_path.as_ref()).is_some();
    let raw_total: usize = shards.iter().map(|s| s.count).sum();
    if raw_total == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "input shards contain zero vectors",
        ));
    }

    let (keep_bits, total) = compute_keep_bitset(&shards, raw_total, has_spans)?;
    if total < raw_total {
        eprintln!(
            "vitna-vec: deduplicated {} -> {} unique vectors (dropped {} older duplicates)",
            raw_total,
            total,
            raw_total - total
        );
    }

    fs::create_dir_all(output_dir)?;
    let (top, per_top, lists) = list_layout(total, config.lists_override);
    let code_bytes = dims.div_ceil(8);
    let stride = config.quant.stride(dims);

    // 1. Sample and train two-level spherical k-means.
    let sampled = sample_vectors(&shards, raw_total, dims, config.sample_size)?;
    let sample_count = sampled.len() / dims;
    eprintln!(
        "vitna-vec: sampled {} / {} unique vectors, training {}x{}={} lists",
        sample_count, total, top, per_top, lists
    );
    let upper = spherical_kmeans(&sampled, sample_count, dims, top, config.iterations, 7);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); top];
    for r in 0..sample_count {
        let g = nearest_centroid(&upper, top, dims, &sampled[r * dims..(r + 1) * dims]);
        groups[g].push(r);
    }
    let mut centroids = vec![0.0f32; lists * dims];
    let lower_blocks: Vec<Vec<f32>> = (0..top)
        .into_par_iter()
        .map(|g| {
            let idxs = &groups[g];
            if idxs.is_empty() {
                let mut fallback = vec![0.0f32; per_top * dims];
                for c in 0..per_top {
                    fallback[c * dims..(c + 1) * dims]
                        .copy_from_slice(&upper[g * dims..(g + 1) * dims]);
                }
                fallback
            } else {
                let mut members = vec![0.0f32; idxs.len() * dims];
                for (pos, &r) in idxs.iter().enumerate() {
                    members[pos * dims..(pos + 1) * dims]
                        .copy_from_slice(&sampled[r * dims..(r + 1) * dims]);
                }
                spherical_kmeans(&members, idxs.len(), dims, per_top, config.iterations, 11 + g as u32)
            }
        })
        .collect();
    for (g, block) in lower_blocks.into_iter().enumerate() {
        let start = g * per_top * dims;
        centroids[start..start + per_top * dims].copy_from_slice(&block);
    }
    drop(sampled);
    drop(groups);

    // 2. Pass 1: assign each kept vector to its list and compute 1-bit residual code + scale.
    let mut list_of = vec![0u32; total];
    let mut raw_ids = vec![0u64; total];
    let mut raw_scales = vec![0.0f32; total];
    let mut raw_codes = vec![0u8; total * code_bytes];
    let mut kept_global_row = vec![0u32; total];
    let mut raw_spans = if has_spans {
        vec![
            SpanRecord {
                chunk_index: 0,
                byte_start: 0,
                byte_end: 0,
                char_start: 0,
                char_end: 0,
            };
            total
        ]
    } else {
        Vec::new()
    };

    const CHUNK_ROWS: usize = 32_768;
    let mut global_row = 0usize;
    let mut kept_cursor = 0usize;
    for shard in &shards {
        let mut id_file = File::open(&shard.ids_path)?;
        let mut vec_file = File::open(&shard.vecs_path)?;
        let mut span_file = shard.spans_path.as_ref().map(File::open).transpose()?;
        let elem = match shard.dtype {
            InputDtype::F16 => 2,
            InputDtype::F32 => 4,
        };
        let mut remaining = shard.count;
        while remaining > 0 {
            let take = remaining.min(CHUNK_ROWS);
            let mut id_bytes = vec![0u8; take * 8];
            let mut vec_bytes = vec![0u8; take * dims * elem];
            let mut span_bytes = if span_file.is_some() {
                vec![0u8; take * SPAN_STRIDE]
            } else {
                Vec::new()
            };
            id_file.read_exact(&mut id_bytes)?;
            vec_file.read_exact(&mut vec_bytes)?;
            if let Some(sf) = span_file.as_mut() {
                sf.read_exact(&mut span_bytes)?;
            }

            let kept_local: Vec<usize> = (0..take)
                .filter(|&i| is_bit_set(&keep_bits, global_row + i))
                .collect();

            if !kept_local.is_empty() {
                let mut f32_chunk = vec![0.0f32; take * dims];
                decode_vectors(&vec_bytes, shard.dtype, &mut f32_chunk);

                let chunk_out: Vec<(usize, u32, f32, Vec<u8>)> = kept_local
                    .par_iter()
                    .map(|&i| {
                        let mut v = f32_chunk[i * dims..(i + 1) * dims].to_vec();
                        normalize_unit(&mut v);
                        let g = nearest_centroid(&upper, top, dims, &v);
                        let sub_centroids = &centroids[g * per_top * dims..(g + 1) * per_top * dims];
                        let local_l = nearest_centroid(sub_centroids, per_top, dims, &v);
                        let list = g * per_top + local_l;
                        let c_slice = &centroids[list * dims..(list + 1) * dims];
                        let mut mag = 0.0f32;
                        let mut code = vec![0u8; code_bytes];
                        for d in 0..dims {
                            let res = v[d] - c_slice[d];
                            mag += res.abs();
                            if res > 0.0 {
                                code[d >> 3] |= 1u8 << (d & 7);
                            }
                        }
                        (i, list as u32, mag / dims as f32, code)
                    })
                    .collect();

                for (i, list, scale, code) in chunk_out {
                    let row = kept_cursor;
                    kept_cursor += 1;
                    kept_global_row[row] = (global_row + i) as u32;
                    raw_ids[row] =
                        u64::from_le_bytes(id_bytes[i * 8..(i + 1) * 8].try_into().unwrap());
                    if has_spans {
                        raw_spans[row] = SpanRecord::from_le_bytes(
                            &span_bytes[i * SPAN_STRIDE..(i + 1) * SPAN_STRIDE],
                        );
                    }
                    list_of[row] = list;
                    raw_scales[row] = scale;
                    raw_codes[row * code_bytes..(row + 1) * code_bytes].copy_from_slice(&code);
                }
            }
            global_row += take;
            remaining -= take;
        }
    }
    drop(keep_bits);
    assert_eq!(kept_cursor, total);

    // 3. Counting sort into IVF list order, recording `slot_of_global[raw_row]` (u32::MAX if dropped).
    let mut offsets = vec![0u32; lists + 1];
    for &l in &list_of {
        offsets[l as usize + 1] += 1;
    }
    for l in 0..lists {
        offsets[l + 1] += offsets[l];
    }
    let mut cursor = offsets[..lists].to_vec();
    let mut slot_of_global = vec![u32::MAX; raw_total];
    let mut ord_ids = vec![0u64; total];
    let mut ord_scales = vec![0.0f32; total];
    let mut ord_codes = vec![0u8; total * code_bytes];
    let mut ord_spans = if has_spans {
        vec![
            SpanRecord {
                chunk_index: 0,
                byte_start: 0,
                byte_end: 0,
                char_start: 0,
                char_end: 0,
            };
            total
        ]
    } else {
        Vec::new()
    };

    for row in 0..total {
        let l = list_of[row] as usize;
        let slot = cursor[l] as usize;
        cursor[l] += 1;
        slot_of_global[kept_global_row[row] as usize] = slot as u32;
        ord_ids[slot] = raw_ids[row];
        ord_scales[slot] = raw_scales[row];
        ord_codes[slot * code_bytes..(slot + 1) * code_bytes]
            .copy_from_slice(&raw_codes[row * code_bytes..(row + 1) * code_bytes]);
        if has_spans {
            ord_spans[slot] = raw_spans[row];
        }
    }
    drop(list_of);
    drop(kept_global_row);
    drop(raw_ids);
    drop(raw_scales);
    drop(raw_codes);
    drop(raw_spans);

    // 4. Write `ivf.bin` atomically.
    let ivf_tmp = output_dir.join("ivf.bin.tmp");
    let ivf_path = output_dir.join("ivf.bin");
    {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(&ivf_tmp)?);
        let header = IvfHeader {
            format: "VVEC2IVF".to_string(),
            model: config.model.clone(),
            dimensions: dims,
            count: total,
            top_clusters: top,
            per_top,
            lists,
            code_bytes,
            built_at: config.built_at.clone(),
        };
        let mut written = write_header(&mut w, IVF_MAGIC, &header)?;

        // Section 1: upper_centroids (top * dims * 4)
        for &v in &upper {
            w.write_all(&v.to_le_bytes())?;
        }
        written += upper.len() * 4;
        write_padding(&mut w, &mut written)?;

        // Section 2: centroids (lists * dims * 4)
        for &v in &centroids {
            w.write_all(&v.to_le_bytes())?;
        }
        written += centroids.len() * 4;
        write_padding(&mut w, &mut written)?;

        // Section 3: offsets ((lists + 1) * 4)
        for &v in &offsets {
            w.write_all(&v.to_le_bytes())?;
        }
        written += offsets.len() * 4;
        write_padding(&mut w, &mut written)?;

        // Section 4: doc_ids (total * 8)
        for &v in &ord_ids {
            w.write_all(&v.to_le_bytes())?;
        }
        written += ord_ids.len() * 8;
        write_padding(&mut w, &mut written)?;

        // Section 5: scales (total * 4)
        for &v in &ord_scales {
            w.write_all(&v.to_le_bytes())?;
        }
        written += ord_scales.len() * 4;
        write_padding(&mut w, &mut written)?;

        // Section 6: codes (total * code_bytes)
        w.write_all(&ord_codes)?;
        written += ord_codes.len();
        write_padding(&mut w, &mut written)?;
        let _ = written;
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    fs::rename(&ivf_tmp, &ivf_path)?;
    drop(ord_scales);
    drop(ord_codes);

    // 5. Write `idmap.bin` (sorted by `(doc_id, chunk_index)` so O(log N) lower-bound hits chunk 0).
    let idmap_tmp = output_dir.join("idmap.bin.tmp");
    let idmap_path = output_dir.join("idmap.bin");
    {
        let mut pairs: Vec<(u64, u32, u32)> = ord_ids
            .iter()
            .enumerate()
            .map(|(slot, &id)| {
                let cidx = if has_spans {
                    ord_spans[slot].chunk_index
                } else {
                    0
                };
                (id, cidx, slot as u32)
            })
            .collect();
        pairs.par_sort_unstable();

        let mut w = BufWriter::with_capacity(4 << 20, File::create(&idmap_tmp)?);
        let header = IdMapHeader {
            format: "VVEC2IDM".to_string(),
            count: total,
            built_at: config.built_at.clone(),
        };
        write_header(&mut w, IDMAP_MAGIC, &header)?;
        for (id, _, slot) in pairs {
            w.write_all(&id.to_le_bytes())?;
            w.write_all(&slot.to_le_bytes())?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    fs::rename(&idmap_tmp, &idmap_path)?;
    drop(ord_ids);

    // 5b. Write `spans.bin` when shards provided passage chunk spans.
    let spans_digest = if has_spans {
        let spans_tmp = output_dir.join("spans.bin.tmp");
        let spans_path = output_dir.join("spans.bin");
        {
            let mut w = BufWriter::with_capacity(4 << 20, File::create(&spans_tmp)?);
            let header = SpansHeader {
                format: "VVEC2SPN".to_string(),
                count: total,
                stride: SPAN_STRIDE,
                built_at: config.built_at.clone(),
            };
            let mut written = write_header(&mut w, SPANS_MAGIC, &header)?;
            for sp in &ord_spans {
                w.write_all(&sp.to_le_bytes())?;
            }
            written += ord_spans.len() * SPAN_STRIDE;
            write_padding(&mut w, &mut written)?;
            w.flush()?;
            w.get_ref().sync_all()?;
        }
        fs::rename(&spans_tmp, &spans_path)?;
        Some(digest_file(&spans_path)?)
    } else {
        None
    };
    drop(ord_spans);

    // 6. Pass 2: stream shards into slot-ordered `rescore.bin` via preallocated mmap/pwrite.
    let rescore_tmp = output_dir.join("rescore.bin.tmp");
    let rescore_path = output_dir.join("rescore.bin");
    {
        let header = RescoreHeader {
            format: "VVEC2RSC".to_string(),
            model: config.model.clone(),
            dimensions: dims,
            count: total,
            quant: config.quant,
            stride,
            built_at: config.built_at.clone(),
        };
        let mut header_buf = Vec::new();
        let data_offset = write_header(&mut header_buf, RESCORE_MAGIC, &header)?;
        let total_size = align8(data_offset + total * stride);

        let mut file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&rescore_tmp)?;
        file.set_len(total_size as u64)?;
        file.write_all(&header_buf)?;
        file.flush()?;

        // SAFETY: We own this temporary file exclusively and do not resize it while mapped.
        let mut mmap = unsafe { memmap2::MmapMut::map_mut(&file)? };
        let body = &mut mmap[data_offset..data_offset + total * stride];

        let mut global_row = 0usize;
        for shard in &shards {
            let mut vec_file = File::open(&shard.vecs_path)?;
            let elem = match shard.dtype {
                InputDtype::F16 => 2,
                InputDtype::F32 => 4,
            };
            let mut remaining = shard.count;
            while remaining > 0 {
                let take = remaining.min(CHUNK_ROWS);
                let mut vec_bytes = vec![0u8; take * dims * elem];
                vec_file.read_exact(&mut vec_bytes)?;
                let mut f32_chunk = vec![0.0f32; take * dims];
                decode_vectors(&vec_bytes, shard.dtype, &mut f32_chunk);

                let records: Vec<(usize, Vec<u8>)> = (0..take)
                    .into_par_iter()
                    .filter_map(|i| {
                        let slot = slot_of_global[global_row + i];
                        if slot == u32::MAX {
                            return None;
                        }
                        let mut v = f32_chunk[i * dims..(i + 1) * dims].to_vec();
                        normalize_unit(&mut v);
                        let mut rec = vec![0u8; stride];
                        quantize_vector(&v, config.quant, &mut rec);
                        Some((slot as usize, rec))
                    })
                    .collect();

                for (slot, rec) in records {
                    body[slot * stride..(slot + 1) * stride].copy_from_slice(&rec);
                }
                global_row += take;
                remaining -= take;
            }
        }
        mmap.flush()?;
        drop(mmap);
        file.sync_all()?;
    }
    fs::rename(&rescore_tmp, &rescore_path)?;

    // 7. Write SHA-256 verified manifest.json last (atomic completion marker).
    let manifest = IndexManifest {
        format: "VVEC2".to_string(),
        model: config.model.clone(),
        dimensions: dims,
        count: total,
        lists,
        quant: config.quant,
        built_at: config.built_at.clone(),
        ivf: digest_file(&ivf_path)?,
        rescore: digest_file(&rescore_path)?,
        idmap: digest_file(&idmap_path)?,
        spans: spans_digest,
    };
    let manifest_tmp = output_dir.join("manifest.json.tmp");
    let manifest_path = output_dir.join("manifest.json");
    fs::write(&manifest_tmp, serde_json::to_vec_pretty(&manifest).unwrap())?;
    fs::rename(&manifest_tmp, &manifest_path)?;

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_f32_simd_matches_scalar_across_lengths() {
        for &dims in &[0usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 384, 768] {
            let a: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.37).sin() - 0.15) * 0.5)
                .collect();
            let b: Vec<f32> = (0..dims)
                .map(|i| ((i as f32 * 0.61).cos() + 0.1) * 0.5)
                .collect();
            let expected = dot_f32_scalar(&a, &b);
            let actual = dot_f32(&a, &b);
            assert!(
                (actual - expected).abs() <= 1e-4,
                "dims={dims}: actual={actual} expected={expected}"
            );
        }
    }
}
