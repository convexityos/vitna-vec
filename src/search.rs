//! Query engine for `VVEC2` indexes supporting both:
//! - Local shared `mmap` (`ivf.bin`, `rescore.bin`, `idmap.bin` on local NVMe)
//! - Remote Cloudflare R2 byte-range serving backed by a bounded NVMe LRU
//!   cache (`remote.json` pointer, centroids/offsets pinned in RAM, IVF lists
//!   and 16 KiB rescore/doc_id pages fetched on demand via SigV4 Range GET).

use crate::cache::DiskLruCache;
use crate::format::{
    align8, dequantize_unit, digest_file, dot_quantized, read_header, IdMapHeader, IndexManifest,
    IvfHeader, QuantMode, RemotePointer, RescoreHeader, SpanRecord, SpansHeader, IDMAP_MAGIC,
    IVF_MAGIC, MAX_DIMENSIONS, MAX_HEADER_BYTES, MAX_LISTS, REMOTE_POINTER_FORMAT, RESCORE_MAGIC,
    SPANS_MAGIC, SPAN_STRIDE,
};
use crate::kmeans::dot_f32;
use crate::r2::R2Client;
#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Serialize;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, File};
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

const META_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const REMOTE_PAGE_BYTES: u64 = 16_384;
const REMOTE_IO_THREADS: usize = 24;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SearchHit {
    pub doc_id: u64,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_index: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_start: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_end: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_start: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_end: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexStats {
    pub model: String,
    pub dimensions: usize,
    pub count: usize,
    pub lists: usize,
    pub quant: QuantMode,
    pub ivf_bytes: u64,
    pub rescore_bytes: u64,
    pub idmap_bytes: u64,
    pub built_at: String,
    pub storage_mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_spans: Option<bool>,
}

#[derive(Clone)]
pub struct RemoteContext {
    pub r2: Arc<R2Client>,
    pub cache: Arc<DiskLruCache>,
    pub io_pool: Arc<rayon::ThreadPool>,
}

impl RemoteContext {
    pub fn new(r2: Arc<R2Client>, cache: Arc<DiskLruCache>) -> io::Result<Self> {
        let io_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(REMOTE_IO_THREADS)
            .thread_name(|idx| format!("vitna-r2-io-{}", idx))
            .build()
            .map_err(|e| io::Error::other(format!("failed to create R2 I/O pool: {}", e)))?;
        Ok(Self {
            r2,
            cache,
            io_pool: Arc::new(io_pool),
        })
    }
}

#[derive(Copy, Clone)]
struct MinEntry {
    score: f32,
    slot: u32,
}

impl PartialEq for MinEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.slot == other.slot
    }
}
impl Eq for MinEntry {}
impl PartialOrd for MinEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so Rust's max-heap acts as a min-heap (smallest score at top).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

#[derive(Default)]
struct SearchScratch {
    query: Vec<f32>,
    list_scores: Vec<(f32, usize)>,
    lut: Vec<f32>,
    heap: BinaryHeap<MinEntry>,
    slots: Vec<u32>,
}

thread_local! {
    static SEARCH_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::default());
}

struct ScratchGuard(Option<SearchScratch>);

impl ScratchGuard {
    fn take() -> Self {
        let scratch = SEARCH_SCRATCH
            .try_with(|cell| std::mem::take(&mut *cell.borrow_mut()))
            .unwrap_or_default();
        Self(Some(scratch))
    }
}

impl Deref for ScratchGuard {
    type Target = SearchScratch;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().unwrap()
    }
}

impl DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().unwrap()
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            let _ = SEARCH_SCRATCH.try_with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
}

pub struct LocalMmap {
    ivf_mmap: Mmap,
    rescore_mmap: Mmap,
    idmap_mmap: Mmap,
    spans_mmap: Option<Mmap>,
    centroids_off: usize,
    offsets_off: usize,
    doc_ids_off: usize,
    scales_off: usize,
    codes_off: usize,
    rescore_off: usize,
    idmap_off: usize,
    spans_off: usize,
}

pub struct RemoteIndex {
    remote: RemoteContext,
    namespace: String,
    ivf_key: String,
    rescore_key: String,
    idmap_key: String,
    spans_key: Option<String>,
    ivf_bytes: u64,
    rescore_bytes: u64,
    idmap_bytes: u64,
    spans_bytes: u64,
    centroids: Vec<f32>,
    offsets: Vec<u32>,
    doc_ids_off: u64,
    scales_off: u64,
    codes_off: u64,
    rescore_off: u64,
    idmap_off: u64,
    spans_off: u64,
}

enum IndexBackend {
    Local(LocalMmap),
    Remote(RemoteIndex),
}

pub struct VecIndex {
    pub ivf_header: IvfHeader,
    pub rescore_header: RescoreHeader,
    backend: IndexBackend,
}

impl VecIndex {
    #[allow(dead_code)]
    pub fn open(dir: &Path, verify_hashes: bool) -> io::Result<Self> {
        Self::open_with_remote(dir, verify_hashes, None)
    }

    pub fn open_with_remote(
        dir: &Path,
        verify_hashes: bool,
        remote: Option<&RemoteContext>,
    ) -> io::Result<Self> {
        let remote_pointer = dir.join("remote.json");
        if remote_pointer.exists() {
            let ctx = remote.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "remote.json present but R2 read credentials are not configured",
                )
            })?;
            return Self::open_remote(&remote_pointer, ctx);
        }
        Self::open_local(dir, verify_hashes)
    }

    fn open_local(dir: &Path, verify_hashes: bool) -> io::Result<Self> {
        let ivf_path = dir.join("ivf.bin");
        let rescore_path = dir.join("rescore.bin");
        let idmap_path = dir.join("idmap.bin");
        let spans_path = dir.join("spans.bin");
        let manifest_path = dir.join("manifest.json");

        let manifest: Option<IndexManifest> = if manifest_path.exists() {
            Some(
                serde_json::from_slice(&fs::read(&manifest_path)?)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            )
        } else {
            None
        };

        if verify_hashes {
            if let Some(m) = &manifest {
                for (path, expected) in [
                    (&ivf_path, &m.ivf),
                    (&rescore_path, &m.rescore),
                    (&idmap_path, &m.idmap),
                ] {
                    let actual = digest_file(path)?;
                    if actual.bytes != expected.bytes || actual.sha256 != expected.sha256 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("SHA-256 mismatch for {}", path.display()),
                        ));
                    }
                }
                if let Some(expected_spans) = &m.spans {
                    let actual = digest_file(&spans_path)?;
                    if actual.bytes != expected_spans.bytes
                        || actual.sha256 != expected_spans.sha256
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("SHA-256 mismatch for {}", spans_path.display()),
                        ));
                    }
                }
            }
        }

        // SAFETY: Index files are immutable once renamed into place; reloads open a new directory.
        let ivf_mmap = unsafe { Mmap::map(&File::open(&ivf_path)?)? };
        let rescore_mmap = unsafe { Mmap::map(&File::open(&rescore_path)?)? };
        let idmap_mmap = unsafe { Mmap::map(&File::open(&idmap_path)?)? };
        let has_spans = manifest.as_ref().is_some_and(|m| m.spans.is_some()) || spans_path.exists();
        let spans_mmap = if has_spans {
            Some(unsafe { Mmap::map(&File::open(&spans_path)?)? })
        } else {
            None
        };

        #[cfg(unix)]
        {
            // Disable sequential readahead on random-access slot files so page-cache
            // memory and NVMe read bandwidth are not wasted on adjacent unused slots.
            let _ = rescore_mmap.advise(Advice::Random);
            let _ = idmap_mmap.advise(Advice::Random);
            if let Some(sm) = &spans_mmap {
                let _ = sm.advise(Advice::Random);
            }
        }

        let (ivf_header, at): (IvfHeader, usize) = read_header(&ivf_mmap, IVF_MAGIC)?;
        let (rescore_header, rescore_off): (RescoreHeader, usize) =
            read_header(&rescore_mmap, RESCORE_MAGIC)?;
        let (idmap_header, idmap_off): (IdMapHeader, usize) =
            read_header(&idmap_mmap, IDMAP_MAGIC)?;
        let spans_off = if let Some(sm) = &spans_mmap {
            let (spans_header, off): (SpansHeader, usize) = read_header(sm, SPANS_MAGIC)?;
            if spans_header.format != "VVEC2SPN"
                || spans_header.count != ivf_header.count
                || spans_header.stride != SPAN_STRIDE
                || (off + ivf_header.count * SPAN_STRIDE) as u64 > sm.len() as u64
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid or truncated spans.bin",
                ));
            }
            off
        } else {
            0
        };

        let layout = validate_and_layout(
            &ivf_header,
            &rescore_header,
            &idmap_header,
            at,
            rescore_off,
            idmap_off,
            ivf_mmap.len() as u64,
            rescore_mmap.len() as u64,
            idmap_mmap.len() as u64,
        )?;

        Ok(Self {
            ivf_header,
            rescore_header,
            backend: IndexBackend::Local(LocalMmap {
                ivf_mmap,
                rescore_mmap,
                idmap_mmap,
                spans_mmap,
                centroids_off: layout.centroids_off,
                offsets_off: layout.offsets_off,
                doc_ids_off: layout.doc_ids_off,
                scales_off: layout.scales_off,
                codes_off: layout.codes_off,
                rescore_off,
                idmap_off,
                spans_off,
            }),
        })
    }

    fn open_remote(pointer_path: &Path, ctx: &RemoteContext) -> io::Result<Self> {
        let raw = fs::read(pointer_path)?;
        let pointer: RemotePointer = serde_json::from_slice(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if pointer.format != REMOTE_POINTER_FORMAT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported remote pointer format '{}'", pointer.format),
            ));
        }

        let prefix = pointer.prefix.trim().trim_matches('/');
        if prefix.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "remote pointer missing prefix",
            ));
        }

        let ns = derive_namespace(&pointer.manifest.ivf.sha256);
        let ivf_key = format!("{}/ivf.bin", prefix);
        let rescore_key = format!("{}/rescore.bin", prefix);
        let idmap_key = format!("{}/idmap.bin", prefix);

        let ivf_bytes = pointer.manifest.ivf.bytes;
        let rescore_bytes = pointer.manifest.rescore.bytes;
        let idmap_bytes = pointer.manifest.idmap.bytes;
        if ivf_bytes < 16 || rescore_bytes < 16 || idmap_bytes < 16 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "remote manifest reports truncated file size",
            ));
        }

        let hdr_cap = (MAX_HEADER_BYTES + 24) as u64;
        let ivf_head = fetch_cached_slice(
            ctx,
            &ns,
            "ivf_hdr",
            &ivf_key,
            0,
            (ivf_bytes - 1).min(hdr_cap - 1),
        )?;
        let rsc_head = fetch_cached_slice(
            ctx,
            &ns,
            "rsc_hdr",
            &rescore_key,
            0,
            (rescore_bytes - 1).min(hdr_cap - 1),
        )?;
        let idm_head = fetch_cached_slice(
            ctx,
            &ns,
            "idm_hdr",
            &idmap_key,
            0,
            (idmap_bytes - 1).min(hdr_cap - 1),
        )?;

        let (ivf_header, at): (IvfHeader, usize) = read_header(&ivf_head, IVF_MAGIC)?;
        let (rescore_header, rescore_off): (RescoreHeader, usize) =
            read_header(&rsc_head, RESCORE_MAGIC)?;
        let (idmap_header, idmap_off): (IdMapHeader, usize) =
            read_header(&idm_head, IDMAP_MAGIC)?;

        let (spans_key, spans_bytes, spans_off) = if let Some(sp) = &pointer.manifest.spans {
            if sp.bytes < 16 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "remote manifest reports truncated spans file size",
                ));
            }
            let key = format!("{}/spans.bin", prefix);
            let sp_head = fetch_cached_slice(
                ctx,
                &ns,
                "spn_hdr",
                &key,
                0,
                (sp.bytes - 1).min(hdr_cap - 1),
            )?;
            let (spans_header, off): (SpansHeader, usize) = read_header(&sp_head, SPANS_MAGIC)?;
            if spans_header.format != "VVEC2SPN"
                || spans_header.count != ivf_header.count
                || spans_header.stride != SPAN_STRIDE
                || (off + ivf_header.count * SPAN_STRIDE) as u64 > sp.bytes
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid remote spans header",
                ));
            }
            (Some(key), sp.bytes, off as u64)
        } else {
            (None, 0, 0)
        };

        let layout = validate_and_layout(
            &ivf_header,
            &rescore_header,
            &idmap_header,
            at,
            rescore_off,
            idmap_off,
            ivf_bytes,
            rescore_bytes,
            idmap_bytes,
        )?;
        if ivf_header.count != pointer.manifest.count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "remote manifest count disagrees with ivf header",
            ));
        }

        // Load [centroids_off .. doc_ids_off) in parallel chunks so centroids
        // and IVF list offsets live in RAM for sub-millisecond cluster selection.
        let meta_start = layout.centroids_off;
        let meta_end = layout.doc_ids_off;
        let total_meta_len = meta_end.saturating_sub(meta_start);
        let chunk_specs: Vec<(usize, u64, u64)> = (0..total_meta_len.div_ceil(META_CHUNK_BYTES))
            .map(|idx| {
                let rel_start = idx * META_CHUNK_BYTES;
                let rel_end = ((idx + 1) * META_CHUNK_BYTES).min(total_meta_len);
                (
                    idx,
                    (meta_start + rel_start) as u64,
                    (meta_start + rel_end - 1) as u64,
                )
            })
            .collect();

        let chunks: Vec<Vec<u8>> = ctx.io_pool.install(|| {
            chunk_specs
                .par_iter()
                .map(|&(idx, s, e)| {
                    fetch_cached_slice(ctx, &ns, &format!("meta_{}", idx), &ivf_key, s, e)
                })
                .collect::<io::Result<Vec<Vec<u8>>>>()
        })?;

        let mut meta_buf = Vec::with_capacity(total_meta_len);
        for c in chunks {
            meta_buf.extend_from_slice(&c);
        }
        if meta_buf.len() != total_meta_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated remote ivf metadata region",
            ));
        }

        let dims = ivf_header.dimensions;
        let lists = ivf_header.lists;
        let centroids_len = lists * dims;
        let mut centroids = Vec::with_capacity(centroids_len);
        for i in 0..centroids_len {
            let b = i * 4;
            centroids.push(f32::from_le_bytes(meta_buf[b..b + 4].try_into().unwrap()));
        }

        let offsets_rel = layout.offsets_off - meta_start;
        let mut offsets = Vec::with_capacity(lists + 1);
        for i in 0..=lists {
            let b = offsets_rel + i * 4;
            offsets.push(u32::from_le_bytes(meta_buf[b..b + 4].try_into().unwrap()));
        }

        Ok(Self {
            ivf_header,
            rescore_header,
            backend: IndexBackend::Remote(RemoteIndex {
                remote: ctx.clone(),
                namespace: ns,
                ivf_key,
                rescore_key,
                idmap_key,
                spans_key,
                ivf_bytes,
                rescore_bytes,
                idmap_bytes,
                spans_bytes,
                centroids,
                offsets,
                doc_ids_off: layout.doc_ids_off as u64,
                scales_off: layout.scales_off as u64,
                codes_off: layout.codes_off as u64,
                rescore_off: rescore_off as u64,
                idmap_off: idmap_off as u64,
                spans_off,
            }),
        })
    }

    pub fn stats(&self) -> IndexStats {
        let (ivf_bytes, rescore_bytes, idmap_bytes, storage_mode, has_spans) = match &self.backend {
            IndexBackend::Local(local) => (
                local.ivf_mmap.len() as u64,
                local.rescore_mmap.len() as u64,
                local.idmap_mmap.len() as u64,
                "local".to_string(),
                local.spans_mmap.is_some(),
            ),
            IndexBackend::Remote(rem) => (
                rem.ivf_bytes,
                rem.rescore_bytes,
                rem.idmap_bytes,
                "remote".to_string(),
                rem.spans_key.is_some(),
            ),
        };
        IndexStats {
            model: self.ivf_header.model.clone(),
            dimensions: self.ivf_header.dimensions,
            count: self.ivf_header.count,
            lists: self.ivf_header.lists,
            quant: self.rescore_header.quant,
            ivf_bytes,
            rescore_bytes,
            idmap_bytes,
            built_at: self.ivf_header.built_at.clone(),
            storage_mode,
            has_spans: has_spans.then_some(true),
        }
    }

    /// Lower-bound binary search `idmap.bin` to find a document's primary slot (chunk 0) for `/v1/similar`.
    pub fn find_slot(&self, doc_id: u64) -> io::Result<Option<usize>> {
        let count = self.ivf_header.count;
        if count == 0 {
            return Ok(None);
        }
        match &self.backend {
            IndexBackend::Local(local) => {
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let base = local.idmap_off + mid * 12;
                    let mid_id = u64::from_le_bytes(
                        local.idmap_mmap[base..base + 8].try_into().unwrap(),
                    );
                    if mid_id < doc_id {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < count {
                    let base = local.idmap_off + lo * 12;
                    let found_id = u64::from_le_bytes(
                        local.idmap_mmap[base..base + 8].try_into().unwrap(),
                    );
                    if found_id == doc_id {
                        let slot = u32::from_le_bytes(
                            local.idmap_mmap[base + 8..base + 12].try_into().unwrap(),
                        );
                        return Ok(Some(slot as usize));
                    }
                }
                Ok(None)
            }
            IndexBackend::Remote(rem) => {
                let mut page_memo: HashMap<u64, Vec<u8>> = HashMap::new();
                let mut lo = 0usize;
                let mut hi = count;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let byte_off = rem.idmap_off + (mid as u64) * 12;
                    let rec = read_remote_slice_memo(
                        &rem.remote,
                        &rem.namespace,
                        "idm",
                        &rem.idmap_key,
                        rem.idmap_bytes,
                        byte_off,
                        12,
                        &mut page_memo,
                    )?;
                    let mid_id = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                    if mid_id < doc_id {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < count {
                    let byte_off = rem.idmap_off + (lo as u64) * 12;
                    let rec = read_remote_slice_memo(
                        &rem.remote,
                        &rem.namespace,
                        "idm",
                        &rem.idmap_key,
                        rem.idmap_bytes,
                        byte_off,
                        12,
                        &mut page_memo,
                    )?;
                    let found_id = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                    if found_id == doc_id {
                        let slot = u32::from_le_bytes(rec[8..12].try_into().unwrap());
                        return Ok(Some(slot as usize));
                    }
                }
                Ok(None)
            }
        }
    }

    /// Search for the top `limit` nearest neighbours to `raw_query`.
    pub fn search(
        &self,
        raw_query: &[f32],
        limit: usize,
        probes: usize,
        rescore_k: usize,
        exclude_doc_id: Option<u64>,
    ) -> io::Result<Vec<SearchHit>> {
        let dims = self.ivf_header.dimensions;
        if raw_query.len() != dims {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected {} dimensions, got {}", dims, raw_query.len()),
            ));
        }
        if limit == 0 || self.ivf_header.count == 0 {
            return Ok(Vec::new());
        }

        let mut scratch = ScratchGuard::take();
        let query_sum = normalize_query_into(raw_query, &mut scratch.query)?;

        match &self.backend {
            IndexBackend::Local(local) => self.search_local(
                local,
                &mut scratch,
                query_sum,
                limit,
                probes,
                rescore_k,
                exclude_doc_id,
            ),
            IndexBackend::Remote(rem) => self.search_remote(
                rem,
                &mut scratch,
                query_sum,
                limit,
                probes,
                rescore_k,
                exclude_doc_id,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_local(
        &self,
        local: &LocalMmap,
        scratch: &mut SearchScratch,
        query_sum: f32,
        limit: usize,
        probes: usize,
        rescore_k: usize,
        exclude_doc_id: Option<u64>,
    ) -> io::Result<Vec<SearchHit>> {
        let dims = self.ivf_header.dimensions;
        let lists = self.ivf_header.lists;
        let query = scratch.query.as_slice();
        // SAFETY: centroids_off is 8-byte aligned and bounds-checked at open.
        let centroids_f32: &[f32] = unsafe {
            std::slice::from_raw_parts(
                local.ivf_mmap.as_ptr().add(local.centroids_off) as *const f32,
                lists * dims,
            )
        };
        select_probe_lists_into(
            centroids_f32,
            lists,
            dims,
            query,
            probes,
            &mut scratch.list_scores,
        );

        let code_bytes = self.ivf_header.code_bytes;
        build_code_lut_into(query, dims, code_bytes, &mut scratch.lut);

        let rescore_cap = rescore_k.max(limit + usize::from(exclude_doc_id.is_some()));
        scratch.heap.clear();
        if scratch.heap.capacity() < rescore_cap + 1 {
            let need = (rescore_cap + 1) - scratch.heap.capacity();
            scratch.heap.reserve(need);
        }
        let codes = &local.ivf_mmap[local.codes_off..];
        let scales = &local.ivf_mmap[local.scales_off..];

        for &(base_score, list) in &scratch.list_scores {
            let start = local.list_offset(list);
            let end = local.list_offset(list + 1);
            if start >= end {
                continue;
            }
            let list_scales = &scales[start * 4..end * 4];
            let list_codes = &codes[start * code_bytes..end * code_bytes];
            scan_list_codes(
                base_score,
                start,
                end - start,
                code_bytes,
                &scratch.lut,
                list_scales,
                list_codes,
                rescore_cap,
                &mut scratch.heap,
            );
        }

        scratch.slots.clear();
        scratch.slots.extend(scratch.heap.drain().map(|e| e.slot));
        scratch.slots.sort_unstable();

        let quant = self.rescore_header.quant;
        let stride = self.rescore_header.stride;

        #[cfg(unix)]
        if scratch.slots.len() > 1 {
            let mut last_page = usize::MAX;
            for &slot in &scratch.slots {
                let off = local.rescore_off + (slot as usize) * stride;
                let end_page = (off + stride - 1) >> 12;
                if end_page != last_page {
                    last_page = end_page;
                    let _ = local.rescore_mmap.advise_range(Advice::WillNeed, off, stride);
                }
            }
        }

        if let Some(spans_mmap) = &local.spans_mmap {
            let mut scored: Vec<(usize, u64, f32)> = Vec::with_capacity(scratch.slots.len());
            for &slot_u32 in &scratch.slots {
                let slot = slot_u32 as usize;
                let doc_id = local.doc_id_at(slot);
                if exclude_doc_id == Some(doc_id) {
                    continue;
                }
                let rec = local.rescore_record(slot, stride);
                let exact = dot_quantized(query, query_sum, rec, quant);
                scored.push((slot, doc_id, exact));
            }
            scored.sort_unstable_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut seen = HashSet::with_capacity(limit);
            let mut out = Vec::with_capacity(limit);
            for (slot, doc_id, score) in scored {
                if !seen.insert(doc_id) {
                    continue;
                }
                let base = local.spans_off + slot * SPAN_STRIDE;
                let sp = SpanRecord::from_le_bytes(&spans_mmap[base..base + SPAN_STRIDE]);
                out.push(SearchHit {
                    doc_id,
                    score,
                    chunk_index: Some(sp.chunk_index),
                    byte_start: Some(sp.byte_start),
                    byte_end: Some(sp.byte_end),
                    char_start: Some(sp.char_start),
                    char_end: Some(sp.char_end),
                });
                if out.len() >= limit {
                    break;
                }
            }
            return Ok(out);
        }

        let mut rescored: Vec<SearchHit> = Vec::with_capacity(scratch.slots.len());
        for &slot_u32 in &scratch.slots {
            let slot = slot_u32 as usize;
            let doc_id = local.doc_id_at(slot);
            if exclude_doc_id == Some(doc_id) {
                continue;
            }
            let rec = local.rescore_record(slot, stride);
            let exact = dot_quantized(query, query_sum, rec, quant);
            rescored.push(SearchHit {
                doc_id,
                score: exact,
                chunk_index: None,
                byte_start: None,
                byte_end: None,
                char_start: None,
                char_end: None,
            });
        }
        finalize_hits(rescored, limit)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_remote(
        &self,
        rem: &RemoteIndex,
        scratch: &mut SearchScratch,
        query_sum: f32,
        limit: usize,
        probes: usize,
        rescore_k: usize,
        exclude_doc_id: Option<u64>,
    ) -> io::Result<Vec<SearchHit>> {
        let dims = self.ivf_header.dimensions;
        let lists = self.ivf_header.lists;
        let query = scratch.query.as_slice();
        select_probe_lists_into(
            &rem.centroids,
            lists,
            dims,
            query,
            probes,
            &mut scratch.list_scores,
        );

        let code_bytes = self.ivf_header.code_bytes;
        build_code_lut_into(query, dims, code_bytes, &mut scratch.lut);

        let non_empty: Vec<(f32, usize, usize, usize)> = scratch
            .list_scores
            .iter()
            .filter_map(|&(base_score, list)| {
                let start = rem.offsets[list] as usize;
                let end = rem.offsets[list + 1] as usize;
                (start < end).then_some((base_score, list, start, end))
            })
            .collect();

        // Fetch all probed IVF lists (scales + binary codes) in parallel via cache.
        let fetched_lists: Vec<(f32, usize, usize, Vec<u8>)> = rem.remote.io_pool.install(|| {
            non_empty
                .par_iter()
                .map(|&(base_score, list, start, end)| {
                    let blob = fetch_remote_list_blob(rem, list, start, end, code_bytes)?;
                    Ok((base_score, start, end - start, blob))
                })
                .collect::<io::Result<Vec<_>>>()
        })?;

        let rescore_cap = rescore_k.max(limit + usize::from(exclude_doc_id.is_some()));
        scratch.heap.clear();
        if scratch.heap.capacity() < rescore_cap + 1 {
            let need = (rescore_cap + 1) - scratch.heap.capacity();
            scratch.heap.reserve(need);
        }
        for (base_score, start, n, blob) in &fetched_lists {
            let scales_len = n * 4;
            let codes_len = n * code_bytes;
            if blob.len() < scales_len + codes_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated cached IVF list blob",
                ));
            }
            scan_list_codes(
                *base_score,
                *start,
                *n,
                code_bytes,
                &scratch.lut,
                &blob[0..scales_len],
                &blob[scales_len..scales_len + codes_len],
                rescore_cap,
                &mut scratch.heap,
            );
        }

        scratch.slots.clear();
        scratch.slots.extend(scratch.heap.drain().map(|e| e.slot));
        if scratch.slots.is_empty() {
            return Ok(Vec::new());
        }
        scratch.slots.sort_unstable();

        let stride = self.rescore_header.stride;
        let quant = self.rescore_header.quant;
        let rescore_ranges: Vec<(u64, usize)> = scratch
            .slots
            .iter()
            .map(|&slot| (rem.rescore_off + (slot as u64) * (stride as u64), stride))
            .collect();

        if let Some(spans_key) = &rem.spans_key {
            // Spanned indexes can have multiple chunks per doc_id, so fetch doc_ids
            // and rescore vectors concurrently to halve remote round-trips.
            let doc_id_ranges: Vec<(u64, usize)> = scratch
                .slots
                .iter()
                .map(|&slot| (rem.doc_ids_off + (slot as u64) * 8, 8))
                .collect();
            let (doc_id_res, rescore_res) = rem.remote.io_pool.install(|| {
                rayon::join(
                    || {
                        fetch_paged_slices(
                            &rem.remote,
                            &rem.namespace,
                            "ivf",
                            &rem.ivf_key,
                            rem.ivf_bytes,
                            &doc_id_ranges,
                        )
                    },
                    || {
                        fetch_paged_slices(
                            &rem.remote,
                            &rem.namespace,
                            "rsc",
                            &rem.rescore_key,
                            rem.rescore_bytes,
                            &rescore_ranges,
                        )
                    },
                )
            });
            let doc_id_bytes = doc_id_res?;
            let rescore_bytes = rescore_res?;

            let mut scored: Vec<(u32, u64, f32)> = Vec::with_capacity(scratch.slots.len());
            for (idx, &slot) in scratch.slots.iter().enumerate() {
                let doc_id = u64::from_le_bytes(doc_id_bytes[idx][0..8].try_into().unwrap());
                if exclude_doc_id == Some(doc_id) {
                    continue;
                }
                let exact = dot_quantized(query, query_sum, &rescore_bytes[idx], quant);
                scored.push((slot, doc_id, exact));
            }
            if scored.is_empty() {
                return Ok(Vec::new());
            }
            scored.sort_unstable_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut seen = HashSet::with_capacity(limit);
            let mut winners: Vec<(u32, u64, f32)> = Vec::with_capacity(limit);
            for (slot, doc_id, score) in scored {
                if !seen.insert(doc_id) {
                    continue;
                }
                winners.push((slot, doc_id, score));
                if winners.len() >= limit {
                    break;
                }
            }
            let span_ranges: Vec<(u64, usize)> = winners
                .iter()
                .map(|&(slot, _, _)| {
                    (
                        rem.spans_off + (slot as u64) * (SPAN_STRIDE as u64),
                        SPAN_STRIDE,
                    )
                })
                .collect();
            let span_bytes = fetch_paged_slices(
                &rem.remote,
                &rem.namespace,
                "spn",
                spans_key,
                rem.spans_bytes,
                &span_ranges,
            )?;
            let mut out = Vec::with_capacity(winners.len());
            for (idx, &(_, doc_id, score)) in winners.iter().enumerate() {
                let sp = SpanRecord::from_le_bytes(&span_bytes[idx]);
                out.push(SearchHit {
                    doc_id,
                    score,
                    chunk_index: Some(sp.chunk_index),
                    byte_start: Some(sp.byte_start),
                    byte_end: Some(sp.byte_end),
                    char_start: Some(sp.char_start),
                    char_end: Some(sp.char_end),
                });
            }
            return Ok(out);
        }

        // Spanless index: every slot has a unique doc_id, so rescore first and fetch
        // doc_ids ONLY for the winning shortlist (including score ties for exact parity).
        let rescore_bytes = fetch_paged_slices(
            &rem.remote,
            &rem.namespace,
            "rsc",
            &rem.rescore_key,
            rem.rescore_bytes,
            &rescore_ranges,
        )?;
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(scratch.slots.len());
        for (idx, &slot) in scratch.slots.iter().enumerate() {
            let exact = dot_quantized(query, query_sum, &rescore_bytes[idx], quant);
            scored.push((slot, exact));
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let needed = limit + usize::from(exclude_doc_id.is_some());
        if scored.len() > needed {
            let cutoff_bits = scored[needed - 1].1.to_bits();
            let mut keep = needed;
            while keep < scored.len() && scored[keep].1.to_bits() == cutoff_bits {
                keep += 1;
            }
            scored.truncate(keep);
        }

        let doc_id_ranges: Vec<(u64, usize)> = scored
            .iter()
            .map(|&(slot, _)| (rem.doc_ids_off + (slot as u64) * 8, 8))
            .collect();
        let doc_id_bytes = fetch_paged_slices(
            &rem.remote,
            &rem.namespace,
            "ivf",
            &rem.ivf_key,
            rem.ivf_bytes,
            &doc_id_ranges,
        )?;

        let mut rescored: Vec<SearchHit> = Vec::with_capacity(scored.len());
        for (idx, &(_, score)) in scored.iter().enumerate() {
            let doc_id = u64::from_le_bytes(doc_id_bytes[idx][0..8].try_into().unwrap());
            if exclude_doc_id == Some(doc_id) {
                continue;
            }
            rescored.push(SearchHit {
                doc_id,
                score,
                chunk_index: None,
                byte_start: None,
                byte_end: None,
                char_start: None,
                char_end: None,
            });
        }
        finalize_hits(rescored, limit)
    }

    /// Nearest neighbours of an already-indexed document, using its stored quantized vector.
    pub fn similar(
        &self,
        doc_id: u64,
        limit: usize,
        probes: usize,
        rescore_k: usize,
    ) -> io::Result<Option<Vec<SearchHit>>> {
        let Some(slot) = self.find_slot(doc_id)? else {
            return Ok(None);
        };
        let stride = self.rescore_header.stride;
        let query = match &self.backend {
            IndexBackend::Local(local) => dequantize_unit(
                local.rescore_record(slot, stride),
                self.ivf_header.dimensions,
                self.rescore_header.quant,
            ),
            IndexBackend::Remote(rem) => {
                let offset = rem.rescore_off + (slot as u64) * (stride as u64);
                let slices = fetch_paged_slices(
                    &rem.remote,
                    &rem.namespace,
                    "rsc",
                    &rem.rescore_key,
                    rem.rescore_bytes,
                    &[(offset, stride)],
                )?;
                dequantize_unit(
                    &slices[0],
                    self.ivf_header.dimensions,
                    self.rescore_header.quant,
                )
            }
        };
        let hits = self.search(&query, limit, probes, rescore_k, Some(doc_id))?;
        Ok(Some(hits))
    }
}

impl LocalMmap {
    #[inline]
    fn list_offset(&self, list: usize) -> usize {
        let base = self.offsets_off + list * 4;
        u32::from_le_bytes(self.ivf_mmap[base..base + 4].try_into().unwrap()) as usize
    }

    #[inline]
    fn doc_id_at(&self, slot: usize) -> u64 {
        let base = self.doc_ids_off + slot * 8;
        u64::from_le_bytes(self.ivf_mmap[base..base + 8].try_into().unwrap())
    }

    #[inline]
    fn rescore_record(&self, slot: usize, stride: usize) -> &[u8] {
        let base = self.rescore_off + slot * stride;
        &self.rescore_mmap[base..base + stride]
    }
}

struct IvfLayout {
    centroids_off: usize,
    offsets_off: usize,
    doc_ids_off: usize,
    scales_off: usize,
    codes_off: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_and_layout(
    ivf_header: &IvfHeader,
    rescore_header: &RescoreHeader,
    idmap_header: &IdMapHeader,
    at: usize,
    rescore_off: usize,
    idmap_off: usize,
    ivf_len: u64,
    rescore_len: u64,
    idmap_len: u64,
) -> io::Result<IvfLayout> {
    if ivf_header.count != rescore_header.count
        || ivf_header.count != idmap_header.count
        || ivf_header.dimensions != rescore_header.dimensions
        || ivf_header.model != rescore_header.model
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ivf, rescore, and idmap headers disagree",
        ));
    }
    if ivf_header.dimensions == 0
        || ivf_header.dimensions > MAX_DIMENSIONS
        || ivf_header.lists == 0
        || ivf_header.lists > MAX_LISTS
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "index dimensions or lists out of bounds",
        ));
    }

    let dims = ivf_header.dimensions;
    let count = ivf_header.count;
    let lists = ivf_header.lists;
    let code_bytes = ivf_header.code_bytes;

    let mut cur = align8(at + ivf_header.top_clusters * dims * 4);
    let centroids_off = cur;
    cur = align8(cur + lists * dims * 4);
    let offsets_off = cur;
    cur = align8(cur + (lists + 1) * 4);
    let doc_ids_off = cur;
    cur = align8(cur + count * 8);
    let scales_off = cur;
    cur = align8(cur + count * 4);
    let codes_off = cur;
    let ivf_end = align8(codes_off + count * code_bytes);

    if (ivf_end as u64) > ivf_len
        || (rescore_off + count * rescore_header.stride) as u64 > rescore_len
        || (idmap_off + count * 12) as u64 > idmap_len
    {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated index file",
        ));
    }

    Ok(IvfLayout {
        centroids_off,
        offsets_off,
        doc_ids_off,
        scales_off,
        codes_off,
    })
}

fn normalize_query_into(raw_query: &[f32], out: &mut Vec<f32>) -> io::Result<f32> {
    let norm_sq = dot_f32(raw_query, raw_query);
    let norm = norm_sq.sqrt();
    if !(norm > 1e-12 && norm.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "zero or non-finite query vector",
        ));
    }
    let inv = 1.0 / norm;
    out.clear();
    out.reserve(raw_query.len().saturating_sub(out.capacity()));
    let mut sum = 0.0f32;
    for &x in raw_query {
        let v = x * inv;
        sum += v;
        out.push(v);
    }
    Ok(sum)
}

fn select_probe_lists_into(
    centroids: &[f32],
    lists: usize,
    dims: usize,
    query: &[f32],
    probes: usize,
    list_scores: &mut Vec<(f32, usize)>,
) {
    let probes = probes.clamp(1, lists);
    list_scores.clear();
    if list_scores.capacity() < lists {
        list_scores.reserve(lists - list_scores.capacity());
    }
    for l in 0..lists {
        let score = dot_f32(&centroids[l * dims..(l + 1) * dims], query);
        list_scores.push((score, l));
    }
    if probes < lists {
        list_scores.select_nth_unstable_by(probes - 1, |a, b| b.0.total_cmp(&a.0));
        list_scores.truncate(probes);
    }
}

/// Build an L1d-resident 4-bit nibble lookup table (`code_bytes * 32` floats = 6 KiB @ 384 dims)
/// for fast asymmetric binary residual scoring.
fn build_code_lut_into(query: &[f32], dims: usize, code_bytes: usize, table: &mut Vec<f32>) {
    table.clear();
    table.resize(code_bytes * 32, 0.0f32);
    for byte in 0..code_bytes {
        let base = byte * 32;
        let first = byte * 8;
        let width = (dims - first).min(8);

        let lo_w = width.min(4);
        let mut lo_neg = 0.0f32;
        for bit in 0..lo_w {
            lo_neg -= query[first + bit];
        }
        table[base] = lo_neg;
        for val in 1usize..16 {
            let lsb = val.trailing_zeros() as usize;
            let prev = val & (val - 1);
            table[base + val] = table[base + prev]
                + if lsb < lo_w {
                    2.0 * query[first + lsb]
                } else {
                    0.0
                };
        }

        let hi_base = base + 16;
        let hi_w = width.saturating_sub(4);
        let mut hi_neg = 0.0f32;
        for bit in 0..hi_w {
            hi_neg -= query[first + 4 + bit];
        }
        table[hi_base] = hi_neg;
        for val in 1usize..16 {
            let lsb = val.trailing_zeros() as usize;
            let prev = val & (val - 1);
            table[hi_base + val] = table[hi_base + prev]
                + if lsb < hi_w {
                    2.0 * query[first + 4 + lsb]
                } else {
                    0.0
                };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_list_codes(
    base_score: f32,
    start: usize,
    n: usize,
    code_bytes: usize,
    table: &[f32],
    scales_bytes: &[u8],
    codes_bytes: &[u8],
    rescore_cap: usize,
    heap: &mut BinaryHeap<MinEntry>,
) {
    assert!(scales_bytes.len() >= n * 4);
    assert!(codes_bytes.len() >= n * code_bytes);
    assert!(table.len() >= code_bytes * 32);

    let mut threshold = if heap.len() >= rescore_cap {
        heap.peek().map_or(f32::NEG_INFINITY, |e| e.score)
    } else {
        f32::NEG_INFINITY
    };

    for rel in 0..n {
        let code_slice = &codes_bytes[rel * code_bytes..(rel + 1) * code_bytes];
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        let mut e2 = 0.0f32;
        let mut e3 = 0.0f32;
        let mut b = 0usize;
        while b + 1 < code_bytes {
            let byte0 = code_slice[b] as usize;
            let byte1 = code_slice[b + 1] as usize;
            let t = &table[b * 32..b * 32 + 64];
            e0 += t[byte0 & 0x0f];
            e1 += t[16 + (byte0 >> 4)];
            e2 += t[32 + (byte1 & 0x0f)];
            e3 += t[48 + (byte1 >> 4)];
            b += 2;
        }
        if b < code_bytes {
            let byte0 = code_slice[b] as usize;
            let t = &table[b * 32..b * 32 + 32];
            e0 += t[byte0 & 0x0f];
            e1 += t[16 + (byte0 >> 4)];
        }
        let est = (e0 + e1) + (e2 + e3);
        let s_off = rel * 4;
        let scale = f32::from_le_bytes([
            scales_bytes[s_off],
            scales_bytes[s_off + 1],
            scales_bytes[s_off + 2],
            scales_bytes[s_off + 3],
        ]);
        let score = base_score + scale * est;
        if heap.len() < rescore_cap {
            heap.push(MinEntry {
                score,
                slot: (start + rel) as u32,
            });
            if heap.len() == rescore_cap {
                threshold = heap.peek().unwrap().score;
            }
        } else if score > threshold {
            if let Some(mut worst) = heap.peek_mut() {
                *worst = MinEntry {
                    score,
                    slot: (start + rel) as u32,
                };
            }
            threshold = heap.peek().unwrap().score;
        }
    }
}

fn finalize_hits(mut rescored: Vec<SearchHit>, limit: usize) -> io::Result<Vec<SearchHit>> {
    rescored.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    rescored.truncate(limit);
    Ok(rescored)
}

fn derive_namespace(sha256: &str) -> String {
    let clean: String = sha256
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(16)
        .collect();
    if clean.is_empty() {
        "default".to_string()
    } else {
        clean
    }
}

fn fetch_cached_slice(
    ctx: &RemoteContext,
    namespace: &str,
    cache_key: &str,
    r2_key: &str,
    start: u64,
    end_inclusive: u64,
) -> io::Result<Vec<u8>> {
    ctx.cache
        .get_or_fetch(namespace, cache_key, || ctx.r2.get_range(r2_key, start, end_inclusive))
}

fn fetch_remote_list_blob(
    rem: &RemoteIndex,
    list: usize,
    start: usize,
    end: usize,
    code_bytes: usize,
) -> io::Result<Vec<u8>> {
    let key = format!("list_{}", list);
    rem.remote.cache.get_or_fetch(&rem.namespace, &key, || {
        let s_start = rem.scales_off + (start as u64) * 4;
        let s_end = rem.scales_off + (end as u64) * 4 - 1;
        let c_start = rem.codes_off + (start as u64) * (code_bytes as u64);
        let c_end = rem.codes_off + (end as u64) * (code_bytes as u64) - 1;
        let (scales_res, codes_res) = rayon::join(
            || rem.remote.r2.get_range(&rem.ivf_key, s_start, s_end),
            || rem.remote.r2.get_range(&rem.ivf_key, c_start, c_end),
        );
        let mut combined = scales_res?;
        combined.extend_from_slice(&codes_res?);
        Ok(combined)
    })
}

fn fetch_paged_slices(
    ctx: &RemoteContext,
    namespace: &str,
    file_tag: &str,
    r2_key: &str,
    file_len: u64,
    ranges: &[(u64, usize)],
) -> io::Result<Vec<Vec<u8>>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let mut pages: Vec<u64> = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        if len == 0 {
            continue;
        }
        let end_off = off + (len as u64) - 1;
        if end_off >= file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "remote slice offset beyond file length",
            ));
        }
        let p0 = off / REMOTE_PAGE_BYTES;
        let p1 = end_off / REMOTE_PAGE_BYTES;
        for p in p0..=p1 {
            pages.push(p);
        }
    }
    pages.sort_unstable();
    pages.dedup();

    let fetched: Vec<(u64, Vec<u8>)> = ctx.io_pool.install(|| {
        pages
            .par_iter()
            .map(|&p| {
                let p_start = p * REMOTE_PAGE_BYTES;
                let p_end = ((p + 1) * REMOTE_PAGE_BYTES - 1).min(file_len - 1);
                let data = ctx.cache.get_or_fetch(
                    namespace,
                    &format!("{}_p{}", file_tag, p),
                    || ctx.r2.get_range(r2_key, p_start, p_end),
                )?;
                Ok((p, data))
            })
            .collect::<io::Result<Vec<_>>>()
    })?;

    let mut page_map: HashMap<u64, Vec<u8>> = HashMap::with_capacity(fetched.len());
    for (p, bytes) in fetched {
        page_map.insert(p, bytes);
    }

    let mut out = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        if len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut buf = Vec::with_capacity(len);
        let mut cur = off;
        let mut rem_bytes = len;
        while rem_bytes > 0 {
            let p = cur / REMOTE_PAGE_BYTES;
            let in_page = (cur % REMOTE_PAGE_BYTES) as usize;
            let page_bytes = page_map.get(&p).ok_or_else(|| {
                io::Error::other(format!("missing fetched page {}", p))
            })?;
            let avail = page_bytes.len().saturating_sub(in_page);
            let take = rem_bytes.min(avail);
            if take == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated cached page slice",
                ));
            }
            buf.extend_from_slice(&page_bytes[in_page..in_page + take]);
            cur += take as u64;
            rem_bytes -= take;
        }
        out.push(buf);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn read_remote_slice_memo(
    ctx: &RemoteContext,
    namespace: &str,
    file_tag: &str,
    r2_key: &str,
    file_len: u64,
    off: u64,
    len: usize,
    page_memo: &mut HashMap<u64, Vec<u8>>,
) -> io::Result<Vec<u8>> {
    let end_off = off + (len as u64) - 1;
    if end_off >= file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "remote idmap offset beyond file length",
        ));
    }
    let mut out = Vec::with_capacity(len);
    let mut cur = off;
    let mut rem_bytes = len;
    while rem_bytes > 0 {
        let p = cur / REMOTE_PAGE_BYTES;
        if let std::collections::hash_map::Entry::Vacant(e) = page_memo.entry(p) {
            let p_start = p * REMOTE_PAGE_BYTES;
            let p_end = ((p + 1) * REMOTE_PAGE_BYTES - 1).min(file_len - 1);
            let bytes = ctx.cache.get_or_fetch(
                namespace,
                &format!("{}_p{}", file_tag, p),
                || ctx.r2.get_range(r2_key, p_start, p_end),
            )?;
            e.insert(bytes);
        }
        let page_bytes = &page_memo[&p];
        let in_page = (cur % REMOTE_PAGE_BYTES) as usize;
        let avail = page_bytes.len().saturating_sub(in_page);
        let take = rem_bytes.min(avail);
        if take == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated idmap page",
            ));
        }
        out.extend_from_slice(&page_bytes[in_page..in_page + take]);
        cur += take as u64;
        rem_bytes -= take;
    }
    Ok(out)
}
