//! Bounded NVMe disk LRU cache for remote R2 byte ranges and IVF lists.
//!
//! Files live under `<root>/<namespace>/<2-hex-shard>/<key>` so even tens of
//! thousands of cached list blocks spread evenly across 256 subdirectories.
//! The mutex protects only in-memory index metadata; network `fetcher()` calls
//! and disk reads run outside the lock so concurrent queries never block.

use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct CacheStats {
    pub enabled: bool,
    pub max_bytes: u64,
    pub used_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct CacheEntry {
    path: PathBuf,
    size: u64,
    last_used: u64,
}

struct LruState {
    entries: HashMap<String, CacheEntry>,
    lru_order: BTreeSet<(u64, String)>,
    total_bytes: u64,
    clock: u64,
}

pub struct DiskLruCache {
    root: PathBuf,
    max_bytes: u64,
    state: Mutex<LruState>,
    created_dirs: RwLock<HashSet<PathBuf>>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    tmp_seq: AtomicU64,
}

impl DiskLruCache {
    pub fn open(root: impl AsRef<Path>, max_bytes: u64) -> io::Result<Self> {
        let root_path = root.as_ref().to_path_buf();
        if max_bytes > 0 {
            fs::create_dir_all(&root_path)?;
        }

        let mut entries: HashMap<String, CacheEntry> = HashMap::new();
        let mut created_dirs: HashSet<PathBuf> = HashSet::new();
        let mut total_bytes: u64 = 0;
        let mut max_clock: u64 = 0;

        if max_bytes > 0 && root_path.exists() {
            scan_existing_entries(
                &root_path,
                &mut entries,
                &mut created_dirs,
                &mut total_bytes,
                &mut max_clock,
            )?;
        }

        let lru_order: BTreeSet<(u64, String)> = entries
            .iter()
            .map(|(k, e)| (e.last_used, k.clone()))
            .collect();

        let mut state = LruState {
            entries,
            lru_order,
            total_bytes,
            clock: max_clock.saturating_add(1),
        };
        let evicted_paths = evict_to_budget(&mut state, max_bytes, None);
        let initial_evictions = evicted_paths.len() as u64;
        for path in evicted_paths {
            let _ = fs::remove_file(&path);
        }

        Ok(Self {
            root: root_path,
            max_bytes,
            state: Mutex::new(state),
            created_dirs: RwLock::new(created_dirs),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(initial_evictions),
            tmp_seq: AtomicU64::new(1),
        })
    }

    pub fn stats(&self) -> CacheStats {
        let guard = self.state.lock().unwrap();
        CacheStats {
            enabled: self.max_bytes > 0,
            max_bytes: self.max_bytes,
            used_bytes: guard.total_bytes,
            entries: guard.entries.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }

    pub fn get_or_fetch<F>(&self, namespace: &str, key: &str, fetcher: F) -> io::Result<Vec<u8>>
    where
        F: FnOnce() -> io::Result<Vec<u8>>,
    {
        let safe_ns = sanitize_component(namespace)?;
        let safe_key = sanitize_component(key)?;
        if self.max_bytes == 0 {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return fetcher();
        }

        let mut full_key = String::with_capacity(safe_ns.len() + 1 + safe_key.len());
        full_key.push_str(safe_ns);
        full_key.push('/');
        full_key.push_str(safe_key);

        // Fast hit path: check in-memory LRU, bump clock, release lock BEFORE disk read.
        let cached_path = {
            let mut guard = self.state.lock().unwrap();
            let next_tick = guard.clock + 1;
            if let Some(entry) = guard.entries.get_mut(&full_key) {
                let old_tick = entry.last_used;
                entry.last_used = next_tick;
                let path = entry.path.clone();
                guard.clock = next_tick;
                guard.lru_order.remove(&(old_tick, full_key.clone()));
                guard.lru_order.insert((next_tick, full_key.clone()));
                Some(path)
            } else {
                None
            }
        };

        if let Some(path) = cached_path {
            match fs::read(&path) {
                Ok(bytes) => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(bytes);
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    // Evicted between unlocking and fs::read; clear stale entry if unchanged.
                    let mut guard = self.state.lock().unwrap();
                    let stale = guard
                        .entries
                        .get(&full_key)
                        .is_some_and(|e| e.path == path);
                    if stale {
                        if let Some(removed) = guard.entries.remove(&full_key) {
                            guard.lru_order.remove(&(removed.last_used, full_key.clone()));
                            guard.total_bytes = guard.total_bytes.saturating_sub(removed.size);
                        }
                    }
                }
                Err(err) => return Err(err),
            }
        }

        // Miss path: fetch without holding any lock!
        self.misses.fetch_add(1, Ordering::Relaxed);
        let data = fetcher()?;
        let data_len = data.len() as u64;
        if data_len > self.max_bytes {
            return Ok(data);
        }

        let shard = format!("{:02x}", fnv1a_byte(safe_key.as_bytes()));
        let dir = self.root.join(safe_ns).join(&shard);
        let dir_known = self
            .created_dirs
            .read()
            .map(|set| set.contains(&dir))
            .unwrap_or(false);
        if !dir_known {
            fs::create_dir_all(&dir)?;
            if let Ok(mut set) = self.created_dirs.write() {
                set.insert(dir.clone());
            }
        }

        let file_path = dir.join(safe_key);
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dir.join(format!("{}.{}.{}.tmp", safe_key, process::id(), seq));

        {
            let mut file = match File::create(&tmp_path) {
                Ok(f) => f,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir_all(&dir)?;
                    File::create(&tmp_path)?
                }
                Err(err) => return Err(err),
            };
            file.write_all(&data)?;
            file.flush()?;
        }

        if let Err(first_err) = fs::rename(&tmp_path, &file_path) {
            // Windows rename fails if the destination already exists.
            let _ = fs::remove_file(&file_path);
            if let Err(second_err) = fs::rename(&tmp_path, &file_path) {
                let _ = fs::remove_file(&tmp_path);
                let _ = first_err;
                return Err(second_err);
            }
        }

        let evicted_paths = {
            let mut guard = self.state.lock().unwrap();
            guard.clock += 1;
            let tick = guard.clock;
            if let Some(prev) = guard.entries.insert(
                full_key.clone(),
                CacheEntry {
                    path: file_path,
                    size: data_len,
                    last_used: tick,
                },
            ) {
                guard.lru_order.remove(&(prev.last_used, full_key.clone()));
                guard.total_bytes = guard.total_bytes.saturating_sub(prev.size);
            }
            guard.lru_order.insert((tick, full_key.clone()));
            guard.total_bytes += data_len;
            evict_to_budget(&mut guard, self.max_bytes, Some(&full_key))
        };
        let evicted = evicted_paths.len() as u64;
        for victim_path in evicted_paths {
            let _ = fs::remove_file(&victim_path);
        }
        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }

        Ok(data)
    }
}

fn evict_to_budget(state: &mut LruState, max_bytes: u64, keep_key: Option<&str>) -> Vec<PathBuf> {
    let mut evicted_paths = Vec::new();
    let mut skipped: Vec<(u64, String)> = Vec::new();
    while state.total_bytes > max_bytes {
        let Some(oldest) = state.lru_order.pop_first() else {
            break;
        };
        if keep_key == Some(oldest.1.as_str()) {
            skipped.push(oldest);
            continue;
        }
        if let Some(entry) = state.entries.remove(&oldest.1) {
            state.total_bytes = state.total_bytes.saturating_sub(entry.size);
            evicted_paths.push(entry.path);
        }
    }
    for item in skipped {
        state.lru_order.insert(item);
    }
    evicted_paths
}

fn scan_existing_entries(
    root: &Path,
    entries: &mut HashMap<String, CacheEntry>,
    created_dirs: &mut HashSet<PathBuf>,
    total_bytes: &mut u64,
    max_clock: &mut u64,
) -> io::Result<()> {
    for ns_dir in fs::read_dir(root)? {
        let ns_dir = ns_dir?;
        if !ns_dir.file_type()?.is_dir() {
            continue;
        }
        let ns_name = ns_dir.file_name().to_string_lossy().to_string();
        for shard_dir in fs::read_dir(ns_dir.path())? {
            let shard_dir = shard_dir?;
            if !shard_dir.file_type()?.is_dir() {
                continue;
            }
            let shard_path = shard_dir.path();
            created_dirs.insert(shard_path.clone());
            for item in fs::read_dir(&shard_path)? {
                let item = item?;
                let file_name = item.file_name().to_string_lossy().to_string();
                let item_path = item.path();
                if file_name.ends_with(".tmp") {
                    let _ = fs::remove_file(&item_path);
                    continue;
                }
                if !item.file_type()?.is_file() {
                    continue;
                }
                let meta = item.metadata()?;
                let size = meta.len();
                let mtime_micros = meta
                    .modified()
                    .unwrap_or(SystemTime::UNIX_EPOCH)
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                if mtime_micros > *max_clock {
                    *max_clock = mtime_micros;
                }
                let full_key = format!("{}/{}", ns_name, file_name);
                *total_bytes += size;
                entries.insert(
                    full_key,
                    CacheEntry {
                        path: item_path,
                        size,
                        last_used: mtime_micros,
                    },
                );
            }
        }
    }
    Ok(())
}

fn sanitize_component(raw: &str) -> io::Result<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid cache key component",
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("disallowed character in cache key '{}'", trimmed),
        ));
    }
    Ok(trimmed)
}

fn fnv1a_byte(bytes: &[u8]) -> u8 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in bytes {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    (hash & 0xff) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::sync::atomic::AtomicUsize;

    fn temp_cache_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        env::temp_dir().join(format!("vitna-vec-cache-{}-{}", tag, nanos))
    }

    #[test]
    fn cache_hits_avoid_refetch_and_lru_evicts_oldest() {
        let dir = temp_cache_dir("lru");
        // Budget 250 bytes: holds two 100-byte items, evicts oldest on the third.
        let cache = DiskLruCache::open(&dir, 250).unwrap();
        let calls = AtomicUsize::new(0);

        let a1 = cache
            .get_or_fetch("ns1", "block_a", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![1u8; 100])
            })
            .unwrap();
        assert_eq!(a1.len(), 100);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Hit on block_a does not invoke fetcher and keeps block_a younger than block_b.
        let b1 = cache
            .get_or_fetch("ns1", "block_b", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![2u8; 100])
            })
            .unwrap();
        assert_eq!(b1[0], 2);
        let a2 = cache
            .get_or_fetch("ns1", "block_a", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![99u8; 100])
            })
            .unwrap();
        assert_eq!(a2[0], 1);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Inserting block_c triggers eviction of block_b (oldest), preserving block_a.
        let c1 = cache
            .get_or_fetch("ns1", "block_c", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![3u8; 100])
            })
            .unwrap();
        assert_eq!(c1[0], 3);
        let st = cache.stats();
        assert!(st.used_bytes <= 250);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);

        // block_a must still be cached (hit).
        let a3 = cache
            .get_or_fetch("ns1", "block_a", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![99u8; 100])
            })
            .unwrap();
        assert_eq!(a3[0], 1);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // block_b was evicted so it must re-fetch.
        let b2 = cache
            .get_or_fetch("ns1", "block_b", || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![22u8; 100])
            })
            .unwrap();
        assert_eq!(b2[0], 22);
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        // Reopening cache directory hydrates existing files under budget.
        drop(cache);
        let reopened = DiskLruCache::open(&dir, 250).unwrap();
        assert!(reopened.stats().used_bytes <= 250);
        assert!(reopened.stats().entries >= 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
