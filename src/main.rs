mod cache;
mod format;
mod kmeans;
mod r2;
mod search;
mod server;

use crate::cache::DiskLruCache;
use crate::format::QuantMode;
use crate::kmeans::{build_index, BuildConfig};
use crate::r2::{R2Client, R2Config};
use crate::search::{RemoteContext, VecIndex};
use std::env;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("unix:{}", secs)
}

fn usage() -> ! {
    eprintln!(
        "Usage:
  vitna-vec build --input <shard-dir> --output <index-dir> --model <name> --dims <384> [--quant int8|sq4] [--lists N] [--sample N] [--iterations N]
  vitna-vec serve --listen 127.0.0.1:8798 --index research:/path/to/research [--index ...] [--threads 4] [--verify-hashes] [--cache-dir /var/lib/vitna-indexes/vec-cache] [--cache-gb 12]
  vitna-vec bench --index <index-dir> --queries <N> [--probes 64] [--rescore 400] [--cache-dir <dir>] [--cache-gb 12]"
    );
    process::exit(2);
}

fn build_remote_context(cache_dir: Option<PathBuf>, cache_gb: f64) -> Option<RemoteContext> {
    let r2_cfg = match R2Config::from_env() {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return None,
        Err(msg) => {
            eprintln!("vitna-vec: invalid R2 configuration: {}", msg);
            process::exit(1);
        }
    };
    let dir = cache_dir.unwrap_or_else(|| env::temp_dir().join("vitna-vec-cache"));
    let clamped_gb = if cache_gb.is_finite() && cache_gb > 0.0 {
        cache_gb
    } else {
        0.0
    };
    let max_bytes = (clamped_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let cache = match DiskLruCache::open(&dir, max_bytes) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("vitna-vec: failed to open disk cache {}: {}", dir.display(), e);
            process::exit(1);
        }
    };
    let client = Arc::new(R2Client::new(r2_cfg));
    match RemoteContext::new(client, cache) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("vitna-vec: failed to initialize remote context: {}", e);
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "-V" | "--version" | "version" => {
            println!("vitna-vec {}", env!("CARGO_PKG_VERSION"));
        }
        "-h" | "--help" | "help" => {
            println!(
                "Usage:
  vitna-vec build --input <shard-dir> --output <index-dir> --model <name> --dims <384> [--quant int8|sq4] [--lists N] [--sample N] [--iterations N]
  vitna-vec serve --listen 127.0.0.1:8798 --index research:/path/to/research [--index ...] [--threads 4] [--verify-hashes] [--cache-dir /var/lib/vitna-indexes/vec-cache] [--cache-gb 12]
  vitna-vec bench --index <index-dir> --queries <N> [--probes 64] [--rescore 400] [--cache-dir <dir>] [--cache-gb 12]"
            );
        }
        "build" => cmd_build(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        _ => usage(),
    }
}

fn cmd_build(args: &[String]) {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut model = "bge-small-en-v1.5".to_string();
    let mut dimensions: usize = 384;
    let mut quant = QuantMode::Int8;
    let mut lists_override: Option<usize> = None;
    let mut sample_size: usize = 200_000;
    let mut iterations: usize = 10;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args.get(i + 1).map(|s| s.as_str()).unwrap_or_else(|| usage());
        match key {
            "--input" => input = Some(PathBuf::from(val)),
            "--output" => output = Some(PathBuf::from(val)),
            "--model" => model = val.to_string(),
            "--dims" => dimensions = val.parse().unwrap_or_else(|_| usage()),
            "--quant" => {
                quant = match val {
                    "int8" => QuantMode::Int8,
                    "sq4" => QuantMode::Sq4,
                    _ => usage(),
                }
            }
            "--lists" => lists_override = Some(val.parse().unwrap_or_else(|_| usage())),
            "--sample" => sample_size = val.parse().unwrap_or_else(|_| usage()),
            "--iterations" => iterations = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
        i += 2;
    }

    let (Some(input_dir), Some(output_dir)) = (input, output) else {
        usage();
    };
    let t0 = Instant::now();
    let cfg = BuildConfig {
        model,
        dimensions,
        quant,
        lists_override,
        sample_size,
        iterations,
        built_at: iso_now(),
    };
    match build_index(&input_dir, &output_dir, &cfg) {
        Ok(manifest) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "manifest": manifest,
                    "elapsed_secs": t0.elapsed().as_secs_f64()
                }))
                .unwrap()
            );
        }
        Err(e) => {
            eprintln!("vitna-vec build failed: {}", e);
            process::exit(1);
        }
    }
}

fn cmd_serve(args: &[String]) {
    let mut listen = "127.0.0.1:8798".to_string();
    let mut indexes: Vec<(String, PathBuf)> = Vec::new();
    let mut threads: usize = 4;
    let mut verify_hashes = false;
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_gb: f64 = 12.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" => {
                listen = args.get(i + 1).cloned().unwrap_or_else(|| usage());
                i += 2;
            }
            "--index" => {
                let spec = args.get(i + 1).cloned().unwrap_or_else(|| usage());
                let Some((name, path)) = spec.split_once(':') else {
                    eprintln!("--index expects name:path");
                    process::exit(2);
                };
                indexes.push((name.to_string(), PathBuf::from(path)));
                i += 2;
            }
            "--threads" => {
                threads = args
                    .get(i + 1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                i += 2;
            }
            "--verify-hashes" => {
                verify_hashes = true;
                i += 1;
            }
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(args.get(i + 1).cloned().unwrap_or_else(|| usage())));
                i += 2;
            }
            "--cache-gb" => {
                cache_gb = args
                    .get(i + 1)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                i += 2;
            }
            _ => usage(),
        }
    }
    if indexes.is_empty() {
        usage();
    }
    let remote = build_remote_context(cache_dir, cache_gb);
    if let Err(e) = server::serve(&listen, indexes, threads, verify_hashes, remote) {
        eprintln!("vitna-vec serve failed: {}", e);
        process::exit(1);
    }
}

fn cmd_bench(args: &[String]) {
    let mut dir: Option<PathBuf> = None;
    let mut queries: usize = 200;
    let mut probes: usize = 64;
    let mut rescore: usize = 400;
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_gb: f64 = 12.0;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args.get(i + 1).map(|s| s.as_str()).unwrap_or_else(|| usage());
        match key {
            "--index" => dir = Some(PathBuf::from(val)),
            "--queries" => queries = val.parse().unwrap_or_else(|_| usage()),
            "--probes" => probes = val.parse().unwrap_or_else(|_| usage()),
            "--rescore" => rescore = val.parse().unwrap_or_else(|_| usage()),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val)),
            "--cache-gb" => cache_gb = val.parse().unwrap_or_else(|_| usage()),
            _ => usage(),
        }
        i += 2;
    }
    let Some(dir) = dir else { usage() };
    let remote = build_remote_context(cache_dir, cache_gb);
    let idx = VecIndex::open_with_remote(&dir, true, remote.as_ref()).expect("open index");
    let dims = idx.ivf_header.dimensions;
    let mut lats = Vec::with_capacity(queries);
    let mut seed = 123456789u32;
    let mut next_f = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    for _ in 0..queries {
        let q: Vec<f32> = (0..dims).map(|_| next_f()).collect();
        let t0 = Instant::now();
        let hits = idx.search(&q, 10, probes, rescore, None).expect("search");
        assert!(!hits.is_empty());
        lats.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    let p50 = lats[lats.len() / 2];
    let p95 = lats[(lats.len() * 95) / 100];
    let cache_stats = remote.as_ref().map(|r| r.cache.stats());
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "stats": idx.stats(),
            "queries": queries,
            "probes": probes,
            "rescore": rescore,
            "p50_ms": p50,
            "p95_ms": p95,
            "cache": cache_stats
        }))
        .unwrap()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmeans::dot_f32;
    use std::collections::HashSet;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::Path;

    fn make_clustered_vectors(n: usize, dims: usize, clusters: usize, seed_init: u32) -> Vec<Vec<f32>> {
        let mut s = seed_init;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let mut centers = Vec::with_capacity(clusters);
        for _ in 0..clusters {
            let mut v: Vec<f32> = (0..dims).map(|_| next()).collect();
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            centers.push(v);
        }
        // Realistic multi-scale cluster spread: tight top neighbours plus wider tail.
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let c = &centers[i % clusters];
            let spread = 0.02 + 0.004 * ((i / clusters) % 30) as f32;
            let mut v: Vec<f32> = c.iter().map(|&x| x + spread * next()).collect();
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            out.push(v);
        }
        out
    }

    fn write_f16_shard(dir: &Path, ids: &[u64], vecs: &[Vec<f32>]) {
        fs::create_dir_all(dir).unwrap();
        let mut id_f = File::create(dir.join("part-00000.ids")).unwrap();
        let mut v_f = File::create(dir.join("part-00000.f16")).unwrap();
        for &id in ids {
            id_f.write_all(&id.to_le_bytes()).unwrap();
        }
        for v in vecs {
            for &x in v {
                v_f.write_all(&half::f16::from_f32(x).to_le_bytes()).unwrap();
            }
        }
    }

    fn run_recall_test(quant: QuantMode, min_recall: f64) {
        let dims = 384;
        let n = 4_000;
        let vecs = make_clustered_vectors(n, dims, 40, 42);
        let ids: Vec<u64> = (0..n).map(|i| 1_000_000 + i as u64).collect();

        let base = env::temp_dir().join(format!(
            "vitna-vec-test-{:?}-{}",
            quant,
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        write_f16_shard(&in_dir, &ids, &vecs);

        let cfg = BuildConfig {
            model: "bge-small-en-v1.5".to_string(),
            dimensions: dims,
            quant,
            lists_override: Some(64),
            sample_size: 4_000,
            iterations: 8,
            built_at: "2026-11-20T00:00:00Z".to_string(),
        };
        let manifest = build_index(&in_dir, &out_dir, &cfg).expect("build");
        assert_eq!(manifest.count, n);

        let idx = VecIndex::open(&out_dir, true).expect("open verified");

        let mut hits_sum = 0usize;
        let num_q = 40;
        for q_idx in 0..num_q {
            let q = &vecs[q_idx * 73];
            let mut exact: Vec<(f32, u64)> = vecs
                .iter()
                .enumerate()
                .map(|(i, v)| (dot_f32(q, v), ids[i]))
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0));
            let top10: HashSet<u64> = exact.iter().take(10).map(|&(_, id)| id).collect();

            let approx = idx.search(q, 10, 16, 200, None).expect("search");
            let found = approx.iter().filter(|h| top10.contains(&h.doc_id)).count();
            hits_sum += found;
        }
        let recall = hits_sum as f64 / (num_q * 10) as f64;
        assert!(
            recall >= min_recall,
            "{:?} recall@10 {:.3} below {:.3}",
            quant,
            recall,
            min_recall
        );

        // Verify /v1/similar excludes the query document itself and returns close neighbours.
        let sim = idx.similar(ids[10], 5, 16, 200).expect("similar").expect("found");
        assert_eq!(sim.len(), 5);
        assert!(sim.iter().all(|h| h.doc_id != ids[10]));
        let best_i = (sim[0].doc_id - 1_000_000) as usize;
        let true_cos = dot_f32(&vecs[10], &vecs[best_i]);
        assert!(
            (sim[0].score - true_cos).abs() < 0.06 && true_cos > 0.75,
            "sim[0] score {:.3} vs exact {:.3}",
            sim[0].score,
            true_cos
        );
        assert!(idx.similar(999_999_999, 5, 16, 200).expect("missing").is_none());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn int8_build_search_and_similar_recall() {
        run_recall_test(QuantMode::Int8, 0.95);
    }

    #[test]
    fn sq4_build_search_and_similar_recall() {
        run_recall_test(QuantMode::Sq4, 0.85);
    }

    #[test]
    fn dedup_keeps_latest_update_shard_over_baseline() {
        let dims = 64;
        let base = env::temp_dir().join(format!(
            "vitna-vec-dedup-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        fs::create_dir_all(&in_dir).unwrap();

        let write_named = |prefix: &str, ids: &[u64], vecs: &[Vec<f32>]| {
            let mut id_f = File::create(in_dir.join(format!("{}.ids", prefix))).unwrap();
            let mut v_f = File::create(in_dir.join(format!("{}.f16", prefix))).unwrap();
            for &id in ids {
                id_f.write_all(&id.to_le_bytes()).unwrap();
            }
            for v in vecs {
                for &x in v {
                    v_f.write_all(&half::f16::from_f32(x).to_le_bytes()).unwrap();
                }
            }
        };

        let mut base_vecs = make_clustered_vectors(50, dims, 5, 11);
        // Set doc_id=1001 in baseline to +e0
        let mut e0 = vec![0.0f32; dims];
        e0[0] = 1.0;
        base_vecs[0] = e0.clone();
        let base_ids: Vec<u64> = (1001..=1050).collect();

        // Update shard uses pubmed-updates__* which sorts BEFORE pubmed__* in ASCII!
        // Override doc_id=1001 to +e1 and add new doc_id=2001.
        let mut e1 = vec![0.0f32; dims];
        e1[1] = 1.0;
        let mut e2 = vec![0.0f32; dims];
        e2[2] = 1.0;
        write_named("pubmed__pubmed26n0001", &base_ids, &base_vecs);
        write_named("pubmed-updates__pubmed26n1335", &[1001, 2001], &[e1.clone(), e2]);

        let cfg = BuildConfig {
            model: "test".to_string(),
            dimensions: dims,
            quant: QuantMode::Int8,
            lists_override: Some(16),
            sample_size: 64,
            iterations: 4,
            built_at: "2026-11-20T00:00:00Z".to_string(),
        };
        let manifest = build_index(&in_dir, &out_dir, &cfg).expect("build");
        // 50 baseline + 2 updates - 1 duplicate = 51 unique vectors.
        assert_eq!(manifest.count, 51);

        let idx = VecIndex::open(&out_dir, true).expect("open");
        let hits = idx.search(&e1, 5, 16, 51, None).expect("search");
        assert_eq!(hits[0].doc_id, 1001);
        assert!(hits[0].score > 0.98, "expected updated e1 vector for 1001, got {}", hits[0].score);
        // Searching along old +e0 should not match 1001 strongly.
        let old_hits = idx.search(&e0, 5, 16, 51, None).expect("search old");
        assert!(
            old_hits.iter().all(|h| h.doc_id != 1001 || h.score < 0.2),
            "stale baseline vector for 1001 should have been replaced"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn corrupt_file_rejected_by_manifest_sha256() {
        let dims = 64;
        let vecs = make_clustered_vectors(200, dims, 8, 99);
        let ids: Vec<u64> = (1..=200).collect();
        let base = env::temp_dir().join(format!(
            "vitna-vec-corrupt-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        write_f16_shard(&in_dir, &ids, &vecs);
        let cfg = BuildConfig {
            model: "test".to_string(),
            dimensions: dims,
            quant: QuantMode::Int8,
            lists_override: Some(16),
            sample_size: 200,
            iterations: 4,
            built_at: "2026-11-20T00:00:00Z".to_string(),
        };
        build_index(&in_dir, &out_dir, &cfg).expect("build");
        // Flip one byte in ivf.bin
        let ivf_path = out_dir.join("ivf.bin");
        let mut raw = fs::read(&ivf_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&ivf_path, raw).unwrap();
        assert!(VecIndex::open(&out_dir, true).is_err());
        let _ = fs::remove_dir_all(&base);
    }

    fn spawn_range_server(
        files: Arc<std::collections::HashMap<String, Vec<u8>>>,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<std::sync::atomic::AtomicUsize>,
        std::thread::JoinHandle<()>,
    ) {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").unwrap());
        let addr = server.server_addr().to_ip().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let range_reqs = Arc::new(AtomicUsize::new(0));
        let stop_srv = Arc::clone(&stop);
        let reqs_srv = Arc::clone(&range_reqs);
        let srv = Arc::clone(&server);

        let handle = std::thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match srv.recv_timeout(std::time::Duration::from_millis(20)) {
                    Ok(Some(req)) => {
                        let url_path = req.url().split('?').next().unwrap_or("").to_string();
                        if let Some(blob) = files.get(&url_path) {
                            let mut range_hdr: Option<String> = None;
                            for h in req.headers() {
                                if h.field.equiv("range") {
                                    range_hdr = Some(h.value.as_str().to_string());
                                }
                            }
                            if let Some(rh) = range_hdr {
                                reqs_srv.fetch_add(1, Ordering::SeqCst);
                                let spec = rh.strip_prefix("bytes=").unwrap();
                                let (s_str, e_str) = spec.split_once('-').unwrap();
                                let s: usize = s_str.parse().unwrap();
                                let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                let slice = blob[s..=e].to_vec();
                                let cr = tiny_http::Header::from_bytes(
                                    "Content-Range",
                                    format!("bytes {}-{}/{}", s, e, blob.len()),
                                )
                                .unwrap();
                                let _ = req.respond(
                                    tiny_http::Response::from_data(slice)
                                        .with_status_code(tiny_http::StatusCode(206))
                                        .with_header(cr),
                                );
                            } else {
                                let _ = req.respond(
                                    tiny_http::Response::from_data(blob.clone())
                                        .with_status_code(tiny_http::StatusCode(200)),
                                );
                            }
                        } else {
                            let _ = req.respond(
                                tiny_http::Response::from_string("not found")
                                    .with_status_code(tiny_http::StatusCode(404)),
                            );
                        }
                    }
                    Ok(None) => continue,
                    Err(_) => break,
                }
            }
        });
        (format!("http://{}", addr), stop, range_reqs, handle)
    }

    fn verify_remote_matches_local(quant: QuantMode, cache_budget_bytes: u64, expect_eviction: bool) {
        use crate::format::{RemotePointer, REMOTE_POINTER_FORMAT};
        use std::sync::atomic::Ordering;

        let dims = 384;
        let n = 3_200;
        let vecs = make_clustered_vectors(n, dims, 32, 77);
        let ids: Vec<u64> = (0..n).map(|i| 5_000_000 + i as u64).collect();

        let base = env::temp_dir().join(format!(
            "vitna-vec-remote-{:?}-{}-{}",
            quant,
            cache_budget_bytes,
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let in_dir = base.join("in");
        let local_dir = base.join("local");
        let remote_dir = base.join("remote");
        let cache_dir = base.join("cache");
        write_f16_shard(&in_dir, &ids, &vecs);
        fs::create_dir_all(&remote_dir).unwrap();

        let cfg = BuildConfig {
            model: "bge-small-en-v1.5".to_string(),
            dimensions: dims,
            quant,
            lists_override: Some(64),
            sample_size: n,
            iterations: 8,
            built_at: "2026-11-21T00:00:00Z".to_string(),
        };
        let manifest = build_index(&in_dir, &local_dir, &cfg).expect("build");

        let mut served = std::collections::HashMap::new();
        for fname in ["ivf.bin", "rescore.bin", "idmap.bin"] {
            served.insert(
                format!("/vitna-index/vectors/testcorpus/20261121/{}", fname),
                fs::read(local_dir.join(fname)).unwrap(),
            );
        }
        let (endpoint, stop, req_counter, srv_handle) = spawn_range_server(Arc::new(served));

        let ptr = RemotePointer {
            format: REMOTE_POINTER_FORMAT.to_string(),
            prefix: "vectors/testcorpus/20261121".to_string(),
            manifest: manifest.clone(),
        };
        fs::write(
            remote_dir.join("remote.json"),
            serde_json::to_vec_pretty(&ptr).unwrap(),
        )
        .unwrap();

        let r2_cfg = R2Config::validate(&endpoint, "vitna-index", "k", "s", true).unwrap();
        let cache = Arc::new(DiskLruCache::open(&cache_dir, cache_budget_bytes).unwrap());
        let ctx = RemoteContext::new(Arc::new(R2Client::new(r2_cfg)), Arc::clone(&cache)).unwrap();

        let local_idx = VecIndex::open(&local_dir, true).expect("open local");
        let remote_idx =
            VecIndex::open_with_remote(&remote_dir, true, Some(&ctx)).expect("open remote");
        assert_eq!(local_idx.stats().storage_mode, "local");
        assert_eq!(remote_idx.stats().storage_mode, "remote");
        assert_eq!(remote_idx.stats().count, n);

        // Compare search results across several queries.
        for q_i in [0usize, 17, 411] {
            let q = &vecs[q_i];
            let l_hits = local_idx.search(q, 10, 16, 150, None).unwrap();
            let r_hits = remote_idx.search(q, 10, 16, 150, None).unwrap();
            assert_eq!(l_hits.len(), r_hits.len());
            for (lh, rh) in l_hits.iter().zip(r_hits.iter()) {
                assert_eq!(lh.doc_id, rh.doc_id);
                assert!((lh.score - rh.score).abs() < 1e-5);
            }
        }

        // Exact similarity lookup parity.
        let l_sim = local_idx.similar(ids[25], 5, 16, 150).unwrap().unwrap();
        let r_sim = remote_idx.similar(ids[25], 5, 16, 150).unwrap().unwrap();
        assert_eq!(l_sim.len(), r_sim.len());
        for (lh, rh) in l_sim.iter().zip(r_sim.iter()) {
            assert_eq!(lh.doc_id, rh.doc_id);
            assert!((lh.score - rh.score).abs() < 1e-5);
        }
        assert!(remote_idx.similar(999_999_999, 5, 16, 150).unwrap().is_none());

        if !expect_eviction {
            // Re-running an identical query on an ample cache makes zero new R2 requests.
            let _ = remote_idx.search(&vecs[17], 10, 16, 150, None).unwrap();
            let before_reqs = req_counter.load(Ordering::SeqCst);
            let before_hits = cache.stats().hits;
            let _ = remote_idx.search(&vecs[17], 10, 16, 150, None).unwrap();
            let after_reqs = req_counter.load(Ordering::SeqCst);
            let after_hits = cache.stats().hits;
            assert_eq!(before_reqs, after_reqs, "warm query should make zero R2 Range GETs");
            assert!(after_hits > before_hits);
        } else {
            let st = cache.stats();
            assert!(st.evictions > 0, "expected evictions under tight budget");
            assert!(st.used_bytes <= cache_budget_bytes);
            // Repeat search again after eviction to verify evicted blocks re-fetch cleanly.
            let l_hits = local_idx.search(&vecs[0], 10, 16, 150, None).unwrap();
            let r_hits = remote_idx.search(&vecs[0], 10, 16, 150, None).unwrap();
            assert_eq!(l_hits[0].doc_id, r_hits[0].doc_id);
        }

        stop.store(true, Ordering::Relaxed);
        let _ = srv_handle.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn remote_r2_int8_and_sq4_match_local_mmap_and_cache_warm_hits() {
        verify_remote_matches_local(QuantMode::Int8, 64 * 1024 * 1024, false);
        verify_remote_matches_local(QuantMode::Sq4, 64 * 1024 * 1024, false);
    }

    #[test]
    fn remote_r2_tight_lru_budget_evicts_and_stays_bounded() {
        // 256 KiB cache on a ~700 KiB sq4 index forces real evictions while maintaining exact parity.
        verify_remote_matches_local(QuantMode::Sq4, 256 * 1024, true);
    }

    #[test]
    fn chunked_spans_dedup_search_similar_and_remote_parity() {
        use crate::format::{RemotePointer, SpanRecord, REMOTE_POINTER_FORMAT};

        let dims = 32;
        let base = env::temp_dir().join(format!(
            "vitna-vec-spans-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let in_dir = base.join("in");
        let local_dir = base.join("local");
        let remote_dir = base.join("remote");
        let cache_dir = base.join("cache");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&remote_dir).unwrap();

        let make_basis = |axis: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dims];
            v[axis] = 1.0;
            v
        };
        let write_chunked_shard = |prefix: &str, rows: &[(u64, SpanRecord, Vec<f32>)]| {
            let mut id_f = File::create(in_dir.join(format!("{}.ids", prefix))).unwrap();
            let mut v_f = File::create(in_dir.join(format!("{}.f16", prefix))).unwrap();
            let mut sp_f = File::create(in_dir.join(format!("{}.spans", prefix))).unwrap();
            for (doc_id, span, vec) in rows {
                id_f.write_all(&doc_id.to_le_bytes()).unwrap();
                for &x in vec {
                    v_f.write_all(&half::f16::from_f32(x).to_le_bytes()).unwrap();
                }
                sp_f.write_all(&span.to_le_bytes()).unwrap();
            }
        };

        let mut baseline = vec![
            (
                1001,
                SpanRecord { chunk_index: 0, byte_start: 0, byte_end: 100, char_start: 0, char_end: 100 },
                make_basis(0),
            ),
            (
                1001,
                SpanRecord { chunk_index: 1, byte_start: 100, byte_end: 250, char_start: 100, char_end: 240 },
                make_basis(1),
            ),
            (
                1002,
                SpanRecord { chunk_index: 0, byte_start: 0, byte_end: 120, char_start: 0, char_end: 120 },
                make_basis(3),
            ),
            (
                1002,
                SpanRecord { chunk_index: 1, byte_start: 120, byte_end: 300, char_start: 120, char_end: 290 },
                {
                    let mut v = make_basis(2);
                    v[0] = 0.25;
                    v
                },
            ),
        ];
        for i in 0..40u64 {
            baseline.push((
                2000 + i,
                SpanRecord { chunk_index: 0, byte_start: 0, byte_end: 80, char_start: 0, char_end: 80 },
                make_basis(8 + (i as usize % 20)),
            ));
        }

        // Update shard updates doc 1001: chunk 0 keeps basis 0, chunk 1 moves from basis 1 to basis 2
        // with deeper byte span [400..900]. Old chunk 1 on basis 1 must be completely replaced.
        let updates = vec![
            (
                1001,
                SpanRecord { chunk_index: 0, byte_start: 0, byte_end: 100, char_start: 0, char_end: 100 },
                make_basis(0),
            ),
            (
                1001,
                SpanRecord { chunk_index: 1, byte_start: 400, byte_end: 900, char_start: 380, char_end: 850 },
                make_basis(2),
            ),
        ];

        write_chunked_shard("research__part0", &baseline);
        write_chunked_shard("research-updates__part1", &updates);

        let cfg = BuildConfig {
            model: "test-chunks".to_string(),
            dimensions: dims,
            quant: QuantMode::Int8,
            lists_override: Some(16),
            sample_size: 64,
            iterations: 4,
            built_at: "2026-11-21T00:00:00Z".to_string(),
        };
        let manifest = build_index(&in_dir, &local_dir, &cfg).expect("build chunked index");
        assert!(manifest.spans.is_some());
        assert_eq!(manifest.count, 44);

        let local_idx = VecIndex::open(&local_dir, true).expect("open chunked index");
        assert_eq!(local_idx.stats().has_spans, Some(true));

        // Search along basis 2 -> doc 1001 chunk 1 wins cleanly with deduplicated canonical docs.
        let q2 = make_basis(2);
        let hits = local_idx.search(&q2, 10, 16, 44, None).expect("search q2");
        assert_eq!(hits[0].doc_id, 1001);
        assert_eq!(hits[0].chunk_index, Some(1));
        assert_eq!(hits[0].byte_start, Some(400));
        assert_eq!(hits[0].byte_end, Some(900));
        assert_eq!(hits[0].char_start, Some(380));
        assert_eq!(hits[0].char_end, Some(850));
        let doc_ids: HashSet<u64> = hits.iter().map(|h| h.doc_id).collect();
        assert_eq!(doc_ids.len(), hits.len(), "doc_id must be deduplicated across chunks");

        // Stale basis 1 from old chunk 1 of doc 1001 must not return doc 1001 strongly.
        let q1 = make_basis(1);
        let stale_hits = local_idx.search(&q1, 10, 16, 44, None).expect("search q1");
        assert!(
            stale_hits.iter().all(|h| h.doc_id != 1001 || h.score < 0.2),
            "stale chunk vector from replaced shard should be dropped"
        );

        // /v1/similar(1001) excludes ALL chunks of 1001 and returns chunk 1 of 1002.
        let sim = local_idx.similar(1001, 5, 16, 44).expect("similar").expect("found");
        assert!(sim.iter().all(|h| h.doc_id != 1001));
        let h1002 = sim.iter().find(|h| h.doc_id == 1002).expect("neighbor 1002");
        assert_eq!(h1002.chunk_index, Some(1));
        assert_eq!(h1002.byte_start, Some(120));

        // Remote range serving parity including spans.bin.
        let mut served = std::collections::HashMap::new();
        for fname in ["ivf.bin", "rescore.bin", "idmap.bin", "spans.bin"] {
            served.insert(
                format!("/vitna-index/vectors/research/20261121/{}", fname),
                fs::read(local_dir.join(fname)).unwrap(),
            );
        }
        let (endpoint, stop, _reqs, srv_handle) = spawn_range_server(Arc::new(served));
        let ptr = RemotePointer {
            format: REMOTE_POINTER_FORMAT.to_string(),
            prefix: "vectors/research/20261121".to_string(),
            manifest: manifest.clone(),
        };
        fs::write(remote_dir.join("remote.json"), serde_json::to_vec_pretty(&ptr).unwrap()).unwrap();
        let r2_cfg = R2Config::validate(&endpoint, "vitna-index", "k", "s", true).unwrap();
        let cache = Arc::new(DiskLruCache::open(&cache_dir, 16 * 1024 * 1024).unwrap());
        let ctx = RemoteContext::new(Arc::new(R2Client::new(r2_cfg)), cache).unwrap();
        let remote_idx = VecIndex::open_with_remote(&remote_dir, true, Some(&ctx)).expect("open remote spans");
        assert_eq!(remote_idx.stats().has_spans, Some(true));

        let r_hits = remote_idx.search(&q2, 10, 16, 44, None).unwrap();
        assert_eq!(hits.len(), r_hits.len());
        for (lh, rh) in hits.iter().zip(r_hits.iter()) {
            assert_eq!(lh.doc_id, rh.doc_id);
            assert!((lh.score - rh.score).abs() < 1e-5);
            assert_eq!(lh.chunk_index, rh.chunk_index);
            assert_eq!(lh.byte_start, rh.byte_start);
            assert_eq!(lh.byte_end, rh.byte_end);
        }
        let r_sim = remote_idx.similar(1001, 5, 16, 44).unwrap().unwrap();
        assert_eq!(sim[0].doc_id, r_sim[0].doc_id);
        assert_eq!(sim[0].chunk_index, r_sim[0].chunk_index);

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = srv_handle.join();
        drop(remote_idx);
        drop(local_idx);

        // Corrupting spans.bin must fail SHA-256 verification.
        let spans_path = local_dir.join("spans.bin");
        let mut raw_spans = fs::read(&spans_path).unwrap();
        let last_b = raw_spans.len() - 1;
        raw_spans[last_b] ^= 0xff;
        fs::write(&spans_path, raw_spans).unwrap();
        assert!(VecIndex::open(&local_dir, true).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
