//! Loopback HTTP server for `vitna-vec`.
//!
//! Endpoints:
//! - `GET /health`
//! - `GET /status`
//! - `POST /v1/search`  -> `{ index, vector, limit?, probes?, rescore? }`
//! - `POST /v1/similar` -> `{ index, doc_id, limit?, probes?, rescore? }`
//! - `POST /v1/reload`  -> `{ index }` (atomic mmap/remote swap from disk)

use crate::search::{IndexStats, RemoteContext, SearchHit, VecIndex};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY_BYTES: usize = 65_536;
const DEFAULT_PROBES: usize = 64;
const DEFAULT_RESCORE: usize = 400;
const MAX_LIMIT: usize = 1_000;
const MAX_PROBES: usize = 4_096;
const MAX_RESCORE: usize = 4_096;

#[derive(Clone)]
pub struct LoadedIndex {
    pub dir: PathBuf,
    pub index: Option<Arc<VecIndex>>,
    pub error: Option<String>,
}

pub struct ServerState {
    pub indexes: RwLock<HashMap<String, LoadedIndex>>,
    pub verify_hashes: bool,
    pub remote: Option<RemoteContext>,
}

#[derive(Deserialize)]
struct SearchReq {
    index: String,
    vector: Vec<f32>,
    limit: Option<usize>,
    probes: Option<usize>,
    rescore: Option<usize>,
}

#[derive(Deserialize)]
struct SimilarReq {
    index: String,
    doc_id: u64,
    limit: Option<usize>,
    probes: Option<usize>,
    rescore: Option<usize>,
}

#[derive(Deserialize)]
struct ReloadReq {
    index: String,
}

#[derive(Serialize)]
struct SearchResp {
    index: String,
    hits: Vec<SearchHit>,
    latency_ms: f64,
}

#[derive(Serialize)]
struct IndexStatusEntry {
    ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stats: Option<IndexStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn json_response<T: Serialize>(status: u16, body: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap();
    Response::from_data(bytes)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

fn err_response(status: u16, code: &str, message: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    #[derive(Serialize)]
    struct ErrBody<'a> {
        error: ErrInner<'a>,
    }
    #[derive(Serialize)]
    struct ErrInner<'a> {
        code: &'a str,
        message: &'a str,
    }
    json_response(
        status,
        &ErrBody {
            error: ErrInner { code, message },
        },
    )
}

fn read_json_body<T: for<'de> Deserialize<'de>>(
    req: &mut Request,
) -> Result<T, (u16, &'static str, String)> {
    let cap = req
        .body_length()
        .unwrap_or(4096)
        .min(MAX_BODY_BYTES + 1);
    let mut buf = Vec::with_capacity(cap);
    let mut limited = req.as_reader().take((MAX_BODY_BYTES + 1) as u64);
    limited
        .read_to_end(&mut buf)
        .map_err(|e| (400, "invalid_body", e.to_string()))?;
    if buf.len() > MAX_BODY_BYTES {
        return Err((413, "body_too_large", "request exceeds 64 KiB".to_string()));
    }
    serde_json::from_slice(&buf).map_err(|e| (400, "invalid_json", e.to_string()))
}

pub fn handle_request(state: &ServerState, mut req: Request) {
    let path = req.url().split('?').next().unwrap_or("");
    let method = req.method().clone();

    let resp = match (method, path) {
        (Method::Get, "/health") => json_response(200, &serde_json::json!({ "ok": true })),
        (Method::Get, "/status") => {
            let guard = state.indexes.read().unwrap();
            let mut out: HashMap<String, IndexStatusEntry> = HashMap::new();
            for (name, entry) in guard.iter() {
                out.insert(
                    name.clone(),
                    IndexStatusEntry {
                        ready: entry.index.is_some(),
                        stats: entry.index.as_ref().map(|idx| idx.stats()),
                        error: entry.error.clone(),
                    },
                );
            }
            if let Some(ctx) = &state.remote {
                json_response(
                    200,
                    &serde_json::json!({
                        "indexes": out,
                        "cache": ctx.cache.stats(),
                    }),
                )
            } else {
                json_response(200, &serde_json::json!({ "indexes": out }))
            }
        }
        (Method::Post, "/v1/search") => match read_json_body::<SearchReq>(&mut req) {
            Err((s, c, m)) => err_response(s, c, &m),
            Ok(body) => {
                let limit = body.limit.unwrap_or(20).clamp(1, MAX_LIMIT);
                let probes = body.probes.unwrap_or(DEFAULT_PROBES).clamp(1, MAX_PROBES);
                let rescore = body.rescore.unwrap_or(DEFAULT_RESCORE).clamp(limit, MAX_RESCORE);
                let idx_opt = {
                    let guard = state.indexes.read().unwrap();
                    guard.get(&body.index).and_then(|e| e.index.clone())
                };
                match idx_opt {
                    None => err_response(404, "index_not_ready", "requested vector index is not loaded"),
                    Some(idx) => {
                        let t0 = Instant::now();
                        match idx.search(&body.vector, limit, probes, rescore, None) {
                            Ok(hits) => json_response(
                                200,
                                &SearchResp {
                                    index: body.index,
                                    hits,
                                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                },
                            ),
                            Err(e) => err_response(400, "search_failed", &e.to_string()),
                        }
                    }
                }
            }
        },
        (Method::Post, "/v1/similar") => match read_json_body::<SimilarReq>(&mut req) {
            Err((s, c, m)) => err_response(s, c, &m),
            Ok(body) => {
                let limit = body.limit.unwrap_or(20).clamp(1, MAX_LIMIT);
                let probes = body.probes.unwrap_or(DEFAULT_PROBES).clamp(1, MAX_PROBES);
                let rescore = body.rescore.unwrap_or(DEFAULT_RESCORE).clamp(limit, MAX_RESCORE);
                let idx_opt = {
                    let guard = state.indexes.read().unwrap();
                    guard.get(&body.index).and_then(|e| e.index.clone())
                };
                match idx_opt {
                    None => err_response(404, "index_not_ready", "requested vector index is not loaded"),
                    Some(idx) => {
                        let t0 = Instant::now();
                        match idx.similar(body.doc_id, limit, probes, rescore) {
                            Ok(Some(hits)) => json_response(
                                200,
                                &SearchResp {
                                    index: body.index,
                                    hits,
                                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                },
                            ),
                            Ok(None) => err_response(
                                404,
                                "page_not_embedded",
                                "doc_id not found in vector index",
                            ),
                            Err(e) => err_response(400, "similar_failed", &e.to_string()),
                        }
                    }
                }
            }
        },
        (Method::Post, "/v1/reload") => match read_json_body::<ReloadReq>(&mut req) {
            Err((s, c, m)) => err_response(s, c, &m),
            Ok(body) => {
                let dir_opt = {
                    let guard = state.indexes.read().unwrap();
                    guard.get(&body.index).map(|e| e.dir.clone())
                };
                match dir_opt {
                    None => err_response(404, "unknown_index", "index name is not configured"),
                    Some(dir) => match VecIndex::open_with_remote(
                        &dir,
                        state.verify_hashes,
                        state.remote.as_ref(),
                    ) {
                        Ok(new_idx) => {
                            let stats = new_idx.stats();
                            let mut guard = state.indexes.write().unwrap();
                            if let Some(entry) = guard.get_mut(&body.index) {
                                entry.index = Some(Arc::new(new_idx));
                                entry.error = None;
                            }
                            json_response(
                                200,
                                &serde_json::json!({ "reloaded": true, "stats": stats }),
                            )
                        }
                        Err(e) => err_response(500, "reload_failed", &e.to_string()),
                    },
                }
            }
        },
        _ => err_response(404, "not_found", "unknown route"),
    };
    let _ = req.respond(resp);
}

pub fn serve(
    listen: &str,
    configured: Vec<(String, PathBuf)>,
    threads: usize,
    verify_hashes: bool,
    remote: Option<RemoteContext>,
) -> std::io::Result<()> {
    let mut map = HashMap::new();
    for (name, dir) in configured {
        let entry = match VecIndex::open_with_remote(&dir, verify_hashes, remote.as_ref()) {
            Ok(idx) => {
                let st = idx.stats();
                eprintln!(
                    "vitna-vec: loaded '{}' ({} vectors, {} lists, {:?}, mode={})",
                    name, st.count, st.lists, st.quant, st.storage_mode
                );
                LoadedIndex {
                    dir,
                    index: Some(Arc::new(idx)),
                    error: None,
                }
            }
            Err(e) => {
                eprintln!("vitna-vec: '{}' not ready at boot: {}", name, e);
                LoadedIndex {
                    dir,
                    index: None,
                    error: Some(e.to_string()),
                }
            }
        };
        map.insert(name, entry);
    }

    let state = Arc::new(ServerState {
        indexes: RwLock::new(map),
        verify_hashes,
        remote,
    });
    let server = Arc::new(
        Server::http(listen)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::AddrInUse, e.to_string()))?,
    );
    eprintln!("vitna-vec: listening on http://{}", listen);

    let workers = threads.max(1);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let srv = Arc::clone(&server);
        let st = Arc::clone(&state);
        handles.push(thread::spawn(move || {
            for req in srv.incoming_requests() {
                handle_request(&st, req);
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}
