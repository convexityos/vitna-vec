//! AWS SigV4 HTTP client for Cloudflare R2 byte-range reads.
//!
//! Reads the same environment variables as `platform/search/indexes/r2.mjs`
//! (`VITNA_INDEXES_R2_ENDPOINT`, `VITNA_INDEXES_R2_BUCKET`,
//! `VITNA_INDEXES_R2_READ_ACCESS_KEY_ID`,
//! `VITNA_INDEXES_R2_READ_SECRET_ACCESS_KEY`) and uses pure-Rust TLS + keep-alive
//! connection pooling via `ureq::Agent`.

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::env;
use std::fmt::Write as _;
use std::io::{self, Read};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

const EMPTY_PAYLOAD_SHA256: &str =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
const MAX_RETRY_ATTEMPTS: usize = 3;

#[derive(Debug, Clone)]
pub struct R2Config {
    pub endpoint: String,
    pub host: String,
    pub bucket: String,
    pub access_key_id: String,
    pub secret_access_key: String,
}

impl R2Config {
    pub fn from_env() -> Result<Option<Self>, String> {
        let endpoint = env::var("VITNA_INDEXES_R2_ENDPOINT").unwrap_or_default();
        let bucket = env::var("VITNA_INDEXES_R2_BUCKET").unwrap_or_default();
        let access_key_id = env::var("VITNA_INDEXES_R2_READ_ACCESS_KEY_ID").unwrap_or_default();
        let secret_access_key =
            env::var("VITNA_INDEXES_R2_READ_SECRET_ACCESS_KEY").unwrap_or_default();

        let endpoint_t = endpoint.trim();
        let bucket_t = bucket.trim();
        let key_t = access_key_id.trim();
        let sec_t = secret_access_key.trim();

        if endpoint_t.is_empty() && bucket_t.is_empty() && key_t.is_empty() && sec_t.is_empty() {
            return Ok(None);
        }
        if endpoint_t.is_empty() || bucket_t.is_empty() || key_t.is_empty() || sec_t.is_empty() {
            return Err(
                "incomplete R2 read configuration; set VITNA_INDEXES_R2_ENDPOINT, \
                 VITNA_INDEXES_R2_BUCKET, VITNA_INDEXES_R2_READ_ACCESS_KEY_ID, and \
                 VITNA_INDEXES_R2_READ_SECRET_ACCESS_KEY"
                    .to_string(),
            );
        }

        Self::validate(endpoint_t, bucket_t, key_t, sec_t, false).map(Some)
    }

    pub fn validate(
        endpoint: &str,
        bucket: &str,
        access_key_id: &str,
        secret_access_key: &str,
        allow_http: bool,
    ) -> Result<Self, String> {
        let clean_bucket = bucket.trim();
        let b_bytes = clean_bucket.as_bytes();
        let valid_bucket = (3..=63).contains(&b_bytes.len())
            && b_bytes.first().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            && b_bytes.last().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            && b_bytes
                .iter()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-');
        if !valid_bucket {
            return Err("VITNA_INDEXES_R2_BUCKET must be a valid bucket name".to_string());
        }

        let clean_ep = endpoint.trim().trim_end_matches('/');
        let rest = if let Some(r) = clean_ep.strip_prefix("https://") {
            r
        } else if allow_http {
            clean_ep
                .strip_prefix("http://")
                .ok_or_else(|| "endpoint must use http:// or https://".to_string())?
        } else {
            return Err("VITNA_INDEXES_R2_ENDPOINT must be an HTTPS origin".to_string());
        };
        if rest.is_empty()
            || rest.contains('/')
            || rest.contains('?')
            || rest.contains('#')
            || rest.contains('@')
        {
            return Err(
                "VITNA_INDEXES_R2_ENDPOINT must be a bare origin with no path or userinfo"
                    .to_string(),
            );
        }

        if access_key_id.trim().is_empty() || secret_access_key.trim().is_empty() {
            return Err("R2 access key id and secret access key must be non-empty".to_string());
        }

        Ok(Self {
            endpoint: clean_ep.to_string(),
            host: rest.to_string(),
            bucket: clean_bucket.to_string(),
            access_key_id: access_key_id.trim().to_string(),
            secret_access_key: secret_access_key.trim().to_string(),
        })
    }
}

pub struct R2Client {
    config: R2Config,
    agent: ureq::Agent,
    signing_key_cache: Mutex<Option<([u8; 8], [u8; 32])>>,
}

impl R2Client {
    pub fn new(config: R2Config) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout_read(Duration::from_secs(20))
            .timeout_write(Duration::from_secs(10))
            .max_idle_connections(64)
            .max_idle_connections_per_host(64)
            .build();
        Self {
            config,
            agent,
            signing_key_cache: Mutex::new(None),
        }
    }

    /// Fetch exact byte range `[start, end_inclusive]` from R2 key using SigV4.
    pub fn get_range(&self, key: &str, start: u64, end_inclusive: u64) -> io::Result<Vec<u8>> {
        if end_inclusive < start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "end_inclusive must be >= start",
            ));
        }
        let expected_len = usize::try_from(end_inclusive - start + 1).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "range length overflows usize")
        })?;
        let encoded_key = encode_key_path(key)?;
        let canonical_uri = format!("/{}/{}", self.config.bucket, encoded_key);
        let url = format!("{}{}", self.config.endpoint, canonical_uri);
        let range_header = format!("bytes={}-{}", start, end_inclusive);

        let mut last_err: Option<io::Error> = None;
        for attempt in 1..=MAX_RETRY_ATTEMPTS {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let (amz_date, date_stamp) = unix_secs_to_amz_date(secs);
            let auth = self.sign_get_range(
                &canonical_uri,
                &range_header,
                &amz_date,
                &date_stamp,
            );

            let res = self
                .agent
                .get(&url)
                .set("Range", &range_header)
                .set("x-amz-content-sha256", EMPTY_PAYLOAD_SHA256)
                .set("x-amz-date", &amz_date)
                .set("Authorization", &auth)
                .call();

            match res {
                Ok(resp) => {
                    let status = resp.status();
                    if status != 206 && status != 200 {
                        return Err(io::Error::other(format!(
                            "unexpected HTTP {} reading range {}",
                            status, key
                        )));
                    }
                    let mut buf = Vec::with_capacity(expected_len);
                    let limit = (expected_len as u64).saturating_add(1);
                    resp.into_reader().take(limit).read_to_end(&mut buf)?;
                    if buf.len() != expected_len {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "R2 range {} bytes={}-{} returned {} bytes (expected {})",
                                key,
                                start,
                                end_inclusive,
                                buf.len(),
                                expected_len
                            ),
                        ));
                    }
                    return Ok(buf);
                }
                Err(ureq::Error::Status(code, _)) => {
                    let retryable = code == 429 || code >= 500;
                    let err = io::Error::other(format!("R2 HTTP {} reading {}", code, key));
                    if retryable && attempt < MAX_RETRY_ATTEMPTS {
                        last_err = Some(err);
                        thread::sleep(retry_delay(attempt));
                        continue;
                    }
                    return Err(err);
                }
                Err(ureq::Error::Transport(t)) => {
                    let err = io::Error::other(format!("R2 transport error reading {}: {}", key, t));
                    if attempt < MAX_RETRY_ATTEMPTS {
                        last_err = Some(err);
                        thread::sleep(retry_delay(attempt));
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("R2 range request failed")))
    }

    fn signing_key(&self, date_stamp: &str) -> [u8; 32] {
        let stamp_bytes: Option<[u8; 8]> = date_stamp.as_bytes().try_into().ok();
        if let Some(stamp) = stamp_bytes {
            if let Ok(guard) = self.signing_key_cache.lock() {
                if let Some((cached_stamp, key)) = *guard {
                    if cached_stamp == stamp {
                        return key;
                    }
                }
            }
        }
        let mut initial_key = String::with_capacity(4 + self.config.secret_access_key.len());
        initial_key.push_str("AWS4");
        initial_key.push_str(&self.config.secret_access_key);
        let k_date = hmac_sha256_array(initial_key.as_bytes(), date_stamp.as_bytes());
        let k_region = hmac_sha256_array(&k_date, b"auto");
        let k_service = hmac_sha256_array(&k_region, b"s3");
        let k_signing = hmac_sha256_array(&k_service, b"aws4_request");
        if let Some(stamp) = stamp_bytes {
            if let Ok(mut guard) = self.signing_key_cache.lock() {
                *guard = Some((stamp, k_signing));
            }
        }
        k_signing
    }

    fn sign_get_range(
        &self,
        canonical_uri: &str,
        range_header: &str,
        amz_date: &str,
        date_stamp: &str,
    ) -> String {
        let signed_headers = "host;range;x-amz-content-sha256;x-amz-date";

        let mut req_hasher = Sha256::new();
        req_hasher.update(b"GET\n");
        req_hasher.update(canonical_uri.as_bytes());
        req_hasher.update(b"\n\nhost:");
        req_hasher.update(self.config.host.as_bytes());
        req_hasher.update(b"\nrange:");
        req_hasher.update(range_header.as_bytes());
        req_hasher.update(b"\nx-amz-content-sha256:");
        req_hasher.update(EMPTY_PAYLOAD_SHA256.as_bytes());
        req_hasher.update(b"\nx-amz-date:");
        req_hasher.update(amz_date.as_bytes());
        req_hasher.update(b"\n\n");
        req_hasher.update(signed_headers.as_bytes());
        req_hasher.update(b"\n");
        req_hasher.update(EMPTY_PAYLOAD_SHA256.as_bytes());
        let req_hash_bytes = req_hasher.finalize();
        let req_hash = to_hex(&req_hash_bytes);

        let k_signing = self.signing_key(date_stamp);
        let mut mac =
            HmacSha256::new_from_slice(&k_signing).expect("HMAC takes any key length");
        mac.update(b"AWS4-HMAC-SHA256\n");
        mac.update(amz_date.as_bytes());
        mac.update(b"\n");
        mac.update(date_stamp.as_bytes());
        mac.update(b"/auto/s3/aws4_request\n");
        mac.update(req_hash.as_bytes());
        let sig_bytes = mac.finalize().into_bytes();
        let sig = to_hex(&sig_bytes);

        format!(
            "AWS4-HMAC-SHA256 Credential={}/{}/auto/s3/aws4_request, SignedHeaders={}, Signature={}",
            self.config.access_key_id, date_stamp, signed_headers, sig
        )
    }
}

fn retry_delay(attempt: usize) -> Duration {
    match attempt {
        1 => Duration::from_millis(150),
        _ => Duration::from_millis(400),
    }
}

pub fn encode_key_path(key: &str) -> io::Result<String> {
    let clean = key.trim_start_matches('/');
    if clean.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid empty R2 object key",
        ));
    }
    let mut parts = Vec::new();
    for seg in clean.split('/') {
        if seg == ".." {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid R2 object key traversal",
            ));
        }
        parts.push(percent_encode_segment(seg));
    }
    Ok(parts.join("/"))
}

fn percent_encode_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for &b in seg.as_bytes() {
        let unreserved =
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else {
            let _ = write!(&mut out, "%{:02X}", b);
        }
    }
    out
}

/// Pure Howard Hinnant civil-from-days conversion from Unix epoch seconds to
/// `(amz_date, date_stamp)` in UTC (`YYYYMMDDTHHMMSSZ`, `YYYYMMDD`).
pub fn unix_secs_to_amz_date(secs: u64) -> (String, String) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    let date_stamp = format!("{:04}{:02}{:02}", year, month, day);
    let amz_date = format!("{}T{:02}{:02}{:02}Z", date_stamp, hour, min, sec);
    (amz_date, date_stamp)
}

fn hmac_sha256_array(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC takes any key length");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tiny_http::{Header, Response, Server, StatusCode};

    #[test]
    fn utc_date_conversion_handles_epoch_and_leap_day() {
        assert_eq!(
            unix_secs_to_amz_date(0),
            ("19700101T000000Z".to_string(), "19700101".to_string())
        );
        // 2024-02-29T00:00:00Z
        assert_eq!(
            unix_secs_to_amz_date(1_709_164_800),
            ("20240229T000000Z".to_string(), "20240229".to_string())
        );
        // 2025-11-21T00:00:00Z
        assert_eq!(
            unix_secs_to_amz_date(1_763_683_200),
            ("20251121T000000Z".to_string(), "20251121".to_string())
        );
    }

    #[test]
    fn encode_key_path_rejects_traversal_and_preserves_segments() {
        assert_eq!(
            encode_key_path("vectors/research/20261120/ivf.bin").unwrap(),
            "vectors/research/20261120/ivf.bin"
        );
        assert!(encode_key_path("../secret").is_err());
        assert!(encode_key_path("").is_err());
    }

    #[test]
    fn sigv4_get_range_signs_headers_and_retries_500() {
        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let addr = server.server_addr().to_ip().unwrap();
        let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        let payload_srv = payload.clone();
        let srv = Arc::clone(&server);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        let handle = thread::spawn(move || {
            for req in srv.incoming_requests() {
                let n = hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut auth_val = None;
                let mut range_val = None;
                let mut amz_date_val = None;
                let mut sha_val = None;
                for h in req.headers() {
                    if h.field.equiv("authorization") {
                        auth_val = Some(h.value.as_str().to_string());
                    } else if h.field.equiv("range") {
                        range_val = Some(h.value.as_str().to_string());
                    } else if h.field.equiv("x-amz-date") {
                        amz_date_val = Some(h.value.as_str().to_string());
                    } else if h.field.equiv("x-amz-content-sha256") {
                        sha_val = Some(h.value.as_str().to_string());
                    }
                }
                let auth = auth_val.expect("Authorization header");
                assert!(auth.starts_with("AWS4-HMAC-SHA256 Credential=testkey/"));
                assert!(auth.contains("SignedHeaders=host;range;x-amz-content-sha256;x-amz-date"));
                assert!(amz_date_val.is_some());
                assert_eq!(sha_val.as_deref(), Some(EMPTY_PAYLOAD_SHA256));
                assert_eq!(req.url(), "/vitna-index/vectors/research/20261120/rescore.bin");

                if n == 0 {
                    let _ = req.respond(Response::from_string("retry").with_status_code(503));
                    continue;
                }

                let r = range_val.unwrap();
                let (s_str, e_str) = r.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                let s: usize = s_str.parse().unwrap();
                let e: usize = e_str.parse().unwrap();
                let slice = payload_srv[s..=e].to_vec();
                let cr = Header::from_bytes(
                    "Content-Range",
                    format!("bytes {}-{}/{}", s, e, payload_srv.len()),
                )
                .unwrap();
                let _ = req.respond(
                    Response::from_data(slice)
                        .with_status_code(StatusCode(206))
                        .with_header(cr),
                );
                break;
            }
        });

        let cfg = R2Config::validate(
            &format!("http://{}", addr),
            "vitna-index",
            "testkey",
            "testsecret",
            true,
        )
        .unwrap();
        let client = R2Client::new(cfg);
        let got = client
            .get_range("vectors/research/20261120/rescore.bin", 100, 355)
            .expect("range after retry");
        assert_eq!(got, &payload[100..=355]);
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        let _ = handle.join();
    }

    #[test]
    fn sigv4_signing_key_cache_matches_reference_and_rolls_over_daily() {
        let cfg = R2Config::validate(
            "https://example.r2.cloudflarestorage.com",
            "vitna-index",
            "AKIAEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            false,
        )
        .unwrap();
        let client = R2Client::new(cfg.clone());

        let reference_sign = |uri: &str, range: &str, amz_date: &str, date_stamp: &str| {
            let signed_headers = "host;range;x-amz-content-sha256;x-amz-date";
            let canonical_headers = format!(
                "host:{}\nrange:{}\nx-amz-content-sha256:{}\nx-amz-date:{}\n",
                cfg.host, range, EMPTY_PAYLOAD_SHA256, amz_date
            );
            let canonical_request = format!(
                "GET\n{}\n\n{}\n{}\n{}",
                uri, canonical_headers, signed_headers, EMPTY_PAYLOAD_SHA256
            );
            let scope = format!("{}/auto/s3/aws4_request", date_stamp);
            let req_hash = to_hex(&Sha256::digest(canonical_request.as_bytes()));
            let string_to_sign = format!(
                "AWS4-HMAC-SHA256\n{}\n{}\n{}",
                amz_date, scope, req_hash
            );
            let k_date = hmac_sha256_array(
                format!("AWS4{}", cfg.secret_access_key).as_bytes(),
                date_stamp.as_bytes(),
            );
            let k_region = hmac_sha256_array(&k_date, b"auto");
            let k_service = hmac_sha256_array(&k_region, b"s3");
            let k_signing = hmac_sha256_array(&k_service, b"aws4_request");
            let sig = to_hex(&hmac_sha256_array(&k_signing, string_to_sign.as_bytes()));
            format!(
                "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
                cfg.access_key_id, scope, signed_headers, sig
            )
        };

        // First call populates cache; second call hits same-day cache; third rolls over date.
        let s1 = client.sign_get_range(
            "/vitna-index/vectors/a/ivf.bin",
            "bytes=0-16383",
            "20261204T120000Z",
            "20261204",
        );
        assert_eq!(
            s1,
            reference_sign(
                "/vitna-index/vectors/a/ivf.bin",
                "bytes=0-16383",
                "20261204T120000Z",
                "20261204"
            )
        );
        let s2 = client.sign_get_range(
            "/vitna-index/vectors/a/rescore.bin",
            "bytes=16384-32767",
            "20261204T235959Z",
            "20261204",
        );
        assert_eq!(
            s2,
            reference_sign(
                "/vitna-index/vectors/a/rescore.bin",
                "bytes=16384-32767",
                "20261204T235959Z",
                "20261204"
            )
        );
        let s3 = client.sign_get_range(
            "/vitna-index/vectors/a/rescore.bin",
            "bytes=16384-32767",
            "20261205T000000Z",
            "20261205",
        );
        assert_eq!(
            s3,
            reference_sign(
                "/vitna-index/vectors/a/rescore.bin",
                "bytes=16384-32767",
                "20261205T000000Z",
                "20261205"
            )
        );
    }
}
