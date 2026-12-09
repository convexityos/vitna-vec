# vitna-vec

[![CI](https://github.com/convexityos/vitna-vec/actions/workflows/ci.yml/badge.svg)](https://github.com/convexityos/vitna-vec/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/convexityos/vitna-vec?style=flat-square)](https://github.com/convexityos/vitna-vec/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg?style=flat-square)](LICENSE)

Compact, readable **Apache-2.0 Rust vector search engine** built in 7 files: memory-mapped binary-quantized IVF with `int8` / `sq4` rescoring, SHA-256 manifest integrity verification, multi-namespace HTTP serving, and optional S3/R2 SigV4 range-read paging backed by a bounded disk LRU cache.

## Architecture (7 source files)

- `src/format.rs`: On-disk binary index format, `int8` and `sq4` (4-bit scalar) quantization, SIMD/scalar dot products, SHA-256 manifest verification.
- `src/kmeans.rs`: Hierarchical k-means IVF builder over `.ids` + `.f16`/`.f32` shards with baseline/update shard deduplication and chunked span support.
- `src/search.rs`: Local `mmap` and remote range-paged IVF probe + binary coarse filter + `int8`/`sq4` exact rescore engine.
- `src/r2.rs`: Zero-bloat AWS SigV4 HTTP range reader with daily signing-key caching and 5xx retry handling for Cloudflare R2 / S3-compatible object storage.
- `src/cache.rs`: Bounded disk LRU page cache so remote indexes run within a strict storage budget.
- `src/server.rs`: Lightweight HTTP search and similarity server (`tiny_http` + `rayon`).
- `src/main.rs`: `build`, `serve`, and `bench` CLI entry points.

## Install

```bash
# Homebrew (macOS and Linux)
brew install convexityos/tap/vitna-vec
```

Prebuilt SHA-256 verified single binaries are also published on [GitHub Releases](https://github.com/convexityos/vitna-vec/releases) for Linux (`x86_64`, `aarch64`), macOS (`aarch64`, `x86_64`), and Windows (`x86_64`).

Or build from source:

```bash
cargo build --locked --release
./target/release/vitna-vec --version
```

## Quick start

```bash
# Build a binary-quantized IVF index with int8 or sq4 rescore weights
vitna-vec build \
  --input ./shards \
  --output ./index \
  --model bge-small-en-v1.5 \
  --dims 384 \
  --quant int8

# Serve one or more indexes locally over HTTP
vitna-vec serve \
  --listen 127.0.0.1:8798 \
  --index docs:./index \
  --verify-hashes

# Benchmark query latency and recall
vitna-vec bench --index ./index --queries 500 --probes 64 --rescore 400
```

## Testing

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
