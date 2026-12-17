<div align="center">

<img src="assets/banner.png" alt="Veloq — Blazing-Fast Hybrid Vector & BM25 Search in Rust" width="100%" />

<br />

[![CI](https://github.com/Kimobest/veloq/actions/workflows/ci.yml/badge.svg)](https://github.com/Kimobest/veloq/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Kimobest/veloq?color=f97316&label=Download)](https://github.com/Kimobest/veloq/releases)
[![Rust](https://img.shields.io/badge/Rust-2021-orange?logo=rust)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-06b6d4.svg)](LICENSE)

**Blazing-fast local Hybrid Search Engine & Embedded Vector Database in Rust.**  
*HNSW Vector Graph + Okapi BM25 + Reciprocal Rank Fusion + Interactive Terminal UI (`ratatui`) + JSON REST API — all in one single binary.*

[Download Latest Release](https://github.com/Kimobest/veloq/releases) &bull;
[Quick Start](#quick-start) &bull;
[Watch Explainer Video](#explainer-video) &bull;
[Terminal UI](#interactive-terminal-ui) &bull;
[Benchmarks](#benchmarks) &bull;
[REST API](#rest-api)

</div>

---

<div align="center">
  <img src="assets/demo.gif" alt="Veloq CLI, TUI and Hybrid Search Demo" width="88%" />
</div>

---

## Why Veloq?

Building local AI search, RAG pipelines, or fast codebase/notes discovery usually forces you to juggle Docker containers, heavy Python servers, external vector databases, and separate full-text search engines.

**Veloq** packs the entire stack into **one standalone Rust executable** with zero external dependencies:

| Feature | What You Get |
|---|---|
| **HNSW Vector Index** | Multi-layer navigable small-world graph (`Vec<Node>` arena layout, Algorithm 4 diverse neighbor pruning) + exact brute-force scan. |
| **Okapi BM25 Engine** | Full inverted index with Unicode tokenization (supports **English, Arabic, and camelCase/snake_case code**), stopword filtering, and contextual snippets. |
| **Hybrid Search via RRF** | Fuses dense vector similarity and BM25 lexical ranks with **Reciprocal Rank Fusion** (`alpha`-tunable), beating either engine alone. |
| **Offline-First + BYO Embeddings** | Built-in zero-dependency subword feature-hashing embedder works offline out of the box — or push raw OpenAI / Ollama / SentenceTransformers vectors directly via CLI or JSON API. |
| **Multi-Core with Rayon** | Parallel recursive file walking, overlapping document chunking, batch embedding, and parallel batch queries. |
| **Interactive Terminal UI (`ratatui`)** | Run `veloq ui` to open a full-screen interactive Terminal UI with live search-as-you-type, Vector/BM25 score gauges, mode switching, and live HNSW benchmarks. |
| **JSON REST API (`axum`)** | Run `veloq serve` to expose a lightweight JSON API for Python, Go, or any local RAG application. |
| **Crash-Safe Binary Persistence** | Atomic `.veloq` snapshots with magic header verification (`fsync` + atomic swap) for instant reload. |

---

## Explainer Video

> **New to Veloq?** Watch the short Full-HD walkthrough video included in the repository covering the hybrid architecture, live CLI workflow, HNSW benchmark speedups, and the interactive Terminal UI:
>
> **[Watch / Download `assets/veloq-demo.mp4`](assets/veloq-demo.mp4)**

---

## Interactive Terminal UI

Running `veloq ui` (or `veloq demo --ui`) launches a fast, keyboard-driven native Terminal UI built in Rust with `ratatui` + `crossterm` — live search-as-you-type, Vector/BM25 score gauges, alpha tuning, and live benchmarks right inside your terminal:

<div align="center">
  <img src="assets/tui-preview.png" alt="Veloq Interactive Terminal UI" width="90%" />
</div>

| Shortcut | Action |
|---|---|
| Type any text | Live sub-millisecond search updates as you type |
| `Tab` | Switch mode: `HYBRID` → `VECTOR` → `EXACT` → `BM25` |
| `↑` / `↓` | Navigate ranked search results & inspect full text |
| `[` / `]` | Tune hybrid `alpha` weight (BM25 ↔ Vector) |
| `F1` / `F2` | Switch between **Search** and **Live Rust Benchmark** tabs |
| `Esc` / `Ctrl+C` | Exit cleanly |

---

## Architecture

```text
                       ┌────────────────────────────────────┐
                       │   Documents / Code / Raw Vectors   │
                       └─────────────────┬──────────────────┘
                                         │  Rayon Parallel Chunker & Ingest
                          ┌──────────────┴──────────────┐
                          ▼                             ▼
             ┌─────────────────────────┐   ┌─────────────────────────┐
             │   HNSW Vector Graph     │   │  Okapi BM25 Inverted    │
             │  • Multi-layer Arena    │   │  • Unicode (EN/AR/Code) │
             │  • 4x Unrolled SIMD     │   │  • Exact Keyword/IDs    │
             │  • Cosine / Dot / L2    │   │  • Contextual Snippets  │
             └────────────┬────────────┘   └────────────┬────────────┘
                          │                             │
                          └──────────────┬──────────────┘
                                         ▼
                       ┌────────────────────────────────────┐
                       │   Reciprocal Rank Fusion (RRF)     │
                       │  α/(k+r_vec) + (1-α)/(k+r_bm25)    │
                       └─────────────────┬──────────────────┘
                                         │
              ┌──────────────────────────┼──────────────────────────┐
              ▼                          ▼                          ▼
      Fast CLI (`veloq`)      Native Rust TUI (`veloq ui`)   JSON API (`veloq serve`)
```

---

## Installation

### Option 1: Download Prebuilt Binary (No Rust Required!)

Grab the latest executable for **Windows**, **Linux**, or **macOS** from [**GitHub Releases**](https://github.com/Kimobest/veloq/releases):

* **Windows:** Download `veloq-windows-x86_64.zip`, unzip, and run `veloq.exe`.
* **Linux:** Download `veloq-linux-x86_64.tar.gz`, extract, and move `veloq` to `/usr/local/bin`.
* **macOS (Apple Silicon):** Download `veloq-macos-arm64.tar.gz`, extract, and move `veloq` to `/usr/local/bin`.

### Option 2: Build from Source with Cargo

```bash
git clone https://github.com/Kimobest/veloq.git
cd veloq
cargo install --path .
```

---

## Quick Start

### 1. Instant Zero-Setup Demo (Recommended First Run!)

Try Veloq in 1 second using the built-in 16-document AI & Rust showcase dataset:

```bash
# Run sample hybrid queries in your terminal
veloq demo

# Launch the interactive Terminal UI right away!
veloq ui
```

### 2. Index Your Own Folder (Markdown, Notes, Docs, Source Code)

```bash
# Recursively chunk, embed, and index any directory into my.veloq
veloq index ./demo-docs --index my.veloq

# Open the interactive Terminal UI on your own index
veloq ui --index my.veloq

# Hybrid CLI search (HNSW + BM25 fused via RRF)
veloq search "HNSW multi-layer proximity graph" --index my.veloq

# Switch modes: hybrid | vector | exact | bm25
veloq search "rust arena memory" --index my.veloq --mode bm25 -k 5

# Works seamlessly with Arabic documents too!
veloq search "البحث الهجين بالذكاء الاصطناعي" --index my.veloq

# Inspect HNSW graph layers, degree, and BM25 vocabulary
veloq stats --index my.veloq
```

### 3. Add a Single Document or Custom Raw Vector

```bash
veloq add \
  --id "rag-note-1" \
  --title "Hybrid RAG Best Practices" \
  --content "Combining dense HNSW embeddings with BM25 via RRF improves retrieval recall." \
  --tags "rag,ai,search" \
  --index my.veloq
```

### 4. Start the Pure JSON REST API Server (for Python / RAG apps)

```bash
veloq serve --index my.veloq --port 7878
```

### 5. Run the Built-in HNSW vs Brute-Force Benchmark

```bash
veloq bench --vectors 10000 --dim 128 --queries 200 --top-k 10
```

---

## Benchmarks

<!-- BENCHMARK_TABLE_START -->
Measured with `veloq bench --vectors 10000 --dim 128 --queries 200 --top-k 10` (`M=16`, `ef_construction=100`):

* **HNSW Index Build:** `4230.1 ms` (2,364 vectors/sec • 4 layers • avg layer-0 degree `32.0`)

| Engine | Recall@10 | Avg Latency | p99 Latency | Throughput (QPS) | Speedup vs Exact |
|---|---:|---:|---:|---:|---:|
| Brute-Force (Exact) | 100.0% | 0.565 ms | 0.734 ms | **1,770** | **1.00x** |
| **HNSW (ef=16)** | 99.8% | 0.028 ms | 0.093 ms | **35,628** | **20.13x** |
| **HNSW (ef=32)** | 100.0% | 0.034 ms | 0.110 ms | **29,700** | **16.78x** |
| **HNSW (ef=64)** | 100.0% | 0.045 ms | 0.129 ms | **22,153** | **12.51x** |
| **HNSW (ef=128)** | 100.0% | 0.074 ms | 0.139 ms | **13,424** | **7.58x** |
| **HNSW ef=64 (Rayon)** | 100.0% | 0.011 ms | 0.011 ms | **91,752** | **51.83x** |
<!-- BENCHMARK_TABLE_END -->

---

## REST API

When running `veloq serve`, every JSON endpoint is available at `http://127.0.0.1:7878`:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | JSON API manifest and endpoint list |
| `GET` | `/api/health` | Health check and version info |
| `GET` | `/api/stats` | Index statistics (docs, dims, HNSW layers, avg degree, BM25 vocab) |
| `POST` | `/api/search` | Hybrid / Vector / Exact / BM25 search (text or raw `vector` array) |
| `GET` | `/api/search?q=...&mode=hybrid&k=5` | Quick GET search endpoint |
| `POST` | `/api/documents` | Upsert a document (auto-embedded or with custom OpenAI/Ollama `vector`) |
| `GET` | `/api/documents` | List indexed documents (`?limit=50&offset=0`) |
| `DELETE` | `/api/documents/:id` | Soft-delete a document by ID |
| `POST` | `/api/bench` | Run a live HNSW vs Brute-Force benchmark and return JSON metrics |

### Python Integration Example

```python
import requests

# Upsert a document (or pass your own SentenceTransformers/OpenAI vector!)
requests.post("http://127.0.0.1:7878/api/documents", json={
    "id": "paper-1",
    "title": "Efficient HNSW Retrieval",
    "content": "Multi-layer navigable small world graphs achieve O(log N) ANN search.",
    "tags": ["vectors", "rag"],
})

# Run hybrid RRF search
resp = requests.post("http://127.0.0.1:7878/api/search", json={
    "query": "logarithmic approximate nearest neighbor search",
    "mode": "hybrid",
    "top_k": 5,
    "alpha": 0.55,
}).json()

print(f"Found {len(resp['hits'])} hits in {resp['took_ms']:.2f} ms")
for hit in resp["hits"]:
    print(f"  [{hit['score']:.4f}] {hit['title']} ({hit['source']})")
```

---

## Using Veloq as a Rust Library

```rust
use veloq::{Document, IndexConfig, SearchMode, SearchRequest, VeloqIndex};
use std::collections::HashMap;

fn main() -> veloq::Result<()> {
    let mut index = VeloqIndex::new(IndexConfig::default())?;
    index.upsert_document(
        Document {
            id: "doc-1".into(),
            title: "Rust Vector Search".into(),
            content: "HNSW + BM25 hybrid retrieval in pure Rust.".into(),
            source: "notes.md".into(),
            tags: vec!["rust".into(), "ai".into()],
            metadata: HashMap::new(),
        },
        None, // Auto-embed locally, or pass Some(your_embedding_vec)
    )?;

    let mut req = SearchRequest::text("hybrid retrieval in Rust", 3);
    req.mode = SearchMode::Hybrid;
    let res = index.search(&req)?;
    println!("Top hit: {} ({:.2} ms)", res.hits[0].title, res.took_ms);
    Ok(())
}
```

---

## Project Structure

```text
veloq/
├── assets/               # Logo, README banner, TUI showcase, demo GIF & explainer video
├── demo-docs/            # Ready-to-index sample docs (English & Arabic)
├── src/
│   ├── metric.rs         # 4-way unrolled Cosine, Dot, and Euclidean L2 math
│   ├── embedder.rs       # Deterministic offline subword + bigram feature-hashing embedder
│   ├── bm25.rs           # Okapi BM25 inverted index & snippet extractor
│   ├── hnsw.rs           # Arena-based HNSW graph (Algorithm 4 heuristic) + exact scan
│   ├── index.rs          # Unified VeloqIndex, RRF hybrid fusion & atomic persistence
│   ├── ingest.rs         # Rayon parallel directory walker & overlapping text chunker
│   ├── bench.rs          # Reproducible HNSW vs Brute-Force Recall@K benchmark suite
│   ├── tui.rs            # Interactive Terminal UI (ratatui + crossterm)
│   ├── server.rs         # JSON Axum REST API server
│   ├── demo.rs           # Curated 16-document AI/Rust showcase dataset
│   └── main.rs           # Colored Clap CLI
└── tests/
    └── integration_tests.rs
```

---

## License

MIT &copy; 2026 [Kareem Alaa](https://github.com/Kimobest)
