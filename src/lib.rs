//! # Veloq
//!
//! Blazing-fast local Hybrid Search Engine & Embedded Vector Database in Rust.
//!
//! Combines:
//! - **HNSW** approximate nearest-neighbor vector graph + exact brute-force scan
//! - **Okapi BM25** full-text inverted index (Unicode-aware: English, Arabic, code)
//! - **Reciprocal Rank Fusion (RRF)** hybrid ranking
//! - Zero-dependency deterministic local semantic subword embedder (plus raw vector API)
//! - **Rayon** multi-core indexing & parallel batch execution
//! - Crash-safe atomic binary disk persistence
//! - Native interactive **Terminal UI (TUI)** powered by `ratatui` + `crossterm`
//! - Pure JSON **Axum** REST API for Python and application integration

pub mod bench;
pub mod bm25;
pub mod demo;
pub mod embedder;
pub mod error;
pub mod hnsw;
pub mod index;
pub mod ingest;
pub mod metric;
pub mod server;
pub mod tui;

pub use bench::{run_benchmark, BenchParams, BenchReport, BenchRow};
pub use bm25::Bm25Index;
pub use embedder::LocalEmbedder;
pub use error::{Result, VeloqError};
pub use hnsw::{HnswConfig, HnswIndex, VectorHit};
pub use index::{
    Document, IndexConfig, IndexStats, SearchHit, SearchMode, SearchRequest, SearchResponse,
    VeloqIndex,
};
pub use ingest::{ingest_path, IngestConfig, IngestSummary};
pub use metric::DistanceMetric;
