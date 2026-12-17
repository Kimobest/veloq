use crate::error::Result;
use crate::index::{Document, IndexConfig, VeloqIndex};
use std::collections::HashMap;

/// Build a ready-to-explore showcase index populated with curated AI, Rust, and Systems knowledge.
/// Lets first-time users test hybrid search, vector similarity, BM25, and the Web UI in 1 second.
pub fn build_demo_index() -> Result<VeloqIndex> {
    let mut index = VeloqIndex::new(IndexConfig::default())?;
    let docs = demo_documents();
    let items: Vec<(Document, Option<Vec<f32>>)> = docs.into_iter().map(|d| (d, None)).collect();
    index.upsert_batch_parallel(items)?;
    Ok(index)
}

pub fn demo_documents() -> Vec<Document> {
    let raw: &[(&str, &str, &str, &[&str], &str)] = &[
        (
            "hnsw-algorithm",
            "Hierarchical Navigable Small World (HNSW) Graphs",
            "docs/hnsw.md",
            &["vectors", "algorithms", "ann"],
            "HNSW is a multi-layer proximity graph for approximate nearest neighbor search. Upper layers act like express highways with long-range edges, while layer 0 preserves dense local neighborhoods. Greedy descent from the top entry point followed by a beam search with width ef_search yields logarithmic O(log N) query latency with 95-99% Recall@10.",
        ),
        (
            "bm25-ranking",
            "Okapi BM25 Probabilistic Keyword Ranking",
            "docs/bm25.md",
            &["search", "nlp", "algorithms"],
            "Okapi BM25 scores documents against a lexical query using Inverse Document Frequency (IDF) and saturating term frequency controlled by k1 and document length normalization b. Unlike pure vector embeddings, BM25 excels at exact error codes, identifiers, acronyms, function names, and rare domain jargon.",
        ),
        (
            "reciprocal-rank-fusion",
            "Reciprocal Rank Fusion (RRF) for Hybrid RAG",
            "docs/hybrid-rrf.md",
            &["rag", "search", "ai"],
            "Hybrid search fuses dense semantic vector retrieval with sparse BM25 keyword retrieval using Reciprocal Rank Fusion: score(d) = sum(weight / (k + rank_i(d))). Because RRF relies on ranks rather than raw uncalibrated score scales, it consistently outperforms standalone vector or keyword search in RAG pipelines.",
        ),
        (
            "rust-ownership",
            "Rust Ownership, Borrowing, and Arena Graph Design",
            "docs/rust-memory.md",
            &["rust", "systems", "performance"],
            "In Rust, every value has a single owner and the borrow checker prevents data races and use-after-free bugs at compile time with zero garbage collection pauses. For graph structures like HNSW, storing nodes contiguously in a Vec arena and referencing neighbors by integer indices avoids Rc<RefCell<T>> overhead and improves CPU cache locality.",
        ),
        (
            "simd-vector-math",
            "Auto-Vectorized SIMD Dot Product and Cosine Similarity",
            "docs/simd-math.md",
            &["rust", "performance", "vectors"],
            "Pre-normalizing vectors to unit L2 length reduces cosine similarity to a single dot product. Four-way loop unrolling exposes independent floating-point accumulators so LLVM emits AVX2, SSE, or ARM NEON SIMD vector instructions automatically, multiplying throughput on high-dimensional embeddings.",
        ),
        (
            "rayon-parallelism",
            "Data Parallelism in Rust with Rayon Work Stealing",
            "docs/rayon.md",
            &["rust", "concurrency", "performance"],
            "Rayon turns sequential iterators into parallel multi-core pipelines with into_par_iter() using a lock-free work-stealing thread pool. Veloq uses Rayon to read files, chunk markdown documents, generate embeddings, and execute parallel exact vector scans across every CPU core safely.",
        ),
        (
            "rag-chunking",
            "Document Chunking Strategies with Sliding Overlap",
            "docs/rag-chunking.md",
            &["rag", "llm", "ai"],
            "Effective Retrieval-Augmented Generation splits long documents into overlapping chunks aligned to paragraph and sentence boundaries. Overlap prevents critical facts from being severed across chunk borders, improving retrieval accuracy for downstream LLM context windows.",
        ),
        (
            "transformer-attention",
            "Scaled Dot-Product Attention and KV-Cache in LLMs",
            "docs/transformers.md",
            &["llm", "deep-learning", "ai"],
            "Transformer models compute contextual representations via Multi-Head Scaled Dot-Product Attention: softmax(QK^T / sqrt(d_k)) V. During autoregressive token generation, caching past Key and Value tensors (KV-Cache) avoids redundant O(n^2) recomputation and cuts inference latency dramatically.",
        ),
        (
            "onnx-inference",
            "Deploying ONNX Neural Models with Low Latency",
            "docs/onnx-serving.md",
            &["mlops", "deep-learning", "deployment"],
            "Exporting PyTorch or scikit-learn models to ONNX enables cross-platform inference without Python runtime overhead. Combining dynamic request batching with an asynchronous Rust HTTP server like Axum achieves predictable p99 latency under heavy concurrent traffic.",
        ),
        (
            "axum-rest-api",
            "Building Async Microservices with Tokio and Axum",
            "docs/axum-api.md",
            &["rust", "web", "backend"],
            "Axum is a modular, ergonomic async web framework built on Tokio and Hyper. Type-safe extractors parse JSON payloads and query parameters cleanly, while Arc<RwLock<State>> allows dozens of concurrent search queries to read an in-memory index simultaneously without blocking.",
        ),
        (
            "pyo3-extensions",
            "Accelerating Python AI Pipelines with Rust and PyO3",
            "docs/pyo3.md",
            &["rust", "python", "ai"],
            "Modern AI tools like Polars, Ruff, Pydantic-core, and HuggingFace Tokenizers achieve 10x to 100x speedups by writing compute-heavy inner loops in Rust and exposing native Python modules through PyO3 and Maturin while releasing the Python GIL.",
        ),
        (
            "feature-hashing",
            "CountSketch Subword Embeddings for Offline Search",
            "docs/embeddings.md",
            &["vectors", "nlp", "algorithms"],
            "Signed feature hashing projects word tokens, bigrams, and character n-grams into a compact fixed-size dense vector space. By the Johnson-Lindenstrauss lemma, random projections approximately preserve pairwise inner products while capturing typos, morphological stems, and multi-language tokens offline.",
        ),
        (
            "arabic-ai-search",
            "دعم البحث العربي والذكاء الاصطناعي في محركات البحث الهجينة",
            "docs/arabic-search.md",
            &["arabic", "ai", "search"],
            "يدعم محرك البحث الهجين Veloq النصوص العربية والإنجليزية معاً عبر تقطيع Unicode ذكي ودمج خوارزمية BM25 مع البحث المتجهي HNSW، مما يتيح البحث السريع في الملفات والملاحظات والمقالات العربية بدقة عالية وبدون الحاجة للإنترنت.",
        ),
        (
            "evaluation-metrics",
            "Measuring Search Quality: Recall@K, MRR, and NDCG",
            "docs/eval-metrics.md",
            &["ai", "search", "evaluation"],
            "Approximate vector indexes trade tiny recall drops for massive latency wins. Recall@K measures the fraction of true exact nearest neighbors recovered by HNSW, while MRR (Mean Reciprocal Rank) and NDCG@K evaluate how prominently the most relevant document appears at the top of search results.",
        ),
        (
            "atomic-persistence",
            "Crash-Safe Binary Snapshots and Atomic File Saves",
            "docs/persistence.md",
            &["systems", "rust", "database"],
            "Veloq serializes its HNSW graph, BM25 inverted postings, and document metadata into a compact versioned binary file prefixed with a magic header. Writes flush to a temporary file with fsync before atomically swapping into place so crashes never corrupt your index.",
        ),
        (
            "quantization-future",
            "Scalar Quantization and Memory Compression for Vectors",
            "docs/quantization.md",
            &["vectors", "performance", "ai"],
            "Compressing 32-bit floating-point embeddings into 8-bit integers (SQ8) or binary codes cuts RAM consumption by 4x to 32x. Combining coarse quantized candidate retrieval with full-precision float32 rescoring keeps Recall@10 near exact levels at a fraction of the memory footprint.",
        ),
    ];

    raw.iter()
        .map(|(id, title, source, tags, content)| Document {
            id: (*id).to_string(),
            title: (*title).to_string(),
            source: (*source).to_string(),
            content: (*content).to_string(),
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
            metadata: HashMap::from([("dataset".into(), "demo".into())]),
        })
        .collect()
}
