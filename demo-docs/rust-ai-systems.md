# Why Rust Excels for AI Infrastructure

Modern AI infrastructure projects—including Qdrant, Polars, Ruff, HuggingFace Tokenizers, and Candle—choose Rust for predictable tail latency and zero garbage-collection pauses.

Key patterns used inside Veloq:
1. **Index-based Arena Graphs** (`Vec<Node>` instead of `Rc<RefCell<Node>>`) for tight CPU cache locality.
2. **4-way Unrolled Vector Math** enabling LLVM SIMD auto-vectorization (AVX2 / NEON).
3. **Rayon Parallelism** for multi-core file ingestion, chunking, embedding, and parallel exact scan.
4. **Single-Binary Deployment** packing the HNSW graph, BM25 index, native `ratatui` Terminal UI, and Axum JSON API into one pure-Rust executable.
