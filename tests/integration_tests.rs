use std::collections::HashMap;
use tempfile::tempdir;
use veloq::bench::{run_benchmark, BenchParams};
use veloq::demo::build_demo_index;
use veloq::ingest::{ingest_path, IngestConfig};
use veloq::{Document, IndexConfig, SearchMode, SearchRequest, VeloqIndex};

#[test]
fn test_hybrid_vector_and_bm25_search_on_demo() {
    let idx = build_demo_index().expect("demo index should build");
    assert_eq!(idx.active_docs(), 16);

    // Hybrid query for HNSW
    let mut req = SearchRequest::text("HNSW multi-layer graph approximate nearest neighbor", 3);
    req.mode = SearchMode::Hybrid;
    let resp = idx.search(&req).unwrap();
    assert_eq!(resp.hits.len(), 3);
    assert_eq!(resp.hits[0].id, "hnsw-algorithm");

    // Arabic query should retrieve the Arabic doc first
    let req_ar = SearchRequest::text("البحث الهجين بالذكاء الاصطناعي", 3);
    let resp_ar = idx.search(&req_ar).unwrap();
    assert!(!resp_ar.hits.is_empty());
    assert_eq!(resp_ar.hits[0].id, "arabic-ai-search");

    // Tag filter should restrict results
    let mut req_tag = SearchRequest::text("rust performance", 5);
    req_tag.tag = Some("python".into());
    let resp_tag = idx.search(&req_tag).unwrap();
    assert_eq!(resp_tag.hits.len(), 1);
    assert_eq!(resp_tag.hits[0].id, "pyo3-extensions");
}

#[test]
fn test_custom_raw_vector_and_upsert_delete() {
    let mut idx = VeloqIndex::new(IndexConfig {
        dim: 4,
        ..IndexConfig::default()
    })
    .unwrap();

    idx.upsert_document(
        Document {
            id: "v1".into(),
            title: "Alpha".into(),
            content: "first vector".into(),
            source: "api".into(),
            tags: vec![],
            metadata: HashMap::new(),
        },
        Some(vec![1.0, 0.0, 0.0, 0.0]),
    )
    .unwrap();

    idx.upsert_document(
        Document {
            id: "v2".into(),
            title: "Beta".into(),
            content: "second vector".into(),
            source: "api".into(),
            tags: vec![],
            metadata: HashMap::new(),
        },
        Some(vec![0.0, 1.0, 0.0, 0.0]),
    )
    .unwrap();

    let req = SearchRequest {
        query: None,
        vector: Some(vec![0.95, 0.05, 0.0, 0.0]),
        top_k: 2,
        mode: SearchMode::Vector,
        ef_search: Some(32),
        rrf_k: 60.0,
        alpha: 1.0,
        tag: None,
        source_prefix: None,
    };
    let resp = idx.search(&req).unwrap();
    assert_eq!(resp.hits[0].id, "v1");

    // Delete v1 and ensure v2 becomes top result
    assert!(idx.delete_document("v1"));
    assert_eq!(idx.active_docs(), 1);
    let resp_after = idx.search(&req).unwrap();
    assert_eq!(resp_after.hits.len(), 1);
    assert_eq!(resp_after.hits[0].id, "v2");
}

#[test]
fn test_persistence_roundtrip_and_directory_ingest() {
    let dir = tempdir().unwrap();
    let docs_dir = dir.path().join("notes");
    std::fs::create_dir_all(&docs_dir).unwrap();

    std::fs::write(
        docs_dir.join("transformers.md"),
        "# Transformer Architecture\n\nSelf-attention computes compatibility scores across tokens using Query, Key, and Value projections.",
    )
    .unwrap();
    std::fs::write(
        docs_dir.join("rust_guide.md"),
        "# Rust Concurrency\n\nFearless concurrency with Send, Sync, channels, and Rayon parallel iterators.",
    )
    .unwrap();

    let mut idx = VeloqIndex::new(IndexConfig::default()).unwrap();
    let summary = ingest_path(&mut idx, &docs_dir, &IngestConfig::default()).unwrap();
    assert_eq!(summary.files_scanned, 2);
    assert_eq!(summary.chunks_indexed, 2);

    let save_path = dir.path().join("test.veloq");
    let bytes = idx.save(&save_path).unwrap();
    assert!(bytes > 64);

    let reloaded = VeloqIndex::load(&save_path).unwrap();
    assert_eq!(reloaded.active_docs(), 2);

    let resp = reloaded
        .search(&SearchRequest::text("Rayon parallel concurrency", 2))
        .unwrap();
    assert_eq!(resp.hits[0].source, "rust_guide.md");
}

#[test]
fn test_benchmark_engine_smoke() {
    let rep = run_benchmark(&BenchParams {
        num_vectors: 500,
        dim: 32,
        num_queries: 25,
        top_k: 5,
        m: 12,
        ef_construction: 60,
    })
    .unwrap();

    assert_eq!(rep.num_vectors, 500);
    assert!(rep.rows.len() >= 5);
    let high_ef = rep.rows.last().unwrap();
    assert!(
        high_ef.recall_at_k >= 0.90,
        "expected Recall@5 >= 0.90, got {}",
        high_ef.recall_at_k
    );
}
