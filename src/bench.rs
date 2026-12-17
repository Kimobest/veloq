use crate::error::Result;
use crate::hnsw::{HnswConfig, HnswIndex};
use crate::metric::{normalized, DistanceMetric};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

/// Parameters for running a synthetic HNSW vs Brute-Force benchmark.
#[derive(Debug, Clone, Deserialize)]
pub struct BenchParams {
    #[serde(default = "default_vectors")]
    pub num_vectors: usize,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default = "default_queries")]
    pub num_queries: usize,
    #[serde(default = "default_k")]
    pub top_k: usize,
    #[serde(default = "default_m")]
    pub m: usize,
    #[serde(default = "default_ef_c")]
    pub ef_construction: usize,
}

fn default_vectors() -> usize {
    5_000
}
fn default_dim() -> usize {
    128
}
fn default_queries() -> usize {
    150
}
fn default_k() -> usize {
    10
}
fn default_m() -> usize {
    16
}
fn default_ef_c() -> usize {
    100
}

impl Default for BenchParams {
    fn default() -> Self {
        Self {
            num_vectors: 5_000,
            dim: 128,
            num_queries: 150,
            top_k: 10,
            m: 16,
            ef_construction: 100,
        }
    }
}

/// Metrics for a single search configuration row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRow {
    pub engine: String,
    pub ef_search: Option<usize>,
    pub recall_at_k: f64,
    pub avg_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub qps: f64,
    pub speedup_vs_exact: f64,
}

/// Complete structured benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub num_vectors: usize,
    pub dim: usize,
    pub num_queries: usize,
    pub top_k: usize,
    pub m: usize,
    pub ef_construction: usize,
    pub build_time_ms: f64,
    pub build_vectors_per_sec: f64,
    pub hnsw_layers: usize,
    pub avg_layer0_degree: f32,
    pub rows: Vec<BenchRow>,
}

/// Run a reproducible benchmark comparing Exact Brute-Force vs HNSW across multiple `ef_search` settings.
pub fn run_benchmark(params: &BenchParams) -> Result<BenchReport> {
    let n = params.num_vectors.max(100);
    let dim = params.dim.max(8);
    let q_count = params.num_queries.max(10);
    let k = params.top_k.clamp(1, n);

    let mut rng = ChaCha8Rng::seed_from_u64(0x5645_4C4F_515F_4245);

    // Generate clustered vectors on the unit hypersphere mirroring real embedding geometry
    // (intra-topic cosine similarity ~0.60-0.85, inter-topic ~0.0-0.25).
    let num_clusters = (n / 100).clamp(12, 80);
    let centroids: Vec<Vec<f32>> = (0..num_clusters)
        .map(|_| {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            normalized(&v)
        })
        .collect();

    let noise_scale = (1.1 / (dim as f32).sqrt()).clamp(0.05, 0.22);

    let dataset: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let c = &centroids[i % num_clusters];
            let v: Vec<f32> = c
                .iter()
                .map(|&val| val + rng.gen_range(-noise_scale..noise_scale))
                .collect();
            normalized(&v)
        })
        .collect();

    let queries: Vec<Vec<f32>> = (0..q_count)
        .map(|i| {
            let c = &centroids[(i * 7) % num_clusters];
            let v: Vec<f32> = c
                .iter()
                .map(|&val| val + rng.gen_range(-(noise_scale * 1.15)..(noise_scale * 1.15)))
                .collect();
            normalized(&v)
        })
        .collect();

    let cfg = HnswConfig {
        dim,
        metric: DistanceMetric::Cosine,
        m: params.m.max(4),
        m_max0: params.m.max(4) * 2,
        ef_construction: params.ef_construction.max(20),
        ef_search: 64,
    };

    let mut hnsw = HnswIndex::new(cfg)?;

    let build_start = Instant::now();
    for (slot, vec) in dataset.iter().enumerate() {
        hnsw.insert(slot, vec)?;
    }
    let build_time_ms = build_start.elapsed().as_secs_f64() * 1000.0;
    let build_vps = (n as f64) / (build_time_ms / 1000.0).max(1e-6);

    // 1. Exact Brute-Force baseline (single-threaded) & ground-truth sets
    let mut ground_truth: Vec<HashSet<usize>> = Vec::with_capacity(q_count);
    let mut exact_latencies = Vec::with_capacity(q_count);
    for q in &queries {
        let t0 = Instant::now();
        let hits = hnsw.search_exact(q, k, false)?;
        exact_latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
        ground_truth.push(hits.into_iter().map(|h| h.slot).collect());
    }
    let exact_row = summarize_row(
        "Brute-Force (Exact)".to_string(),
        None,
        1.0,
        &mut exact_latencies,
        None,
    );
    let baseline_avg = exact_row.avg_latency_ms;

    let mut rows = vec![exact_row];

    // 2. HNSW across ef_search ladder
    for ef in [16usize, 32, 64, 128] {
        let mut latencies = Vec::with_capacity(q_count);
        let mut recall_sum = 0.0;
        for (qi, q) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let hits = hnsw.search(q, k, Some(ef))?;
            latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

            let matched = hits
                .iter()
                .filter(|h| ground_truth[qi].contains(&h.slot))
                .count();
            recall_sum += matched as f64 / k as f64;
        }
        let recall = recall_sum / q_count as f64;
        rows.push(summarize_row(
            format!("HNSW (ef={ef})"),
            Some(ef),
            recall,
            &mut latencies,
            Some(baseline_avg),
        ));
    }

    // 3. Multi-core Rayon Batch HNSW (ef=64) measuring real concurrent throughput
    use rayon::prelude::*;
    let batch_start = Instant::now();
    let batch_results: Vec<Vec<usize>> = queries
        .par_iter()
        .map(|q| {
            hnsw.search(q, k, Some(64))
                .map(|hits| hits.into_iter().map(|h| h.slot).collect())
                .unwrap_or_default()
        })
        .collect();
    let batch_wall_ms = batch_start.elapsed().as_secs_f64() * 1000.0;
    let batch_recall: f64 = batch_results
        .iter()
        .enumerate()
        .map(|(qi, ids)| {
            ids.iter()
                .filter(|id| ground_truth[qi].contains(id))
                .count() as f64
                / k as f64
        })
        .sum::<f64>()
        / q_count as f64;
    let eff_avg_ms = batch_wall_ms / q_count as f64;
    let batch_qps = (q_count as f64) / (batch_wall_ms / 1000.0).max(1e-6);
    rows.push(BenchRow {
        engine: "HNSW ef=64 (Rayon)".to_string(),
        ef_search: Some(64),
        recall_at_k: batch_recall,
        avg_latency_ms: eff_avg_ms,
        p50_latency_ms: eff_avg_ms,
        p95_latency_ms: eff_avg_ms,
        p99_latency_ms: eff_avg_ms,
        qps: batch_qps,
        speedup_vs_exact: baseline_avg / eff_avg_ms.max(1e-6),
    });

    Ok(BenchReport {
        num_vectors: n,
        dim,
        num_queries: q_count,
        top_k: k,
        m: params.m.max(4),
        ef_construction: params.ef_construction.max(20),
        build_time_ms,
        build_vectors_per_sec: build_vps,
        hnsw_layers: hnsw.max_level() + 1,
        avg_layer0_degree: hnsw.avg_layer0_degree(),
        rows,
    })
}

fn summarize_row(
    engine: String,
    ef_search: Option<usize>,
    recall_at_k: f64,
    latencies_ms: &mut [f64],
    baseline_avg_ms: Option<f64>,
) -> BenchRow {
    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let total_ms: f64 = latencies_ms.iter().sum();
    let count = latencies_ms.len().max(1) as f64;
    let avg = total_ms / count;
    let p50 = percentile(latencies_ms, 0.50);
    let p95 = percentile(latencies_ms, 0.95);
    let p99 = percentile(latencies_ms, 0.99);
    let qps = if avg > 0.0 { 1000.0 / avg } else { 0.0 };
    let speedup = match baseline_avg_ms {
        Some(base) if avg > 0.0 => base / avg,
        _ => 1.0,
    };

    BenchRow {
        engine,
        ef_search,
        recall_at_k,
        avg_latency_ms: avg,
        p50_latency_ms: p50,
        p95_latency_ms: p95,
        p99_latency_ms: p99,
        qps,
        speedup_vs_exact: speedup,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
