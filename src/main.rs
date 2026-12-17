use clap::{Parser, Subcommand};
use colored::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process;
use std::time::Instant;
use veloq::bench::{run_benchmark, BenchParams, BenchReport};
use veloq::demo::build_demo_index;
use veloq::ingest::{ingest_path, IngestConfig};
use veloq::tui::run_tui;
use veloq::{
    DistanceMetric, Document, IndexConfig, SearchMode, SearchRequest, SearchResponse, VeloqIndex,
};

#[derive(Parser)]
#[command(
    name = "veloq",
    version,
    about = "Veloq — Blazing-fast Hybrid Search Engine (HNSW Vectors + Okapi BM25 + RRF) with Terminal UI & JSON API",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Recursively index a file or directory of docs/notes/code into a .veloq binary index
    Index {
        /// File or folder path to index
        path: PathBuf,
        /// Output index file path
        #[arg(short, long, default_value = "veloq.idx")]
        index: PathBuf,
        /// Append/update existing index instead of rebuilding from scratch
        #[arg(long)]
        append: bool,
        /// Embedding vector dimensionality
        #[arg(long, default_value_t = 256)]
        dim: usize,
        /// Distance metric: cosine, dot, euclidean
        #[arg(long, default_value = "cosine")]
        metric: String,
        /// HNSW max links per layer (M)
        #[arg(long, default_value_t = 16)]
        m: usize,
        /// HNSW construction beam width (ef_construction)
        #[arg(long, default_value_t = 100)]
        ef_construction: usize,
        /// Chunk size in characters
        #[arg(long, default_value_t = 900)]
        chunk_size: usize,
        /// Overlap between adjacent chunks in characters
        #[arg(long, default_value_t = 140)]
        overlap: usize,
    },

    /// Query a .veloq index using Hybrid (RRF), Vector (HNSW), Exact, or BM25 search
    Search {
        /// Search query text
        query: String,
        /// Path to .veloq index file
        #[arg(short, long, default_value = "veloq.idx")]
        index: PathBuf,
        /// Number of results to return
        #[arg(short = 'k', long, default_value_t = 5)]
        top_k: usize,
        /// Retrieval mode: hybrid, vector, exact, bm25
        #[arg(short, long, default_value = "hybrid")]
        mode: String,
        /// Hybrid weight for vector rank in [0.0, 1.0] (default 0.55)
        #[arg(long, default_value_t = 0.55)]
        alpha: f32,
        /// Override HNSW ef_search beam width
        #[arg(long)]
        ef_search: Option<usize>,
        /// Filter results by tag
        #[arg(long)]
        tag: Option<String>,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },

    /// Launch the interactive Terminal UI (live search + score gauges + benchmark)
    Ui {
        /// Path to .veloq index file (uses built-in 16-doc showcase dataset if omitted)
        #[arg(short, long)]
        index: Option<PathBuf>,
        /// Optional initial search query
        #[arg(short, long)]
        query: Option<String>,
    },

    /// Add or update a single document (with optional custom embedding vector)
    Add {
        /// Unique document ID
        #[arg(long)]
        id: String,
        /// Document title
        #[arg(long)]
        title: String,
        /// Document body text
        #[arg(long)]
        content: String,
        /// Optional source label or file path
        #[arg(long, default_value = "cli")]
        source: String,
        /// Comma-separated tags (e.g. rust,ai,rag)
        #[arg(long)]
        tags: Option<String>,
        /// Optional comma-separated raw float vector (e.g. "0.1,-0.3,...")
        #[arg(long)]
        vector: Option<String>,
        /// Path to .veloq index file (created if missing)
        #[arg(short, long, default_value = "veloq.idx")]
        index: PathBuf,
        /// Vector dimensionality when creating a brand-new index
        #[arg(long, default_value_t = 256)]
        dim: usize,
    },

    /// Start the JSON REST API server (Axum) for Python / app integration
    Serve {
        /// Path to .veloq index file (optional: starts with curated demo dataset if omitted/missing)
        #[arg(short, long)]
        index: Option<PathBuf>,
        /// Host address to bind
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port to listen on
        #[arg(short, long, default_value_t = 7878)]
        port: u16,
    },

    /// Run a reproducible HNSW vs Brute-Force throughput & Recall@K benchmark
    Bench {
        /// Number of synthetic vectors to index
        #[arg(short = 'n', long, default_value_t = 5000)]
        vectors: usize,
        /// Vector dimensionality
        #[arg(short, long, default_value_t = 128)]
        dim: usize,
        /// Number of benchmark queries
        #[arg(short, long, default_value_t = 150)]
        queries: usize,
        /// Top-K neighbors for Recall@K
        #[arg(short = 'k', long, default_value_t = 10)]
        top_k: usize,
        /// HNSW M parameter
        #[arg(long, default_value_t = 16)]
        m: usize,
        /// HNSW ef_construction parameter
        #[arg(long, default_value_t = 100)]
        ef_construction: usize,
        /// Output benchmark results as JSON
        #[arg(long)]
        json: bool,
    },

    /// Inspect statistics and graph diagnostics for an existing index
    Stats {
        /// Path to .veloq index file
        #[arg(short, long, default_value = "veloq.idx")]
        index: PathBuf,
    },

    /// Instant zero-setup showcase: runs curated hybrid searches or launches the native Rust TUI
    Demo {
        /// Launch the interactive Terminal UI right away
        #[arg(long)]
        ui: bool,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli).await {
        eprintln!("{} {}", "error:".bright_red().bold(), err);
        process::exit(1);
    }
}

async fn run(cli: Cli) -> veloq::Result<()> {
    match cli.command {
        Commands::Index {
            path,
            index,
            append,
            dim,
            metric,
            m,
            ef_construction,
            chunk_size,
            overlap,
        } => {
            print_banner();
            let dist_metric = DistanceMetric::from_name(&metric).ok_or_else(|| {
                veloq::VeloqError::Config(format!(
                    "unknown metric '{metric}' (use cosine, dot, or euclidean)"
                ))
            })?;

            let mut idx = if append && index.exists() {
                println!(
                    "{} Loading existing index {}...",
                    "→".cyan().bold(),
                    index.display()
                );
                VeloqIndex::load(&index)?
            } else {
                VeloqIndex::new(IndexConfig {
                    dim,
                    metric: dist_metric,
                    m,
                    ef_construction,
                    ef_search: 64,
                })?
            };

            let t0 = Instant::now();
            let cfg = IngestConfig {
                chunk_size,
                chunk_overlap: overlap,
                ..IngestConfig::default()
            };
            let summary = ingest_path(&mut idx, &path, &cfg)?;
            let bytes_saved = idx.save(&index)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let st = idx.stats();

            println!(
                "{} Indexed {} files ({} chunks, {:.1} KB text) in {:.1} ms",
                "✓".bright_green().bold(),
                summary.files_scanned.to_string().bold(),
                summary.chunks_indexed.to_string().bright_cyan().bold(),
                summary.total_bytes as f64 / 1024.0,
                elapsed_ms
            );
            println!(
                "  {} Saved {} ({:.1} KB) • HNSW: {} layers, avg degree {:.1} • BM25 vocab: {} terms",
                "•".dimmed(),
                index.display().to_string().bright_white(),
                bytes_saved as f64 / 1024.0,
                st.hnsw_layers,
                st.hnsw_avg_degree,
                st.bm25_vocab_size
            );
        }

        Commands::Search {
            query,
            index,
            top_k,
            mode,
            alpha,
            ef_search,
            tag,
            json,
        } => {
            let idx = VeloqIndex::load(&index)?;
            let search_mode = SearchMode::from_name(&mode).ok_or_else(|| {
                veloq::VeloqError::InvalidQuery(format!(
                    "unknown mode '{mode}' (use hybrid, vector, exact, or bm25)"
                ))
            })?;

            let req = SearchRequest {
                query: Some(query),
                vector: None,
                top_k,
                mode: search_mode,
                ef_search,
                rrf_k: 60.0,
                alpha,
                tag,
                source_prefix: None,
            };
            let resp = idx.search(&req)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&resp).unwrap_or_default()
                );
            } else {
                print_search_response(&resp);
            }
        }

        Commands::Ui { index, query } => {
            let idx = match index {
                Some(path) => VeloqIndex::load(&path)?,
                None => build_demo_index()?,
            };
            run_tui(idx, query)?;
        }

        Commands::Add {
            id,
            title,
            content,
            source,
            tags,
            vector,
            index,
            dim,
        } => {
            let parsed_vec = match vector {
                Some(v) => {
                    let parsed: Result<Vec<f32>, _> =
                        v.split(',').map(|s| s.trim().parse::<f32>()).collect();
                    let floats = parsed.map_err(|e| {
                        veloq::VeloqError::InvalidQuery(format!("invalid vector float: {e}"))
                    })?;
                    Some(floats)
                }
                None => None,
            };

            let mut idx = if index.exists() {
                VeloqIndex::load(&index)?
            } else {
                let d = parsed_vec.as_ref().map(|v| v.len()).unwrap_or(dim);
                VeloqIndex::new(IndexConfig {
                    dim: d,
                    ..IndexConfig::default()
                })?
            };

            let tag_list = tags
                .map(|t| {
                    t.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();

            let doc = Document {
                id: id.clone(),
                title,
                content,
                source,
                tags: tag_list,
                metadata: HashMap::new(),
            };
            idx.upsert_document(doc, parsed_vec)?;
            idx.save(&index)?;
            println!(
                "{} Indexed '{}' into {} (active docs: {})",
                "✓".bright_green().bold(),
                id.bright_cyan(),
                index.display(),
                idx.active_docs()
            );
        }

        Commands::Serve { index, host, port } => {
            print_banner();
            let (idx, persist_path) = match index {
                Some(path) if path.exists() => {
                    println!(
                        "{} Loaded index from {}",
                        "✓".bright_green().bold(),
                        path.display().to_string().bright_white()
                    );
                    (VeloqIndex::load(&path)?, Some(path))
                }
                Some(path) => {
                    println!(
                        "{} Index {} does not exist yet — starting with curated demo docs (writes will save to {})",
                        "i".bright_cyan().bold(),
                        path.display(),
                        path.display()
                    );
                    (build_demo_index()?, Some(path))
                }
                None => {
                    println!(
                        "{} No --index supplied — loaded built-in 16-doc AI/Rust showcase index",
                        "i".bright_cyan().bold()
                    );
                    (build_demo_index()?, None)
                }
            };

            let st = idx.stats();
            println!(
                "  {} {} docs • {}d {} • HNSW {} layers • BM25 {} terms",
                "•".dimmed(),
                st.active_docs.to_string().bright_cyan().bold(),
                st.dim,
                st.metric,
                st.hnsw_layers,
                st.bm25_vocab_size
            );
            println!(
                "\n{} JSON REST API  →  {}",
                "➜".bright_yellow().bold(),
                format!("http://{host}:{port}/api/search")
                    .bright_cyan()
                    .underline()
            );
            println!(
                "{} API Manifest   →  {}",
                "➜".bright_yellow().bold(),
                format!("http://{host}:{port}/").bright_white()
            );
            println!("{}\n", "Press Ctrl+C to stop.".dimmed());

            veloq::server::serve(idx, persist_path, &host, port).await?;
        }

        Commands::Bench {
            vectors,
            dim,
            queries,
            top_k,
            m,
            ef_construction,
            json,
        } => {
            if !json {
                print_banner();
                println!(
                    "{} Running benchmark: {} vectors × {}d, {} queries, Top-{} (M={}, ef_c={})...\n",
                    "⚡".bright_yellow(),
                    vectors.to_string().bright_cyan().bold(),
                    dim,
                    queries,
                    top_k,
                    m,
                    ef_construction
                );
            }
            let report = run_benchmark(&BenchParams {
                num_vectors: vectors,
                dim,
                num_queries: queries,
                top_k,
                m,
                ef_construction,
            })?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_default()
                );
            } else {
                print_bench_report(&report);
            }
        }

        Commands::Stats { index } => {
            print_banner();
            let meta_bytes = std::fs::metadata(&index)?.len();
            let idx = VeloqIndex::load(&index)?;
            let st = idx.stats();
            println!(
                "{} {}",
                "Index File:".dimmed(),
                index.display().to_string().bold()
            );
            println!(
                "{} {:.1} KB",
                "Disk Size: ".dimmed(),
                meta_bytes as f64 / 1024.0
            );
            println!(
                "{} {} active ({} tombstones)",
                "Documents: ".dimmed(),
                st.active_docs.to_string().bright_cyan().bold(),
                st.deleted_docs
            );
            println!("{} {}d ({})", "Vectors:   ".dimmed(), st.dim, st.metric);
            println!(
                "{} {} layers • M={} • ef_c={} • ef_s={} • avg L0 degree {:.2}",
                "HNSW Graph:".dimmed(),
                st.hnsw_layers,
                st.hnsw_m,
                st.hnsw_ef_construction,
                st.hnsw_ef_search,
                st.hnsw_avg_degree
            );
            println!(
                "{} {} unique terms",
                "BM25 Vocab:".dimmed(),
                st.bm25_vocab_size.to_string().bright_yellow()
            );
        }

        Commands::Demo { ui } => {
            if ui {
                let idx = build_demo_index()?;
                run_tui(idx, None)?;
                return Ok(());
            }

            print_banner();
            let t0 = Instant::now();
            let idx = build_demo_index()?;
            println!(
                "{} Built 16-document AI & Rust knowledge index in {:.2} ms\n",
                "✓".bright_green().bold(),
                t0.elapsed().as_secs_f64() * 1000.0
            );

            let sample_queries = [
                (
                    "HNSW multi-layer proximity graph recall",
                    SearchMode::Hybrid,
                ),
                (
                    "Rust ownership arena graph cache locality",
                    SearchMode::Hybrid,
                ),
                ("البحث الهجين بالذكاء الاصطناعي", SearchMode::Hybrid),
            ];

            for (q, mode) in sample_queries {
                let mut req = SearchRequest::text(q, 3);
                req.mode = mode;
                let resp = idx.search(&req)?;
                print_search_response(&resp);
                println!();
            }

            println!(
                "{} Tip: run {} to open the interactive Terminal UI!",
                "→".bright_yellow().bold(),
                "veloq ui".bright_cyan().bold()
            );
        }
    }
    Ok(())
}

fn print_banner() {
    println!(
        "{} {} {}",
        "◆ VELOQ".bright_yellow().bold(),
        format!("v{}", env!("CARGO_PKG_VERSION")).dimmed(),
        "— Hybrid HNSW Vector + BM25 Search Engine".bright_cyan()
    );
}

fn print_search_response(resp: &SearchResponse) {
    println!(
        "{} \"{}\"  {}  {} results in {}",
        "Query:".dimmed(),
        resp.query.bright_white().bold(),
        format!("[{}]", resp.mode.as_str().to_uppercase())
            .bright_cyan()
            .bold(),
        resp.hits.len(),
        format!("{:.2} ms", resp.took_ms).bright_green().bold()
    );
    println!("{}", "─".repeat(78).dimmed());

    if resp.hits.is_empty() {
        println!("{}", "  No matching documents found.".dimmed());
        return;
    }

    for (i, hit) in resp.hits.iter().enumerate() {
        let mut breakdown = format!("score={:.4}", hit.score);
        if let Some(vs) = hit.vector_score {
            breakdown.push_str(&format!(
                "  vec={:.3}(#{})",
                vs,
                hit.vector_rank.unwrap_or(0)
            ));
        }
        if let Some(bs) = hit.bm25_score {
            breakdown.push_str(&format!(
                "  bm25={:.2}(#{})",
                bs,
                hit.bm25_rank.unwrap_or(0)
            ));
        }

        println!(
            "{} {}  {}",
            format!("#{}", i + 1).bright_yellow().bold(),
            hit.title.bright_white().bold(),
            format!("[{breakdown}]").dimmed()
        );
        println!(
            "   {} {}",
            hit.source.cyan(),
            if hit.tags.is_empty() {
                String::new()
            } else {
                format!("• {}", hit.tags.join(", ")).magenta().to_string()
            }
        );
        println!("   {}\n", hit.snippet);
    }
}

fn print_bench_report(rep: &BenchReport) {
    println!(
        "{} HNSW Graph Built: {:.1} ms ({:.0} vec/s) • {} layers • avg L0 degree {:.1}\n",
        "✓".bright_green().bold(),
        rep.build_time_ms,
        rep.build_vectors_per_sec,
        rep.hnsw_layers,
        rep.avg_layer0_degree
    );

    println!(
        "{:<22} {:>10} {:>10} {:>10} {:>10} {:>10}  {}",
        "ENGINE".dimmed(),
        format!("RECALL@{}", rep.top_k).dimmed(),
        "AVG (ms)".dimmed(),
        "P99 (ms)".dimmed(),
        "QPS".dimmed(),
        "SPEEDUP".dimmed(),
        "THROUGHPUT".dimmed()
    );
    println!("{}", "─".repeat(94).dimmed());

    let max_qps = rep.rows.iter().map(|r| r.qps).fold(1.0_f64, f64::max);

    for row in &rep.rows {
        let bar_len = ((row.qps / max_qps) * 16.0).round() as usize;
        let bar = format!(
            "{}{}",
            "█".repeat(bar_len).bright_cyan(),
            "░".repeat(16usize.saturating_sub(bar_len)).dimmed()
        );
        let speedup_str = format!("{:>8.2}x", row.speedup_vs_exact);
        let speedup_colored = if row.speedup_vs_exact >= 2.0 {
            speedup_str.bright_green().bold()
        } else {
            speedup_str.normal()
        };

        println!(
            "{:<22} {:>9.1}% {:>10.3} {:>10.3} {:>10.0} {}  {}",
            row.engine.bright_white(),
            row.recall_at_k * 100.0,
            row.avg_latency_ms,
            row.p99_latency_ms,
            row.qps,
            speedup_colored,
            bar
        );
    }
}
