use crate::bm25::{build_snippet, Bm25Index};
use crate::embedder::LocalEmbedder;
use crate::error::{Result, VeloqError};
use crate::hnsw::{HnswConfig, HnswIndex};
use crate::metric::DistanceMetric;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

const MAGIC_HEADER: &[u8; 8] = b"VELOQ\0\0\x01";

/// A stored document chunk inside Veloq.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    pub source: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

/// Search retrieval strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// Combines HNSW vector similarity + Okapi BM25 via Reciprocal Rank Fusion (RRF).
    #[default]
    Hybrid,
    /// Approximate nearest-neighbor dense vector search (HNSW).
    Vector,
    /// Exact brute-force dense vector scan (100% recall).
    Exact,
    /// Lexical Okapi BM25 inverted index search.
    Bm25,
}

impl SearchMode {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" | "rrf" => Some(Self::Hybrid),
            "vector" | "hnsw" | "semantic" => Some(Self::Vector),
            "exact" | "brute" | "bruteforce" => Some(Self::Exact),
            "bm25" | "keyword" | "lexical" => Some(Self::Bm25),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SearchMode::Hybrid => "hybrid",
            SearchMode::Vector => "vector",
            SearchMode::Exact => "exact",
            SearchMode::Bm25 => "bm25",
        }
    }
}

/// Configuration for creating a new `VeloqIndex`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexConfig {
    pub dim: usize,
    pub metric: DistanceMetric,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            dim: 256,
            metric: DistanceMetric::Cosine,
            m: 16,
            ef_construction: 100,
            ef_search: 64,
        }
    }
}

/// Parameters for executing a search query.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(default)]
    pub ef_search: Option<usize>,
    /// RRF constant `k` (typically 60.0).
    #[serde(default = "default_rrf_k")]
    pub rrf_k: f32,
    /// Hybrid weight in `[0.0, 1.0]`: `1.0` = vector only, `0.0` = BM25 only, `0.5` = balanced.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub source_prefix: Option<String>,
}

fn default_top_k() -> usize {
    5
}
fn default_rrf_k() -> f32 {
    60.0
}
fn default_alpha() -> f32 {
    0.55
}

impl SearchRequest {
    pub fn text(query: impl Into<String>, top_k: usize) -> Self {
        Self {
            query: Some(query.into()),
            vector: None,
            top_k,
            mode: SearchMode::Hybrid,
            ef_search: None,
            rrf_k: 60.0,
            alpha: 0.55,
            tag: None,
            source_prefix: None,
        }
    }
}

/// A single ranked search result with full score attribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub source: String,
    pub snippet: String,
    pub content: String,
    pub tags: Vec<String>,
    pub metadata: HashMap<String, String>,
    pub score: f32,
    pub vector_score: Option<f32>,
    pub bm25_score: Option<f32>,
    pub vector_rank: Option<usize>,
    pub bm25_rank: Option<usize>,
}

/// Search response returned by `VeloqIndex::search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub mode: SearchMode,
    pub took_ms: f64,
    pub total_docs: usize,
    pub hits: Vec<SearchHit>,
}

/// Diagnostic index statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub active_docs: usize,
    pub deleted_docs: usize,
    pub dim: usize,
    pub metric: DistanceMetric,
    pub hnsw_layers: usize,
    pub hnsw_avg_degree: f32,
    pub hnsw_m: usize,
    pub hnsw_ef_construction: usize,
    pub hnsw_ef_search: usize,
    pub bm25_vocab_size: usize,
}

/// Unified Hybrid Search Engine combining HNSW Vector Search + Okapi BM25 + Document Store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VeloqIndex {
    config: IndexConfig,
    embedder: LocalEmbedder,
    hnsw: HnswIndex,
    bm25: Bm25Index,
    docs: Vec<Document>,
    deleted: Vec<bool>,
    id_to_slot: HashMap<String, usize>,
}

impl VeloqIndex {
    pub fn new(config: IndexConfig) -> Result<Self> {
        let hnsw_cfg = HnswConfig {
            dim: config.dim,
            metric: config.metric,
            m: config.m,
            m_max0: config.m * 2,
            ef_construction: config.ef_construction,
            ef_search: config.ef_search,
        };
        let hnsw = HnswIndex::new(hnsw_cfg)?;
        let embedder = LocalEmbedder::new(config.dim);
        Ok(Self {
            config,
            embedder,
            hnsw,
            bm25: Bm25Index::default(),
            docs: Vec::new(),
            deleted: Vec::new(),
            id_to_slot: HashMap::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.config.dim
    }

    pub fn active_docs(&self) -> usize {
        self.id_to_slot.len()
    }

    /// Return a paginated slice of active documents.
    pub fn list_documents(&self, limit: usize, offset: usize) -> Vec<Document> {
        self.docs
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.deleted[*slot])
            .skip(offset)
            .take(limit)
            .map(|(_, d)| d.clone())
            .collect()
    }

    /// Upsert a single document. If `vector` is `None`, embeds `title + content + tags` automatically.
    pub fn upsert_document(&mut self, doc: Document, vector: Option<Vec<f32>>) -> Result<()> {
        let vec = match vector {
            Some(v) => {
                if v.len() != self.config.dim {
                    return Err(VeloqError::DimensionMismatch {
                        expected: self.config.dim,
                        got: v.len(),
                    });
                }
                v
            }
            None => self.embed_document(&doc),
        };
        self.insert_prepared(doc, &vec)
    }

    /// Parallel batch upsert: embeds all documents without precomputed vectors across CPU cores with Rayon.
    pub fn upsert_batch_parallel(
        &mut self,
        items: Vec<(Document, Option<Vec<f32>>)>,
    ) -> Result<usize> {
        let embedder = self.embedder.clone();
        let expected_dim = self.config.dim;

        let prepared: Result<Vec<(Document, Vec<f32>)>> = items
            .into_par_iter()
            .map(|(doc, opt_vec)| {
                let vec = match opt_vec {
                    Some(v) => {
                        if v.len() != expected_dim {
                            return Err(VeloqError::DimensionMismatch {
                                expected: expected_dim,
                                got: v.len(),
                            });
                        }
                        v
                    }
                    None => {
                        let combined = combined_doc_text(&doc);
                        embedder.embed(&combined)
                    }
                };
                Ok((doc, vec))
            })
            .collect();

        let prepared = prepared?;
        let count = prepared.len();
        for (doc, vec) in prepared {
            self.insert_prepared(doc, &vec)?;
        }
        Ok(count)
    }

    /// Delete a document by external ID. Returns `true` if the document existed.
    pub fn delete_document(&mut self, id: &str) -> bool {
        if let Some(slot) = self.id_to_slot.remove(id) {
            self.deleted[slot] = true;
            self.hnsw.remove_slot(slot);
            self.bm25.remove_document(slot);
            true
        } else {
            false
        }
    }

    /// Execute Hybrid (RRF), HNSW Vector, Exact Vector, or BM25 search.
    pub fn search(&self, req: &SearchRequest) -> Result<SearchResponse> {
        let start = Instant::now();
        let top_k = req.top_k.max(1);
        let query_text = req.query.as_deref().unwrap_or("").trim();

        if query_text.is_empty() && req.vector.is_none() {
            return Err(VeloqError::InvalidQuery(
                "provide either `query` text or a raw `vector`".into(),
            ));
        }

        // Oversample candidates when filters are active or fusing rankings
        let has_filters = req.tag.is_some() || req.source_prefix.is_some();
        let fetch_k = (top_k * if has_filters { 8 } else { 4 }).max(40);

        let effective_mode = if req.vector.is_some() && query_text.is_empty() {
            match req.mode {
                SearchMode::Exact => SearchMode::Exact,
                _ => SearchMode::Vector,
            }
        } else {
            req.mode
        };

        let query_vec = match &req.vector {
            Some(v) => {
                if v.len() != self.config.dim {
                    return Err(VeloqError::DimensionMismatch {
                        expected: self.config.dim,
                        got: v.len(),
                    });
                }
                Some(v.clone())
            }
            None if effective_mode != SearchMode::Bm25 => Some(self.embedder.embed(query_text)),
            None => None,
        };

        let mut vec_results: Vec<(usize, f32)> = Vec::new();
        let mut bm25_results: Vec<(usize, f32)> = Vec::new();

        match effective_mode {
            SearchMode::Vector => {
                if let Some(qv) = &query_vec {
                    vec_results = self
                        .hnsw
                        .search(qv, fetch_k, req.ef_search)?
                        .into_iter()
                        .map(|h| (h.slot, h.similarity))
                        .collect();
                }
            }
            SearchMode::Exact => {
                if let Some(qv) = &query_vec {
                    vec_results = self
                        .hnsw
                        .search_exact(qv, fetch_k, true)?
                        .into_iter()
                        .map(|h| (h.slot, h.similarity))
                        .collect();
                }
            }
            SearchMode::Bm25 => {
                bm25_results = self.bm25.search(query_text, fetch_k);
            }
            SearchMode::Hybrid => {
                if let Some(qv) = &query_vec {
                    vec_results = self
                        .hnsw
                        .search(qv, fetch_k, req.ef_search)?
                        .into_iter()
                        .map(|h| (h.slot, h.similarity))
                        .collect();
                }
                if !query_text.is_empty() {
                    bm25_results = self.bm25.search(query_text, fetch_k);
                }
            }
        }

        #[derive(Default)]
        struct Acc {
            score: f32,
            vec_score: Option<f32>,
            bm25_score: Option<f32>,
            vec_rank: Option<usize>,
            bm25_rank: Option<usize>,
        }

        let mut fused: HashMap<usize, Acc> = HashMap::new();
        let alpha = req.alpha.clamp(0.0, 1.0);
        let rrf_k = req.rrf_k.max(1.0);

        match effective_mode {
            SearchMode::Hybrid => {
                for (rank_idx, (slot, sim)) in vec_results.into_iter().enumerate() {
                    if !self.matches_filters(slot, req) {
                        continue;
                    }
                    let rank = rank_idx + 1;
                    let e = fused.entry(slot).or_default();
                    e.vec_score = Some(sim);
                    e.vec_rank = Some(rank);
                    e.score += alpha / (rrf_k + rank as f32);
                }
                for (rank_idx, (slot, bscore)) in bm25_results.into_iter().enumerate() {
                    if !self.matches_filters(slot, req) {
                        continue;
                    }
                    let rank = rank_idx + 1;
                    let e = fused.entry(slot).or_default();
                    e.bm25_score = Some(bscore);
                    e.bm25_rank = Some(rank);
                    e.score += (1.0 - alpha) / (rrf_k + rank as f32);
                }
            }
            SearchMode::Vector | SearchMode::Exact => {
                for (rank_idx, (slot, sim)) in vec_results.into_iter().enumerate() {
                    if !self.matches_filters(slot, req) {
                        continue;
                    }
                    let e = fused.entry(slot).or_default();
                    e.vec_score = Some(sim);
                    e.vec_rank = Some(rank_idx + 1);
                    e.score = sim;
                }
            }
            SearchMode::Bm25 => {
                for (rank_idx, (slot, bscore)) in bm25_results.into_iter().enumerate() {
                    if !self.matches_filters(slot, req) {
                        continue;
                    }
                    let e = fused.entry(slot).or_default();
                    e.bm25_score = Some(bscore);
                    e.bm25_rank = Some(rank_idx + 1);
                    e.score = bscore;
                }
            }
        }

        let mut ranked: Vec<(usize, Acc)> = fused.into_iter().collect();
        ranked.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);

        let hits = ranked
            .into_iter()
            .map(|(slot, acc)| {
                let doc = &self.docs[slot];
                SearchHit {
                    id: doc.id.clone(),
                    title: doc.title.clone(),
                    source: doc.source.clone(),
                    snippet: build_snippet(&doc.content, query_text, 220),
                    content: doc.content.clone(),
                    tags: doc.tags.clone(),
                    metadata: doc.metadata.clone(),
                    score: acc.score,
                    vector_score: acc.vec_score,
                    bm25_score: acc.bm25_score,
                    vector_rank: acc.vec_rank,
                    bm25_rank: acc.bm25_rank,
                }
            })
            .collect();

        Ok(SearchResponse {
            query: query_text.to_string(),
            mode: effective_mode,
            took_ms: start.elapsed().as_secs_f64() * 1000.0,
            total_docs: self.active_docs(),
            hits,
        })
    }

    /// Return diagnostic statistics for this index.
    pub fn stats(&self) -> IndexStats {
        let active = self.active_docs();
        let deleted = self.docs.len().saturating_sub(active);
        IndexStats {
            active_docs: active,
            deleted_docs: deleted,
            dim: self.config.dim,
            metric: self.config.metric,
            hnsw_layers: if active == 0 {
                0
            } else {
                self.hnsw.max_level() + 1
            },
            hnsw_avg_degree: self.hnsw.avg_layer0_degree(),
            hnsw_m: self.config.m,
            hnsw_ef_construction: self.config.ef_construction,
            hnsw_ef_search: self.config.ef_search,
            bm25_vocab_size: self.bm25.vocab_size(),
        }
    }

    /// Atomically persist the entire index (HNSW graph + BM25 postings + documents) to disk.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<u64> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let payload =
            bincode::serialize(self).map_err(|e| VeloqError::Serialization(e.to_string()))?;

        let tmp_path = path.with_extension("veloq.tmp");
        {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(MAGIC_HEADER)?;
            f.write_all(&payload)?;
            f.sync_all()?;
        }

        // On Windows, fs::rename fails if destination already exists; remove cleanly first.
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)?;
        Ok((MAGIC_HEADER.len() + payload.len()) as u64)
    }

    /// Load a previously saved `.veloq` binary index from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut f = fs::File::open(path)?;
        let mut header = [0u8; 8];
        f.read_exact(&mut header).map_err(|_| {
            VeloqError::InvalidIndexFormat("file is too small to be a valid Veloq index".into())
        })?;
        if &header != MAGIC_HEADER {
            return Err(VeloqError::InvalidIndexFormat(
                "magic header mismatch (not a Veloq v1 index)".into(),
            ));
        }

        let mut payload = Vec::new();
        f.read_to_end(&mut payload)?;
        bincode::deserialize(&payload).map_err(|e| VeloqError::Serialization(e.to_string()))
    }

    fn embed_document(&self, doc: &Document) -> Vec<f32> {
        self.embedder.embed(&combined_doc_text(doc))
    }

    fn insert_prepared(&mut self, doc: Document, vector: &[f32]) -> Result<()> {
        // Soft-delete previous version if ID already exists
        if let Some(old_slot) = self.id_to_slot.remove(&doc.id) {
            self.deleted[old_slot] = true;
            self.hnsw.remove_slot(old_slot);
            self.bm25.remove_document(old_slot);
        }

        let slot = self.docs.len();
        let bm25_text = combined_doc_text(&doc);
        let id = doc.id.clone();

        self.docs.push(doc);
        self.deleted.push(false);
        self.id_to_slot.insert(id, slot);

        self.hnsw.insert(slot, vector)?;
        self.bm25.add_document(slot, &bm25_text);
        Ok(())
    }

    fn matches_filters(&self, slot: usize, req: &SearchRequest) -> bool {
        if slot >= self.docs.len() || self.deleted[slot] {
            return false;
        }
        let doc = &self.docs[slot];
        if let Some(tag) = &req.tag {
            let tag_lc = tag.to_ascii_lowercase();
            if !doc.tags.iter().any(|t| t.to_ascii_lowercase() == tag_lc) {
                return false;
            }
        }
        if let Some(prefix) = &req.source_prefix {
            if !doc.source.starts_with(prefix) {
                return false;
            }
        }
        true
    }
}

fn combined_doc_text(doc: &Document) -> String {
    if doc.tags.is_empty() {
        format!("{} {} {} {}", doc.title, doc.title, doc.title, doc.content)
    } else {
        format!(
            "{} {} {} {} {}",
            doc.title,
            doc.title,
            doc.title,
            doc.tags.join(" "),
            doc.content
        )
    }
}
