use crate::error::{Result, VeloqError};
use crate::metric::{normalized, DistanceMetric};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Configuration parameters for the HNSW graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Vector dimensionality.
    pub dim: usize,
    /// Distance metric (Cosine, Dot, Euclidean).
    pub metric: DistanceMetric,
    /// Maximum bidirectional links per node on layers >= 1 (typical: 12..32).
    pub m: usize,
    /// Maximum bidirectional links per node on layer 0 (typical: 2 * m).
    pub m_max0: usize,
    /// Dynamic candidate list size during graph construction (higher = better recall, slower build).
    pub ef_construction: usize,
    /// Default dynamic candidate list size during search.
    pub ef_search: usize,
}

impl HnswConfig {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            metric: DistanceMetric::Cosine,
            m: 16,
            m_max0: 32,
            ef_construction: 100,
            ef_search: 64,
        }
    }
}

/// Internal node stored contiguously in an arena (`Vec<HnswNode>`) for cache locality.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HnswNode {
    /// External slot ID mapped to the document store.
    slot: usize,
    /// Stored vector (pre-normalized when metric is Cosine).
    vector: Vec<f32>,
    /// Neighbors per layer (`neighbors[0]` is base layer 0).
    neighbors: Vec<Vec<usize>>,
    /// Soft-deletion tombstone (kept for graph traversal, excluded from results).
    deleted: bool,
}

/// Search match returned by HNSW or exact brute-force search.
#[derive(Debug, Clone, Copy)]
pub struct VectorHit {
    pub slot: usize,
    pub distance: f32,
    pub similarity: f32,
}

#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: f32,
    node_idx: usize,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node_idx == other.node_idx
    }
}
impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so BinaryHeap pops the smallest distance first.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    dist: f32,
    node_idx: usize,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node_idx == other.node_idx
    }
}
impl Eq for MaxCandidate {}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node_idx.cmp(&other.node_idx))
    }
}

/// Pure-Rust Hierarchical Navigable Small World (HNSW) approximate nearest neighbor index.
///
/// Implements the multi-layer skip-list graph and Algorithm 4 diverse neighbor pruning
/// heuristic from Malkov & Yashunin (2018), backed by a flat index-based arena (`Vec<HnswNode>`)
/// to avoid pointer chasing and `Rc<RefCell>` overhead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HnswIndex {
    config: HnswConfig,
    nodes: Vec<HnswNode>,
    entry_point: Option<usize>,
    max_level: usize,
    level_mult: f64,
    rng_state: u64,
    active_count: usize,
}

impl HnswIndex {
    pub fn new(config: HnswConfig) -> Result<Self> {
        if config.dim == 0 {
            return Err(VeloqError::Config("vector dimension must be > 0".into()));
        }
        if config.m < 2 {
            return Err(VeloqError::Config("HNSW M parameter must be >= 2".into()));
        }
        let level_mult = 1.0 / (config.m as f64).ln();
        Ok(Self {
            config,
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
            level_mult,
            rng_state: 0x243F_6A88_85A3_08D3,
            active_count: 0,
        })
    }

    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    pub fn dim(&self) -> usize {
        self.config.dim
    }

    pub fn len(&self) -> usize {
        self.active_count
    }

    pub fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    pub fn total_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// Average out-degree on base layer 0 (useful diagnostic metric).
    pub fn avg_layer0_degree(&self) -> f32 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let total: usize = self
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| n.neighbors.first().map_or(0, Vec::len))
            .sum();
        if self.active_count == 0 {
            0.0
        } else {
            total as f32 / self.active_count as f32
        }
    }

    /// Soft-delete all HNSW nodes associated with a given external document slot.
    pub fn remove_slot(&mut self, slot: usize) {
        for node in &mut self.nodes {
            if node.slot == slot && !node.deleted {
                node.deleted = true;
                self.active_count = self.active_count.saturating_sub(1);
            }
        }
    }

    /// Insert a vector associated with `slot` into the HNSW graph.
    pub fn insert(&mut self, slot: usize, vector: &[f32]) -> Result<usize> {
        if vector.len() != self.config.dim {
            return Err(VeloqError::DimensionMismatch {
                expected: self.config.dim,
                got: vector.len(),
            });
        }

        let stored_vec = self.prepare_vector(vector);
        let level = self.sample_level();
        let new_idx = self.nodes.len();

        let mut neighbors = Vec::with_capacity(level + 1);
        for l in 0..=level {
            let cap = if l == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };
            neighbors.push(Vec::with_capacity(cap));
        }

        self.nodes.push(HnswNode {
            slot,
            vector: stored_vec,
            neighbors,
            deleted: false,
        });
        self.active_count += 1;

        let Some(mut curr_obj) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_level = level;
            return Ok(new_idx);
        };

        let mut curr_dist = self.dist_between(new_idx, curr_obj);

        // Phase 1: Greedy descent through upper layers above `level`.
        if self.max_level > level {
            for lc in ((level + 1)..=self.max_level).rev() {
                let (next_obj, next_dist) =
                    self.greedy_descent_layer(&self.nodes[new_idx].vector, curr_obj, curr_dist, lc);
                curr_obj = next_obj;
                curr_dist = next_dist;
            }
        }

        // Phase 2: Search & link from min(level, max_level) down to layer 0.
        let top_connect_layer = level.min(self.max_level);
        let query_vec = self.nodes[new_idx].vector.clone();

        for lc in (0..=top_connect_layer).rev() {
            let candidates =
                self.search_layer(&query_vec, curr_obj, self.config.ef_construction, lc);
            if let Some(closest) = candidates.first() {
                curr_obj = closest.node_idx;
            }

            let max_conn = if lc == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };
            let selected = self.select_neighbors_heuristic(&candidates, max_conn);

            // Link new_idx -> selected
            self.nodes[new_idx].neighbors[lc] = selected.clone();

            // Link selected -> new_idx and prune if degree exceeds max_conn
            for &nb_idx in &selected {
                if nb_idx == new_idx || lc >= self.nodes[nb_idx].neighbors.len() {
                    continue;
                }
                if !self.nodes[nb_idx].neighbors[lc].contains(&new_idx) {
                    self.nodes[nb_idx].neighbors[lc].push(new_idx);
                }

                if self.nodes[nb_idx].neighbors[lc].len() > max_conn {
                    let nb_neighbors = self.nodes[nb_idx].neighbors[lc].clone();
                    let mut scored: Vec<MinCandidate> = nb_neighbors
                        .into_iter()
                        .map(|other| MinCandidate {
                            dist: self.dist_between(nb_idx, other),
                            node_idx: other,
                        })
                        .collect();
                    scored.sort_by(|a, b| a.dist.total_cmp(&b.dist));
                    let pruned = self.select_neighbors_heuristic(&scored, max_conn);
                    self.nodes[nb_idx].neighbors[lc] = pruned;
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_idx);
        }

        Ok(new_idx)
    }

    /// Approximate Nearest Neighbor (ANN) search using the HNSW graph.
    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        ef_override: Option<usize>,
    ) -> Result<Vec<VectorHit>> {
        if query.len() != self.config.dim {
            return Err(VeloqError::DimensionMismatch {
                expected: self.config.dim,
                got: query.len(),
            });
        }
        if top_k == 0 || self.active_count == 0 {
            return Ok(Vec::new());
        }
        let Some(mut curr_obj) = self.entry_point else {
            return Ok(Vec::new());
        };

        let q = self.prepare_vector(query);
        let mut curr_dist = self.dist_to_node(&q, curr_obj);

        // Phase 1: Greedy descent from top layer to layer 1.
        for lc in (1..=self.max_level).rev() {
            let (next_obj, next_dist) = self.greedy_descent_layer(&q, curr_obj, curr_dist, lc);
            curr_obj = next_obj;
            curr_dist = next_dist;
        }

        // Phase 2: Beam search on base layer 0.
        let deleted_padding = self.nodes.len().saturating_sub(self.active_count).min(64);
        let ef = ef_override
            .unwrap_or(self.config.ef_search)
            .max(top_k + deleted_padding);
        let candidates = self.search_layer(&q, curr_obj, ef, 0);

        let hits = candidates
            .into_iter()
            .filter(|c| !self.nodes[c.node_idx].deleted)
            .take(top_k)
            .map(|c| VectorHit {
                slot: self.nodes[c.node_idx].slot,
                distance: c.dist,
                similarity: self.config.metric.distance_to_similarity(c.dist),
            })
            .collect();

        Ok(hits)
    }

    /// Exact brute-force scan across all active vectors (uses Rayon for large indexes).
    /// Ideal for exact queries or computing ground-truth Recall@K in benchmarks.
    pub fn search_exact(
        &self,
        query: &[f32],
        top_k: usize,
        parallel: bool,
    ) -> Result<Vec<VectorHit>> {
        if query.len() != self.config.dim {
            return Err(VeloqError::DimensionMismatch {
                expected: self.config.dim,
                got: query.len(),
            });
        }
        if top_k == 0 || self.active_count == 0 {
            return Ok(Vec::new());
        }

        let q = self.prepare_vector(query);
        let assume_unit = self.config.metric == DistanceMetric::Cosine;
        let metric = self.config.metric;

        let mut scored: Vec<(usize, f32)> = if parallel && self.nodes.len() >= 25_000 {
            self.nodes
                .par_iter()
                .filter(|n| !n.deleted)
                .map(|n| (n.slot, metric.distance(&q, &n.vector, assume_unit)))
                .collect()
        } else {
            self.nodes
                .iter()
                .filter(|n| !n.deleted)
                .map(|n| (n.slot, metric.distance(&q, &n.vector, assume_unit)))
                .collect()
        };

        if scored.len() > top_k {
            scored.select_nth_unstable_by(top_k, |a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(top_k);
        }
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        Ok(scored
            .into_iter()
            .map(|(slot, dist)| VectorHit {
                slot,
                distance: dist,
                similarity: metric.distance_to_similarity(dist),
            })
            .collect())
    }

    #[inline]
    fn prepare_vector(&self, v: &[f32]) -> Vec<f32> {
        if self.config.metric == DistanceMetric::Cosine {
            normalized(v)
        } else {
            v.to_vec()
        }
    }

    #[inline]
    fn dist_to_node(&self, query: &[f32], node_idx: usize) -> f32 {
        let assume_unit = self.config.metric == DistanceMetric::Cosine;
        self.config
            .metric
            .distance(query, &self.nodes[node_idx].vector, assume_unit)
    }

    #[inline]
    fn dist_between(&self, a: usize, b: usize) -> f32 {
        let assume_unit = self.config.metric == DistanceMetric::Cosine;
        self.config
            .metric
            .distance(&self.nodes[a].vector, &self.nodes[b].vector, assume_unit)
    }

    fn greedy_descent_layer(
        &self,
        query: &[f32],
        mut curr_obj: usize,
        mut curr_dist: f32,
        layer: usize,
    ) -> (usize, f32) {
        loop {
            let mut improved = false;
            if layer < self.nodes[curr_obj].neighbors.len() {
                for &nb in &self.nodes[curr_obj].neighbors[layer] {
                    let d = self.dist_to_node(query, nb);
                    if d < curr_dist {
                        curr_dist = d;
                        curr_obj = nb;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (curr_obj, curr_dist)
    }

    /// Beam search on a single layer returning candidates sorted ascending by distance.
    fn search_layer(
        &self,
        query: &[f32],
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<MinCandidate> {
        let ef = ef.max(1);
        let mut visited = vec![false; self.nodes.len()];
        let mut candidates = BinaryHeap::with_capacity(ef * 2);
        let mut results = BinaryHeap::with_capacity(ef + 1);

        let entry_dist = self.dist_to_node(query, entry);
        visited[entry] = true;
        candidates.push(MinCandidate {
            dist: entry_dist,
            node_idx: entry,
        });
        results.push(MaxCandidate {
            dist: entry_dist,
            node_idx: entry,
        });

        while let Some(curr) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if curr.dist > worst.dist && results.len() >= ef {
                    break;
                }
            }

            if layer >= self.nodes[curr.node_idx].neighbors.len() {
                continue;
            }

            for &nb in &self.nodes[curr.node_idx].neighbors[layer] {
                if visited[nb] {
                    continue;
                }
                visited[nb] = true;

                let d = self.dist_to_node(query, nb);
                let should_add =
                    results.len() < ef || results.peek().is_none_or(|worst| d < worst.dist);

                if should_add {
                    candidates.push(MinCandidate {
                        dist: d,
                        node_idx: nb,
                    });
                    results.push(MaxCandidate {
                        dist: d,
                        node_idx: nb,
                    });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<MinCandidate> = results
            .into_iter()
            .map(|m| MinCandidate {
                dist: m.dist,
                node_idx: m.node_idx,
            })
            .collect();
        sorted.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        sorted
    }

    /// HNSW Algorithm 4 diverse neighbor selection heuristic with pruned backfill.
    fn select_neighbors_heuristic(
        &self,
        candidates_sorted: &[MinCandidate],
        max_conn: usize,
    ) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(max_conn);
        let mut discarded: Vec<usize> = Vec::new();

        for cand in candidates_sorted {
            if selected.len() >= max_conn {
                break;
            }
            let is_diverse = selected
                .iter()
                .all(|&sel| cand.dist <= self.dist_between(cand.node_idx, sel));
            if is_diverse {
                selected.push(cand.node_idx);
            } else {
                discarded.push(cand.node_idx);
            }
        }

        // Keep pruned closest connections so node degree stays healthy
        for nb in discarded {
            if selected.len() >= max_conn {
                break;
            }
            selected.push(nb);
        }

        selected
    }

    fn sample_level(&mut self) -> usize {
        // Deterministic SplitMix64 uniform float in (0, 1]
        self.rng_state = self.rng_state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;

        let u = ((z >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        ((-u.ln()) * self.level_mult).floor() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::collections::HashSet;

    #[test]
    fn test_hnsw_high_recall_vs_exact() {
        let dim = 32;
        let n = 1000;
        let mut cfg = HnswConfig::new(dim);
        cfg.m = 16;
        cfg.m_max0 = 32;
        cfg.ef_construction = 100;
        cfg.ef_search = 64;

        let mut index = HnswIndex::new(cfg).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);

        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            index.insert(i, &v).unwrap();
        }

        let mut total_recall = 0.0;
        let queries = 40;
        let k = 10;
        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let exact = index.search_exact(&q, k, false).unwrap();
            let approx = index.search(&q, k, Some(64)).unwrap();

            let exact_ids: HashSet<usize> = exact.iter().map(|h| h.slot).collect();
            let hits = approx
                .iter()
                .filter(|h| exact_ids.contains(&h.slot))
                .count();
            total_recall += hits as f64 / k as f64;
        }
        let avg_recall = total_recall / queries as f64;
        assert!(
            avg_recall >= 0.90,
            "expected HNSW Recall@10 >= 0.90, got {avg_recall:.3}"
        );
    }
}
