use crate::embedder::extract_words;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Pure-Rust Okapi BM25 inverted index with tombstone deletions and snippet extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25Index {
    /// BM25 term-frequency saturation parameter (typical: 1.2 - 2.0).
    pub k1: f32,
    /// BM25 document-length normalization parameter (typical: 0.75).
    pub b: f32,
    /// term -> list of (doc_slot, term_frequency)
    postings: HashMap<String, Vec<(usize, u32)>>,
    /// Token count per doc_slot
    doc_lengths: Vec<u32>,
    /// Active (non-deleted) flags per doc_slot
    alive: Vec<bool>,
    /// Number of active documents
    active_docs: usize,
    /// Sum of lengths of active documents
    total_tokens: u64,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new(1.5, 0.75)
    }
}

impl Bm25Index {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            postings: HashMap::new(),
            doc_lengths: Vec::new(),
            alive: Vec::new(),
            active_docs: 0,
            total_tokens: 0,
        }
    }

    /// Number of unique indexed terms in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.postings.len()
    }

    /// Number of active indexed documents.
    pub fn active_doc_count(&self) -> usize {
        self.active_docs
    }

    /// Index a document at the given slot ID.
    pub fn add_document(&mut self, slot: usize, text: &str) {
        if slot >= self.doc_lengths.len() {
            self.doc_lengths.resize(slot + 1, 0);
            self.alive.resize(slot + 1, false);
        }

        // If overwriting an existing active slot, decrement stats first.
        if self.alive[slot] {
            self.total_tokens = self
                .total_tokens
                .saturating_sub(self.doc_lengths[slot] as u64);
            self.active_docs = self.active_docs.saturating_sub(1);
        }

        let tokens = tokenize_bm25(text);
        let doc_len = tokens.len() as u32;
        self.doc_lengths[slot] = doc_len;
        self.alive[slot] = true;
        self.active_docs += 1;
        self.total_tokens += doc_len as u64;

        let mut tf_map: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }

        for (term, tf) in tf_map {
            self.postings.entry(term).or_default().push((slot, tf));
        }
    }

    /// Soft-delete a document slot.
    pub fn remove_document(&mut self, slot: usize) {
        if slot < self.alive.len() && self.alive[slot] {
            self.alive[slot] = false;
            self.total_tokens = self
                .total_tokens
                .saturating_sub(self.doc_lengths[slot] as u64);
            self.active_docs = self.active_docs.saturating_sub(1);
        }
    }

    /// Search for top-k matching document slots sorted by descending BM25 score.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(usize, f32)> {
        if self.active_docs == 0 || top_k == 0 {
            return Vec::new();
        }

        let query_terms = tokenize_bm25(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        // Deduplicate query terms while preserving weight for repeated terms
        let mut q_tf: HashMap<String, f32> = HashMap::new();
        for term in query_terms {
            *q_tf.entry(term).or_insert(0.0) += 1.0;
        }

        let n = self.active_docs as f32;
        let avg_dl = (self.total_tokens as f32 / n).max(1.0);
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for (term, q_weight) in &q_tf {
            if let Some(list) = self.postings.get(term) {
                // Count active doc frequency (excluding tombstones)
                let df = list
                    .iter()
                    .filter(|&&(slot, _)| slot < self.alive.len() && self.alive[slot])
                    .count() as f32;
                if df <= 0.0 {
                    continue;
                }

                // Lucene-style smooth positive IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
                let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();

                for &(slot, tf_u32) in list {
                    if slot >= self.alive.len() || !self.alive[slot] {
                        continue;
                    }
                    let tf = tf_u32 as f32;
                    let dl = self.doc_lengths[slot] as f32;
                    let denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl));
                    let contribution = idf * ((tf * (self.k1 + 1.0)) / denom) * q_weight;
                    *scores.entry(slot).or_insert(0.0) += contribution;
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(top_k);
        ranked
    }
}

/// Tokenize text for BM25: Unicode lowercase words minus common English stopwords.
pub fn tokenize_bm25(text: &str) -> Vec<String> {
    extract_words(text)
        .into_iter()
        .filter(|w| !is_stopword(w) && w.chars().count() >= 2)
        .collect()
}

/// Extract a clean contextual snippet around the densest cluster of matched query terms.
pub fn build_snippet(content: &str, query: &str, max_chars: usize) -> String {
    let cleaned = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() <= max_chars {
        return cleaned;
    }

    let query_terms: HashSet<String> = tokenize_bm25(query).into_iter().collect();
    if query_terms.is_empty() {
        let prefix: String = chars.iter().take(max_chars).collect();
        return format!("{prefix}...");
    }

    let words: Vec<&str> = cleaned.split_whitespace().collect();
    let mut best_word_idx = 0usize;
    let mut best_hits = 0usize;
    let window_words = 24usize;

    for start in 0..words.len() {
        let end = (start + window_words).min(words.len());
        let mut hits = 0usize;
        for w in &words[start..end] {
            for tok in extract_words(w) {
                if query_terms.contains(&tok) {
                    hits += 1;
                }
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_word_idx = start;
        }
    }

    let start_idx = best_word_idx.saturating_sub(4);
    let mut snippet = String::new();
    if start_idx > 0 {
        snippet.push_str("...");
    }
    for w in &words[start_idx..] {
        if snippet.chars().count() + w.chars().count() + 4 > max_chars {
            snippet.push_str("...");
            break;
        }
        if !snippet.is_empty() && !snippet.ends_with("...") {
            snippet.push(' ');
        }
        snippet.push_str(w);
    }
    snippet
}

fn is_stopword(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "for"
            | "that"
            | "with"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "been"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "you"
            | "your"
            | "they"
            | "their"
            | "into"
            | "about"
            | "can"
            | "will"
            | "would"
            | "should"
            | "could"
            | "its"
            | "our"
            | "out"
            | "all"
            | "any"
            | "how"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bm25_ranking_and_deletion() {
        let mut idx = Bm25Index::default();
        idx.add_document(0, "Rust ownership and borrow checker eliminate data races");
        idx.add_document(1, "Python data science pandas dataframe analysis");
        idx.add_document(2, "HNSW approximate nearest neighbor vector search in Rust");

        let hits = idx.search("Rust borrow checker", 3);
        assert_eq!(hits[0].0, 0);

        idx.remove_document(0);
        let hits_after = idx.search("Rust borrow checker", 3);
        assert!(hits_after.iter().all(|(id, _)| *id != 0));
    }
}
