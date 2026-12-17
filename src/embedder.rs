use crate::metric::normalize_in_place;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Zero-dependency, deterministic local dense text embedder.
///
/// Uses signed multi-probe feature hashing (CountSketch / random projection) over:
/// - Whole Unicode words (English, Arabic, code identifiers)
/// - Word bigrams (phrase context)
/// - Subword character 3/4/5-grams (morphological similarity & typo tolerance)
///
/// Followed by sublinear term-frequency damping (`1 + ln(tf)`) and L2 normalization.
/// Produces fast, distance-preserving dense vectors offline with zero model downloads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalEmbedder {
    dim: usize,
}

impl LocalEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(16) }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Encode arbitrary text into an L2-normalized dense vector of length `self.dim`.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let tokens = extract_words(text);
        if tokens.is_empty() {
            return vec;
        }

        // Count features first so we can apply sublinear TF weighting (1 + ln(count)).
        let mut feature_counts: HashMap<u64, (f32, f32)> = HashMap::with_capacity(tokens.len() * 6);

        // 1. Whole words (highest weight)
        for token in &tokens {
            let h = fnv1a_64_tagged(1, token.as_bytes());
            let entry = feature_counts.entry(h).or_insert((0.0, 2.4));
            entry.0 += 1.0;

            // 2. Character n-grams (3, 4, 5) with boundary markers for stems & typos
            let chars: Vec<char> = format!("<{token}>").chars().collect();
            for n in 3..=5 {
                if chars.len() >= n {
                    let weight = match n {
                        3 => 0.75,
                        4 => 1.0,
                        _ => 0.9,
                    };
                    for window in chars.windows(n) {
                        let h_ng = hash_char_slice(n as u64 + 10, window);
                        let e = feature_counts.entry(h_ng).or_insert((0.0, weight));
                        e.0 += 1.0;
                    }
                }
            }
        }

        // 3. Word bigrams (phrase-level semantics)
        for pair in tokens.windows(2) {
            let mut h = fnv1a_64_tagged(2, pair[0].as_bytes());
            h = fnv1a_continue(h, b" ");
            h = fnv1a_continue(h, pair[1].as_bytes());
            let entry = feature_counts.entry(h).or_insert((0.0, 1.7));
            entry.0 += 1.0;
        }

        // Project each hashed feature onto 2 signed coordinates (sparse random projection)
        let dim = self.dim as u64;
        for (hash, (count, base_weight)) in feature_counts {
            let tf = 1.0 + count.ln();
            let w = tf * base_weight;

            let h1 = splitmix64(hash);
            let h2 = splitmix64(h1);

            let idx1 = (h1 % dim) as usize;
            let sign1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx1] += sign1 * w;

            let idx2 = (h2 % dim) as usize;
            let sign2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx2] += sign2 * (w * std::f32::consts::FRAC_1_SQRT_2);
        }

        normalize_in_place(&mut vec);
        vec
    }
}

/// Extract normalized lowercase Unicode tokens (splits snake_case / camelCase / punctuation).
pub fn extract_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            // Split camelCase boundaries like `HybridSearch` -> `hybrid`, `search`
            if ch.is_uppercase() && prev_lower && !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
            prev_lower = ch.is_lowercase();
        } else {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            prev_lower = false;
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

#[inline]
fn fnv1a_64_tagged(tag: u64, bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ tag.wrapping_mul(0x9e3779b97f4a7c15);
    h = fnv1a_continue(h, bytes);
    h
}

#[inline]
fn fnv1a_continue(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn hash_char_slice(tag: u64, chars: &[char]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ tag.wrapping_mul(0x9e3779b97f4a7c15);
    let mut buf = [0u8; 4];
    for &c in chars {
        let encoded = c.encode_utf8(&mut buf);
        h = fnv1a_continue(h, encoded.as_bytes());
    }
    h
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::dot_product;

    #[test]
    fn test_similar_texts_score_higher_than_unrelated() {
        let emb = LocalEmbedder::new(256);
        let q = emb.embed("optimizing neural network vector search");
        let close = emb.embed("neural networks optimization with fast vector indexing");
        let far = emb.embed("italian pasta recipe with fresh basil and olive oil");

        let sim_close = dot_product(&q, &close);
        let sim_far = dot_product(&q, &far);
        assert!(
            sim_close > sim_far + 0.2,
            "expected sim_close ({sim_close}) > sim_far ({sim_far})"
        );
    }

    #[test]
    fn test_arabic_and_camelcase_support() {
        let emb = LocalEmbedder::new(128);
        let a = emb.embed("محرك بحث سريع للذكاء الاصطناعي HybridSearch");
        let b = emb.embed("البحث السريع باستخدام الذكاء الاصطناعي hybrid search");
        let sim = dot_product(&a, &b);
        assert!(sim > 0.3, "expected meaningful similarity, got {sim}");
    }
}
