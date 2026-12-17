use serde::{Deserialize, Serialize};
use std::fmt;

/// Supported vector distance / similarity metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DistanceMetric {
    /// Cosine distance: `1.0 - cosine_similarity(a, b)` in `[0.0, 2.0]`.
    #[default]
    Cosine,
    /// Negative dot product: `-dot(a, b)`. Higher dot product -> smaller distance.
    Dot,
    /// Euclidean (L2) distance: `sqrt(sum((a_i - b_i)^2))`.
    Euclidean,
}

impl DistanceMetric {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cosine" | "cos" => Some(Self::Cosine),
            "dot" | "ip" | "inner" | "inner_product" => Some(Self::Dot),
            "euclidean" | "l2" => Some(Self::Euclidean),
            _ => None,
        }
    }

    /// Compute distance between two equal-length vectors.
    /// When `assume_unit_norm` is true and metric is `Cosine`, skips norm calculation
    /// because both vectors are already L2-normalized.
    #[inline]
    pub fn distance(&self, a: &[f32], b: &[f32], assume_unit_norm: bool) -> f32 {
        match self {
            DistanceMetric::Cosine => {
                if assume_unit_norm {
                    (1.0 - dot_product(a, b)).max(0.0)
                } else {
                    cosine_distance(a, b)
                }
            }
            DistanceMetric::Dot => -dot_product(a, b),
            DistanceMetric::Euclidean => l2_distance_squared(a, b).sqrt(),
        }
    }

    /// Convert a distance value into an intuitive higher-is-better similarity score.
    #[inline]
    pub fn distance_to_similarity(&self, dist: f32) -> f32 {
        match self {
            DistanceMetric::Cosine => (1.0 - dist).clamp(-1.0, 1.0),
            DistanceMetric::Dot => -dist,
            DistanceMetric::Euclidean => 1.0 / (1.0 + dist.max(0.0)),
        }
    }
}

impl fmt::Display for DistanceMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DistanceMetric::Cosine => write!(f, "cosine"),
            DistanceMetric::Dot => write!(f, "dot"),
            DistanceMetric::Euclidean => write!(f, "euclidean"),
        }
    }
}

/// 4-way unrolled dot product structured for clean LLVM auto-vectorization (SSE/AVX2/NEON).
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let chunks = len / 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut i = 0;
    for _ in 0..chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// 4-way unrolled squared Euclidean distance.
#[inline]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let chunks = len / 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut i = 0;
    for _ in 0..chunks {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    while i < len {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum
}

/// L2 norm of a vector.
#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot_product(v, v).sqrt()
}

/// Normalize a vector in-place to unit L2 length. Returns the original norm.
#[inline]
pub fn normalize_in_place(v: &mut [f32]) -> f32 {
    let norm = l2_norm(v);
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

/// Return an L2-normalized copy of a vector.
#[inline]
pub fn normalized(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    normalize_in_place(&mut out);
    out
}

/// Full cosine distance for unnormalized vectors.
#[inline]
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let denom = l2_norm(a) * l2_norm(b);
    if denom <= 1e-12 {
        1.0
    } else {
        (1.0 - (dot_product(a, b) / denom)).clamp(0.0, 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_and_normalization() {
        let a = normalized(&[3.0, 4.0, 0.0, 0.0, 0.0]);
        let b = normalized(&[6.0, 8.0, 0.0, 0.0, 0.0]);
        let c = normalized(&[-4.0, 3.0, 0.0, 0.0, 0.0]);

        assert!(DistanceMetric::Cosine.distance(&a, &b, true) < 1e-5);
        assert!((DistanceMetric::Cosine.distance(&a, &c, true) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [1.0, 2.0, 3.0, 7.0, 9.0];
        let d = DistanceMetric::Euclidean.distance(&a, &b, false);
        assert!((d - 5.0).abs() < 1e-5);
    }
}
