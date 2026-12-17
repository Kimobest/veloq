# HNSW Approximate Nearest Neighbor Search

Hierarchical Navigable Small World (HNSW) graphs achieve logarithmic O(log N) vector search latency by organizing embeddings into hierarchical proximity layers.

- **Upper layers** provide sparse long-range shortcuts to jump quickly toward the target neighborhood.
- **Layer 0** maintains a dense connected neighborhood with up to `2 * M` bidirectional edges.
- **Heuristic Neighbor Selection** preserves directional diversity so queries never get trapped in disconnected clusters.

Tuning `ef_search` lets you seamlessly trade milliseconds of latency for higher Recall@10 (commonly 95% to 99.5%).
