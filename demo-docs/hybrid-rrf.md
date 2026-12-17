# Hybrid Search with BM25 and Reciprocal Rank Fusion

Pure semantic vector search understands concepts and paraphrases, while Okapi BM25 pinpoints exact keywords, acronyms, error codes, and function signatures.

Veloq combines both signals using **Reciprocal Rank Fusion (RRF)**:

`score(d) = alpha / (k + rank_vector(d)) + (1 - alpha) / (k + rank_bm25(d))`

Because RRF operates on ranks instead of incompatible raw similarity scales, it delivers robust top-k precision for Retrieval-Augmented Generation (RAG) and local developer search without requiring manual score calibration.
