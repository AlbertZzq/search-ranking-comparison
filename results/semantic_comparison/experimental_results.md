# Four-method Cranfield retrieval comparison

## Dataset and relevance judgments

The Glasgow Cranfield collection contains 1400 documents and 225 queries. Documents use the same title-plus-abstract text as the existing project. All four methods use the complete collection and identical queries. The archive SHA-256 is `8a1b4594aab4f49cf9227af4c1262c4c52c6a8969d019211736fd9c03963dea9`.

Binary metrics count positive qrels grades 1-4 as relevant, preserving the existing Precision@k and MAP contract. NDCG uses the level meanings in the `cranqrel.readme` shipped inside the archive: grade 1 is a complete answer, 2 is highly relevant, 3 is useful background or a method reference, and 4 is minimum interest. The NDCG gain is `2 ** (5 - grade) - 1`; grade -1 and unjudged documents have zero gain. Note: the public `ir_datasets` adapter documents the positive levels in the reverse order. This experiment follows the archive's accompanying readme; verify the intended convention with the course instructor before treating NDCG as definitive.

## Methods

- **TF-IDF + Cosine** and **BM25** retain the project's original implementations and preprocessing.
- **Dense Semantic Retrieval** uses `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` on CPU with normalized embeddings. Documents are encoded as provided; queries receive the model card's retrieval instruction prefix.
- **BM25 + Dense RRF** combines the two full rankings with reciprocal rank fusion and fixed `k=60`.

The shared document preprocessing is outside model-specific index timers. Dense model loading is reported separately. Index construction includes loading or creating the document embedding cache. Hybrid index time is the sum of its BM25 and Dense component index times; the components are shared in this run. Query processing time includes lexical query preprocessing where applicable, dense query encoding, full-corpus scoring/sorting, and RRF fusion. One warm-up query is excluded; method execution order rotates across benchmark queries. Timings are specific to this machine and cache state.

Document embedding cache hit: **True**. Model files and embeddings are kept under the ignored `.cache/` directory.
Runtime: Python 3.13.12 on Windows-11-10.0.26200-SP0, processor `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`. The dependency versions are pinned in `requirements.txt`; the model revision is pinned above.

## Results

| Method | P@5 | P@10 | MAP | NDCG@10 | Index ms | Mean query ms | Median query ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Cosine | 0.2649 | 0.2036 | 0.2528 | 0.2989 | 52.47 | 4.09 | 3.99 |
| BM25 | 0.3138 | 0.2373 | 0.2936 | 0.3510 | 17.42 | 3.01 | 2.92 |
| Dense Semantic Retrieval | 0.3404 | 0.2564 | 0.3346 | 0.3893 | 13.04 | 14.91 | 13.75 |
| BM25 + Dense RRF | 0.3636 | 0.2711 | 0.3469 | 0.4022 | 30.45 | 19.45 | 18.11 |

`summary.csv` contains aggregate metrics and timings, `per_query_results.csv` contains all query-level metrics, and `rankings.csv` contains the complete ranking for every method and query. Charts are in `charts/`.

## Reproducibility and limitations

Use the pinned requirements, CPU device, the same Cranfield archive, and model name above. The first run downloads the model and encodes all documents; later runs can load the local embedding cache. No parameters were tuned on the benchmark queries. Cranfield is a small, historical aeronautics collection, so results do not imply performance on modern or general-domain search. Query timings are single-run per query and should not be interpreted as universal speed claims. The conflicting published relevance-level direction should be resolved before using NDCG in a final academic conclusion.
