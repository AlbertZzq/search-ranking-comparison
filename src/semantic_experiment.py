"""Evaluate the four ranking methods without replacing the original results."""
import csv
import hashlib
import platform
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .bm25 import BM25Index
from .dataset import ARCHIVE, load_cranfield_with_grades
from .dense import DenseIndex, MODEL_NAME, MODEL_REVISION, load_sentence_model
from .evaluation import average_precision, ndcg_at_k, precision_at_k
from .hybrid import HybridIndex, RRF_K
from .preprocessing import preprocess
from .tfidf import TfidfIndex

METHODS = (
    "TF-IDF + Cosine",
    "BM25",
    "Dense Semantic Retrieval",
    "BM25 + Dense RRF",
)
METHOD_COLORS = ["#315c85", "#d18245", "#458b72", "#bd5965"]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank_query(method, query, models):
    if method in {"TF-IDF + Cosine", "BM25"}:
        return models[method].rank(preprocess(query))
    return models[method].rank(query)


def run_experiment(root, output_dir=None, device="cpu"):
    root = Path(root)
    output = Path(output_dir) if output_dir else root / "results" / "semantic_comparison"
    charts = output / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    documents, queries, grades = load_cranfield_with_grades()
    relevant = {qid: {doc_id for doc_id, grade in query_grades.items() if grade > 0}
                for qid, query_grades in grades.items()}
    token_docs = {doc_id: preprocess(text) for doc_id, text in documents.items()}

    index_times = {}
    start = time.perf_counter()
    tfidf = TfidfIndex(token_docs)
    index_times["TF-IDF + Cosine"] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    bm25 = BM25Index(token_docs)
    index_times["BM25"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    encoder = load_sentence_model(device)
    model_load_time = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    dense = DenseIndex(documents, model=encoder, cache_dir=root / ".cache" / "embeddings")
    index_times["Dense Semantic Retrieval"] = (time.perf_counter() - start) * 1000
    hybrid = HybridIndex(bm25, dense, k=RRF_K)
    index_times["BM25 + Dense RRF"] = index_times["BM25"] + index_times["Dense Semantic Retrieval"]
    models = {
        "TF-IDF + Cosine": tfidf,
        "BM25": bm25,
        "Dense Semantic Retrieval": dense,
        "BM25 + Dense RRF": hybrid,
    }

    warmup_query = next(iter(queries.values()))
    for method in METHODS:
        rank_query(method, warmup_query, models)

    per_query_rows = []
    ranking_path = output / "rankings.csv"
    with ranking_path.open("w", newline="", encoding="utf-8") as ranking_file:
        ranking_writer = csv.DictWriter(ranking_file, fieldnames=[
            "query_id", "method", "rank", "document_id", "score",
            "relevance_grade", "relevant",
        ])
        ranking_writer.writeheader()
        for number, (qid, query) in enumerate(queries.items()):
            by_method = {}
            offset = number % len(METHODS)
            execution_order = METHODS[offset:] + METHODS[:offset]
            for method in execution_order:
                start = time.perf_counter()
                ranking = rank_query(method, query, models)
                elapsed = (time.perf_counter() - start) * 1000
                ids = [doc_id for doc_id, _ in ranking]
                positives = relevant.get(qid, set())
                query_grades = grades.get(qid, {})
                per_query_rows.append({
                    "query_id": qid,
                    "method": method,
                    "precision_at_5": precision_at_k(ids, positives, 5),
                    "precision_at_10": precision_at_k(ids, positives, 10),
                    "average_precision": average_precision(ids, positives),
                    "ndcg_at_10": ndcg_at_k(ids, query_grades, 10),
                    "query_time_ms": elapsed,
                })
                by_method[method] = ranking

            for method in METHODS:
                query_grades = grades.get(qid, {})
                positives = relevant.get(qid, set())
                for rank, (doc_id, score) in enumerate(by_method[method], 1):
                    ranking_writer.writerow({
                        "query_id": qid,
                        "method": method,
                        "rank": rank,
                        "document_id": doc_id,
                        "score": float(score),
                        "relevance_grade": query_grades.get(doc_id, 0),
                        "relevant": int(doc_id in positives),
                    })

    per_query_rows.sort(key=lambda row: (int(row["query_id"]), METHODS.index(row["method"])))
    summary = []
    for method in METHODS:
        selected = [row for row in per_query_rows if row["method"] == method]
        summary.append({
            "method": method,
            "precision_at_5": statistics.mean(row["precision_at_5"] for row in selected),
            "precision_at_10": statistics.mean(row["precision_at_10"] for row in selected),
            "map": statistics.mean(row["average_precision"] for row in selected),
            "ndcg_at_10": statistics.mean(row["ndcg_at_10"] for row in selected),
            "model_load_time_ms": model_load_time if method in METHODS[2:] else 0.0,
            "index_build_time_ms": index_times[method],
            "average_query_time_ms": statistics.mean(row["query_time_ms"] for row in selected),
            "median_query_time_ms": statistics.median(row["query_time_ms"] for row in selected),
            "embedding_cache_hit": int(dense.cache_hit) if method in METHODS[2:] else "",
        })

    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_query_results.csv", per_query_rows)
    create_charts(charts, summary)
    create_report(output / "experimental_results.md", documents, queries, grades, summary, dense.cache_hit)

    print(f"Documents: {len(documents)}; queries: {len(queries)}; device: {device}")
    for row in summary:
        print(
            f"{row['method']}: P@5={row['precision_at_5']:.4f}, "
            f"P@10={row['precision_at_10']:.4f}, MAP={row['map']:.4f}, "
            f"NDCG@10={row['ndcg_at_10']:.4f}, "
            f"index={row['index_build_time_ms']:.2f} ms, "
            f"query mean/median={row['average_query_time_ms']:.2f}/"
            f"{row['median_query_time_ms']:.2f} ms"
        )
    print(f"Results written to: {output}")
    return summary


def create_charts(charts, summary):
    metrics = [
        ("precision_at_5", "Precision@5", "Mean P@5", "precision_at_5.png"),
        ("precision_at_10", "Precision@10", "Mean P@10", "precision_at_10.png"),
        ("map", "Mean Average Precision", "MAP", "map.png"),
        ("ndcg_at_10", "NDCG@10", "NDCG@10", "ndcg_at_10.png"),
        ("index_build_time_ms", "Index build time", "Milliseconds", "index_build_time.png"),
        ("average_query_time_ms", "Mean query processing time", "Milliseconds", "query_time.png"),
    ]
    for column, title, ylabel, filename in metrics:
        values = [row[column] for row in summary]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bars = ax.bar(METHODS, values, color=METHOD_COLORS, width=0.62)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(charts / filename, dpi=180)
        plt.close(fig)


def create_report(path, documents, queries, grades, summary, cache_hit):
    table = "\n".join(
        f"| {row['method']} | {row['precision_at_5']:.4f} | "
        f"{row['precision_at_10']:.4f} | {row['map']:.4f} | "
        f"{row['ndcg_at_10']:.4f} | {row['index_build_time_ms']:.2f} | "
        f"{row['average_query_time_ms']:.2f} | {row['median_query_time_ms']:.2f} |"
        for row in summary
    )
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    report = f"""# Four-method Cranfield retrieval comparison

## Dataset and relevance judgments

The Glasgow Cranfield collection contains {len(documents)} documents and {len(queries)} queries. Documents use the same title-plus-abstract text as the existing project. All four methods use the complete collection and identical queries. The archive SHA-256 is `{digest}`.

Binary metrics count positive qrels grades 1-4 as relevant, preserving the existing Precision@k and MAP contract. NDCG uses the level meanings in the `cranqrel.readme` shipped inside the archive: grade 1 is a complete answer, 2 is highly relevant, 3 is useful background or a method reference, and 4 is minimum interest. The NDCG gain is `2 ** (5 - grade) - 1`; grade -1 and unjudged documents have zero gain. Note: the public `ir_datasets` adapter documents the positive levels in the reverse order. This experiment follows the archive's accompanying readme; verify the intended convention with the course instructor before treating NDCG as definitive.

## Methods

- **TF-IDF + Cosine** and **BM25** retain the project's original implementations and preprocessing.
- **Dense Semantic Retrieval** uses `{MODEL_NAME}` at revision `{MODEL_REVISION}` on CPU with normalized embeddings. Documents are encoded as provided; queries receive the model card's retrieval instruction prefix.
- **BM25 + Dense RRF** combines the two full rankings with reciprocal rank fusion and fixed `k={RRF_K}`.

The shared document preprocessing is outside model-specific index timers. Dense model loading is reported separately. Index construction includes loading or creating the document embedding cache. Hybrid index time is the sum of its BM25 and Dense component index times; the components are shared in this run. Query processing time includes lexical query preprocessing where applicable, dense query encoding, full-corpus scoring/sorting, and RRF fusion. One warm-up query is excluded; method execution order rotates across benchmark queries. Timings are specific to this machine and cache state.

Document embedding cache hit: **{cache_hit}**. Model files and embeddings are kept under the ignored `.cache/` directory.
Runtime: Python {platform.python_version()} on {platform.platform()}, processor `{platform.processor() or 'not reported'}`. The dependency versions are pinned in `requirements.txt`; the model revision is pinned above.

## Results

| Method | P@5 | P@10 | MAP | NDCG@10 | Index ms | Mean query ms | Median query ms |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

`summary.csv` contains aggregate metrics and timings, `per_query_results.csv` contains all query-level metrics, and `rankings.csv` contains the complete ranking for every method and query. Charts are in `charts/`.

## Reproducibility and limitations

Use the pinned requirements, CPU device, the same Cranfield archive, and model name above. The first run downloads the model and encodes all documents; later runs can load the local embedding cache. No parameters were tuned on the benchmark queries. Cranfield is a small, historical aeronautics collection, so results do not imply performance on modern or general-domain search. Query timings are single-run per query and should not be interpreted as universal speed claims. The conflicting published relevance-level direction should be resolved before using NDCG in a final academic conclusion.
"""
    path.write_text(report, encoding="utf-8")