"""Run all queries, write results, figures and an evidence-based report."""
from collections import Counter
import csv
import hashlib
import platform
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import load_cranfield, ARCHIVE
from .preprocessing import preprocess
from .tfidf import TfidfIndex
from .bm25 import BM25Index
from .evaluation import precision_at_k, average_precision

METHODS = ("TF-IDF + Cosine", "BM25")

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run_experiment(root: Path):
    results = root / "results"
    charts = results / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    (root / "report").mkdir(exist_ok=True)
    documents, queries, relevant = load_cranfield()
    token_docs = {doc_id: preprocess(text) for doc_id, text in documents.items()}
    models = {"TF-IDF + Cosine": TfidfIndex(token_docs), "BM25": BM25Index(token_docs)}
    rows, ranked_rows, by_query = [], [], {}
    for number, (qid, text) in enumerate(queries.items()):
        tokens = preprocess(text)
        by_query[qid] = {}
        # Alternate execution order to reduce a fixed first/second ordering effect.
        order = METHODS if number % 2 == 0 else METHODS[::-1]
        for method in order:
            start = time.perf_counter()
            ranking = models[method].rank(tokens)
            elapsed = (time.perf_counter() - start) * 1000
            ids = [doc_id for doc_id, _ in ranking]
            positives = relevant.get(qid, set())
            row = {"query_id": qid, "method": method,
                   "precision_at_5": precision_at_k(ids, positives, 5),
                   "precision_at_10": precision_at_k(ids, positives, 10),
                   "average_precision": average_precision(ids, positives),
                   "query_time_ms": elapsed}
            rows.append(row)
            by_query[qid][method] = (row, ranking)
            for rank, (doc_id, score) in enumerate(ranking, 1):
                ranked_rows.append({"query_id": qid, "method": method, "rank": rank,
                                    "document_id": doc_id, "score": score,
                                    "relevant": int(doc_id in positives)})
    rows.sort(key=lambda r: (int(r["query_id"]), METHODS.index(r["method"])))
    ranked_rows.sort(key=lambda r: (int(r["query_id"]), METHODS.index(r["method"]), r["rank"]))
    summary = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        summary.append({"method": method,
                        "precision_at_5": statistics.mean(r["precision_at_5"] for r in selected),
                        "precision_at_10": statistics.mean(r["precision_at_10"] for r in selected),
                        "map": statistics.mean(r["average_precision"] for r in selected),
                        "average_query_time_ms": statistics.mean(r["query_time_ms"] for r in selected),
                        "median_query_time_ms": statistics.median(r["query_time_ms"] for r in selected)})
    write_csv(results / "summary.csv", summary)
    write_csv(results / "per_query_results.csv", rows)
    write_csv(results / "rankings.csv", ranked_rows)
    for column, title, ylabel, filename in [
        ("precision_at_5", "Precision at 5", "Mean P@5", "precision_at_5.png"),
        ("precision_at_10", "Precision at 10", "Mean P@10", "precision_at_10.png"),
        ("map", "Mean Average Precision", "MAP", "map.png"),
        ("average_query_time_ms", "Average query processing time", "Milliseconds per query", "query_time.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        values = [r[column] for r in summary]
        bars = ax.bar(METHODS, values, color=["#315c85", "#d18245"], width=0.55)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.2 if max(values) else 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(charts / filename, dpi=180)
        plt.close(fig)
    create_report(root, documents, queries, relevant, token_docs, models, by_query, summary)
    print(f"Documents: {len(documents)}; queries: {len(queries)}")
    for row in summary:
        print(f"{row['method']}: P@5={row['precision_at_5']:.4f}, P@10={row['precision_at_10']:.4f}, MAP={row['map']:.4f}, mean={row['average_query_time_ms']:.3f} ms, median={row['median_query_time_ms']:.3f} ms")

def create_report(root, documents, queries, relevant, token_docs, models, by_query, summary):
    table = "\n".join(f"| {r['method']} | {r['precision_at_5']:.4f} | {r['precision_at_10']:.4f} | {r['map']:.4f} | {r['average_query_time_ms']:.3f} | {r['median_query_time_ms']:.3f} |" for r in summary)
    diff = lambda q: by_query[q]["BM25"][0]["precision_at_5"] - by_query[q]["TF-IDF + Cosine"][0]["precision_at_5"]
    qids = list(queries)
    best_bm = max(qids, key=diff)
    best_tf = min(qids, key=diff)
    remaining = [q for q in qids if q not in {best_bm, best_tf}]
    similar = min(remaining, key=lambda q: (abs(diff(q)), int(q)))
    chosen = list(dict.fromkeys([best_bm, best_tf, similar]))
    examples = []
    for qid in chosen:
        qterms = preprocess(queries[qid])
        lines = [f"### Query {qid}", "", f"> {queries[qid]}", "",
                 f"Relevant judgments: {len(relevant.get(qid, set()))}; preprocessed query terms: {', '.join(qterms)}.", "",
                 "| Rank | TF-IDF document (relevant?) | BM25 document (relevant?) |",
                 "|---:|---|---|"]
        for i in range(5):
            entries = []
            for method in METHODS:
                doc_id = by_query[qid][method][1][i][0]
                entries.append(f"{doc_id} ({'yes' if doc_id in relevant.get(qid, set()) else 'no'})")
            lines.append(f"| {i+1} | {entries[0]} | {entries[1]} |")
        t = by_query[qid][METHODS[0]][0]
        b = by_query[qid][METHODS[1]][0]
        lines.extend(["", f"TF-IDF P@5 = {t['precision_at_5']:.2f}; BM25 P@5 = {b['precision_at_5']:.2f}. "
                      "The table shows observed ordering and judged relevance; it does not by itself establish why a particular document moved."])
        left = by_query[qid][METHODS[0]][1]
        right = by_query[qid][METHODS[1]][1]
        first_difference = next((i for i in range(5) if left[i][0] != right[i][0]), 0)
        lines.append(f"The first differing position is rank {first_difference + 1}. Compare its two documents:")
        for doc_id in dict.fromkeys([left[first_difference][0], right[first_difference][0]]):
            counts = Counter(token_docs[doc_id])
            matched = ", ".join(f"{term}:{counts[term]}" for term in dict.fromkeys(qterms) if counts[term]) or "none"
            ranks = {method: next(i for i, (d, _) in enumerate(by_query[qid][method][1], 1) if d == doc_id) for method in METHODS}
            length = len(token_docs[doc_id])
            factor = 1 - models["BM25"].b + models["BM25"].b * length / models["BM25"].avgdl
            lines.append(f"- Document {doc_id}: {length} tokens, BM25 length factor {factor:.3f}; TF-IDF rank {ranks[METHODS[0]]}, BM25 rank {ranks[METHODS[1]]}; matched term frequencies: {matched}.")
        lines.append(f"The collection average length is {models['BM25'].avgdl:.1f} tokens. BM25 uses the shown factor in its TF denominator (a larger factor reduces each term contribution); TF-IDF instead normalizes the whole weighted vector. Differences in matched terms, their frequencies and IDFs also affect the scores, so these observations do not isolate a single cause.")
        examples.append("\n".join(lines))
    winner = max(summary, key=lambda r:r["map"])["method"]
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    text = f"""# Experimental results: TF-IDF + cosine vs BM25

## Dataset

The [University of Glasgow Cranfield collection](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/) contains {len(documents)} aeronautics documents and {len(queries)} natural-language queries. We use each document's title and abstract, and the query order as its qrels ID, matching [ir_datasets](https://ir-datasets.com/cranfield.html). The downloaded archive is stored in data/ (this copy was transparently decompressed during download); SHA-256: {digest}. In the supplied judgments, grades 1–4 are relevant; -1 is not relevant. Unjudged documents are treated as nonrelevant. {sum(not relevant.get(q) for q in queries)} queries have no positive judgments; their AP is defined as zero and included in MAP.

## Preprocessing

Both methods use exactly the same lowercase ASCII alphanumeric tokenization, punctuation splitting, and fixed stop-word list in src/preprocessing.py. No stemming is used. Document length is the number of tokens after preprocessing.

## TF-IDF + cosine

For a term occurring tf times, TF = 1 + log10(tf), IDF = log10(N/df), and weight = TF × IDF. We build document and query vectors with the same IDF, normalize both using their L2 norms, and take their dot product. Zero vectors have score 0.

## BM25

BM25 sums, once per query-token occurrence, IDF(t) × tf × (k1 + 1) / [tf + k1 × (1 − b + b × |D|/avgdl)]. Here k1 = 1.5 and b = 0.75. We use the positive IDF variant ln(1 + (N − df + 0.5)/(df + 0.5)); this is a specific BM25 variant, so results may differ from other implementations. Document TF saturates, and the denominator adjusts for document length. Repeated query tokens repeat the contribution.

## Evaluation

P@5 and P@10 divide the number of relevant results in the first 5 and 10 positions by 5 and 10. AP averages precision at every relevant rank using the **total** positive judgments as denominator, and MAP averages AP across all queries. Rankings include all documents; zero-score ties use ascending numeric document ID. This makes MAP a full-ranking measure rather than AP@10. The same qrels and queries are used for both systems.

Timing uses time.perf_counter() once per query and method for scoring and sorting the **complete** ranking; query preprocessing, loading, index building, evaluation and output are excluded. Method order alternates by query. Times reflect this implementation and the machine, and are not general speed claims. Environment: Python {platform.python_version()}, {platform.platform()}, processor {platform.processor() or 'not reported'}.

## Results

| Method | P@5 | P@10 | MAP | Mean time (ms) | Median time (ms) |
|---|---:|---:|---:|---:|---:|
{table}

The CSV files contain full precision values, individual queries, and complete rankings. See results/charts/ for four figures.

## Example queries

Queries were selected by the largest BM25 and TF-IDF differences in P@5, plus one close case. “No” includes both explicitly nonrelevant and unjudged documents.

{chr(10).join(examples)}

## Analysis

The P@5 and P@10 values describe early relevance, while MAP also reflects the ranking of relevant documents beyond the first ten. TF-IDF applies logarithmic term frequency and cosine vector normalization; BM25 applies saturating term frequency and explicit document-length normalization. These distinctions can change order, but the displayed examples alone do not isolate their causal effects. Comparisons of query times are specific to these Python implementations, the tested corpus and this run; they do not establish which algorithm is universally faster.

## Limitations

Cranfield is small, specialized, and historically scoped; conclusions may differ on web-scale or modern collections. The evaluation uses binary judgments and treats unjudged material as nonrelevant. Only two traditional lexical methods and one parameter setting are compared. Timing includes a single measurement per method per query and varies with hardware, operating system load, and implementation. No significance test or parameter tuning is performed.

## Conclusion

On this run, **{winner}** has the higher observed MAP. The table should be read alongside P@5, P@10, timing, and the query examples rather than interpreted as a universal ranking of methods.
"""
    (root / "report" / "experimental_results.md").write_text(text, encoding="utf-8")
