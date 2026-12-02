"""Experiment results and methodology pages for IR Search."""
from collections import defaultdict
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "results" / "semantic_comparison"
METHODS = (
    "TF-IDF + Cosine",
    "BM25",
    "Dense Semantic Retrieval",
    "BM25 + Dense RRF",
)
RETRIEVAL_METRICS = {
    "precision_at_5": "Precision@5",
    "precision_at_10": "Precision@10",
    "map": "MAP",
    "ndcg_at_10": "NDCG@10",
}
SUMMARY_COLUMNS = {
    **RETRIEVAL_METRICS,
    "model_load_time_ms": "Model load (ms)",
    "index_build_time_ms": "Index build (ms)",
    "average_query_time_ms": "Mean query time (ms)",
    "median_query_time_ms": "Median query time (ms)",
}


def read_summary():
    path = RESULTS / "summary.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as source:
        return {
            row["method"]: {column: float(row[column]) for column in SUMMARY_COLUMNS}
            for row in csv.DictReader(source)
        }


def select_examples(queries):
    path = RESULTS / "per_query_results.csv"
    if not path.is_file():
        return [], {}
    scores = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["query_id"] in queries:
                scores[row["query_id"]][row["method"]] = float(row["average_precision"])

    comparisons = {qid: pair for qid, pair in scores.items()
                   if all(method in pair for method in METHODS)}
    if not comparisons:
        return [], scores
    spreads = {qid: max(pair.values()) - min(pair.values())
               for qid, pair in comparisons.items()}
    widest = max(spreads, key=spreads.get)
    examples = [(widest, "Largest AP spread")]
    closest = min((qid for qid in spreads if qid != widest),
                  key=lambda qid: spreads[qid], default=None)
    if closest is not None:
        examples.append((closest, "Closest AP comparison"))
    return examples, comparisons


@st.cache_data(show_spinner=False)
def read_example_rankings(query_ids, modified_ns):
    rankings = {qid: {method: {} for method in METHODS} for qid in query_ids}
    with (RESULTS / "rankings.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["query_id"] in rankings and row["method"] in METHODS:
                rankings[row["query_id"]][row["method"]][row["document_id"]] = (
                    int(row["rank"]), row["relevant"] == "1"
                )
    return rankings


def show_example_ranking(rankings):
    columns = st.columns(len(METHODS))
    for column, method in zip(columns, METHODS):
        top_five = sorted(rankings[method].items(), key=lambda item: item[1][0])[:5]
        with column:
            st.markdown(f"**{method} Top 5**")
            for doc_id, (rank, relevant) in top_five:
                suffix = " · relevant" if relevant else ""
                st.markdown(f"{rank}. Document {doc_id}{suffix}")


def show_results(queries):
    st.title("Experiment Results")
    st.write(f"Overall experiment summary across the {len(queries):,} Cranfield benchmark queries.")
    summary = read_summary()
    if summary:
        frame = pd.DataFrame([
            {"Algorithm": method, **{label: values[column] for column, label in SUMMARY_COLUMNS.items()}}
            for method, values in summary.items()
        ])
        higher_columns = [label for label in RETRIEVAL_METRICS.values() if frame[label].nunique() > 1]
        style = frame.style.format({
            label: "{:.4f}" if column in RETRIEVAL_METRICS else "{:.3f}"
            for column, label in SUMMARY_COLUMNS.items()
        })
        if higher_columns:
            style = style.highlight_max(subset=higher_columns, color="#e7f2ff")
        st.dataframe(style, hide_index=True, width="stretch")
        st.caption("Shading marks the higher retrieval values. Model load and index construction are reported separately from query time.")
    else:
        st.info("The experiment summary is unavailable. Run the experiment to generate it.")

    st.subheader("Comparison Charts")
    charts = [
        "precision_at_5.png", "precision_at_10.png", "map.png",
        "ndcg_at_10.png", "index_build_time.png", "query_time.png",
    ]
    columns = st.columns(2)
    for index, name in enumerate(charts):
        path = RESULTS / "charts" / name
        if path.is_file():
            with columns[index % 2]:
                st.image(str(path), width="stretch")

    st.subheader("Performance Across Queries")
    examples, scores = select_examples(queries)
    if not examples:
        st.info("Saved per-query measurements are unavailable.")
        return
    st.caption("Examples are selected from the largest AP gains for each method and the closest AP comparison.")
    for qid, reason in examples:
        values = scores[qid]
        winner = max(values, key=values.get)
        st.markdown(f"#### Query #{qid} · {reason}")
        st.write(queries[qid])
        scores_text = " · ".join(f"**{method}** {values[method]:.4f}" for method in METHODS)
        st.markdown(f"{scores_text} · **Highest AP** {winner}")

    st.subheader("Example Ranking Analysis")
    path = RESULTS / "rankings.csv"
    if not path.is_file():
        st.info("Saved document rankings are unavailable.")
        return
    rankings = read_example_rankings(tuple(qid for qid, _ in examples), path.stat().st_mtime_ns)
    for tab, (qid, _) in zip(st.tabs([f"Query #{qid}" for qid, _ in examples]), examples):
        with tab:
            st.write(queries[qid])
            show_example_ranking(rankings[qid])


def show_about(document_count, query_count):
    st.title("A Comparative Study of Search Engine Ranking Algorithms")
    st.write("This INFO 4105 project compares TF-IDF with cosine similarity, BM25, BGE dense retrieval, "
             "and BM25-Dense RRF under shared Cranfield queries. It measures retrieval effectiveness, "
             "index construction, and query processing time.")

    st.subheader("Cranfield Dataset")
    st.markdown(f"""
- **{document_count:,} documents** contain titles and abstracts from aeronautics research.
- **{query_count:,} queries** are natural-language questions used to test retrieval.
- **Relevance judgments** identify which documents answer each benchmark question. They provide the ground truth for evaluation.
""")

    st.subheader("System Workflow")
    st.html("""
        <div class="workflow" aria-label="Retrieval evaluation workflow">
          <span>Cranfield documents and benchmark queries</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <span>Text preprocessing</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <span>Indexing</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <div class="workflow-branch"><span>TF-IDF + Cosine</span><span>BM25</span><span>Dense BGE</span><span>BM25 + Dense RRF</span></div>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <span>Ranked results</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <strong>Precision@5 · Precision@10 · MAP · NDCG@10 · Index and query time</strong>
        </div>
    """)

    st.subheader("Text Preprocessing")
    st.markdown("**Lowercasing → Tokenization → Punctuation removal → Stop-word removal**")
    st.write("The tokenizer keeps letters and digits and splits around punctuation. Both methods "
             "remove the same common words, such as “the” and “and,” and use the same title and "
             "abstract text. This keeps differences in ranking from coming from different inputs.")

    st.subheader("TF-IDF + Cosine Similarity")
    st.markdown("""
- **Term frequency (TF)** counts occurrences of a term in one document. Log weighting reduces the effect of repetition.
- **Document frequency (DF)** counts documents containing that term.
- **Inverse document frequency (IDF)** gives rarer terms more weight. Here, $N$ is the number of documents.
""")
    st.latex(r"\mathrm{IDF}(t)=\log_{10}\frac{N}{\mathrm{df}_t}")
    st.latex(r"w_{t,d}=(1+\log_{10}\mathrm{tf}_{t,d})\,\mathrm{IDF}(t)\quad \text{for a term present in } d")
    st.write("Each dimension of a document or query vector represents a term. The corresponding "
             "TF-IDF weight is zero when the term is absent. Cosine similarity compares the "
             "direction of the vectors after normalization to unit length.")
    st.latex(r"\operatorname{cos}(q,d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert_2\,\lVert\vec d\rVert_2}")

    st.subheader("BM25")
    st.write("BM25 scores the contribution of each query term using its document frequency and term "
             "frequency. Repetition adds less weight after the first few occurrences. The score also "
             "adjusts for document length relative to the collection average.")
    st.markdown("**Parameters** $k_1=1.5$ controls term-frequency saturation. $b=0.75$ controls document-length normalization.")
    st.latex(r"\mathrm{IDF}(t)=\ln\left(1+\frac{N-\mathrm{df}_t+0.5}{\mathrm{df}_t+0.5}\right)")
    st.latex(r"\mathrm{BM25}(d,q)=\sum_{t\in q}\mathrm{IDF}(t)\,"
             r"\frac{\mathrm{tf}_{t,d}(k_1+1)}{\mathrm{tf}_{t,d}+k_1\bigl(1-b+b\,|d|/\mathrm{avgdl}\bigr)}")
    st.write("Here, $|d|$ is the number of preprocessed tokens in the document and $\\mathrm{avgdl}$ "
             "is the collection average. Repeated query terms contribute once per occurrence.")
    st.markdown("**The core BM25 scoring algorithm was implemented manually in Python for this project.**")

    st.subheader("Dense and Hybrid Retrieval")
    st.write("Dense retrieval uses BAAI/bge-small-en-v1.5 to encode document text and the query, then ranks normalized vectors by cosine similarity. Hybrid retrieval combines complete BM25 and Dense rankings using Reciprocal Rank Fusion with k=60.")

    st.subheader("TF-IDF vs BM25")
    st.markdown("""
| Feature | TF-IDF + Cosine | BM25 |
| --- | --- | --- |
| Term frequency | Logarithmic term weight | Frequency contribution with diminishing returns |
| IDF | Log of collection size over document frequency | Smoothed probabilistic IDF |
| Length handling | Cosine normalization of the vector | Explicit adjustment relative to average document length |
| TF saturation | Logarithmic scaling without a fixed limit | Term-frequency factor approaches a limit |
| Main idea | Vector similarity | Probabilistic ranking |
""")

    st.subheader("Evaluation Metrics")
    st.markdown("""
- **Precision@5** is the number of relevant documents in the first five ranks divided by five.
- **Precision@10** is the number of relevant documents in the first ten ranks divided by ten.
- **Average Precision (AP)** adds the precision at each relevant document’s rank and divides by the total number of known relevant documents for that query.
- **Mean Average Precision (MAP)** averages AP across the benchmark queries.
- **NDCG@10** discounts lower-ranked results and uses the graded qrels. This implementation follows the direction in the archive readme; a public dataset adapter documents a conflicting direction.
- **Index build time** and **query processing time** are reported separately; query time includes method-specific query encoding/preprocessing and ranking.
""")
    st.caption("Cranfield grades 1–4 count as relevant. Grade −1 and unjudged documents do not count as relevant.")

    st.subheader("Experimental Findings")
    summary = read_summary()
    if summary:
        st.write("Current experiment values are available on the Results page. Interpret them within this dataset, model, preprocessing, and timing setup.")
    else:
        st.info("Run `python main.py` to generate the four-method experiment summary.")

    st.subheader("Limitations")
    st.markdown(f"""
- Cranfield contains only {document_count:,} documents, mainly from aeronautics. Results may differ on larger and more varied collections.
- The experiment compares two lexical ranking methods under one set of parameters and does not represent a production-scale web search engine.
- Query timing depends on hardware, system load and the implementation.
""")
