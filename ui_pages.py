"""Experiment results and methodology pages for IR Search."""
from collections import defaultdict
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "results"
TFIDF = "TF-IDF + Cosine"
BM25 = "BM25"
METHODS = (TFIDF, BM25)
RETRIEVAL_METRICS = {
    "precision_at_5": "Precision@5",
    "precision_at_10": "Precision@10",
    "map": "MAP",
}
SUMMARY_COLUMNS = {
    **RETRIEVAL_METRICS,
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

    gaps = {qid: pair[BM25] - pair[TFIDF] for qid, pair in scores.items()
            if TFIDF in pair and BM25 in pair}
    if not gaps:
        return [], scores

    examples = []
    best_bm = max(gaps, key=gaps.get)
    best_tf = min(gaps, key=gaps.get)
    if gaps[best_bm] > 0:
        examples.append((best_bm, "Largest BM25 AP gain"))
    if gaps[best_tf] < 0:
        examples.append((best_tf, "Largest TF-IDF AP gain"))

    used = {qid for qid, _ in examples}
    comparable = [qid for qid in gaps if qid not in used]
    if comparable:
        closest = min(comparable, key=lambda qid: (
            abs(gaps[qid]), -min(scores[qid][TFIDF], scores[qid][BM25]), int(qid)
        ))
        examples.append((closest, "Closest AP"))
    return examples, scores


@st.cache_data(show_spinner=False)
def read_example_rankings(query_ids, modified_ns):
    # The file modification time invalidates these examples when the experiment is rerun.
    rankings = {qid: {method: {} for method in METHODS} for qid in query_ids}
    with (RESULTS / "rankings.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["query_id"] in rankings and row["method"] in METHODS:
                rankings[row["query_id"]][row["method"]][row["document_id"]] = (
                    int(row["rank"]), row["relevant"] == "1"
                )
    return rankings


def show_example_ranking(rankings):
    candidates = set()
    columns = st.columns(2)
    for column, method in zip(columns, METHODS):
        top_five = sorted(rankings[method].items(), key=lambda item: item[1][0])[:5]
        with column:
            label = "TF-IDF" if method == TFIDF else method
            st.markdown(f"**{label} Top 5**")
            for doc_id, (rank, relevant) in top_five:
                candidates.add(doc_id)
                suffix = " · relevant" if relevant else ""
                st.markdown(f"{rank}. Document {doc_id}{suffix}")

    observations = []
    for method, other in (METHODS, METHODS[::-1]):
        own, alternative = rankings[method], rankings[other]
        raised = [doc for doc in candidates if doc in own and doc in alternative
                  and own[doc][0] < alternative[doc][0]]
        if raised:
            doc_id = max(raised, key=lambda doc: (alternative[doc][0] - own[doc][0], -own[doc][0]))
            observations.append(f"{method} ranked Document {doc_id} #{own[doc_id][0]}. "
                                f"It was #{alternative[doc_id][0]} in {other}.")
    if observations:
        st.markdown(" ".join(observations))
    elif candidates:
        st.markdown("The saved rankings show no position changes among the displayed documents that appear in both lists.")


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
        st.caption("Shading marks the higher retrieval values. Times measure scoring and ranking after indexing.")
    else:
        st.info("The experiment summary is unavailable. Run the experiment to generate it.")

    st.subheader("Comparison Charts")
    charts = ["precision_at_5.png", "precision_at_10.png", "map.png", "query_time.png"]
    columns = st.columns(2)
    for index, name in enumerate(charts):
        path = RESULTS / "charts" / name
        if path.is_file():
            with columns[index % 2]:
                st.image(str(path), width="stretch")

    if all(method in summary for method in METHODS):
        st.subheader("BM25 Improvement over TF-IDF")
        changes = []
        for column, label in RETRIEVAL_METRICS.items():
            baseline = summary[TFIDF][column]
            delta = f"{(summary[BM25][column] - baseline) / baseline:+.2%}" if baseline else "undefined"
            changes.append(f"**{label}** {delta}")
        st.markdown(" · ".join(changes))
        st.caption("For this Cranfield experiment, relative change divides the difference by the TF-IDF value.")

    st.subheader("Performance Across Queries")
    examples, scores = select_examples(queries)
    if not examples:
        st.info("Saved per-query measurements are unavailable.")
        return
    st.caption("Examples are selected from the largest AP gains for each method and the closest AP comparison.")
    for qid, reason in examples:
        left, right = scores[qid][TFIDF], scores[qid][BM25]
        winner = "Tie" if left == right else BM25 if right > left else TFIDF
        st.markdown(f"#### Query #{qid} · {reason}")
        st.write(queries[qid])
        st.markdown(f"**TF-IDF Average Precision** {left:.4f} · **BM25 Average Precision** {right:.4f} · "
                    f"**Better result in this query** {winner}")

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
    st.write("This INFO 4105 project compares TF-IDF with cosine similarity and BM25 under the same "
             "experimental conditions. It measures retrieval effectiveness and query processing "
             "performance using the Cranfield collection.")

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
          <div class="workflow-branch"><span>TF-IDF + Cosine Similarity</span><span>BM25</span></div>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <span>Ranked results</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <strong>Precision@5 · Precision@10 · MAP · Query time</strong>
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
- **Query processing time** covers scoring and sorting after indexing. It excludes data loading, preprocessing and evaluation.
""")
    st.caption("Cranfield grades 1–4 count as relevant. Grade −1 and unjudged documents do not count as relevant.")

    st.subheader("Experimental Findings")
    summary = read_summary()
    if all(method in summary for method in METHODS):
        if all(summary[BM25][key] > summary[TFIDF][key] for key in RETRIEVAL_METRICS):
            st.write("In our Cranfield experiment, BM25 achieved higher Precision@5, Precision@10, "
                     "and MAP than TF-IDF with cosine similarity.")
        values = " · ".join(f"**{label}** {summary[TFIDF][key]:.4f} → {summary[BM25][key]:.4f}"
                            for key, label in RETRIEVAL_METRICS.items())
        st.markdown(f"TF-IDF → BM25. {values}")
        st.caption("These results reflect this dataset, preprocessing pipeline, parameters and implementation.")
    else:
        st.info("The experiment summary is unavailable.")

    st.subheader("Limitations")
    st.markdown(f"""
- Cranfield contains only {document_count:,} documents, mainly from aeronautics. Results may differ on larger and more varied collections.
- The experiment compares two lexical ranking methods under one set of parameters and does not represent a production-scale web search engine.
- Query timing depends on hardware, system load and the implementation.
""")
