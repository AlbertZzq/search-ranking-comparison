"""Experiment results and methodology pages for IR Search."""
from collections import defaultdict
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

from ui_search import METHODS as ALL_METHODS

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


SEMANTIC_RESULTS = RESULTS / "semantic_comparison"
SEMANTIC_COLUMNS = {**SUMMARY_COLUMNS, "ndcg_at_10": "NDCG@10",
                    "model_load_time_ms": "Model load (ms)", "index_build_time_ms": "Index build (ms)"}


def read_summary(directory=RESULTS, columns=SUMMARY_COLUMNS):
    path = directory / "summary.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as source:
        return {
            row["method"]: {column: float(row[column]) for column in columns}
            for row in csv.DictReader(source)
        }


def select_examples(queries, directory, methods):
    path = directory / "per_query_results.csv"
    if not path.is_file():
        return [], {}
    scores = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["query_id"] in queries:
                scores[row["query_id"]][row["method"]] = float(row["average_precision"])

    if methods == ALL_METHODS:
        spreads = {qid: max(pair.values()) - min(pair.values()) for qid, pair in scores.items()
                   if all(m in pair for m in methods)}
        if not spreads:
            return [], scores
        widest = max(spreads, key=spreads.get)
        examples = [(widest, "Largest AP spread")]
        closest = min((q for q in spreads if q != widest), key=spreads.get, default=None)
        if closest is not None:
            examples.append((closest, "Closest AP comparison"))
        return examples, scores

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
def read_example_rankings(path, methods, query_ids, modified_ns):
    # The file modification time invalidates these examples when the experiment is rerun.
    rankings = {qid: {method: {} for method in methods} for qid in query_ids}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader)
        q, m, d, r, rel = (header.index(key) for key in
                            ("query_id", "method", "document_id", "rank", "relevant"))
        for row in reader:
            if row[q] in rankings and row[m] in methods:
                rankings[row[q]][row[m]][row[d]] = (int(row[r]), row[rel] == "1")
    return rankings


def show_example_ranking(rankings):
    candidates = set()
    columns = st.columns(len(rankings))
    for column, method in zip(columns, rankings):
        top_five = sorted(rankings[method].items(), key=lambda item: item[1][0])[:5]
        with column:
            label = "TF-IDF" if method == TFIDF else method
            st.markdown(f"**{label} Top 5**")
            for doc_id, (rank, relevant) in top_five:
                candidates.add(doc_id)
                suffix = " · relevant" if relevant else ""
                st.markdown(f"{rank}. Document {doc_id}{suffix}")

    if len(rankings) != 2:
        return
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


def show_evaluation(queries):
    st.title("Evaluation")
    experiment = st.radio("Experiment", ["Classroom (TF-IDF and BM25)", "Four methods (including dense)"],
                          horizontal=True, key="experiment")
    four = experiment == "Four methods (including dense)"
    directory = SEMANTIC_RESULTS if four else RESULTS
    methods = ALL_METHODS if four else METHODS
    columns_spec = SEMANTIC_COLUMNS if four else SUMMARY_COLUMNS
    metrics = {**RETRIEVAL_METRICS, "ndcg_at_10": "NDCG@10"} if four else RETRIEVAL_METRICS
    st.subheader("Overall benchmark results")
    st.write(f"Overall experiment summary across the {len(queries):,} Cranfield benchmark queries.")
    summary = read_summary(directory, columns_spec)
    if summary:
        frame = pd.DataFrame([
            {"Algorithm": method, **{label: values[column] for column, label in columns_spec.items()}}
            for method, values in summary.items()
        ])
        higher_columns = [label for label in metrics.values() if frame[label].nunique() > 1]
        style = frame.style.format({
            label: "{:.4f}" if column in metrics else "{:.3f}"
            for column, label in columns_spec.items()
        })
        if higher_columns:
            style = style.highlight_max(subset=higher_columns, color="#e7f2ff")
        st.dataframe(style, hide_index=True, width="stretch")
        st.caption("Precision@5 and Precision@10 measure the share of relevant documents in the first five "
                   "and ten results, averaged across queries. MAP averages each query’s full-ranking AP. "
                   "Shading marks the higher retrieval values. Times cover scoring and sorting after indexing.")
    else:
        st.info("Run python main.py to generate the four-method results." if four else "The saved classroom summary is unavailable.")
        return

    st.subheader("Comparison Charts")
    charts = ["precision_at_5.png", "precision_at_10.png", "map.png", "query_time.png"]
    if four:
        charts += ["ndcg_at_10.png", "index_build_time.png"]
        st.caption("NDCG uses graded judgments. Index construction and model loading are measured separately from query time.")
    columns = st.columns(2)
    for index, name in enumerate(charts):
        path = directory / "charts" / name
        if path.is_file():
            with columns[index % 2]:
                st.image(str(path), width="stretch")

    if not four and all(method in summary for method in METHODS):
        st.subheader("BM25 Improvement over TF-IDF")
        changes = []
        for column, label in RETRIEVAL_METRICS.items():
            baseline = summary[TFIDF][column]
            delta = f"{(summary[BM25][column] - baseline) / baseline:+.2%}" if baseline else "undefined"
            changes.append(f"**{label}** {delta}")
        st.markdown(" · ".join(changes))
        st.caption("For this Cranfield experiment, relative change divides the difference by the TF-IDF value.")

    st.subheader("Benchmark case studies")
    examples, scores = select_examples(queries, directory, methods)
    if not examples:
        st.info("Saved per-query measurements are unavailable.")
        return
    if not four:
        st.caption("Examples are selected from the largest AP gains for each method and the closest AP comparison.")
    path = directory / "rankings.csv"
    rankings = (read_example_rankings(path, methods, tuple(qid for qid, _ in examples), path.stat().st_mtime_ns)
                if path.is_file() else {})
    for tab, (qid, reason) in zip(st.tabs([f"Query #{qid}" for qid, _ in examples]), examples):
        with tab:
            st.caption(reason)
            st.write(queries[qid])
            values = scores[qid]
            st.markdown(" · ".join(f"**{'TF-IDF' if m == TFIDF else m} Average Precision** {values[m]:.4f}"
                                 for m in methods))
            if four:
                st.caption(f"Highest AP: {max(methods, key=values.get)}")
            if qid in rankings:
                show_example_ranking(rankings[qid])
            else:
                st.info("Saved document rankings are unavailable.")


def show_about(document_count, query_count):
    st.title("A Comparative Study of Search Engine Ranking Algorithms")
    st.write("If two search engines see the same question and the same papers, which one puts useful papers "
             "nearer the top? This INFO 4105 project tests that question on a collection of aeronautics research.")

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
          <div class="workflow-branch"><span>TF-IDF + Cosine Similarity</span><span>BM25</span><span>Dense BGE</span><span>BM25 + Dense RRF</span></div>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <span>Ranked results</span>
          <span class="workflow-arrow" aria-hidden="true">↓</span>
          <strong>Precision@5 · Precision@10 · MAP · NDCG@10 · Timing</strong>
        </div>
    """)

    st.subheader("Text Preprocessing")
    st.markdown("**Lowercasing → Tokenization → Punctuation removal → Stop-word removal**")
    st.write("The tokenizer keeps letters and digits and splits around punctuation. The lexical methods "
             "remove the same common words, such as “the” and “and,” and use the same title and "
             "abstract text. This keeps differences in ranking from coming from different inputs.")

    st.subheader("TF-IDF + Cosine Similarity")
    st.write("Words that occur in fewer papers carry more weight. A paper ranks highly when its mix of "
             "weighted words resembles the words in the question.")
    st.subheader("BM25")
    st.write("BM25 also rewards rare matching words. Repeating a word helps a little less each time, "
             "and the score accounts for the length of the paper.")
    st.subheader("Dense and hybrid retrieval")
    st.write("BGE embeds the original query and document text and ranks by cosine similarity. "
             "Hybrid retrieval fuses the complete BM25 and dense rankings using Reciprocal Rank Fusion (k=60).")
    with st.expander("Scoring formulas and parameters"):
        show_scoring_details()

    show_evaluation_and_findings(document_count)


def show_scoring_details():
    st.markdown("**TF-IDF + Cosine Similarity**")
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

    st.markdown("**BM25**")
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

def show_evaluation_and_findings(document_count):
    st.subheader("Evaluation Metrics")
    st.markdown("""
- **Precision@5** is the number of relevant documents in the first five ranks divided by five.
- **Precision@10** is the number of relevant documents in the first ten ranks divided by ten.
- **Average Precision (AP)** adds the precision at each relevant document’s rank and divides by the total number of known relevant documents for that query.
- **Mean Average Precision (MAP)** averages AP across the benchmark queries.
- **NDCG@10** uses graded relevance and discounts later positions. The grade direction follows the original Cranfield archive readme.
- **Query time** measures query processing after indexing. The four-method experiment includes query preprocessing or encoding and reports model loading and index build times separately.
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
- The comparisons use one dense model and fixed lexical and fusion settings. Performance can differ on larger collections.
- Query timing depends on hardware, system load and the implementation.
""")
