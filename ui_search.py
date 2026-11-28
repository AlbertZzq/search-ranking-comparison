"""Search UI and query measurements using the existing Cranfield rankers."""
from dataclasses import dataclass
from html import escape
import re
import tarfile
from time import perf_counter

import streamlit as st

from src.bm25 import BM25Index
from src.dataset import ARCHIVE, load_cranfield, parse_records
from src.evaluation import average_precision, precision_at_k
from src.preprocessing import preprocess
from src.tfidf import TfidfIndex

TOP_K = 10
METHOD_NAMES = {"TF-IDF + Cosine": "TF-IDF", "BM25": "BM25"}
WORD = re.compile(r"([a-zA-Z0-9]+)")


@dataclass
class SearchRun:
    query: str
    benchmark_id: str | None
    rankings: dict[str, list[tuple[str, float]]]
    times: dict[str, float]
    metrics: dict[str, tuple[float, float, float]]


@st.cache_resource(show_spinner=False)
def collection():
    return load_cranfield()


@st.cache_resource(show_spinner=False)
def prepare_models():
    documents, _, _ = collection()
    tokens = {doc_id: preprocess(text) for doc_id, text in documents.items()}
    return {"TF-IDF + Cosine": TfidfIndex(tokens), "BM25": BM25Index(tokens)}


@st.cache_data(show_spinner=False)
def document_fields():
    # The ranking loader returns title and abstract together; the UI displays them separately.
    with tarfile.open(ARCHIVE) as archive:
        with archive.extractfile("cran.all.1400") as source:
            records = parse_records(source.read().decode("utf-8"))
    return {row["I"]: (row.get("T", ""), row.get("W", "")) for row in records}


def run_search(query, mode, benchmark_id=None):
    _, _, qrels = collection()
    relevant = qrels.get(benchmark_id)
    tokens = preprocess(query)
    models = prepare_models()
    visible = tuple(models) if mode == "Compare Both" else (mode,)
    run = SearchRun(query, benchmark_id, {}, {}, {})
    # Benchmark evaluation needs both methods and the complete rankings.
    for method in models if relevant is not None else visible:
        start = perf_counter()
        ranking = models[method].rank(tokens)
        run.times[method] = (perf_counter() - start) * 1000
        if method in visible:
            run.rankings[method] = ranking[:TOP_K]
        if relevant is not None:
            doc_ids = [doc_id for doc_id, _ in ranking]
            run.metrics[method] = (
                precision_at_k(doc_ids, relevant, 5),
                precision_at_k(doc_ids, relevant, 10),
                average_precision(doc_ids, relevant),
            )
    return run


def highlighted_preview(text, matches):
    if not text:
        return "No abstract available."
    # For a long abstract, try to show the first match with room for context.
    match = next((word for word in WORD.finditer(text) if word[0].lower() in matches), None)
    start = text.rfind(" ", 0, match.start() - 45) + 1 if match and match.start() > 130 else 0
    snippet = text[start:start + 180]
    clipped = start + len(snippet) < len(text)
    if clipped and " " in snippet:
        snippet = snippet.rsplit(" ", 1)[0]
    highlighted = "".join(
        f"<mark>{escape(piece)}</mark>" if piece.lower() in matches else escape(piece)
        for piece in WORD.split(snippet)
    )
    return ("…" if start else "") + highlighted + ("…" if clipped else "")


def show_ranked(documents, fields, ranking, terms, relevant, presentation):
    for position, (doc_id, score) in enumerate(ranking, 1):
        text = documents[doc_id]
        title, abstract = fields.get(doc_id, ("", text))
        document_terms = set(preprocess(text))
        matched = [term for term in terms if term in document_terms]
        preview_text = abstract.removeprefix(f"{title} ") if title else abstract
        preview = highlighted_preview(preview_text, set(matched))
        title_html = f'<p class="document-title">{escape(title)}</p>' if title else ""
        badge = '<span class="relevant-badge">Relevant ✓</span>' if doc_id in relevant else ""
        with st.container(border=True):
            st.html(f"""
                <div class="ranked-document">
                  <div class="document-meta">
                    <strong>#{position} · Document {escape(doc_id)}</strong>
                    <span>Score {score:.4f}</span>{badge}
                  </div>
                  {title_html}
                  <p class="document-preview">{preview}</p>
                  <p class="matched-terms"><strong>Matched terms</strong> {escape(" · ".join(matched) or "None")}</p>
                </div>
            """)
            if not presentation:
                with st.expander(f"View full document · Document {doc_id}"):
                    st.text(abstract or text)


def fill_benchmark_query(queries):
    query_id = st.session_state.benchmark_query
    if query_id:
        st.session_state.search_query = queries[query_id]
        st.session_state.pop("search_error", None)


def show_benchmark_selector(queries):
    with st.popover("Try a Cranfield Benchmark Query", type="tertiary"):
        st.caption("Choose a query to fill the search box, then press Search.")
        st.selectbox(
            "Cranfield query", ["", *queries],
            format_func=lambda qid: f"#{qid} · {queries[qid]}" if qid else "Custom search",
            key="benchmark_query", on_change=fill_benchmark_query, args=(queries,),
        )


def show_comparison(rankings):
    tf_ranks, bm_ranks = (
        {doc_id: rank for rank, (doc_id, _) in enumerate(ranking, 1)}
        for ranking in rankings.values()
    )
    shared = tf_ranks.keys() & bm_ranks.keys()
    st.subheader("Ranking Comparison")
    st.markdown(
        f"Documents in both Top {TOP_K}: **{len(shared)}** · "
        f"TF-IDF unique results: **{len(tf_ranks) - len(shared)}** · "
        f"BM25 unique results: **{len(bm_ranks) - len(shared)}**"
    )
    if shared:
        differences = [
            {"Document ID": doc_id, "TF-IDF Rank": f"#{tf_ranks[doc_id]}",
             "BM25 Rank": f"#{bm_ranks[doc_id]}",
             "Rank Difference": abs(tf_ranks[doc_id] - bm_ranks[doc_id])}
            for doc_id in sorted(shared, key=tf_ranks.get)
        ]
        differences.sort(key=lambda row: row["Rank Difference"], reverse=True)
        with st.expander("Ranking Differences"):
            st.table(differences)


def show_search_results(run):
    documents, _, qrels = collection()
    terms = list(dict.fromkeys(preprocess(run.query)))
    relevance = qrels.get(run.benchmark_id, set())
    fields = document_fields()
    benchmark = f" · Benchmark Query #{run.benchmark_id}" if run.benchmark_id else ""
    times = "".join(f'<span>{METHOD_NAMES[method]} query time: {elapsed:.2f} ms</span>'
                    for method, elapsed in run.times.items())
    with st.container(key="result_area"):
        st.html(f"""
            <div class="search-summary">
              <p><strong>Query</strong> {escape(run.query)}{benchmark}</p>
              <div class="summary-facts">
                <span>{len(documents):,} documents searched</span>
                <span>Top {TOP_K} results shown per method</span>
                {times}
              </div>
            </div>
        """)
        presentation = st.toggle("Presentation View", key="presentation_view")
        if presentation:
            st.html("""
                <style>
                  .st-key-home input,
                  .st-key-home [data-testid="stRadio"] label p,
                  .st-key-home [data-testid="stFormSubmitButton"] button p,
                  .st-key-result_area .search-summary p,
                  .st-key-result_area [data-testid="stTable"] :is(th, td) { font-size: 1.1rem; }
                  .st-key-result_area .ranked-document .document-title { font-size: 1.15rem; }
                  .st-key-result_area .ranked-document .document-preview { font-size: 1.05rem; }
                  .st-key-result_area .ranked-document :is(.document-meta, .matched-terms),
                  .st-key-result_area .search-summary .summary-facts { font-size: .98rem; }
                </style>
            """)
        else:
            st.caption("Scores indicate ranking within each method. The two methods use different score scales.")
        for column, (method, ranking) in zip(st.columns(len(run.rankings)), run.rankings.items()):
            with column:
                st.subheader("TF-IDF + Cosine Similarity" if method == "TF-IDF + Cosine" else method)
                show_ranked(documents, fields, ranking, terms, relevance, presentation)

        if len(run.rankings) == 2:
            show_comparison(run.rankings)

        if run.metrics:
            st.subheader("Query Evaluation")
            st.table({
                "Metric": ["Precision@5", "Precision@10", "Average Precision"],
                **{METHOD_NAMES[method]: [f"{value:.4f}" for value in values]
                   for method, values in run.metrics.items()},
            })
            st.caption("Average Precision uses the complete ranking for each method.")
        else:
            st.caption("Evaluation metrics are available only for Cranfield benchmark queries with relevance judgments.")
