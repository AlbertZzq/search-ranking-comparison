"""Search UI and query measurements using the existing Cranfield rankers."""
from dataclasses import dataclass
from html import escape
import re
import tarfile
from time import perf_counter

import streamlit as st

from src.bm25 import BM25Index
from src.dataset import ARCHIVE, load_cranfield_with_grades, parse_records
from src.dense import DenseIndex, load_sentence_model
from src.evaluation import average_precision, ndcg_at_k, precision_at_k
from src.hybrid import HybridIndex
from src.preprocessing import preprocess
from src.tfidf import TfidfIndex

TOP_K = 10
FEATURED_QUERY_TOPICS = {
    "12": "Ground-effect flight",
    "34": "Wind tunnel interference",
    "95": "Heat transfer",
    "108": "Structural fatigue",
    "183": "Sonic boom strength",
}
METHODS = ("TF-IDF + Cosine", "BM25", "Dense Semantic Retrieval", "BM25 + Dense RRF")
METHOD_NAMES = {
    "TF-IDF + Cosine": "TF-IDF",
    "BM25": "BM25",
    "Dense Semantic Retrieval": "Dense",
    "BM25 + Dense RRF": "Hybrid RRF",
}
SEARCH_MODES = ("Compare Both", *METHODS, "Compare All")
WORD = re.compile(r"([a-zA-Z0-9]+)")


@dataclass
class SearchRun:
    query: str
    benchmark_id: str | None
    rankings: dict[str, list[tuple[str, float]]]
    times: dict[str, float]
    metrics: dict[str, tuple[float, float, float, float]]

    @property
    def mode(self):
        if len(self.rankings) == len(METHODS):
            return "Compare All"
        return "Compare Both" if len(self.rankings) == 2 else next(iter(self.rankings))


@st.cache_resource(show_spinner=False)
def collection():
    return load_cranfield_with_grades()


@st.cache_resource(show_spinner=False)
def prepare_lexical_models():
    documents, _, _ = collection()
    tokens = {doc_id: preprocess(text) for doc_id, text in documents.items()}
    return {"TF-IDF + Cosine": TfidfIndex(tokens), "BM25": BM25Index(tokens)}


@st.cache_resource(show_spinner="Loading BGE model and document vectors...")
def prepare_dense_model():
    documents, _, _ = collection()
    encoder = load_sentence_model(device="cpu")
    return DenseIndex(documents, model=encoder)


def prepare_models(methods):
    models = dict(prepare_lexical_models())
    if "Dense Semantic Retrieval" in methods or "BM25 + Dense RRF" in methods:
        models["Dense Semantic Retrieval"] = prepare_dense_model()
    if "BM25 + Dense RRF" in methods:
        models["BM25 + Dense RRF"] = HybridIndex(
            models["BM25"], models["Dense Semantic Retrieval"]
        )
    return models


@st.cache_data(show_spinner=False)
def document_fields():
    # The ranking loader returns title and abstract together; the UI displays them separately.
    with tarfile.open(ARCHIVE) as archive:
        with archive.extractfile("cran.all.1400") as source:
            records = parse_records(source.read().decode("utf-8"))
    return {row["I"]: (row.get("T", ""), row.get("W", "")) for row in records}


@st.cache_data(show_spinner=False, max_entries=128)
def run_search(query, mode, benchmark_id=None):
    _, _, qrels = collection()
    query_grades = qrels.get(benchmark_id, {}) if benchmark_id else {}
    relevant = {doc_id for doc_id, grade in query_grades.items() if grade > 0}
    visible = METHODS[:2] if mode == "Compare Both" else METHODS if mode == "Compare All" else (mode,)
    models = prepare_models(visible)
    run = SearchRun(query, benchmark_id, {}, {}, {})
    for method in visible:
        start = perf_counter()
        if method in {"TF-IDF + Cosine", "BM25"}:
            ranking = models[method].rank(preprocess(query))
        else:
            ranking = models[method].rank(query)
        run.times[method] = (perf_counter() - start) * 1000
        top = ranking[:TOP_K]
        run.rankings[method] = [(doc, score) for doc, score in top if score > 0] if method in METHODS[:2] else top
        if benchmark_id:
            doc_ids = [doc_id for doc_id, _ in ranking]
            run.metrics[method] = (
                precision_at_k(doc_ids, relevant, 5),
                precision_at_k(doc_ids, relevant, 10),
                average_precision(doc_ids, relevant),
                ndcg_at_k(doc_ids, query_grades, 10),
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


def show_ranked(documents, fields, ranking, terms, relevant, presentation, other_ranks, other_label):
    for position, (doc_id, score) in enumerate(ranking, 1):
        text = documents[doc_id]
        title, abstract = fields.get(doc_id, ("", text))
        document_terms = set(preprocess(text))
        matched = [term for term in terms if term in document_terms]
        preview_text = abstract.removeprefix(f"{title} ") if title else abstract
        preview = highlighted_preview(preview_text, set(matched))
        title_html = f'<p class="document-title">{escape(title)}</p>' if title else ""
        badge = '<span class="relevant-badge">Relevant ✓</span>' if doc_id in relevant else ""
        if doc_id in other_ranks:
            badge += f'<span class="shared-badge">Also {other_label} #{other_ranks[doc_id]}</span>'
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
                with st.expander(f"View full abstract · Document {doc_id}"):
                    st.text(abstract or "No abstract available.")


def fill_benchmark_query(queries):
    query_id = st.session_state.benchmark_query
    if query_id:
        st.session_state.search_query = queries[query_id]
        st.session_state.pop("search_error", None)


def show_benchmark_selector(queries):
    selected = st.session_state.get("benchmark_query")
    if selected and selected not in FEATURED_QUERY_TOPICS:
        st.session_state.benchmark_query = ""
    with st.container(key="benchmark_picker"):
        with st.expander("Try a Cranfield Benchmark Query"):
            st.radio(
                "Cranfield query", ["", *FEATURED_QUERY_TOPICS], label_visibility="collapsed",
                format_func=lambda qid: f"Query #{qid} — {FEATURED_QUERY_TOPICS[qid]}" if qid else "Custom search",
                key="benchmark_query", on_change=fill_benchmark_query, args=(queries,),
            )


def rank_positions(rankings):
    return {method: {doc: rank for rank, (doc, _) in enumerate(rows, 1)}
            for method, rows in rankings.items()}


def show_comparison(positions):
    tf_ranks, bm_ranks = positions["TF-IDF + Cosine"], positions["BM25"]
    shared = tf_ranks.keys() & bm_ranks.keys()
    st.subheader("Ranking Comparison Summary")
    st.markdown(
        f"Documents in both Top {TOP_K}: **{len(shared)}** · "
        f"TF-IDF unique results: **{len(tf_ranks) - len(shared)}** · "
        f"BM25 unique results: **{len(bm_ranks) - len(shared)}**"
    )
    with st.expander("Document IDs by group"):
        for label, docs in (
            ("Both methods", [d for d in tf_ranks if d in shared]),
            ("TF-IDF only", [d for d in tf_ranks if d not in shared]),
            ("BM25 only", [d for d in bm_ranks if d not in shared]),
        ):
            st.markdown(f"**{label}** · {', '.join(docs) or 'None'}")
    if shared:
        doc = max(shared, key=lambda d: (abs(tf_ranks[d] - bm_ranks[d]), -tf_ranks[d]))
        if tf_ranks[doc] != bm_ranks[doc]:
            st.write(f"Largest change among shared documents: Document {doc} ranks "
                     f"#{tf_ranks[doc]} with TF-IDF and #{bm_ranks[doc]} with BM25.")
        else:
            st.write("Every shared document has the same rank in both lists.")


def show_search_summary(run, document_count):
    topic = (f"<strong>Query #{run.benchmark_id} · {escape(FEATURED_QUERY_TOPICS[run.benchmark_id])}</strong>"
             if run.benchmark_id else "")
    times = "".join(f'<span>{METHOD_NAMES[method]} query time: {elapsed:.2f} ms</span>'
                    for method, elapsed in run.times.items())
    st.html(f'<div class="summary-facts">{topic}<span>{document_count:,} documents searched</span>{times}</div>')


def show_query_evaluation(run):
    if run.metrics:
        st.subheader("Query Evaluation")
        st.table({
            "Metric": ["Precision@5", "Precision@10", "Average Precision", "NDCG@10"],
            **{METHOD_NAMES[method]: [f"{value:.4f}" for value in values]
               for method, values in run.metrics.items()},
        })
        st.caption("AP uses the complete ranking for this query. MAP averages AP across all benchmark queries. NDCG@10 uses graded judgments.")
    else:
        st.caption("Evaluation metrics are available only for Cranfield benchmark queries with relevance judgments.")


NO_MATCHES = "No matching documents found. Try a different term, such as wing or airflow."


def show_position_chart(positions, relevant):
    methods = list(positions)
    documents = set().union(*(ranks.keys() for ranks in positions.values()))
    # Read down the first method's ranking, then show matches unique to the second.
    ordered = sorted(documents, key=lambda doc: tuple(ranks.get(doc, TOP_K + 1)
                                                       for ranks in positions.values()))
    rows = []
    for doc in ordered:
        badge = ' <span class="judged-hit" aria-label="Judged relevant">✓</span>' if doc in relevant else ""
        cells = []
        for method in methods:
            rank = positions[method].get(doc)
            if rank is None:
                cells.append('<td class="missing-rank">—</td>')
            else:
                width = (TOP_K + 1 - rank) * 100 / TOP_K
                color = "tf" if method == "TF-IDF + Cosine" else "bm"
                change = ""
                if method == "BM25" and doc in positions.get("TF-IDF + Cosine", {}):
                    delta = positions["TF-IDF + Cosine"][doc] - rank
                    if delta:
                        change = f'<small>{"↑" if delta > 0 else "↓"}{abs(delta)}</small>'
                cells.append(f'<td><span class="rank-meter {color}" style="--width:{width}%">#{rank}{change}</span></td>')
        rows.append(f'<tr><th scope="row">{escape(doc)}{badge}</th>{"".join(cells)}</tr>')
    headers = "".join(f'<th scope="col">{METHOD_NAMES[m]}</th>' for m in methods)
    st.html(f'<table class="rank-chart"><caption>Document positions in the Top {TOP_K}</caption>'
            f'<thead><tr><th scope="col">Document</th>{headers}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')



def show_search_results(run, presentation):
    documents, _, qrels = collection()
    terms = list(dict.fromkeys(preprocess(run.query)))
    relevance = {doc for doc, grade in qrels.get(run.benchmark_id, {}).items() if grade > 0}
    positions = rank_positions(run.rankings)
    if not any(run.rankings.values()):
        st.info(NO_MATCHES)
        if len(positions) == 2:
            show_comparison(positions)
        show_query_evaluation(run)
        return
    fields = document_fields()
    if presentation:
        st.html("""
            <style>
              .st-key-result_area [data-testid="stTable"] :is(th, td) { font-size: 1.1rem; }
              .st-key-result_area .ranked-document .document-title { font-size: 1.15rem; }
              .st-key-result_area .ranked-document .document-preview { font-size: 1.05rem; }
              .st-key-result_area .ranked-document :is(.document-meta, .matched-terms),
              .st-key-result_area .summary-facts { font-size: .98rem; }
            </style>
        """)
    if run.benchmark_id:
        counts = [f"{METHOD_NAMES[method]} {sum(doc in relevance for doc, _ in ranking[:5])}/5"
                  for method, ranking in run.rankings.items()]
        st.markdown("Top 5 relevant papers: **" + " · ".join(counts) + "**")
    for column, (method, ranking) in zip(st.columns(len(run.rankings)), run.rankings.items()):
        with column:
            st.html(f'<h2 class="method-title">{escape(method)}</h2>')
            other = "BM25" if method == "TF-IDF + Cosine" else "TF-IDF + Cosine"
            if ranking:
                show_ranked(documents, fields, ranking, terms, relevance, presentation,
                            positions.get(other, {}) if method in METHODS[:2] else {}, METHOD_NAMES[other])
            else:
                st.info("No matching documents for this method.")

    if not presentation:
        st.caption("Scores indicate ranking within each method. Methods use different score scales.")
    if len(positions) == 2:
        show_comparison(positions)
    show_query_evaluation(run)
    st.subheader("Ranking Differences" if len(positions) > 1 else "Ranking Positions")
    if len(positions) == 2:
        st.caption("Arrows show the change from TF-IDF to BM25. A dash means the document is outside that method’s displayed matches.")
    if run.benchmark_id and len(positions) < len(METHODS):
        st.caption("A check mark identifies a document judged relevant to this query.")
    if len(positions) == len(METHODS):
        doc_ids = sorted(set().union(*positions.values()), key=int)
        rows = [{"Document ID": doc, **{METHOD_NAMES[m]: ranks.get(doc) for m, ranks in positions.items()}}
                for doc in doc_ids]
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        show_position_chart(positions, relevance)
