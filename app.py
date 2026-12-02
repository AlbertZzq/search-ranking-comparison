"""Minimal Streamlit interface for the existing Cranfield ranking models."""
from html import escape
from urllib.parse import urlencode

import streamlit as st
import streamlit.components.v1 as components

from src.preprocessing import preprocess
from ui_pages import show_about, show_evaluation
from ui_search import (FEATURED_QUERY_TOPICS, SEARCH_MODES, collection, run_search,
                       show_benchmark_selector, show_search_results, show_search_summary)


st.set_page_config(page_title="IR Search", layout="wide", initial_sidebar_state="collapsed")
st.html("""
<style>
    .stApp { background: #fff; color: #112243; }
    header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    [data-testid="stMain"] { scroll-padding-block-start: 4.75rem; }
    .block-container { padding: 0 0 clamp(2rem, 6vh, 4rem); max-width: none; min-height: 100svh; }
    [data-testid="stLayoutWrapper"]:has(> .st-key-navigation) { position: sticky; top: 0; z-index: 100; }
    [data-testid="stLayoutWrapper"]:has(> .st-key-scroll_events) { display: none; }
    .st-key-navigation { background: #071d40; padding: 0.8rem max(3rem, calc((100vw - 1300px)/2)); }
    .st-key-navigation p { color: #fff; font-weight: 700; font-size: 1.18rem; margin: 0; }
    .st-key-navigation nav { display: flex; justify-content: flex-end; gap: clamp(.65rem, 2vw, 1.75rem); }
    .st-key-navigation nav a { color: white; text-decoration: none; padding: .3rem 0; border-bottom: 3px solid transparent; font-size: .95rem; font-weight: 600; }
    .st-key-navigation nav a[aria-current] { border-color: #3287ed; }
    .st-key-navigation a:focus-visible, :is(.st-key-home, .st-key-result_area) [data-testid="stForm"] label:has(input:focus-visible) { outline: 2px solid #77b4ff; outline-offset: 3px; }
    .st-key-home { max-width: 1050px; margin: 0 auto; padding: clamp(3rem, 13vh, 8rem) 2rem 2rem; }
    .stApp:has(.search-guide) .st-key-home { min-height: calc(78svh - 4rem); }
    .st-key-benchmark_picker { max-width: 26rem; }
    .st-key-benchmark_picker details { background: white; }
    .st-key-benchmark_picker [role="radiogroup"] { gap: .15rem; }
    .st-key-benchmark_picker [role="radiogroup"] label { min-height: 2rem; }
    .search-guide { max-width: 986px; margin: 0 auto; width: calc(100% - 4rem); border-top: 1px solid #dbe3ed; padding: 1.5rem 0; }
    .search-guide h2 { font-size: 1.35rem; color: #112243; padding: 0 0 .8rem; }
    .search-guide dl { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; margin: 0; }
    .search-guide dt { color: #1765c6; font-weight: 650; }
    .search-guide dd { color: #475569; margin: .25rem 0 0; line-height: 1.45; }
    .hero-copy { text-align: center; margin-bottom: 2.5rem; }
    .hero-copy h1 { color: #0a1d40; font-size: clamp(2.15rem, 3.4vw, 3.3rem); line-height: 1.12; font-weight: 750; margin: 0 0 .8rem; }
    .hero-copy h2 { color: #1765c6; font-size: clamp(1.2rem, 2vw, 1.8rem); font-weight: 650; margin: 0 0 1rem; }
    .hero-copy p { color: #546176; font-size: 1rem; margin: 0; }
    :is(.st-key-home, .st-key-result_area) [data-testid="stForm"] { border: 0; padding: 0; }
    :is(.st-key-home, .st-key-result_area) [data-testid="stTextInput"] [data-baseweb="input"] { min-height: 3.3rem; border-radius: .6rem; align-items: center; }
    :is(.st-key-home, .st-key-result_area) button[data-testid="stBaseButton-primaryFormSubmit"] { min-height: 3.3rem; width: 100%; background: #1262c8; border: 0; border-radius: .6rem; color: white; font-weight: 650; }
    :is(.st-key-home [data-testid="stForm"], .st-key-result_area .st-key-method) [role="radiogroup"] { justify-content: center; gap: .6rem; flex-wrap: wrap; }
    :is(.st-key-home [data-testid="stForm"], .st-key-result_area .st-key-method) [role="radiogroup"] label { border: 1px solid #d5dce5; border-radius: 100px; padding: .4rem .8rem; margin: 0; background: white; }
    :is(.st-key-home [data-testid="stForm"], .st-key-result_area .st-key-method) [role="radiogroup"] label:has(input:checked) { border-color: #78b4fa; background: #e6f2ff; }
    :is(.st-key-home, .st-key-result_area) [data-testid="stForm"] [data-testid="stRadio"] label p { font-size: .9rem; }
    .st-key-result_area, .st-key-secondary { max-width: 1100px; margin: 3rem auto 0; padding: 0 2rem; }
    .st-key-result_area h3, .st-key-secondary h1 { color: #0a1d40; }
    .st-key-result_area [data-testid="stExpander"] { border-color: #e1e6ed; margin-bottom: .3rem; }
    .st-key-result_area [data-testid="stCaptionContainer"] p { font-size: .84rem; line-height: 1.35; margin-bottom: .6rem; }
    .st-key-result_area { margin-top: .75rem; gap: .65rem; }
    .st-key-result_area h1 { font-size: 1.85rem; padding: 0; }
    .st-key-result_area .method-title { color: #0a1d40; font-size: 1.45rem; font-weight: 750; padding: .2rem 0; }
    .st-key-result_area .document-meta strong { font-size: 1.15rem; font-weight: 750; }
    .st-key-result_area .summary-facts strong { color: #17579f; }
    .summary-facts, .st-key-result_area .document-meta { display: flex; flex-wrap: wrap; align-items: center; gap: .15rem 1rem; color: #475569; font-size: .85rem; }
    .st-key-result_area .document-meta strong, .st-key-result_area .document-title { color: #112243; }
    .st-key-result_area .ranked-document p { margin: .4rem 0 0; }
    .st-key-result_area .document-title { font-size: 1rem; font-weight: 650; }
    .st-key-result_area .document-preview { font-size: .9rem; line-height: 1.45; }
    .st-key-result_area .matched-terms { color: #334155; font-size: .82rem; }
    .st-key-result_area .matched-terms strong { margin-right: .35rem; }
    .st-key-result_area .document-preview mark { color: #44360e; background: #fff1b8; border-radius: .15rem; }
    .st-key-result_area .relevant-badge { background: #e8f4ee; color: #176043; border-radius: 1rem; padding: .1rem .45rem; font-weight: 650; }
    .shared-badge { background: #eaf2fc; color: #174d87; border-radius: 1rem; padding: .1rem .45rem; }
    .ranked-document, .st-key-result_area [data-testid="stText"] :is(div, pre) { overflow-wrap: anywhere; white-space: normal; }
    .rank-chart { width: 100%; max-width: 48rem; border-collapse: collapse; table-layout: fixed; color: #112243; font-variant-numeric: tabular-nums; }
    .rank-chart caption { text-align: left; font-weight: 650; padding-bottom: .45rem; }
    .rank-chart :is(td, th) { padding: .25rem .5rem; border: 0; border-bottom: 1px solid #e1e6ed; text-align: left; }
    .rank-chart thead { background: #f4f7fb; }
    .rank-meter { display: block; position: relative; isolation: isolate; padding: .1rem .4rem; font-size: .9rem; }
    .rank-meter::before { content: ''; position: absolute; z-index: -1; inset: 0 auto 0 0; width: var(--width); background: #dceafb; border-left: 3px solid #507daa; }
    .rank-meter.bm::before { background: #cce0fb; border-color: #1262c8; }
    .rank-meter small { color: #174d87; font-weight: 650; margin-left: .4rem; }
    .judged-hit { color: #176043; }
    .missing-rank { color: #58677c; }
    .st-key-secondary .workflow { display: grid; justify-items: center; gap: .3rem; padding: .9rem; background: #f6f9fd; border: 1px solid #e1e9f4; border-radius: .6rem; text-align: center; }
    .st-key-secondary .workflow .workflow-branch { display: flex; flex-wrap: wrap; justify-content: center; gap: .5rem; }
    .st-key-secondary .workflow .workflow-branch span { background: #fff; border: 1px solid #d5e1f1; border-radius: .4rem; padding: .25rem .8rem; }
    .st-key-secondary .workflow .workflow-arrow { color: #1765c6; line-height: 1; }
    @media (max-width: 700px) {
        .st-key-navigation { padding: .7rem 1rem; }
        .st-key-navigation [data-testid="stHorizontalBlock"], :is(.st-key-home, .st-key-result_area) [data-testid="stForm"] [data-testid="stHorizontalBlock"] { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .5rem; }
        :is(.st-key-home, .st-key-result_area) [data-testid="stForm"] [data-testid="stHorizontalBlock"] { grid-template-columns: minmax(0, 1fr) auto; }
        :is(.st-key-navigation, :is(.st-key-home, .st-key-result_area) [data-testid="stForm"]) [data-testid="stColumn"] { width: 100%; min-width: 0; }
        .st-key-home { padding: clamp(2rem, 7vh, 4rem) 1.2rem 1.5rem; }
        .search-guide { width: calc(100% - 2.4rem); }
        .search-guide dl { grid-template-columns: 1fr; gap: .9rem; }
        .st-key-result_area, .st-key-secondary { padding: 0 1.2rem; }
    }
</style>
""")

# The URL identifies a submitted search even after a new Streamlit session starts.
documents, queries, qrels = collection()
page = st.query_params.get("page", "search")
if page not in ("search", "results", "evaluation", "about"):
    page = "search"
query = st.query_params.get("q", "").strip()
mode = st.query_params.get("method", "Compare Both")
if mode not in SEARCH_MODES:
    mode = "Compare Both"
benchmark_id = st.query_params.get("benchmark")
if benchmark_id not in FEATURED_QUERY_TOPICS or queries[benchmark_id] != query:
    benchmark_id = None
route = (page, query, mode, benchmark_id)
previous = st.session_state.get("route")
if previous != route:
    # A method-only switch leaves the text field's unsubmitted draft in the form.
    if not previous or (previous[0], previous[1]) != (page, query):
        st.session_state.search_query = query
    st.session_state.update(route=route, method=mode, benchmark_query=benchmark_id or "")


def route_params(destination, text, method, benchmark):
    params = {"page": destination}
    if text or destination == "results":
        params["method"] = method
    if text:
        params["q"] = text
        if benchmark:
            params["benchmark"] = benchmark
    return params


def page_href(destination):
    return escape("?" + urlencode(route_params(destination, query, mode, benchmark_id)), quote=True)


with st.container(key="navigation"):
    brand, links = st.columns([2, 3], vertical_alignment="center")
    with brand:
        st.markdown("**:material/search: IR Search**")
    with links:
        items = []
        for dest, label in (("search", "Search"), ("evaluation", "Evaluation"), ("about", "About")):
            active = ' aria-current="page"' if dest == page else ""
            if dest == "search" and page == "results":
                active = ' aria-current="location"'
            items.append(f'<a href="{page_href(dest)}" target="_self"{active}>{label}</a>')
        st.html('<nav aria-label="Main navigation">' + "".join(items) + '</nav>')

# Streamlit scrolls its main pane. Only navigation and opening the picker should reposition it.
with st.container(key="scroll_events"):
    components.html("""
        <script>
        const host = window.parent;
        const doc = host.document;
        const main = doc.querySelector('[data-testid="stMain"]');
        host.history.scrollRestoration = 'manual';
        host.requestAnimationFrame(() => main.scrollTo(0, 0));
        const renderedSearch = host.location.search;
        function restoreHistory() {
            if (host.location.search !== renderedSearch) host.location.reload();
        }
        function revealChoices(event) {
            if (event.target.matches('.st-key-benchmark_picker details[open]')) {
                const picker = event.target;
                // Streamlit animates from the collapsed height. Reveal the complete list first.
                for (const animation of picker.getAnimations()) animation.finish();
                host.requestAnimationFrame(() => picker.scrollIntoView({block: 'nearest'}));
            }
        }
        host.addEventListener('popstate', restoreHistory);
        doc.addEventListener('toggle', revealChoices, true);
        window.addEventListener('pagehide', () => {
            host.removeEventListener('popstate', restoreHistory);
            doc.removeEventListener('toggle', revealChoices, true);
        });
        </script>
    """ + f"<!-- route {hash(route)} -->", height=0, tab_index=-1)


def switch_result_method(committed_query, benchmark):
    st.query_params.from_dict(route_params("results", committed_query, st.session_state.method, benchmark))


def submit_query():
    text = st.session_state.search_query.strip()
    if not preprocess(text):
        st.session_state.search_error = "Enter a query containing searchable terms."
        return
    st.session_state.pop("search_error", None)
    chosen = st.session_state.get("benchmark_query") if page == "search" else benchmark_id
    if queries.get(chosen) != text:
        chosen = None
    selected = st.session_state.method
    if ("results", text, selected, chosen) != route:
        st.query_params.from_dict(route_params("results", text, selected, chosen))


def search_form():
    with st.form("search_form", border=False):
        field, button = st.columns([6, 1], vertical_alignment="center")
        with field:
            st.text_input("Search query", placeholder="Enter a search query...",
                          label_visibility="collapsed", icon=":material/search:", key="search_query")
        with button:
            st.form_submit_button("Search", key="submit_search", type="primary", on_click=submit_query)
        if page == "search":
            st.radio("Ranking method", SEARCH_MODES, horizontal=True, label_visibility="collapsed", key="method")
    if page == "results":
        st.radio("Ranking method", SEARCH_MODES, horizontal=True, label_visibility="collapsed", key="method",
                 on_change=switch_result_method, args=(query, benchmark_id))
    if st.session_state.get("search_error"):
        st.warning(st.session_state.search_error)


if page == "search":
    with st.container(key="home"):
        st.markdown("""<div class="hero-copy">
          <h1>Search Engine Ranking Algorithm Comparison</h1>
          <h2>TF-IDF + Cosine Similarity vs BM25</h2>
          <p>Compare keyword rankings, or choose dense and hybrid retrieval for the same Cranfield query.</p>
        </div>""", unsafe_allow_html=True)
        search_form()
        show_benchmark_selector(queries)
    st.html("""
        <section class="search-guide" aria-labelledby="guide-heading">
          <h2 id="guide-heading">How it works</h2>
          <dl>
            <div><dt>Search</dt><dd>Enter your own terms or try a benchmark question from the Cranfield collection.</dd></div>
            <div><dt>Compare</dt><dd>Choose Compare Both to see where each method places the same paper in its top ten.</dd></div>
            <div><dt>Evaluate</dt><dd>Benchmark queries show which papers are relevant. Open Evaluation for scores across all 225 queries.</dd></div>
          </dl>
        </section>
    """)

elif page == "results":
    with st.container(key="result_area"):
        st.html(f'<a href="{page_href("search")}" target="_self">← Back to Search</a>')
        heading, view = st.columns([4, 1], vertical_alignment="center")
        heading.title("Search Results")
        presentation = view.toggle("Presentation View", key="presentation_view")
        if preprocess(query):
            try:
                run = run_search(query, mode, benchmark_id)
            except (ImportError, OSError, RuntimeError) as error:
                st.session_state.pop("search_run", None)
                search_form()
                st.error(f"Search failed: {error}")
                st.stop()
            st.session_state.search_run = run
            show_search_summary(run, len(documents))
            search_form()
            show_search_results(run, presentation)
        else:
            search_form()
            st.info("Enter a query to see ranked documents.")
else:
    with st.container(key="secondary"):
        if page == "evaluation":
            show_evaluation(queries)
        else:
            show_about(len(documents), len(queries))
