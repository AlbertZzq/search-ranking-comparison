"""Minimal Streamlit interface for the existing Cranfield ranking models."""
import streamlit as st

from src.preprocessing import preprocess
from ui_pages import show_about, show_results
from ui_search import METHODS, collection, run_search, show_benchmark_selector, show_search_results


st.set_page_config(page_title="IR Search", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
    .stApp { background: #fff; color: #112243; }
    header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding: 0 0 4rem; max-width: none; }
    .st-key-navigation { background: #071d40; padding: 0.8rem max(3rem, calc((100vw - 1300px)/2)); }
    .st-key-navigation p { color: #fff; font-weight: 700; font-size: 1.18rem; margin: 0; }
    .st-key-navigation [data-testid="stRadio"] > div { justify-content: flex-end; gap: 1.75rem; }
    .st-key-navigation [data-testid="stRadio"] label { color: #fff; padding: .3rem 0; }
    .st-key-navigation [data-testid="stRadio"] label p { font-size: .95rem; font-weight: 600; }
    .st-key-navigation [data-testid="stRadio"] label > div:first-child { display: none; }
    .st-key-navigation [data-testid="stRadio"] label:has(input:checked) { border-bottom: 3px solid #3287ed; }
    .st-key-home { max-width: 1050px; margin: 0 auto; padding: 15vh 2rem 0; }
    .st-key-home.has-results { padding-top: 4rem; }
    .hero-copy { text-align: center; margin-bottom: 2.5rem; }
    .hero-copy h1 { color: #0a1d40; font-size: clamp(2.15rem, 3.4vw, 3.3rem); line-height: 1.12; font-weight: 750; margin: 0 0 .8rem; }
    .hero-copy h2 { color: #1765c6; font-size: clamp(1.2rem, 2vw, 1.8rem); font-weight: 650; margin: 0 0 1rem; }
    .hero-copy p { color: #546176; font-size: 1rem; margin: 0; }
    .st-key-search_form { border: 0; padding: 0; }
    .st-key-search_form [data-testid="stTextInput"] input { min-height: 3.3rem; border-radius: .6rem; }
    .st-key-search_form [data-testid="stFormSubmitButton"] button { min-height: 3.3rem; width: 100%; background: #1262c8; border: 0; border-radius: .6rem; color: white; font-weight: 650; }
    .st-key-search_form [data-testid="stRadio"] > div { justify-content: center; gap: .6rem; flex-wrap: wrap; }
    .st-key-search_form [data-testid="stRadio"] label { border: 1px solid #d5dce5; border-radius: 100px; padding: .4rem .8rem; margin: 0; background: white; }
    .st-key-search_form [data-testid="stRadio"] label:has(input:checked) { border-color: #78b4fa; background: #e6f2ff; }
    .st-key-search_form [data-testid="stRadio"] label p { font-size: .9rem; }
    .st-key-result_area, .st-key-secondary { max-width: 1100px; margin: 3rem auto 0; padding: 0 2rem; }
    .st-key-result_area h3, .st-key-secondary h1 { color: #0a1d40; }
    .st-key-result_area [data-testid="stExpander"] { border-color: #e1e6ed; margin-bottom: .3rem; }
    .st-key-result_area [data-testid="stCaptionContainer"] p { font-size: .84rem; line-height: 1.35; margin-bottom: .6rem; }
    .st-key-result_area .search-summary { padding: .8rem 1rem; background: #f6f9fd; border: 1px solid #e1e9f4; border-radius: .6rem; }
    .st-key-result_area .search-summary p { margin: 0 0 .3rem; overflow-wrap: anywhere; }
    .st-key-result_area .search-summary strong { margin-right: .35rem; }
    .st-key-result_area .summary-facts, .st-key-result_area .document-meta { display: flex; flex-wrap: wrap; align-items: center; gap: .15rem 1rem; }
    .st-key-result_area .summary-facts, .st-key-result_area .document-meta { color: #475569; font-size: .85rem; }
    .st-key-result_area .document-meta strong, .st-key-result_area .document-title { color: #112243; }
    .st-key-result_area .ranked-document p { margin: .4rem 0 0; }
    .st-key-result_area .document-title { font-size: 1rem; font-weight: 650; }
    .st-key-result_area .document-preview { font-size: .9rem; line-height: 1.45; }
    .st-key-result_area .matched-terms { color: #334155; font-size: .82rem; }
    .st-key-result_area .matched-terms strong { margin-right: .35rem; }
    .st-key-result_area .document-preview mark { color: #44360e; background: #fff1b8; border-radius: .15rem; }
    .st-key-result_area .relevant-badge { background: #e8f4ee; color: #176043; border-radius: 1rem; padding: .1rem .45rem; font-weight: 650; }
    .st-key-secondary .workflow { display: grid; justify-items: center; gap: .3rem; padding: .9rem; background: #f6f9fd; border: 1px solid #e1e9f4; border-radius: .6rem; text-align: center; }
    .st-key-secondary .workflow .workflow-branch { display: flex; flex-wrap: wrap; justify-content: center; gap: .5rem; }
    .st-key-secondary .workflow .workflow-branch span { background: #fff; border: 1px solid #d5e1f1; border-radius: .4rem; padding: .25rem .8rem; }
    .st-key-secondary .workflow .workflow-arrow { color: #1765c6; line-height: 1; }
    @media (max-width: 700px) {
        .st-key-navigation { padding: .7rem 1rem; }
        .st-key-navigation [data-testid="stRadio"] > div { justify-content: flex-start; gap: .9rem; }
        .st-key-home { padding: 7vh 1.2rem 0; }
        .st-key-result_area, .st-key-secondary { padding: 0 1.2rem; }
    }
</style>
""", unsafe_allow_html=True)

with st.container(key="navigation"):
    brand, links = st.columns([2, 3], vertical_alignment="center")
    with brand:
        st.markdown("**:material/search: IR Search**")
    with links:
        page = st.radio("Navigation", ["Search", "Results", "About"], horizontal=True,
                        label_visibility="collapsed", key="page")

if page == "Search":
    _, benchmark_queries, _ = collection()
    with st.container(key="home"):
        st.markdown("""<div class="hero-copy">
          <h1>Search Engine Ranking Algorithm Comparison</h1>
          <h2>Lexical, Dense Semantic, and Hybrid Ranking</h2>
          <p>Compare four ranking methods on the Cranfield dataset.</p>
        </div>""", unsafe_allow_html=True)
        with st.form("search_form", border=False):
            field, button = st.columns([6, 1], vertical_alignment="center")
            with field:
                query = st.text_input("Search query", placeholder="Enter a search query...",
                                      label_visibility="collapsed", icon=":material/search:",
                                      key="search_query")
            with button:
                submitted = st.form_submit_button("Search", key="submit_search", type="primary")
            method = st.radio("Ranking method", ["Compare All", *METHODS],
                              horizontal=True, label_visibility="collapsed", key="method")
        if submitted:
            query = query.strip()
            benchmark_id = st.session_state.get("benchmark_query") or None
            if benchmark_id is not None and query != benchmark_queries[benchmark_id]:
                st.session_state.benchmark_query = ""
                benchmark_id = None

            if preprocess(query):
                try:
                    st.session_state.search_run = run_search(query, method, benchmark_id)
                    st.session_state.pop("search_error", None)
                except Exception as error:
                    st.session_state.pop("search_run", None)
                    st.session_state.search_error = f"Search failed: {error}"
            else:
                st.session_state.pop("search_run", None)
                st.session_state.search_error = "Enter a query containing searchable terms."
        show_benchmark_selector(benchmark_queries)
        if st.session_state.get("search_error"):
            st.error(st.session_state.search_error)
    if "search_run" in st.session_state:
        show_search_results(st.session_state.search_run)

else:
    documents, queries, _ = collection()
    with st.container(key="secondary"):
        if page == "Results":
            show_results(queries)
        else:
            show_about(len(documents), len(queries))
