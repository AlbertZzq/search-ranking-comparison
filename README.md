# A Comparative Study of Search Engine Ranking Algorithms

This INFO 4105 Streamlit project searches the titles and abstracts of 1,400 Cranfield aeronautics papers. The classroom demo opens with **Compare Both**: TF-IDF + Cosine on the left and BM25 on the right. **Compare All** runs those methods alongside Dense Semantic Retrieval and BM25 + Dense RRF. Each method can also run on its own.

## Run the project

In a Python virtual environment, install the project requirements. The dense model runs on CPU. On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`. The Cranfield archive is included at `data/cran.tar.gz`. The lexical demo runs from this archive. The first dense or hybrid search downloads the pinned BGE model (`BAAI/bge-small-en-v1.5`) and encodes the documents. Model and embedding caches live under `.cache/`.

## Classroom demo

1. On Search, type a custom query or open **Try a Cranfield Benchmark Query**. The five shortcuts cover ground-effect flight (#12), wind tunnel interference (#34), heat transfer (#95), structural fatigue (#108), and sonic boom strength (#183). Choosing one fills in its original text.
2. Select #34, leave **Compare Both** selected and click **Search**. The separate Search Results page opens in the same tab. TF-IDF ranks Document 516 first and has 0 relevant papers in its first five; BM25 ranks Document 1153 first and has 2.
3. Click a ranking method on Search Results to update the cards, times, benchmark metrics and URL. Switching methods uses the last submitted query. The search box keeps edits until you press Enter or Search. Expand a paper to read its full abstract, or use Presentation View for larger text. The URL restores the submitted query, method and benchmark ID on refresh.

**Evaluation** lets you choose the saved classroom experiment or the four-method benchmark. Both run across the full set of 225 queries. The classroom view includes the three lexical case studies; the four-method view includes cases with the widest and closest AP spread. **About** explains the methods, dataset and evaluation.

## Experiments and tests

```powershell
python main.py
python -m pytest
```

`python main.py` downloads the model on first use and creates `results/semantic_comparison/` with summary, per-query and ranking CSVs, charts and an experimental report. The tests exercise real dense and hybrid searches and compare the UI with saved outputs. When no four-method results exist, the integration test generates them in a temporary directory. The original lexical CSVs and charts remain in `results/`, with their report in `report/experimental_results.md`.

## How to read the results

- TF-IDF uses log term frequency and cosine normalization. BM25 uses positive IDF, `k1=1.5` and `b=0.75`. Both preprocess query and document tokens identically. Dense retrieval uses normalized BGE vectors; hybrid retrieval fuses BM25 and dense ranks using reciprocal rank fusion (`k=60`). Raw scores use different scales.
- Benchmark results show P@5, P@10, full-ranking Average Precision and graded NDCG@10. Binary metrics count grades 1–4 as relevant. NDCG follows the grade order documented in the Cranfield archive. MAP is the mean AP across the 225 queries. Custom queries have no relevance judgments.
- The four-method experiment reports model load, index construction and query processing times separately. Its query time includes method-specific preprocessing or encoding. The saved lexical experiment timed scoring and sorting after preprocessing. Timings depend on the machine and run.
