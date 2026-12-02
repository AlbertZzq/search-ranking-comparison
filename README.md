# Search Ranking Comparison

This project compares four retrieval methods on the University of Glasgow Cranfield collection (1,400 documents, 225 queries):

- TF-IDF with cosine similarity
- BM25 (`k1=1.5`, `b=0.75`)
- Dense semantic retrieval using `BAAI/bge-small-en-v1.5`
- BM25 + Dense Hybrid using Reciprocal Rank Fusion (`k=60`)

All methods use the same document collection and queries. TF-IDF/BM25 share the project's lowercase tokenizer and stop-word list. Dense retrieval encodes the original title-plus-abstract text, adds the BGE retrieval instruction to queries, and ranks normalized vectors by cosine similarity. Hybrid combines the complete BM25 and Dense rankings.

## Requirements

Tested with Python 3.14 on Windows. The first run requires internet access to download the BGE model. CPU inference is supported; no GPU is required.

## Setup on Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The PyTorch CPU wheel command is intentional. Run it before installing the remaining requirements so the project does not pull a CUDA build. If PowerShell blocks activation, run commands with `.\.venv\Scripts\python.exe -m pip ...` instead.

## Run

Run the four-method experiment. New files are written only to `results/semantic_comparison/`; the original `results/` and `report/` artifacts are retained.

```powershell
python main.py
```

Start the interactive search app:

```powershell
streamlit run app.py
```

Run all unit and UI tests:

```powershell
python -m pytest
```

## Results and caches

`results/semantic_comparison/summary.csv` contains aggregate P@5, P@10, MAP, NDCG@10, model load time, index build time, and query time. `per_query_results.csv` contains query-level metrics. `rankings.csv` contains complete document rankings. Six charts and `experimental_results.md` are stored beside them.

The model download and document-vector cache live under `.cache/`, which is ignored by Git. Deleting the cache is safe; the next run will download or encode the required data again. The embedding cache is invalidated when the model revision or document text changes.

## Evaluation notes

Binary metrics count positive qrels grades 1-4 as relevant, preserving the original project's P@5, P@10, and MAP behavior. NDCG uses graded gain. The `cranqrel.readme` bundled in the original archive defines grade 1 as a complete answer, 2 as highly relevant, 3 as useful background/method material, and 4 as minimum interest; grade -1 and unjudged documents have zero gain. A public `ir_datasets` Cranfield adapter documents the positive-grade direction in reverse. The generated report records this discrepancy; confirm the intended convention with the course instructor before using NDCG as a definitive conclusion.

The experiment excludes model loading from query time and reports it separately. One warm-up query is excluded, query execution order rotates across methods, and index construction includes loading or creating the Dense embedding cache. Timings depend on the machine and cache state. RRF uses `1 / (60 + rank)` with 1-based ranks.

