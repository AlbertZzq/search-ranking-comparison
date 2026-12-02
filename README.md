# Search Ranking Comparison

This project was developed for INFO 4105 to compare the effectiveness and efficiency of different search engine ranking algorithms using the Cranfield dataset, which contains 1,400 documents and 225 queries.

## Ranking Methods

The project compares four retrieval methods:

- **TF-IDF + Cosine Similarity** – ranks documents based on term importance and vector similarity.
- **BM25** – improves keyword-based retrieval by considering term frequency and document length.
- **Dense Semantic Retrieval** – uses the BGE model (`BAAI/bge-small-en-v1.5`) to retrieve documents based on semantic similarity.
- **Hybrid Retrieval (BM25 + Dense RRF)** – combines keyword-based and semantic search results using Reciprocal Rank Fusion.

The goal is to explore how traditional keyword-based methods compare with semantic and hybrid approaches.

## Features

- Interactive search interface built with Streamlit
- Individual and side-by-side ranking comparisons
- Cranfield benchmark queries
- Top 10 search results for each method
- Evaluation metrics including Precision@5, Precision@10, MAP, and NDCG@10
- Comparison of indexing and query processing time
- Experimental results and visualization charts

## Installation

The project was tested using Python 3.14 on Windows.

Create and activate a virtual environment:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

An internet connection is required on the first run to download the BGE model. The project can run on a CPU without a GPU.

## Usage

Run the ranking comparison experiment:

```bash
python main.py
```

Launch the interactive search application:

```bash
streamlit run app.py
```

Run the tests:

```bash
python -m pytest
```

## Experimental Results

The new experimental results are saved in `results/semantic_comparison/`, including:

- `summary.csv` – overall evaluation results
- `per_query_results.csv` – evaluation results for individual queries
- `rankings.csv` – document rankings for each retrieval method
- `charts/` – performance comparison charts
- `experimental_results.md` – detailed experimental report

The original TF-IDF and BM25 experiment results are also retained.

## Evaluation

The four methods are evaluated using the same Cranfield documents and queries. Retrieval effectiveness is measured using Precision@5, Precision@10, MAP, and NDCG@10. Index construction time and query processing time are also recorded to compare computational efficiency.

NDCG is calculated using the relevance grading convention described in the original Cranfield archive. Further details and limitations are discussed in the experimental report.

## Notes

The downloaded model and document embeddings are cached locally in `.cache/` to reduce processing time on subsequent runs.

Since Cranfield is a relatively small collection of aeronautics documents, the experimental results may not generalize to larger or more diverse search datasets.