# A Comparative Study of Search Engine Ranking Algorithms

This INFO 4105 project implements TF-IDF + cosine similarity and BM25 in Python and evaluates both on the same Cranfield documents, queries and relevance judgments. It reports P@5, P@10, full-ranking MAP and per-query processing time, as well as example queries.

## Requirements and installation

Python 3.11 or later is required by the pinned plotting dependency. From this directory:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python main.py
    python -m pytest

On macOS/Linux activate with source .venv/bin/activate instead. Standard installations may also use pip and pytest directly. The provided Cranfield archive is already in data/; no download is required. If it is missing, download [cran.tar.gz from the University of Glasgow](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz) to data/cran.tar.gz. The loader supports both compressed and uncompressed tar files; this copy was decompressed during HTTP download. Its SHA-256 is 8a1b4594aab4f49cf9227af4c1262c4c52c6a8969d019211736fd9c03963dea9.

On the machine where the project was built, Python's system alias is unavailable. A local set of packages is provided in packages/, and main.py adds it to the Python search path. To run the experiment and tests with that existing package set, use PowerShell:

    & "C:\Users\zhaoz\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" main.py
    $env:PYTHONPATH = "$PWD\packages"
    & "C:\Users\zhaoz\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m pytest

For portable use on another machine, create a fresh environment with the installation commands above. The local package set was installed for Python 3.12 on Windows.


## Search website

The Streamlit interface uses the existing ranking code. From the project folder,
after installing requirements, start it with:

    streamlit run app.py

On the machine where this project was built, use the existing Python runtime and
project-local packages in PowerShell:

    $env:PYTHONPATH = "$PWD\ui_packages;$PWD\packages"
    & "C:\Users\zhaoz\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m streamlit run app.py --global.developmentMode=false

Open the local URL printed by Streamlit. The Search page shows no results before
submission; enter a query and choose one or both methods. The Results page reads
the experiment CSV and charts, and About explains the dataset and methods.
Re-running the experiment updates what appears on Results. The per-method scores
use different scales and should not be compared directly.

## Project files

- main.py runs the complete experiment; app.py runs the search website.
- src/dataset.py reads the Glasgow archive directly, preprocessing.py defines the shared tokenizer and fixed stop words, and tfidf.py and bm25.py implement scoring.
- src/evaluation.py implements the metrics; src/experiment.py runs queries and generates outputs.
- tests/ contains hand-calculated algorithm and metric tests and loader checks.
- data/cran.tar.gz is the supplied dataset archive.
- results/summary.csv and results/per_query_results.csv hold summary and per-query measurements.
- results/rankings.csv contains all document rankings and binary relevance labels for each query and method.
- results/charts/ contains four PNG charts.
- report/experimental_results.md contains actual results and three query analyses.

Rerunning python main.py overwrites result files, charts and the report. Effectiveness results are deterministic under the supplied data and tie rule; timings vary between runs.

## Method choices

We index title plus abstract and use the same preprocessing for documents and queries. Glasgow query IDs in the raw query file skip numbers; queries are numbered sequentially to align with qrels as in ir_datasets. Judgment grades 1–4 are relevant; -1 and unjudged documents are nonrelevant. P@K uses a fixed denominator K; AP uses all known relevant documents as its denominator and the complete ranking. Ties use ascending numeric document ID.

TF-IDF uses (1 + log10(tf)) * log10(N / df) and L2-normalized document and query vectors. BM25 uses k1=1.5, b=0.75 and positive IDF ln(1 + (N - df + 0.5)/(df + 0.5)); duplicate query tokens contribute repeatedly. These choices are documented in the report so results can be reproduced and compared fairly.

Timing excludes loading, preprocessing, index construction, evaluation, and output. It measures scoring and sorting all 1,400 documents once per method and query, with alternating method order. Timing varies by machine, load and implementation and does not establish universal speed.
