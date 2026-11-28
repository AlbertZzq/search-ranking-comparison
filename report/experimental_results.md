# Experimental results: TF-IDF + cosine vs BM25

## Dataset

The [University of Glasgow Cranfield collection](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/) contains 1400 aeronautics documents and 225 natural-language queries. We use each document's title and abstract, and the query order as its qrels ID, matching [ir_datasets](https://ir-datasets.com/cranfield.html). The downloaded archive is stored in data/ (this copy was transparently decompressed during download); SHA-256: 8a1b4594aab4f49cf9227af4c1262c4c52c6a8969d019211736fd9c03963dea9. In the supplied judgments, grades 1–4 are relevant; -1 is not relevant. Unjudged documents are treated as nonrelevant. 0 queries have no positive judgments; their AP is defined as zero and included in MAP.

## Preprocessing

Both methods use exactly the same lowercase ASCII alphanumeric tokenization, punctuation splitting, and fixed stop-word list in src/preprocessing.py. No stemming is used. Document length is the number of tokens after preprocessing.

## TF-IDF + cosine

For a term occurring tf times, TF = 1 + log10(tf), IDF = log10(N/df), and weight = TF × IDF. We build document and query vectors with the same IDF, normalize both using their L2 norms, and take their dot product. Zero vectors have score 0.

## BM25

BM25 sums, once per query-token occurrence, IDF(t) × tf × (k1 + 1) / [tf + k1 × (1 − b + b × |D|/avgdl)]. Here k1 = 1.5 and b = 0.75. We use the positive IDF variant ln(1 + (N − df + 0.5)/(df + 0.5)); this is a specific BM25 variant, so results may differ from other implementations. Document TF saturates, and the denominator adjusts for document length. Repeated query tokens repeat the contribution.

## Evaluation

P@5 and P@10 divide the number of relevant results in the first 5 and 10 positions by 5 and 10. AP averages precision at every relevant rank using the **total** positive judgments as denominator, and MAP averages AP across all queries. Rankings include all documents; zero-score ties use ascending numeric document ID. This makes MAP a full-ranking measure rather than AP@10. The same qrels and queries are used for both systems.

Timing uses time.perf_counter() once per query and method for scoring and sorting the **complete** ranking; query preprocessing, loading, index building, evaluation and output are excluded. Method order alternates by query. Times reflect this implementation and the machine, and are not general speed claims. Environment: Python 3.12.14, Windows-11-10.0.26200-SP0, processor Intel64 Family 6 Model 183 Stepping 1, GenuineIntel.

## Results

| Method | P@5 | P@10 | MAP | Mean time (ms) | Median time (ms) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Cosine | 0.2649 | 0.2036 | 0.2528 | 1.607 | 1.551 |
| BM25 | 0.3138 | 0.2373 | 0.2936 | 1.296 | 1.268 |

The CSV files contain full precision values, individual queries, and complete rankings. See results/charts/ for four figures.

## Example queries

Queries were selected by the largest BM25 and TF-IDF differences in P@5, plus one close case. “No” includes both explicitly nonrelevant and unjudged documents.

### Query 84

> references on the methods available for accurately estimating aerodynamic heat transfer to conical bodies for both laminar and turbulent flow .

Relevant judgments: 11; preprocessed query terms: references, methods, available, accurately, estimating, aerodynamic, heat, transfer, conical, bodies, both, laminar, turbulent, flow.

| Rank | TF-IDF document (relevant?) | BM25 document (relevant?) |
|---:|---|---|
| 1 | 19 (no) | 294 (yes) |
| 2 | 376 (no) | 142 (yes) |
| 3 | 398 (no) | 435 (no) |
| 4 | 925 (no) | 522 (yes) |
| 5 | 295 (no) | 1104 (no) |

TF-IDF P@5 = 0.00; BM25 P@5 = 0.60. The table shows observed ordering and judged relevance; it does not by itself establish why a particular document moved.
The first differing position is rank 1. Compare its two documents:
- Document 19: 48 tokens, BM25 length factor 0.591; TF-IDF rank 1, BM25 rank 24; matched term frequencies: available:1, conical:3, bodies:2, flow:1.
- Document 294: 177 tokens, BM25 length factor 1.507; TF-IDF rank 9, BM25 rank 1; matched term frequencies: heat:5, transfer:5, conical:1, bodies:2, both:1, laminar:5, turbulent:6, flow:3.
The collection average length is 105.6 tokens. BM25 uses the shown factor in its TF denominator (a larger factor reduces each term contribution); TF-IDF instead normalizes the whole weighted vector. Differences in matched terms, their frequencies and IDFs also affect the scores, so these observations do not isolate a single cause.
### Query 29

> what is the effect of cross sectional shape on the flow over simple delta wings with sharp leading edges .

Relevant judgments: 9; preprocessed query terms: effect, cross, sectional, shape, flow, over, simple, delta, wings, sharp, leading, edges.

| Rank | TF-IDF document (relevant?) | BM25 document (relevant?) |
|---:|---|---|
| 1 | 465 (yes) | 465 (yes) |
| 2 | 612 (yes) | 612 (yes) |
| 3 | 250 (yes) | 420 (no) |
| 4 | 420 (no) | 222 (no) |
| 5 | 514 (yes) | 901 (no) |

TF-IDF P@5 = 0.80; BM25 P@5 = 0.40. The table shows observed ordering and judged relevance; it does not by itself establish why a particular document moved.
The first differing position is rank 3. Compare its two documents:
- Document 250: 42 tokens, BM25 length factor 0.548; TF-IDF rank 3, BM25 rank 12; matched term frequencies: cross:3, over:1, delta:3, wings:4.
- Document 420: 101 tokens, BM25 length factor 0.967; TF-IDF rank 4, BM25 rank 3; matched term frequencies: flow:5, delta:4, wings:6, sharp:2, leading:5, edges:2.
The collection average length is 105.6 tokens. BM25 uses the shown factor in its TF denominator (a larger factor reduces each term contribution); TF-IDF instead normalizes the whole weighted vector. Differences in matched terms, their frequencies and IDFs also affect the scores, so these observations do not isolate a single cause.
### Query 2

> what are the structural and aeroelastic problems associated with flight of high speed aircraft .

Relevant judgments: 24; preprocessed query terms: structural, aeroelastic, problems, associated, flight, high, speed, aircraft.

| Rank | TF-IDF document (relevant?) | BM25 document (relevant?) |
|---:|---|---|
| 1 | 12 (yes) | 12 (yes) |
| 2 | 875 (no) | 746 (yes) |
| 3 | 746 (yes) | 141 (no) |
| 4 | 51 (yes) | 51 (yes) |
| 5 | 884 (no) | 724 (no) |

TF-IDF P@5 = 0.60; BM25 P@5 = 0.60. The table shows observed ordering and judged relevance; it does not by itself establish why a particular document moved.
The first differing position is rank 2. Compare its two documents:
- Document 875: 29 tokens, BM25 length factor 0.456; TF-IDF rank 2, BM25 rank 10; matched term frequencies: structural:1, aeroelastic:2.
- Document 746: 83 tokens, BM25 length factor 0.839; TF-IDF rank 3, BM25 rank 2; matched term frequencies: aeroelastic:3, problems:5, flight:2, high:2, speed:2.
The collection average length is 105.6 tokens. BM25 uses the shown factor in its TF denominator (a larger factor reduces each term contribution); TF-IDF instead normalizes the whole weighted vector. Differences in matched terms, their frequencies and IDFs also affect the scores, so these observations do not isolate a single cause.

## Analysis

The P@5 and P@10 values describe early relevance, while MAP also reflects the ranking of relevant documents beyond the first ten. TF-IDF applies logarithmic term frequency and cosine vector normalization; BM25 applies saturating term frequency and explicit document-length normalization. These distinctions can change order, but the displayed examples alone do not isolate their causal effects. Comparisons of query times are specific to these Python implementations, the tested corpus and this run; they do not establish which algorithm is universally faster.

## Limitations

Cranfield is small, specialized, and historically scoped; conclusions may differ on web-scale or modern collections. The evaluation uses binary judgments and treats unjudged material as nonrelevant. Only two traditional lexical methods and one parameter setting are compared. Timing includes a single measurement per method per query and varies with hardware, operating system load, and implementation. No significance test or parameter tuning is performed.

## Conclusion

On this run, **BM25** has the higher observed MAP. The table should be read alongside P@5, P@10, timing, and the query examples rather than interpreted as a universal ranking of methods.
