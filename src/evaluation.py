"""Binary relevance metrics computed over the complete ranking."""
from math import log2

def precision_at_k(ranked, relevant, k):
    return sum(doc_id in relevant for doc_id in ranked[:k]) / k

def average_precision(ranked, relevant):
    if not relevant:
        return 0.0
    found = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            found += 1
            total += found / rank
    return total / len(relevant)

def mean_average_precision(values):
    return sum(values) / len(values) if values else 0.0

def ndcg_at_k(ranked, relevance, k=10):
    """Compute NDCG using Cranfield's inverse 1-4 relevance scale."""
    if k <= 0:
        return 0.0

    def gain(grade):
        if not 1 <= grade <= 4:
            return 0
        return 2 ** (5 - grade) - 1

    dcg = sum(gain(relevance.get(doc_id, 0)) / log2(rank + 2)
              for rank, doc_id in enumerate(ranked[:k]))
    ideal_grades = sorted(grade for grade in relevance.values() if 1 <= grade <= 4)
    idcg = sum(gain(grade) / log2(rank + 2)
               for rank, grade in enumerate(ideal_grades[:k]))
    return dcg / idcg if idcg else 0.0
