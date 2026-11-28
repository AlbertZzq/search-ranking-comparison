"""Binary relevance metrics computed over the complete ranking."""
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
