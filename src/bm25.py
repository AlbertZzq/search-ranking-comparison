"""Manual BM25 with positive probabilistic IDF."""
from collections import Counter
from math import log

class BM25Index:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.doc_ids = sorted(documents, key=lambda x: int(x))
        self.counts = {doc_id: Counter(documents[doc_id]) for doc_id in self.doc_ids}
        self.lengths = {doc_id: len(documents[doc_id]) for doc_id in self.doc_ids}
        self.avgdl = sum(self.lengths.values()) / len(self.doc_ids)
        self.k1, self.b = k1, b
        df = Counter(term for frequencies in self.counts.values() for term in frequencies)
        n = len(self.doc_ids)
        self.idf = {term: log(1 + (n - count + 0.5) / (count + 0.5))
                    for term, count in df.items()}

    def rank(self, query, top_k=None):
        scores = []
        for doc_id in self.doc_ids:
            score = 0.0
            for term in query:
                tf = self.counts[doc_id].get(term, 0)
                if tf:
                    # IDF times TF saturation and document-length normalization.
                    denominator = tf + self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / self.avgdl)
                    score += self.idf[term] * tf * (self.k1 + 1) / denominator
            scores.append((doc_id, score))
        scores.sort(key=lambda item: -item[1])
        return scores if top_k is None else scores[:top_k]
