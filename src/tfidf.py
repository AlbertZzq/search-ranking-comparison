"""Explicit log TF-IDF vectors and cosine similarity."""
from collections import Counter
from math import log10, sqrt

class TfidfIndex:
    def __init__(self, documents):
        self.doc_ids = sorted(documents, key=lambda x: int(x))
        counts = {doc_id: Counter(documents[doc_id]) for doc_id in self.doc_ids}
        df = Counter(term for counts_in_doc in counts.values() for term in counts_in_doc)
        n = len(self.doc_ids)
        self.idf = {term: log10(n / freq) for term, freq in df.items()}
        self.weights = {}
        self.normalized = {}
        for doc_id, frequencies in counts.items():
            # tf-idf(t,d) = (1 + log10(tf)) * log10(N / df)
            weights = {term: (1 + log10(tf)) * self.idf[term]
                       for term, tf in frequencies.items()}
            self.weights[doc_id] = weights
            norm = sqrt(sum(w * w for w in weights.values()))
            self.normalized[doc_id] = {term: w / norm for term, w in weights.items()} if norm else {}

    def rank(self, query, top_k=None):
        frequencies = Counter(query)
        weights = {term: (1 + log10(tf)) * self.idf[term]
                   for term, tf in frequencies.items() if term in self.idf}
        norm = sqrt(sum(w * w for w in weights.values()))
        query_vector = {term: w / norm for term, w in weights.items()} if norm else {}
        # Dot product of L2-normalized vectors is cosine similarity.
        scores = [(doc_id, sum(weight * self.normalized[doc_id].get(term, 0)
                               for term, weight in query_vector.items()))
                  for doc_id in self.doc_ids]
        scores.sort(key=lambda item: -item[1])  # stable: ascending numeric ID breaks ties
        return scores if top_k is None else scores[:top_k]
