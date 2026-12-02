"""Reciprocal Rank Fusion of BM25 and dense rankings."""
from .preprocessing import preprocess

RRF_K = 60


def reciprocal_rank_fusion(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], int(item[0])))


class HybridIndex:
    def __init__(self, bm25, dense, k=RRF_K):
        self.bm25 = bm25
        self.dense = dense
        self.k = k

    def rank(self, query, top_k=None):
        rankings = [self.bm25.rank(preprocess(query)), self.dense.rank(query)]
        fused = reciprocal_rank_fusion(rankings, self.k)
        return fused if top_k is None else fused[:top_k]