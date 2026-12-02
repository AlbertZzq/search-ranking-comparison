import pytest

from src.hybrid import HybridIndex, RRF_K, reciprocal_rank_fusion


def test_rrf_uses_one_based_ranks_and_k_60():
    fused = reciprocal_rank_fusion([
        [("1", 0.9), ("2", 0.8)],
        [("2", 0.95), ("1", 0.7)],
    ])
    expected = 1 / 61 + 1 / 62
    assert RRF_K == 60
    assert [doc_id for doc_id, _ in fused] == ["1", "2"]
    assert fused[0][1] == pytest.approx(expected)
    assert fused[1][1] == pytest.approx(expected)


def test_hybrid_combines_bm25_and_dense_rankings():
    class FakeRanker:
        def __init__(self, ranking):
            self.ranking = ranking

        def rank(self, query):
            return self.ranking

    model = HybridIndex(
        FakeRanker([("2", 4.0), ("1", 3.0)]),
        FakeRanker([("1", 0.9), ("2", 0.8)]),
    )
    assert [doc_id for doc_id, _ in model.rank("query")] == ["1", "2"]