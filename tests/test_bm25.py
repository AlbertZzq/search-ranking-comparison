import math
import pytest
from src.bm25 import BM25Index

def test_bm25_manual_score_and_zero():
    model = BM25Index({"1": ["cat", "cat"], "2": ["dog"]})
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
    scores = dict(model.rank(["cat"]))
    assert scores["1"] == pytest.approx(expected)
    assert scores["2"] == 0

def test_term_frequency_and_length_normalization():
    model = BM25Index({"1": ["cat", "cat", "x", "x"], "2": ["cat", "x", "x", "x"], "3": ["cat"]})
    scores = dict(model.rank(["cat"]))
    assert scores["1"] > scores["2"]
    assert scores["3"] > scores["2"]
    assert dict(model.rank(["cat", "cat"]))["1"] == pytest.approx(scores["1"] * 2)
