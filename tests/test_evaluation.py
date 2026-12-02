import pytest
from src.evaluation import precision_at_k, average_precision, mean_average_precision, ndcg_at_k

def test_precision_uses_fixed_k_and_ap_all_relevant():
    ranked = ["a", "x", "b", "y", "z", "c"]
    relevant = {"a", "b", "c", "not-retrieved"}
    assert precision_at_k(ranked, relevant, 5) == pytest.approx(2/5)
    assert precision_at_k(ranked, relevant, 10) == pytest.approx(3/10)
    assert average_precision(ranked, relevant) == pytest.approx((1 + 2/3 + 3/6)/4)
    assert mean_average_precision([0.5, 0.25]) == pytest.approx(0.375)
    assert average_precision(ranked, set()) == 0

def test_ndcg_is_one_for_ideal_cranfield_order():
    grades = {"complete": 1, "high": 2, "useful": 3, "minimum": 4}
    assert ndcg_at_k(["complete", "high", "useful", "minimum"], grades, 10) == pytest.approx(1.0)

def test_ndcg_penalizes_wrong_order():
    grades = {"complete": 1, "high": 2, "useful": 3, "minimum": 4}
    assert ndcg_at_k(["minimum", "useful", "high", "complete"], grades, 10) < 1.0

def test_ndcg_treats_unjudged_and_negative_grades_as_zero_gain():
    grades = {"negative": -1, "complete": 1}
    expected = 1 / 2
    assert ndcg_at_k(["negative", "unjudged", "complete"], grades, 10) == pytest.approx(expected)

def test_ndcg_returns_zero_when_ideal_dcg_is_zero():
    assert ndcg_at_k(["negative", "unjudged"], {"negative": -1}, 10) == 0.0
    assert ndcg_at_k([], {}, 10) == 0.0
