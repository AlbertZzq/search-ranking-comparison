import pytest
from src.evaluation import precision_at_k, average_precision, mean_average_precision

def test_precision_uses_fixed_k_and_ap_all_relevant():
    ranked = ["a", "x", "b", "y", "z", "c"]
    relevant = {"a", "b", "c", "not-retrieved"}
    assert precision_at_k(ranked, relevant, 5) == pytest.approx(2/5)
    assert precision_at_k(ranked, relevant, 10) == pytest.approx(3/10)
    assert average_precision(ranked, relevant) == pytest.approx((1 + 2/3 + 3/6)/4)
    assert mean_average_precision([0.5, 0.25]) == pytest.approx(0.375)
    assert average_precision(ranked, set()) == 0
