import math
import pytest
from src.tfidf import TfidfIndex

def test_weights_and_cosine():
    model = TfidfIndex({"1": ["cat", "cat", "dog"], "2": ["dog", "bird"]})
    assert model.idf["cat"] == pytest.approx(math.log10(2))
    assert model.idf["dog"] == 0
    assert model.weights["1"]["cat"] == pytest.approx((1 + math.log10(2)) * math.log10(2))
    assert model.rank(["cat"])[0] == ("1", pytest.approx(1.0))
    assert model.rank(["missing"])[0][1] == 0

def test_cosine_multiple_terms_and_ties():
    model = TfidfIndex({"1": ["cat", "cat", "bird"], "2": ["dog"]})
    expected = (1 + math.log10(2)) / math.sqrt((1 + math.log10(2)) ** 2 + 1)
    assert model.rank(["cat"])[0][1] == pytest.approx(expected)
    assert [x[0] for x in model.rank(["absent"])] == ["1", "2"]
