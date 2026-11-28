from src.preprocessing import preprocess

def test_normalization_and_stopwords():
    assert preprocess("The QUICK, brown foxes! AND dogs.") == ["quick", "brown", "foxes", "dogs"]
