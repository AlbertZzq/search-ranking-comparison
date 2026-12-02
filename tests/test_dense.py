import numpy as np

from src.dense import DenseIndex, QUERY_INSTRUCTION


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = {
            "Document one": [1.0, 0.0],
            "Document two": [0.0, 1.0],
            f"{QUERY_INSTRUCTION}query": [1.0, 0.0],
        }
        return np.asarray([vectors[text] for text in texts], dtype=np.float32)


def test_dense_ranks_by_similarity_and_caches_document_embeddings(tmp_path):
    documents = {"2": "Document two", "1": "Document one"}
    first_encoder = FakeEncoder()
    first = DenseIndex(documents, model=first_encoder, cache_dir=tmp_path)

    assert first.rank("query")[0][0] == "1"
    assert first.cache_hit is False
    assert first_encoder.calls[0] == ["Document one", "Document two"]

    second_encoder = FakeEncoder()
    second = DenseIndex(documents, model=second_encoder, cache_dir=tmp_path)
    assert second.cache_hit is True
    assert len(second_encoder.calls) == 0
    assert second.rank("query")[0][0] == "1"


def test_dense_cache_key_changes_when_document_text_changes(tmp_path):
    first = DenseIndex({"1": "Document one"}, model=FakeEncoder(), cache_dir=tmp_path)
    second = DenseIndex({"1": "Document two"}, model=FakeEncoder(), cache_dir=tmp_path)
    assert first.cache_path != second.cache_path