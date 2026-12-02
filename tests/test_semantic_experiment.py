import numpy as np

from src import semantic_experiment
from src.dense import QUERY_INSTRUCTION


class FakeEncoder:
    def encode(self, texts, **kwargs):
        vectors = {
            "alpha document": [1.0, 0.0],
            "beta document": [0.0, 1.0],
            "other document": [0.7, 0.7],
            f"{QUERY_INSTRUCTION}alpha query": [1.0, 0.0],
            f"{QUERY_INSTRUCTION}beta query": [0.0, 1.0],
        }
        return np.asarray([vectors[text] for text in texts], dtype=np.float32)


def test_experiment_writes_all_methods_to_separate_output(tmp_path, monkeypatch):
    documents = {
        "1": "alpha document",
        "2": "beta document",
        "3": "other document",
    }
    queries = {"1": "alpha query", "2": "beta query"}
    grades = {"1": {"1": 1, "3": 3}, "2": {"2": 1, "3": 4}}
    monkeypatch.setattr(
        semantic_experiment, "load_cranfield_with_grades",
        lambda: (documents, queries, grades),
    )
    monkeypatch.setattr(
        semantic_experiment, "load_sentence_model",
        lambda device: FakeEncoder(),
    )

    output = tmp_path / "new-results"
    summary = semantic_experiment.run_experiment(tmp_path, output_dir=output)

    assert [row["method"] for row in summary] == list(semantic_experiment.METHODS)
    assert all("ndcg_at_10" in row and "index_build_time_ms" in row for row in summary)
    assert (output / "summary.csv").is_file()
    assert (output / "per_query_results.csv").is_file()
    assert (output / "rankings.csv").is_file()
    assert (output / "experimental_results.md").is_file()
    assert (output / "charts" / "ndcg_at_10.png").is_file()
    assert not (tmp_path / "results").exists()