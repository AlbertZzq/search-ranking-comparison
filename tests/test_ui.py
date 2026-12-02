from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"

def test_home_is_empty_before_search():
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.text_input[0].value == ""
    assert not app.expander
    picker = app.selectbox(key="benchmark_query")
    assert picker.value == ""
    assert picker.options[0] == "Custom search"
    assert len(picker.options[1:]) == 225
    assert not app.toggle
    assert not app.table
    assert app.radio(key="method").value == "Compare All"
    assert len(app.radio(key="method").options) == 5
    assert "Search Engine Ranking Algorithm Comparison" in " ".join(x.value for x in app.markdown)

def test_search_displays_all_four_methods():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].input("aerodynamic heat transfer")
    app.button(key="submit_search").click().run(timeout=90)
    assert not app.exception
    document_views = [item for item in app.expander if item.label.startswith("View full document")]
    assert len(document_views) == 40
    html = " ".join(element.proto.body for element in app.get("html"))
    assert "1,400 documents searched" in html
    assert "measurement of convective heat transfer" in html.lower()
    assert "<mark>heat</mark>" in html
    assert "Relevant ✓" not in html
    assert not any(item.value == "Query Evaluation" for item in app.subheader)
    assert any(item.value == "Ranking Comparison" for item in app.subheader)
    assert len(app.dataframe) == 1

def test_single_method_limits_results():
    app = AppTest.from_file(str(APP)).run()
    app.radio(key="method").set_value("BM25")
    app.text_input[0].input("aircraft wing")
    app.button(key="submit_search").click().run(timeout=30)
    assert not app.exception
    assert len(app.expander) == 10
    assert app.radio(key="method").value == "BM25"

def test_results_and_about_navigation():
    app = AppTest.from_file(str(APP)).run()
    app.radio(key="page").set_value("Results").run()
    assert not app.exception
    assert not app.exception
    app.radio(key="page").set_value("About").run()
    assert not app.exception
    assert "Cranfield" in " ".join(x.value for x in app.markdown)


def test_benchmark_uses_graded_qrels_and_ndcg():
    app = AppTest.from_file(str(APP)).run()
    benchmark_text = "how can the aerodynamic performance of channel flow ground effect machines be calculated ."
    app.selectbox(key="benchmark_query").set_value("12").run()
    assert app.text_input[0].value == benchmark_text
    assert not app.expander
    app.radio(key="method").set_value("BM25")
    app.button(key="submit_search").click().run(timeout=30)
    assert not app.exception
    assert len(app.expander) == 10
    assert "Document 650" in app.expander[1].label
    html = " ".join(element.proto.body for element in app.get("html"))
    assert "Benchmark Query #12" in html
    badges = [item.proto.body for item in app.get("html") if "Relevant ✓" in item.proto.body]
    assert len(badges) == 2
    assert "Document 650" in badges[0]
    assert "Document 649" in badges[1]

    metrics = app.table[0].value.set_index("Metric")
    assert list(metrics.index) == ["Precision@5", "Precision@10", "Average Precision", "NDCG@10"]
    assert 0 <= float(metrics.loc["NDCG@10", "BM25"]) <= 1

    app.text_input[0].input("aircraft wing")
    app.button(key="submit_search").click().run(timeout=30)
    assert not app.table
    assert app.selectbox(key="benchmark_query").value == ""
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))

    app.text_input[0].input(benchmark_text)
    app.button(key="submit_search").click().run(timeout=30)
    assert not app.table
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))


def test_presentation_keeps_benchmark_comparison_and_evaluation():
    app = AppTest.from_file(str(APP)).run()
    app.selectbox(key="benchmark_query").set_value("12").run()
    app.button(key="submit_search").click().run(timeout=90)
    app.toggle(key="presentation_view").set_value(True).run()
    assert not app.exception
    assert app.text_input[0].value
    assert app.radio(key="method").value == "Compare All"
    html = " ".join(element.proto.body for element in app.get("html"))
    assert html.count('class="ranked-document"') == 40
    assert "Relevant ✓" in html
    assert any("Average Precision" in table.value.values for table in app.table)
    assert not any(item.label.startswith("View full document") for item in app.expander)


def test_experiment_uses_saved_metrics_and_examples():
    import csv

    app = AppTest.from_file(str(APP)).run()
    app.radio(key="page").set_value("Results").run()
    assert not app.exception
    summary = app.dataframe[0].value.set_index("Algorithm")
    with (APP.parent / "results" / "semantic_comparison" / "summary.csv").open(encoding="utf-8", newline="") as source:
        actual = {row["method"]: row for row in csv.DictReader(source)}
    for method, row in actual.items():
        assert summary.loc[method, "NDCG@10"] == float(row["ndcg_at_10"])
        assert summary.loc[method, "Index build (ms)"] == float(row["index_build_time_ms"])
    assert len(summary) == 4
    assert len(app.tabs) == 2
