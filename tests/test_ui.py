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
    assert app.radio(key="method").value == "Compare Both"
    assert "Search Engine Ranking Algorithm Comparison" in " ".join(x.value for x in app.markdown)

def test_search_displays_real_ranked_documents():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].input("aerodynamic heat transfer").run()
    app.button(key="submit_search").click().run()
    assert not app.exception
    document_views = [item for item in app.expander if item.label.startswith("View full document")]
    assert len(document_views) == 20
    assert "Document 120" in document_views[0].label
    assert "Document 142" in document_views[10].label
    html = " ".join(element.proto.body for element in app.get("html"))
    assert "1,400 documents searched" in html
    assert "measurement of convective heat transfer" in html.lower()
    assert "<mark>heat</mark>" in html
    assert "Relevant ✓" not in html
    assert not any(item.value == "Query Evaluation" for item in app.subheader)
    assert any("only for Cranfield benchmark queries" in x.value for x in app.caption)
    comparison = next(x.value for x in app.markdown if "Documents in both Top 10" in x.value)
    assert "Documents in both Top 10: **5**" in comparison
    assert "TF-IDF unique results: **5**" in comparison
    assert "BM25 unique results: **5**" in comparison
    assert any(item.label == "Ranking Differences" for item in app.expander)
    differences = app.table[0].value
    assert list(differences["Document ID"]) == ["606", "142", "120", "861", "981"]
    assert list(differences["Rank Difference"]) == [4, 2, 1, 1, 0]
    assert tuple(differences.iloc[0][["TF-IDF Rank", "BM25 Rank"]]) == ("#10", "#6")

def test_single_method_limits_results():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].input("aircraft wing").run()
    app.radio(key="method").set_value("BM25").run()
    app.button(key="submit_search").click().run()
    assert not app.exception
    assert len(app.expander) == 10

def test_results_and_about_navigation():
    app = AppTest.from_file(str(APP)).run()
    app.radio(key="page").set_value("Results").run()
    assert not app.exception
    assert app.dataframe
    app.radio(key="page").set_value("About").run()
    assert not app.exception
    assert "Cranfield" in " ".join(x.value for x in app.markdown)


def test_benchmark_uses_qrels_and_full_ranking_for_both_methods():
    app = AppTest.from_file(str(APP)).run()
    benchmark_text = "how can the aerodynamic performance of channel flow ground effect machines be calculated ."
    app.selectbox(key="benchmark_query").set_value("12").run()
    assert app.text_input[0].value == benchmark_text
    assert not app.expander
    app.radio(key="method").set_value("BM25")
    app.button(key="submit_search").click().run()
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
    assert list(metrics["TF-IDF"].astype(float)) == [0.4, 0.3, 0.2589]
    assert list(metrics["BM25"].astype(float)) == [0.4, 0.2, 0.3099]

    app.text_input[0].input("aircraft wing")
    app.button(key="submit_search").click().run()
    assert not app.table
    assert app.selectbox(key="benchmark_query").value == ""
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))

    app.text_input[0].input(benchmark_text)
    app.button(key="submit_search").click().run()
    assert not app.table
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))


def test_presentation_keeps_benchmark_comparison_and_evaluation():
    app = AppTest.from_file(str(APP)).run()
    app.selectbox(key="benchmark_query").set_value("12").run()
    app.button(key="submit_search").click().run()
    app.toggle(key="presentation_view").set_value(True).run()
    assert not app.exception
    assert app.text_input[0].value
    assert app.radio(key="method").value == "Compare Both"
    html = " ".join(element.proto.body for element in app.get("html"))
    assert html.count('class="ranked-document"') == 20
    assert html.count("Relevant ✓") == 5
    assert any("Average Precision" in table.value.values for table in app.table)
    assert not any(item.label.startswith("View full document") for item in app.expander)


def test_experiment_uses_saved_metrics_and_examples():
    import csv

    app = AppTest.from_file(str(APP)).run()
    app.radio(key="page").set_value("Results").run()
    assert not app.exception
    summary = app.dataframe[0].value.set_index("Algorithm")
    with (APP.parent / "results" / "summary.csv").open(encoding="utf-8", newline="") as source:
        actual = {row["method"]: row for row in csv.DictReader(source)}
    assert summary.loc["BM25", "Median query time (ms)"] == float(actual["BM25"]["median_query_time_ms"])
    assert summary.loc["TF-IDF + Cosine", "Mean query time (ms)"] == float(actual["TF-IDF + Cosine"]["average_query_time_ms"])
    improvements = " ".join(x.value for x in app.markdown)
    assert "+18.46%" in improvements
    assert "+16.59%" in improvements
    assert "+16.12%" in improvements
    assert {tab.label for tab in app.tabs} == {"Query #119", "Query #17", "Query #86"}
    assert "Document 926" in improvements
    example = next(tab for tab in app.tabs if tab.label == "Query #119")
    example_text = "\n".join(x.value for x in example.markdown)
    assert "5. Document 1133" in example_text
    assert "5. Document 897" in example_text
