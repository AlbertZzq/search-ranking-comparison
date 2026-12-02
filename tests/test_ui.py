import csv
from pathlib import Path
from xml.etree import ElementTree

import pytest
from streamlit.testing.v1 import AppTest
from src.dataset import load_cranfield

APP = Path(__file__).resolve().parents[1] / "app.py"


def visit(app, page):
    app.query_params["page"] = page
    return app.run()


def test_home_is_empty_before_search():
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.text_input[0].value == ""
    assert [item.label for item in app.expander] == ["Try a Cranfield Benchmark Query"]
    picker = app.radio(key="benchmark_query")
    assert picker.value == ""
    assert picker.options == [
        "Custom search", "Query #12 — Ground-effect flight", "Query #34 — Wind tunnel interference",
        "Query #95 — Heat transfer", "Query #108 — Structural fatigue", "Query #183 — Sonic boom strength",
    ]
    assert not app.toggle
    assert not app.table
    assert app.radio(key="method").value == "Compare Both"
    assert app.radio(key="method").options == [
        "Compare Both", "TF-IDF + Cosine", "BM25", "Dense Semantic Retrieval", "BM25 + Dense RRF", "Compare All"
    ]
    assert "Search Engine Ranking Algorithm Comparison" in " ".join(x.value for x in app.markdown)

def test_featured_queries_fill_original_text_and_allow_custom_search():
    _, queries, _ = load_cranfield()
    app = AppTest.from_file(str(APP)).run()
    for qid in ("12", "34", "95", "108", "183"):
        app.radio(key="benchmark_query").set_value(qid).run()
        assert not app.exception
        assert app.text_input[0].value == queries[qid]
        assert "search_run" not in app.session_state
    app.radio(key="benchmark_query").set_value("").run()
    app.text_input[0].input("airflow")
    app.button(key="submit_search").click().run()
    assert app.session_state["search_run"].benchmark_id is None
    assert app.session_state["search_run"].query == "airflow"


def test_search_displays_real_ranked_documents():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].input("aerodynamic heat transfer")
    app.button(key="submit_search").click().run()
    assert not app.exception
    document_views = [item for item in app.expander if item.label.startswith("View full abstract")]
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
    assert [h.value for h in app.subheader] == [
        "Ranking Comparison Summary", "Ranking Differences"
    ]
    chart = next(x.proto.body for x in app.get("html") if 'class="rank-chart"' in x.proto.body)
    rows = ElementTree.fromstring(chart).findall("./tbody/tr")
    shifts = {}
    for row in rows:
        left, right = (cell.find("span") for cell in row.findall("td"))
        if left is not None and right is not None:
            shifts[row.find("th").text] = (int(left.text[1:]), int(right.text[1:]))
    assert shifts["606"] == (10, 6)
    assert {doc: abs(a - b) for doc, (a, b) in shifts.items()} == {
        "606": 4, "142": 2, "120": 1, "861": 1, "981": 0
    }

def test_single_method_limits_results():
    app = AppTest.from_file(str(APP)).run()
    app.text_input[0].input("aircraft wing")
    app.radio(key="method").set_value("BM25")
    app.button(key="submit_search").click().run()
    assert not app.exception
    assert sum(item.label.startswith("View full abstract") for item in app.expander) == 10


def test_sparse_matches_and_empty_search_replace_previous_results():
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.text_input[0].input("interferometer")
    app.button(key="submit_search").click().run()
    run = app.session_state["search_run"]
    assert all(len(rows) == 4 and all(score > 0 for _, score in rows)
               for rows in run.rankings.values())
    assert sum(x.proto.body.count('class="shared-badge"') for x in app.get("html")) == 8

    app.text_input[0].input("zzzznonexistent")
    app.button(key="submit_search").click().run()
    assert not app.exception
    assert any("No matching documents" in msg.value for msg in app.info)
    assert not any("View full abstract" in item.label for item in app.expander)
    assert not any('class="rank-chart"' in x.proto.body for x in app.get("html"))
    visit(app, "search")
    assert app.text_input[0].value == "zzzznonexistent"
    assert not app.info and not app.table


def test_latest_benchmark_survives_navigation_and_shows_judged_positions():
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.radio(key="benchmark_query").set_value("12").run()
    app.radio(key="method").set_value("TF-IDF + Cosine")
    app.button(key="submit_search").click().run()
    run = app.session_state["search_run"]
    assert app.title[0].value == "Search Results"
    assert not app.exception
    summary = next(x.proto.body for x in app.get("html") if 'class="summary-facts"' in x.proto.body)
    chart = next(x.proto.body for x in app.get("html") if 'class="rank-chart"' in x.proto.body)
    assert run.query not in summary and "Query #12 · Ground-effect flight" in summary
    assert "TF-IDF query time" in summary and "BM25" not in summary
    assert chart.count('class="rank-meter tf"') == 10 and "rank-meter bm" not in chart
    assert chart.count('class="judged-hit"') == 3
    assert "Average Precision" in app.table[0].value.values
    visit(app, "evaluation")
    assert app.title[0].value == "Evaluation" and app.dataframe
    assert not app.table and not any('<div class="summary-facts">' in x.proto.body for x in app.get("html"))
    visit(app, "search")
    assert app.text_input[0].value == run.query
    assert app.radio(key="method").value == run.mode
    assert app.radio(key="benchmark_query").value == run.benchmark_id

def test_results_and_about_navigation():
    app = AppTest.from_file(str(APP)).run()
    visit(app, "evaluation")
    assert not app.exception
    assert app.dataframe
    visit(app, "about")
    assert not app.exception
    assert "Cranfield" in " ".join(x.value for x in app.markdown)


def test_benchmark_uses_qrels_and_full_ranking_for_selected_method():
    app = AppTest.from_file(str(APP)).run()
    benchmark_text = "how can the aerodynamic performance of channel flow ground effect machines be calculated ."
    app.radio(key="benchmark_query").set_value("12").run()
    assert app.text_input[0].value == benchmark_text
    assert [item.label for item in app.expander] == ["Try a Cranfield Benchmark Query"]
    app.radio(key="method").set_value("BM25")
    app.button(key="submit_search").click().run()
    assert not app.exception
    views = [item for item in app.expander if item.label.startswith("View full abstract")]
    assert len(views) == 10
    assert "Document 650" in views[1].label
    html = " ".join(element.proto.body for element in app.get("html"))
    assert "Query #12 · Ground-effect flight" in html
    badges = [item.proto.body for item in app.get("html") if "Relevant ✓" in item.proto.body]
    assert len(badges) == 2
    assert "Document 650" in badges[0]
    assert "Document 649" in badges[1]

    metrics = app.table[0].value.set_index("Metric")
    assert list(metrics.columns) == ["BM25"]
    assert list(metrics.index) == ["Precision@5", "Precision@10", "Average Precision", "NDCG@10"]
    assert list(metrics["BM25"].iloc[:3].astype(float)) == [0.4, 0.2, 0.3099]
    assert 0 <= float(metrics.loc["NDCG@10", "BM25"]) <= 1

    app.text_input[0].input("aircraft wing")
    app.button(key="submit_search").click().run()
    assert not app.table
    assert "benchmark" not in app.query_params
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))

    app.text_input[0].input(benchmark_text)
    app.button(key="submit_search").click().run()
    assert not app.table
    assert "Relevant ✓" not in " ".join(x.proto.body for x in app.get("html"))


def test_presentation_keeps_benchmark_comparison_and_evaluation():
    app = AppTest.from_file(str(APP)).run()
    app.radio(key="benchmark_query").set_value("12").run()
    app.button(key="submit_search").click().run()
    app.toggle(key="presentation_view").set_value(True).run()
    assert not app.exception
    assert app.text_input[0].value
    assert app.radio(key="method").value == "Compare Both"
    html = " ".join(element.proto.body for element in app.get("html"))
    assert html.count('class="ranked-document"') == 20
    assert html.count("Relevant ✓") == 5
    assert any("Average Precision" in table.value.values for table in app.table)
    assert not any(item.label.startswith("View full abstract") for item in app.expander)


def test_experiment_uses_saved_metrics_and_examples():
    app = AppTest.from_file(str(APP)).run()
    visit(app, "evaluation")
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
    _, queries, _ = load_cranfield()
    for tab in app.tabs:
        question = queries[tab.label.split("#")[1]]
        assert sum(x.value == question for x in app.markdown) == 1
        text = "\n".join(x.value for x in tab.markdown)
        assert all(label in text for label in (question, "TF-IDF Average Precision", "BM25 Average Precision",
                                                "TF-IDF Top 5", "BM25 Top 5"))



@pytest.mark.parametrize("qid", ["12", "34", "95", "108", "183"])
def test_benchmark_results_route_and_refresh(qid):
    _, queries, _ = load_cranfield()
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.radio(key="benchmark_query").set_value(qid).run()
    app.button(key="submit_search").click().run()
    assert not app.exception and app.title[0].value == "Search Results"
    assert app.query_params["benchmark"] == qid
    assert [h.value for h in app.subheader] == [
        "Ranking Comparison Summary", "Query Evaluation", "Ranking Differences"
    ]
    run = app.session_state["search_run"]
    assert run.query == queries[qid] and run.benchmark_id == qid
    with (APP.parent / "results" / "per_query_results.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["query_id"] == qid:
                assert run.metrics[row["method"]][:3] == pytest.approx([
                    float(row[col]) for col in ("precision_at_5", "precision_at_10", "average_precision")
                ])
    fresh = AppTest.from_file(str(APP), default_timeout=10)
    fresh.query_params.update(app.query_params)
    fresh.run()
    assert not fresh.exception
    assert fresh.session_state["search_run"].times == run.times
    assert fresh.text_input[0].value == queries[qid]


def test_query_34_switches_method_without_submitting_draft():
    _, queries, _ = load_cranfield()
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.radio(key="benchmark_query").set_value("34").run()
    app.button(key="submit_search").click().run()
    expected = {"TF-IDF + Cosine": ("516", "TF-IDF", "0/5"), "BM25": ("1153", "BM25", "2/5")}
    app.text_input[0].input("boundary layer")
    for mode in ("BM25", "TF-IDF + Cosine", "Compare Both"):
        app.radio(key="method").set_value(mode).run()
        assert not app.exception
        assert app.session_state["search_run"].query == queries["34"]
        assert app.query_params["q"] == queries["34"]
        assert app.query_params["benchmark"] == "34" and app.query_params["method"] == mode
        run = app.session_state["search_run"]
        methods = list(expected) if mode == "Compare Both" else [mode]
        assert list(run.rankings) == list(run.metrics) == list(run.times) == methods
        assert list(app.table[0].value.columns) == ["Metric", *(expected[m][1] for m in methods)]
        line = next(x.value for x in app.markdown if "Top 5 relevant papers" in x.value)
        for method in methods:
            first, label, count = expected[method]
            assert run.rankings[method][0][0] == first
            assert f"{label} {count}" in line
    # AppTest rebuilds form widgets on rerun. Stage the browser draft again for submission.
    app.text_input[0].input("boundary layer")
    app.button(key="submit_search").click().run()
    assert app.session_state["search_run"].query == "boundary layer"
    assert "benchmark" not in app.query_params
    assert not any("Top 5 relevant papers" in x.value for x in app.markdown)


def test_search_displays_all_four_methods():
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    app.radio(key="method").set_value("Compare All")
    app.text_input[0].input("aerodynamic heat transfer")
    app.button(key="submit_search").click().run()
    assert not app.exception
    assert len([item for item in app.expander if item.label.startswith("View full abstract")]) == 40
    html = " ".join(x.proto.body for x in app.get("html"))
    assert "1,400 documents searched" in html
    assert "measurement of convective heat transfer" in html.lower()
    assert "<mark>heat</mark>" in html and "Relevant ✓" not in html
    assert not any(item.value == "Query Evaluation" for item in app.subheader)
    assert list(app.dataframe[0].value.columns) == ["Document ID", "TF-IDF", "BM25", "Dense", "Hybrid RRF"]

    visit(app, "search")
    app.radio(key="benchmark_query").set_value("12").run()
    app.button(key="submit_search").click().run()
    app.toggle(key="presentation_view").set_value(True).run()
    assert not app.exception and app.radio(key="method").value == "Compare All"
    html = " ".join(x.proto.body for x in app.get("html"))
    assert html.count('class="ranked-document"') == 40 and "Relevant ✓" in html
    assert not any(x.label.startswith("View full abstract") for x in app.expander)
    metrics = app.table[0].value.set_index("Metric")
    assert list(metrics.columns) == ["TF-IDF", "BM25", "Dense", "Hybrid RRF"]
    assert "Average Precision" in metrics.index and "NDCG@10" in metrics.index

    for method in ("Dense Semantic Retrieval", "BM25 + Dense RRF"):
        app.radio(key="method").set_value(method).run()
        run = app.session_state["search_run"]
        assert not app.exception and app.query_params["method"] == method
        assert run.benchmark_id == "12" and list(run.rankings) == [method]
        assert len(run.rankings[method]) == 10


def test_four_method_experiment_uses_saved_metrics_and_examples(tmp_path, monkeypatch):
    import ui_pages
    from src.semantic_experiment import run_experiment

    directory = ui_pages.SEMANTIC_RESULTS
    if not (directory / "summary.csv").is_file():
        directory = tmp_path / "semantic_comparison"
        run_experiment(APP.parent, output_dir=directory)
        monkeypatch.setattr(ui_pages, "SEMANTIC_RESULTS", directory)

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    visit(app, "evaluation")
    app.radio(key="experiment").set_value("Four methods (including dense)").run()
    assert not app.exception
    summary = app.dataframe[0].value.set_index("Algorithm")
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            assert summary.loc[row["method"], "NDCG@10"] == float(row["ndcg_at_10"])
            assert summary.loc[row["method"], "Index build (ms)"] == float(row["index_build_time_ms"])
    assert len(summary) == 4 and len(app.tabs) == 2
