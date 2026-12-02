from src.dataset import parse_records, parse_qrels, parse_qrels_grades

def test_parse_records_and_sequential_queries():
    data = ".I 99\n.W\nFirst query\n.I 12\n.W\nSecond query\n"
    records = parse_records(data)
    assert records[0]["W"] == "First query"
    assert records[1]["I"] == "12"

def test_relevance_threshold():
    qrels = parse_qrels("1 3 -1\n1 4 1\n1 5 4\n")
    assert qrels["1"] == {"4", "5"}

def test_parse_qrels_grades_preserves_original_values():
    text = "1 3 -1\n1 4 1\n1 5 4\n"
    assert parse_qrels_grades(text) == {"1": {"3": -1, "4": 1, "5": 4}}
    assert parse_qrels(text) == {"1": {"4", "5"}}

def test_load_original_archive():
    from src.dataset import load_cranfield, load_cranfield_with_grades
    documents, queries, relevant = load_cranfield()
    _, _, grades = load_cranfield_with_grades()
    assert len(documents) == 1400
    assert len(queries) == 225
    assert "184" in relevant["1"]
    assert grades["1"]["184"] == 2
    assert grades["1"]["13"] == 4
    assert grades["1"]["486"] == -1
