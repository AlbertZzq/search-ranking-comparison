from src.dataset import parse_records, parse_qrels

def test_parse_records_and_sequential_queries():
    data = ".I 99\n.W\nFirst query\n.I 12\n.W\nSecond query\n"
    records = parse_records(data)
    assert records[0]["W"] == "First query"
    assert records[1]["I"] == "12"

def test_relevance_threshold():
    qrels = parse_qrels("1 3 -1\n1 4 1\n1 5 4\n")
    assert qrels["1"] == {"4", "5"}

def test_load_original_archive():
    from src.dataset import load_cranfield
    documents, queries, relevant = load_cranfield()
    assert len(documents) == 1400
    assert len(queries) == 225
    assert "184" in relevant["1"]
