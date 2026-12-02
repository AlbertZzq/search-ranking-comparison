"""Load the original Glasgow archive without extracting untrusted paths."""
from collections import defaultdict
from pathlib import Path
import tarfile

ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "cran.tar.gz"

def parse_records(text):
    records = []
    current = None
    field = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(".I "):
            current = {"I": line[3:].strip()}
            records.append(current)
            field = None
        elif line in {".T", ".A", ".B", ".W"}:
            field = line[1:]
            current[field] = ""
        elif current is not None and field and line:
            current[field] = (current[field] + " " + line).strip()
    return records

def parse_qrels(text):
    relevant = defaultdict(set)
    for line in text.splitlines():
        if not line.strip():
            continue
        qid, doc_id, grade = line.split()
        if int(grade) > 0:
            relevant[qid].add(doc_id)
    return dict(relevant)

def parse_qrels_grades(text):
    grades = defaultdict(dict)
    for line in text.splitlines():
        if not line.strip():
            continue
        qid, doc_id, grade = line.split()
        grades[qid][doc_id] = int(grade)
    return dict(grades)

def load_cranfield_with_grades(archive=ARCHIVE):
    with tarfile.open(archive, "r:*") as data:
        def read(name):
            return data.extractfile(name).read().decode("utf-8")
        docs_raw = parse_records(read("cran.all.1400"))
        query_raw = parse_records(read("cran.qry"))
        grades = parse_qrels_grades(read("cranqrel"))
    # Glasgow query record numbers skip values; qrels refer to sequential order.
    documents = {r["I"]: (r.get("T", "") + " " + r.get("W", "")).strip() for r in docs_raw}
    queries = {str(i): r.get("W", "") for i, r in enumerate(query_raw, 1)}
    return documents, queries, grades

def load_cranfield(archive=ARCHIVE):
    documents, queries, grades = load_cranfield_with_grades(archive)
    relevant = {qid: {doc_id for doc_id, grade in query_grades.items() if grade > 0}
                for qid, query_grades in grades.items()}
    return documents, queries, relevant
