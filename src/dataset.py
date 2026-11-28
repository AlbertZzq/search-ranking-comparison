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

def load_cranfield(archive=ARCHIVE):
    with tarfile.open(archive, "r:*") as data:
        def read(name):
            return data.extractfile(name).read().decode("utf-8")
        docs_raw = parse_records(read("cran.all.1400"))
        query_raw = parse_records(read("cran.qry"))
        relevant = parse_qrels(read("cranqrel"))
    # Glasgow query record numbers skip values; qrels refer to sequential order.
    documents = {r["I"]: (r.get("T", "") + " " + r.get("W", "")).strip() for r in docs_raw}
    queries = {str(i): r.get("W", "") for i, r in enumerate(query_raw, 1)}
    return documents, queries, relevant
