# ingest.py
import os, time, uuid
from typing import Iterable, Dict, List
from db import ensure_index, index
from embedder import embed_docs

def chunk_text(text: str, target_chars=900, overlap=120) -> List[str]:
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(n, start + target_chars)
        chunks.append(text[start:end])
        if end == n: break
        start = max(0, end - overlap)
    return chunks

def normalize_tags(tags: Iterable[str]):
    return [t.strip().lower() for t in tags]

def ingest_document(doc: Dict):
    now = int(time.time())
    chunks = chunk_text(doc["text"])
    records = []
    for i, c in enumerate(chunks):
        records.append({
            "id": str(uuid.uuid4()),
            "course": doc.get("course", ""),
            "unit": doc.get("unit", ""),
            "lesson": doc.get("lesson", ""),
            "level": doc.get("level", ""),
            "tags": ",".join(normalize_tags(doc.get("tags", []))),
            "source": doc.get("source", ""),
            "chunk_index": i,
            "timestamp": now,
            "text": c,
        })
    embs = embed_docs([r["text"] for r in records])
    for r, v in zip(records, embs):
        r["embedding"] = v
    index.load(records)

from parallel import Parallel


if __name__ == "__main__":
    ensure_index(overwrite=True)
    # example
    ingest_document({
        "course": "algebra1",
        "unit": "linear_equations",
        "lesson": "slope_intercept",
        "level": "beginner",
        "tags": ["definition","example"],
        "source": "/Users/hrishi/Downloads/vector_textbook.pdf",
        "text": "Slope-intercept form is y = mx + b ... (your content here)"
    })
    client = Parallel(api_key="")
    response = client.beta.search(mode="one-shot", max_results=10,
                                  objective="Find information about quadratic equations from https://tutorial.math.lamar.edu/classes/alg/solvequadraticeqnsi.aspx")
    index.load("".join("".join(excerpt for excerpt in value.excerpts) for value in response.results))
