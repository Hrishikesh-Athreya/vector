# mem_ltm.py
import os, time, uuid
from typing import List, Dict, Any, Optional, Iterable

from redisvl.schema import IndexSchema
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag
from embedder import embed_docs, embed_queries  # <-- your existing Gemini embedder
                                                # embed_docs for storage, embed_queries for search

REDIS_URL = os.getenv("REDIS_URL", "redis://:password@localhost:6379")
LTM_INDEX_NAME = os.getenv("LTM_INDEX_NAME", "memltm-idx")
LTM_PREFIX = os.getenv("LTM_PREFIX", "ltm")
EMBED_DIM = int(os.getenv("GEMINI_OUTPUT_DIM", "768"))  # must match your embedder/schema

# Schema: simple, fast, per-user LTM
_schema = IndexSchema.from_dict({
    "index": {
        "name": LTM_INDEX_NAME,
        "prefix": LTM_PREFIX,
        "key_separator": ":",
        "storage_type": "json",
    },
    "fields": [
        {"name": "id", "type": "tag"},
        {"name": "user_id", "type": "tag"},
        {"name": "topics", "type": "tag"},        # comma-joined tags
        {"name": "text", "type": "text"},
        {"name": "created_at", "type": "numeric"},
        {
            "name": "embedding",
            "type": "vector",
            "attrs": {
                "algorithm": "hnsw",
                "dims": EMBED_DIM,
                "distance_metric": "cosine",
                "datatype": "float32",
            }
        },
    ]
})

_index = SearchIndex(schema=_schema, redis_url=REDIS_URL, validate_on_load=True)

def ensure_ltm_index(overwrite: bool = False):
    _index.create(overwrite=overwrite, drop=overwrite)

def _norm_tags(tags: Iterable[str]) -> str:
    return ",".join(t.strip().lower() for t in (tags or []))

def add_memories(user_id: str, items: List[Dict[str, Any]]) -> int:
    """
    items: [{ "text": str, "topics": [str,...] }, ...]
    Stores concise memories with Gemini embeddings.
    """
    if not items:
        return 0
    now = int(time.time())
    records = []
    for it in items:
        txt = (it.get("text") or "").strip()
        if not txt:
            continue
        records.append({
            "id": str(uuid.uuid4()),
            "user_id": user_id,
            "topics": _norm_tags(it.get("topics", [])),
            "text": txt,
            "created_at": now,
        })
    if not records:
        return 0
    embs = embed_docs([r["text"] for r in records])   # document/task type
    for r, v in zip(records, embs):
        r["embedding"] = v
    _index.load(records)
    return len(records)

def search_memories(user_id: str, query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Query user-scoped LTM with Gemini query embeddings.
    """
    qvec = embed_queries([query])[0]
    filt = (Tag("user_id") == user_id)
    vq = VectorQuery(
        vector=qvec,
        vector_field_name="embedding",
        return_fields=["id","user_id","topics","text","created_at"],
        filter_expression=filt,
        num_results=k,
        normalize_vector_distance=True,
        ef_runtime=80,
    )
    return _index.query(vq)
