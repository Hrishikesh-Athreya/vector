# retrieve.py
import os, time, uuid, json
from typing import List, Optional, Dict, Any

from redisvl.query import VectorQuery
from redisvl.query.filter import Tag, Num
from redisvl.schema import IndexSchema
from redisvl.index import SearchIndex

from db import index as corpus_index               # your content index
from embedder import embed_queries                 # same embedder you already use


# -------------------------------
# Semantic cache for RETRIEVAL hits
# -------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://:password@localhost:6379")
CACHE_INDEX_NAME = os.getenv("RETR_CACHE_INDEX", "retrcache-idx")
CACHE_PREFIX     = os.getenv("RETR_CACHE_PREFIX", "rqc")
CACHE_EMBED_DIM  = int(os.getenv("RETR_CACHE_EMBED_DIM", "768"))   # 768 (Gemini) / 1536 (OpenAI)
CACHE_TTL_SEC    = int(os.getenv("RETR_CACHE_TTL", str(7*24*3600)))
CACHE_MIN_SIM    = float(os.getenv("RETR_CACHE_MIN_SIM", "0.92"))

_cache_schema = IndexSchema.from_dict({
    "index": {
        "name": CACHE_INDEX_NAME,
        "prefix": CACHE_PREFIX,
        "key_separator": ":",
        "storage_type": "json",
    },
    "fields": [
        {"name": "id", "type": "tag"},
        {"name": "course", "type": "tag"},
        {"name": "unit", "type": "tag"},
        {"name": "lesson", "type": "tag"},
        {"name": "level", "type": "tag"},
        {"name": "query_text", "type": "text"},
        {"name": "hits_json", "type": "text"},      # serialized retrieval results
        {"name": "created_at", "type": "numeric"},
        {"name": "expires_at", "type": "numeric"},
        {"name": "max_ts", "type": "numeric"},      # newest chunk timestamp in cached hits
        {
            "name": "qvec",
            "type": "vector",
            "attrs": {
                "algorithm": "hnsw",
                "dims": CACHE_EMBED_DIM,
                "distance_metric": "cosine",
                "datatype": "float32"
            }
        },
    ]
})

_retr_cache = SearchIndex(schema=_cache_schema, redis_url=REDIS_URL, validate_on_load=True)
_retr_cache.create(overwrite=False, drop=False)   # ensure exists


def _sim(hit: Dict[str, Any]) -> float:
    # similarity when normalize_vector_distance=True
    return 1.0 - float(hit["vector_distance"])


def _cache_get(q: str,
               course: Optional[str],
               unit: Optional[str],
               lesson: Optional[str],
               level: Optional[str],
               newer_than: Optional[int]) -> Optional[List[Dict[str, Any]]]:
    qvec = embed_queries([q])[0]
    now = int(time.time())

    # scope & freshness filters
    filt = None
    def _and(lhs, rhs): return (lhs & rhs) if lhs is not None else rhs
    if course:     filt = _and(filt, Tag("course") == course)
    if unit:       filt = _and(filt, Tag("unit") == unit)
    if lesson:     filt = _and(filt, Tag("lesson") == lesson)
    if level:      filt = _and(filt, Tag("level") == level)
    filt = _and(filt, Num("expires_at") >= now)
    if newer_than is not None:
        # only serve cached results if they were built on chunks at least this new
        filt = _and(filt, Num("max_ts") >= int(newer_than))

    vq = VectorQuery(
        vector=qvec,
        vector_field_name="qvec",
        return_fields=["hits_json", "max_ts", "expires_at"],
        filter_expression=filt,
        num_results=1,
        normalize_vector_distance=True,
        ef_runtime=100,
    )
    hits = _retr_cache.query(vq)
    if not hits or _sim(hits[0]) < CACHE_MIN_SIM:
        return None
    try:
        return json.loads(hits[0]["hits_json"])
    except Exception:
        return None


def _cache_put(q: str,
               hits: List[Dict[str, Any]],
               course: Optional[str],
               unit: Optional[str],
               lesson: Optional[str],
               level: Optional[str]) -> None:
    now = int(time.time())
    expires_at = now + CACHE_TTL_SEC
    max_ts = 0
    for h in hits:
        try:
            max_ts = max(max_ts, int(h.get("timestamp", 0)))
        except Exception:
            pass

    qvec = embed_queries([q])[0]
    doc = {
        "id": str(uuid.uuid4()),
        "course": course or "",
        "unit": unit or "",
        "lesson": lesson or "",
        "level": level or "",
        "query_text": q,
        "hits_json": json.dumps(hits),
        "created_at": now,
        "expires_at": expires_at,
        "max_ts": max_ts,
        "qvec": qvec,
    }
    _retr_cache.load([doc])


# -------------------------------
# Actual retrieval (now cache-aware)
# -------------------------------
def _build_filter(
    course: Optional[str] = None,
    unit: Optional[str] = None,
    lesson: Optional[str] = None,
    level: Optional[str] = None,
    newer_than: Optional[int] = None,
):
    expr = None
    def _and(lhs, rhs): return (lhs & rhs) if lhs is not None else rhs
    if course:     expr = _and(expr, Tag("course") == course)
    if unit:       expr = _and(expr, Tag("unit") == unit)
    if lesson:     expr = _and(expr, Tag("lesson") == lesson)
    if level:      expr = _and(expr, Tag("level") == level)
    if newer_than: expr = _and(expr, Num("timestamp") >= int(newer_than))
    return expr


def search_chunks(
    query: str,
    k: int = 5,
    course: Optional[str] = None,
    unit: Optional[str] = None,
    lesson: Optional[str] = None,
    level: Optional[str] = None,
    newer_than: Optional[int] = None,
    *,
    use_cache: bool = True,            # you can disable cache per-call if needed
    min_similarity: Optional[float] = None,   # override default threshold
) -> List[Dict[str, Any]]:
    """
    Cache-aware retrieval.
    - On cache hit: returns cached hits.
    - On miss: runs vector search against corpus_index, stores result, and returns hits.
    """
    global CACHE_MIN_SIM
    if min_similarity is not None:
        CACHE_MIN_SIM = float(min_similarity)

    # 1) Try cache
    if use_cache:
        cached = _cache_get(query, course, unit, lesson, level, newer_than)
        if cached:
            return cached

    # 2) Miss -> actual vector search
    qvec = embed_queries([query])[0]
    vq = VectorQuery(
        vector=qvec,
        vector_field_name="embedding",
        return_fields=["id","course","unit","lesson","level","tags","source","chunk_index","text","timestamp"],
        filter_expression=_build_filter(course, unit, lesson, level, newer_than),
        num_results=k,
        normalize_vector_distance=True,
        ef_runtime=100,
    )
    hits = corpus_index.query(vq)

    # 3) Store in cache (even empty result is okay)
    if use_cache:
        try:
            _cache_put(query, hits, course, unit, lesson, level)
        except Exception:
            pass

    return hits
