# rag_cache.py
import os, uuid, time, json, hashlib
from typing import Any, Dict, List, Optional, Callable

from redisvl.schema import IndexSchema
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag, Num

from embedder import embed_queries  # Gemini/OpenAI—whatever you already wired

# ------------ Config ------------
REDIS_URL         = os.getenv("REDIS_URL", "redis://:password@localhost:6379")
CACHE_INDEX_NAME  = os.getenv("RAG_CACHE_INDEX", "ragcache-idx")
CACHE_PREFIX      = os.getenv("RAG_CACHE_PREFIX", "ragq")
CACHE_EMBED_DIM   = int(os.getenv("RAG_CACHE_EMBED_DIM", "768"))  # 768 for Gemini; 1536 for OpenAI t-e-3-small
DEFAULT_TTL       = int(os.getenv("RAG_CACHE_TTL", str(7*24*3600)))  # 7 days default
DEFAULT_MIN_SIM   = float(os.getenv("RAG_CACHE_MIN_SIM", "0.92"))     # similarity threshold

# ------------ Schema ------------
# We cache: query text, answer text, citations, retrieval fingerprints, and the query vector.
_schema = IndexSchema.from_dict({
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
        {"name": "answer", "type": "text"},
        {"name": "citations_json", "type": "text"},

        # Context binding—so we don't serve an answer if the underlying retrieved chunks changed
        {"name": "context_hash", "type": "tag"},
        {"name": "retrieval_ids_json", "type": "text"},

        {"name": "created_at", "type": "numeric"},
        {"name": "expires_at", "type": "numeric"},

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

_index = SearchIndex(schema=_schema, redis_url=REDIS_URL, validate_on_load=True)

def ensure_rag_cache_index(overwrite: bool = False):
    _index.create(overwrite=overwrite, drop=overwrite)

# ------------ Helpers ------------
def _similarity(hit: Dict[str, Any]) -> float:
    # set normalize_vector_distance=True in VectorQuery; similarity = 1 - distance
    return 1.0 - float(hit["vector_distance"])

def _build_scope_filter(course=None, unit=None, lesson=None, level=None, now=None, context_hash: Optional[str]=None):
    expr = None
    def _and(lhs, rhs): return (lhs & rhs) if lhs is not None else rhs
    if course:       expr = _and(expr, Tag("course") == course)
    if unit:         expr = _and(expr, Tag("unit") == unit)
    if lesson:       expr = _and(expr, Tag("lesson") == lesson)
    if level:        expr = _and(expr, Tag("level") == level)
    if now is not None:
        expr = _and(expr, Num("expires_at") >= int(now))
    if context_hash:
        expr = _and(expr, Tag("context_hash") == context_hash)
    return expr

def compute_context_hash(hits: List[Dict[str, Any]]) -> str:
    """
    Fingerprint retrieval to ensure cached answer matches *this* context.
    Uses ids + chunk_index + optional source/timestamp if present.
    """
    parts = []
    for h in hits:
        parts.append(f"{h.get('id','')}|{h.get('chunk_index','')}|{h.get('source','')}")
    digest = hashlib.sha1("|".join(sorted(parts)).encode("utf-8")).hexdigest()
    return digest

# ------------ Public API ------------
def rag_cache_get(
    query: str,
    *,
    course: Optional[str]=None,
    unit: Optional[str]=None,
    lesson: Optional[str]=None,
    level: Optional[str]=None,
    min_similarity: float = DEFAULT_MIN_SIM,
    context_hash: Optional[str] = None,  # pass to require a context match
) -> Optional[Dict[str, Any]]:
    qvec = embed_queries([query])[0]
    now = int(time.time())
    filt = _build_scope_filter(course, unit, lesson, level, now=now, context_hash=context_hash)

    vq = VectorQuery(
        vector=qvec,
        vector_field_name="qvec",
        return_fields=[
            "id","query_text","answer","citations_json",
            "course","unit","lesson","level","created_at","expires_at","context_hash","retrieval_ids_json"
        ],
        filter_expression=filt,
        num_results=1,
        normalize_vector_distance=True,
        ef_runtime=120,
    )
    hits = _index.query(vq)
    if not hits:
        return None
    hit = hits[0]
    if _similarity(hit) >= min_similarity:
        hit["similarity"] = _similarity(hit)
        return hit
    return None

def rag_cache_put(
    *,
    query: str,
    answer: str,
    citations: Any,           # JSON-serializable list/dict
    hits: List[Dict[str, Any]],
    course: Optional[str]=None,
    unit: Optional[str]=None,
    lesson: Optional[str]=None,
    level: Optional[str]=None,
    ttl_seconds: int = DEFAULT_TTL,
) -> str:
    qvec = embed_queries([query])[0]
    now = int(time.time())
    expires_at = now + int(ttl_seconds)

    ctx_hash = compute_context_hash(hits)
    retrieval_ids = [h.get("id") for h in hits]

    doc = {
        "id": str(uuid.uuid4()),
        "course": course or "",
        "unit": unit or "",
        "lesson": lesson or "",
        "level": level or "",

        "query_text": query,
        "answer": answer,
        "citations_json": json.dumps(citations) if citations is not None else "[]",

        "context_hash": ctx_hash,
        "retrieval_ids_json": json.dumps(retrieval_ids),

        "created_at": now,
        "expires_at": expires_at,

        "qvec": qvec,
    }
    _index.load([doc])
    return doc["id"]

def rag_answer_with_cache(
    q: str,
    *,
    retrieve_fn: Callable[..., List[Dict[str, Any]]],
    generate_fn: Callable[[str, List[Dict[str, Any]]], str],
    citations_fn: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
    k: int = 5,
    course: Optional[str] = None,
    unit: Optional[str] = None,
    lesson: Optional[str] = None,
    level: Optional[str] = None,
    newer_than: Optional[int] = None,
    min_similarity: float = DEFAULT_MIN_SIM,
    ttl_seconds: int = DEFAULT_TTL,
) -> Dict[str, Any]:
    """
    1) Run retrieval to determine context (so we can bind cache to it via context_hash).
    2) Try semantic cache with (query embedding + scope + context_hash).
    3) If miss, call generator on (q, hits), then store and return.

    generate_fn takes (q, hits) and returns answer string.
    citations_fn takes (hits) and returns a JSON-serializable citations payload.
    """
    # 1) Retrieve context first
    hits = retrieve_fn(
        q, k=k, course=course, unit=unit, lesson=lesson, level=level, newer_than=newer_than
    )
    ctx_hash = compute_context_hash(hits)

    # 2) Cache lookup that *requires* the same context
    cached = rag_cache_get(
        query=q, course=course, unit=unit, lesson=lesson, level=level,
        min_similarity=min_similarity, context_hash=ctx_hash
    )
    if cached:
        return {
            "answer": cached["answer"],
            "citations": _safe_loads(cached.get("citations_json", "[]")),
            "cache_hit": True,
            "similarity": cached.get("similarity"),
            "cached_id": cached.get("id"),
            "context_hash": cached.get("context_hash"),
        }

    # 3) Miss -> generate with the hits we just retrieved
    answer = generate_fn(q, hits)
    citations = citations_fn(hits) if citations_fn else [
        {"lesson": h.get("lesson"), "chunk_index": h.get("chunk_index"), "source": h.get("source"), "id": h.get("id")}
        for h in hits
    ]

    rag_cache_put(
        query=q, answer=answer, citations=citations, hits=hits,
        course=course, unit=unit, lesson=lesson, level=level, ttl_seconds=ttl_seconds
    )
    return {
        "answer": answer,
        "citations": citations,
        "cache_hit": False,
        "hits": hits,
        "context_hash": ctx_hash,
    }

def _safe_loads(s: str):
    try:
        return json.loads(s)
    except Exception:
        return []
