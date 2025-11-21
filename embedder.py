# embedder.py
import os
import numpy as np
from typing import List

from google import genai
from google.genai import types

# Create Gemini client (AI Studio / Gemini API)
# Expects GEMINI_API_KEY in env (or use genai.configure(api_key=...))
client = genai.Client(api_key="")

GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
OUTPUT_DIM = int(os.getenv("GEMINI_OUTPUT_DIM", "768"))  # keep in sync with schema

# --- helpers ---
def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n == 0 else (v / n)

def _embed(texts: List[str], task_type: str) -> List[List[float]]:
    # Use batch call; falls back to chunked calls if you prefer.
    # Task types improve retrieval performance. See docs.  # :contentReference[oaicite:3]{index=3}
    result = client.models.embed_content(
        model=GEMINI_EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,                 # "RETRIEVAL_DOCUMENT" or "RETRIEVAL_QUERY"
            output_dimensionality=OUTPUT_DIM    # 768, 1536, or 3072
        )
    )
    vecs = [np.array(e.values, dtype="float32") for e in result.embeddings]
    # For dims != 3072, normalize per Google guidance.  # :contentReference[oaicite:4]{index=4}
    if OUTPUT_DIM != 3072:
        vecs = [_norm(v) for v in vecs]
    return [v.astype("float32").tolist() for v in vecs]

def embed_docs(texts: List[str]) -> List[List[float]]:
    # Use for indexing chunks
    return _embed(texts, task_type="RETRIEVAL_DOCUMENT")

def embed_queries(texts: List[str]) -> List[List[float]]:
    # Use for user queries
    return _embed(texts, task_type="RETRIEVAL_QUERY")
