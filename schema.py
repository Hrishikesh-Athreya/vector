from redisvl.schema import IndexSchema

# If you change models, update EMBED_DIM accordingly:
EMBED_DIM = 768  # gemini-embedding-001 with output_dimensionality=768

schema = IndexSchema.from_dict({
    "index": {
        "name": "tutor-text-idx",
        "prefix": "chunk",
        "key_separator": ":",
        "storage_type": "json",
    },
    "fields": [
        {"name": "id", "type": "tag"},
        {"name": "course", "type": "tag"},
        {"name": "unit", "type": "tag"},
        {"name": "lesson", "type": "tag"},
        {"name": "level", "type": "tag"},
        {"name": "tags", "type": "tag"},            # comma-separated lowercased tags
        {"name": "source", "type": "text"},         # file/path/url
        {"name": "chunk_index", "type": "numeric"}, # position in the source
        {"name": "timestamp", "type": "numeric"},   # unix seconds (for freshness filters)
        {"name": "text", "type": "text"},           # the chunk content
        {
            "name": "embedding",
            "type": "vector",
            "attrs": {
                "algorithm": "hnsw",
                "dims": EMBED_DIM,
                "distance_metric": "cosine",
                "datatype": "float32"
            }
        }
    ]
})
