import os
from redisvl.index import SearchIndex
from schema import schema

REDIS_URL = os.getenv("REDIS_URL", "redis://:password@localhost:6379")
#                    note the ":" before the password ^

index = SearchIndex(schema=schema, redis_url=REDIS_URL, validate_on_load=True)

def ensure_index(overwrite: bool = False):
    index.create(overwrite=overwrite, drop=overwrite)
