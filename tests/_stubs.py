"""
Lets tests import services.rag_service on machines without the heavy AI
dependencies. Real packages are used whenever they are installed.
"""

import importlib.util
import os
import sys
from unittest.mock import MagicMock

for _key in ("GEMINI_API_KEY", "HF_SPACE_API_URL", "HF_SPACE_API_KEY", "HF_USERNAME", "HF_WRITE_TOKEN"):
    os.environ.setdefault(_key, "test")

_HEAVY_MODULES = [
    "chromadb",
    "huggingface_hub",
    "jinja2",
    "langchain_google_genai",
    "llama_index",
    "llama_index.core",
    "llama_index.core.vector_stores",
    "llama_index.vector_stores",
    "llama_index.vector_stores.chroma",
    "llama_index.embeddings",
    "llama_index.embeddings.gemini",
]


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


for _name in _HEAVY_MODULES:
    if _name not in sys.modules and not _installed(_name):
        sys.modules[_name] = MagicMock(name=_name)


class FakeCollection:
    """
    In-memory stand-in for a Chroma collection: add, get and update with the
    `where` operators the app uses. Like Chroma, it rejects a `where` with
    more than one top-level key, so unscoped multi-key filters fail loudly.
    """

    def __init__(self):
        self.rows: dict[str, dict] = {}

    def add(self, documents, metadatas, ids, embeddings=None):
        for chunk_id, meta in zip(ids, metadatas):
            self.rows[chunk_id] = dict(meta)

    def get(self, where=None, include=None, limit=None):
        ids = [i for i, meta in self.rows.items() if _matches(meta, where)]
        if limit:
            ids = ids[:limit]
        return {"ids": ids, "metadatas": [dict(self.rows[i]) for i in ids]}

    def update(self, ids, metadatas):
        for chunk_id, meta in zip(ids, metadatas):
            self.rows[chunk_id] = dict(meta)


def _matches(meta: dict, where) -> bool:
    if not where:
        return True

    if len(where) != 1:
        raise ValueError(f"Expected where to have exactly one operator, got {where}")

    (key, cond), = where.items()

    if key == "$and":
        return all(_matches(meta, clause) for clause in cond)

    if isinstance(cond, dict):
        (op, value), = cond.items()
        if op == "$in":
            return meta.get(key) in value
        if op == "$eq":
            return meta.get(key) == value
        raise ValueError(f"Unsupported operator {op}")

    return meta.get(key) == cond
