import hashlib
from typing import Any


class QueryCache:
    """
    Simple in-memory cache for storing
    previously generated RAG responses.
    """

    def __init__(self):

        self.cache: dict[str, Any] = {}

    def _hash(
        self,
        question: str,
        k: int | None,
        source: str | None,
    ) -> str:

        # k and source change the answer, so they are part of the key.
        key = repr((question.strip().lower(), k, source))

        return hashlib.sha256(key.encode()).hexdigest()

    def get(
        self,
        question: str,
        k: int | None = None,
        source: str | None = None,
    ):

        key = self._hash(question, k, source)

        return self.cache.get(key)

    def set(
        self,
        question: str,
        answer,
        k: int | None = None,
        source: str | None = None,
    ):

        key = self._hash(question, k, source)

        self.cache[key] = answer

    def clear(self):

        self.cache.clear()

    def size(self):

        return len(self.cache)