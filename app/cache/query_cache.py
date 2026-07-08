import hashlib
from typing import Any


class QueryCache:
    """
    Simple in-memory cache for storing
    previously generated RAG responses.
    """

    def __init__(self):

        self.cache: dict[str, Any] = {}

    def _hash(self, question: str) -> str:

        return hashlib.sha256(
            question.strip().lower().encode()
        ).hexdigest()

    def get(
        self,
        question: str,
    ):

        key = self._hash(question)

        return self.cache.get(key)

    def set(
        self,
        question: str,
        answer,
    ):

        key = self._hash(question)

        self.cache[key] = answer

    def clear(self):

        self.cache.clear()

    def size(self):

        return len(self.cache)