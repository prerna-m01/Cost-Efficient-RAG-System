class EmbeddingCache:
    """
    Simple in-memory cache for embeddings.
    """

    def __init__(self):
        self.cache = {}

    def get(self, text: str):
        return self.cache.get(text)

    def set(self, text: str, embedding):
        self.cache[text] = embedding

    def clear(self):
        self.cache.clear()

    def size(self):
        return len(self.cache)