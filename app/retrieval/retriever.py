from app.config import RETRIEVAL_DISTANCE_THRESHOLD
from app.embeddings.embedder import Embedder
from app.vectorstore.database import VectorDatabase


class Retriever:
    """
    Retrieves the most relevant document chunks
    from the vector database.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        database: VectorDatabase | None = None,
    ):

        self.embedder = embedder or Embedder()

        self.database = database or VectorDatabase()

    def retrieve(
        self,
        query: str,
        k: int = 5,
        source: str | None = None,
    ):

        embedding = self.embedder.embed_text(query)

        results = self.database.search(
            embedding=embedding,
            k=k,
            source=source,
        )

        filtered = [
            row
            for row in results
            if row["_distance"] <= RETRIEVAL_DISTANCE_THRESHOLD
        ]

        return filtered