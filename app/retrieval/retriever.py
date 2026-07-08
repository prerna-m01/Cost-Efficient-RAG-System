from app.config import RETRIEVAL_DISTANCE_THRESHOLD
from app.embeddings.embedder import Embedder
from app.vectorstore.database import VectorDatabase


class Retriever:
    """
    Retrieves the most relevant document chunks
    from the vector database.
    """

    def __init__(self):

        self.embedder = Embedder()

        self.database = VectorDatabase()

    def retrieve(
        self,
        query: str,
        k: int = 5,
        source: str | None = None,
    ):

        print("=" * 40)
        print("Retriever is running")
        print(f"Question: {query!r}")
        print(f"k: {k}")
        print(f"source: {source!r}")
        print("=" * 40)

        embedding = self.embedder.embed_text(query)

        results = self.database.search(
            embedding=embedding,
            k=k,
            source=source,
        )

        print("Results from database:")
        print(results)

        filtered = [
            row
            for row in results
            if row["_distance"] <= RETRIEVAL_DISTANCE_THRESHOLD
        ]

        print("Results after threshold:")
        print(filtered)

        return filtered