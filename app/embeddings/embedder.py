from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL
from app.cache.embedding_cache import EmbeddingCache
from app.logger import logger


class Embedder:
    """
    Generates embeddings using a SentenceTransformer model.
    """

    def __init__(self):

        logger.info(
            f"Loading embedding model: {EMBEDDING_MODEL}"
        )

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.cache = EmbeddingCache()

        logger.info(
            "Embedding model loaded successfully."
        )

    def embed_text(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate an embedding for a single text.
        Uses an in-memory cache to avoid
        recomputing embeddings.
        """

        cached_embedding = self.cache.get(text)

        if cached_embedding is not None:

            logger.info(
                "Embedding retrieved from cache."
            )

            return cached_embedding

        logger.info(
            "Generating new embedding."
        )

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
        ).tolist()

        self.cache.set(
            text,
            embedding,
        )

        return embedding

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.
        """

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
        )

        return embeddings.tolist()