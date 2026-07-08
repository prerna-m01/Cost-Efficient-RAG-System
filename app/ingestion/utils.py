import hashlib


def generate_chunk_id(text: str) -> str:
    """
    Generates a unique SHA-256 hash for a chunk.
    Used to prevent duplicate vectors.
    """

    return hashlib.sha256(text.encode("utf-8")).hexdigest()