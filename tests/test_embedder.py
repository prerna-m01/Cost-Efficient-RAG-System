from app.embeddings.embedder import Embedder


def test_embedding_dimension():

    embedder = Embedder()

    embedding = embedder.embed_text(
        "Artificial Intelligence"
    )

    assert isinstance(embedding, list)

    assert len(embedding) == 384