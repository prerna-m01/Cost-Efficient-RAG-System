from app.vectorstore.database import VectorDatabase


def test_open_database():

    db = VectorDatabase()

    assert db.table is not None


def test_existing_ids():

    db = VectorDatabase()

    ids = db.get_existing_ids()

    assert isinstance(
        ids,
        set,
    )


def test_search_returns_list():

    db = VectorDatabase()

    results = db.search(
        embedding=[0.0] * 384,
        k=3,
    )

    assert isinstance(
        results,
        list,
    )


def test_stats():

    db = VectorDatabase()

    stats = db.get_stats()

    assert "documents" in stats

    assert "chunks" in stats

    assert "embedding_dimension" in stats