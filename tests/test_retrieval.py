from app.retrieval import Retriever


def test_retrieve():

    retriever = Retriever()

    results = retriever.retrieve(

        "What is Artificial Intelligence?",

        k=3,
    )

    assert isinstance(
        results,
        list,
    )


def test_top_k():

    retriever = Retriever()

    results = retriever.retrieve(

        "Artificial Intelligence",

        k=2,
    )

    assert len(results) <= 2