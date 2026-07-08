from app.rag import RAGService


def test_rag():

    rag = RAGService()

    response = rag.ask(
        "What is Artificial Intelligence?"
    )

    assert "answer" in response

    assert "citations" in response

    assert "token_usage" in response

    assert response["retrieved_chunk_count"] >= 1