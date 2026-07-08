from app.rag.generator import Generator


def test_generation():

    generator = Generator()

    response = generator.generate(
        "Say hello."
    )

    assert isinstance(
        response,
        dict,
    )

    assert "answer" in response

    assert "model" in response

    assert "token_usage" in response