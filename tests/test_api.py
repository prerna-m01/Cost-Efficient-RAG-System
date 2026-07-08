from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health():

    response = client.get("/health")

    assert response.status_code == 200


def test_stats():

    response = client.get("/stats")

    assert response.status_code == 200


def test_documents():

    response = client.get("/documents")

    assert response.status_code == 200


def test_ask():

    response = client.post(

        "/ask",

        json={

            "question": "What is Artificial Intelligence?",

            "k": 2,
        },
    )

    assert response.status_code == 200

    assert "answer" in response.json()