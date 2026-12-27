"""Tests use a fake embedding model and a fake Gemini: no key, no network."""

import os
import tempfile
import zlib

os.environ["VECTOR_DATABASE_PATH"] = tempfile.mkdtemp()
os.environ["GEMINI_API_KEY"] = "test"

import numpy as np
import pytest
import sentence_transformers


class FakeModel:
    """Bag of words, so texts sharing words are close to each other."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, text, **kwargs):

        vector = np.zeros(384, dtype="float32")

        for word in text.lower().replace("?", "").replace(".", "").split():
            vector[zlib.crc32(word.encode()) % 384] += 1

        return vector / (np.linalg.norm(vector) or 1)


sentence_transformers.SentenceTransformer = FakeModel


class FakeGenerator:

    def __init__(self):
        self.prompts = []
        self.fail = False

    def generate(self, prompt):

        self.prompts.append(prompt)

        if self.fail:
            return {
                "answer": "Failed to generate a response.",
                "model": "fake",
                "token_usage": 0,
                "failed": True,
            }

        return {"answer": "ok", "model": "fake", "token_usage": 10}


@pytest.fixture
def api(tmp_path, monkeypatch):
    """The API with an empty database, a temp upload folder and fake Gemini."""

    from fastapi.testclient import TestClient

    from app.api import routes
    from main import app

    routes.db.create_table()
    routes.rag.cache.clear()

    monkeypatch.setattr(routes, "UPLOAD_DIRECTORY", tmp_path / "docs")
    routes.UPLOAD_DIRECTORY.mkdir()

    generator = FakeGenerator()
    monkeypatch.setattr(routes.rag, "generator", generator)

    client = TestClient(app)
    client.generator = generator
    client.docs = routes.UPLOAD_DIRECTORY

    return client
