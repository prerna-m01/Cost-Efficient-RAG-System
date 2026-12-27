import pytest

from app.cache.query_cache import QueryCache
from app.ingestion.chunker import TextChunker
from app.optimization.adaptive_retrieval import choose_k
from app.optimization.prompt_optimizer import compress_chunks


def chunk(text, distance, number=0, source="a.md"):
    return {
        "text": text,
        "_distance": distance,
        "chunk_number": number,
        "source": source,
    }


@pytest.mark.parametrize("question, k", [
    ("Who built the project?", 2),
    ("Why does the build fail?", 4),
    ("Compare LanceDB and FAISS", 6),
    ("What is the difference between recall and precision?", 6),
])
def test_choose_k(question, k):
    assert choose_k(question) == k


def test_compress_drops_chunks_far_from_the_best():

    kept = compress_chunks(
        [chunk("near", 0.4), chunk("close", 0.5, 5), chunk("far", 0.7, 9)],
        margin=0.15,
    )

    assert [c["text"] for c in kept] == ["near", "close"]


def test_compress_removes_overlap_without_losing_text():

    text = " ".join(f"word{i}" for i in range(120))
    parts = TextChunker().chunk_text(text, chunk_size=500, overlap=100)
    chunks = [chunk(part, 0.4, i) for i, part in enumerate(parts)]

    kept = compress_chunks(chunks)

    assert "".join(c["text"] for c in kept).replace(" ", "") == text.replace(" ", "")
    assert chunks[1]["text"] == parts[1]


def test_compress_leaves_other_documents_alone():

    same = "the same sentence appears in both documents"

    kept = compress_chunks([
        chunk(same, 0.4, 0, "a.md"),
        chunk(same, 0.4, 1, "b.md"),
    ])

    assert [c["text"] for c in kept] == [same, same]


def test_compress_handles_no_chunks():
    assert compress_chunks([]) == []


def test_cache_separates_k_and_source():

    cache = QueryCache()
    cache.set("Q?", "answer", k=2, source="a.md")

    assert cache.get(" q? ", k=2, source="a.md") == "answer"
    assert cache.get("Q?", k=4, source="a.md") is None
    assert cache.get("Q?", k=2, source="b.md") is None
