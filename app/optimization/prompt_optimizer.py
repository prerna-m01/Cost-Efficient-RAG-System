from app.config import COMPRESSION_MARGIN

MIN_OVERLAP = 20


def _shared_edge(left: str, right: str) -> int:
    """Length of the longest end of `left` that is also the start of `right`."""

    for size in range(min(len(left), len(right)), MIN_OVERLAP - 1, -1):
        if left.endswith(right[:size]):
            return size

    return 0


def compress_chunks(
    chunks: list[dict],
    margin: float = COMPRESSION_MARGIN,
) -> list[dict]:
    """
    Cuts prompt tokens before generation:

    1. drops chunks much less relevant than the best one, and
    2. removes the text neighbouring chunks repeat because of chunk overlap.
    """

    if not chunks:
        return []

    best = min(chunk["_distance"] for chunk in chunks)

    kept = [
        dict(chunk)
        for chunk in chunks
        if chunk["_distance"] <= best + margin
    ]

    original = {
        (chunk["source"], chunk["chunk_number"]): chunk["text"]
        for chunk in kept
    }

    for chunk in kept:

        previous = original.get(
            (chunk["source"], chunk["chunk_number"] - 1)
        )

        if previous:
            size = _shared_edge(previous, chunk["text"])
            chunk["text"] = chunk["text"][size:].lstrip()

    return [chunk for chunk in kept if chunk["text"]]
