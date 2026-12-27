"""
Compares retrieval settings on evaluation/corpus. Runs locally: no API key,
no Gemini calls.

    uv run python -m evaluation.evaluate
"""

import json
import logging
import tempfile
from pathlib import Path
from statistics import mean

from app.embeddings.embedder import Embedder
from app.ingestion.ingest import IngestionPipeline
from app.optimization.adaptive_retrieval import choose_k
from app.optimization.prompt_optimizer import compress_chunks
from app.rag.prompt import PromptBuilder
from app.retrieval import Retriever
from app.vectorstore.database import VectorDatabase

HERE = Path(__file__).parent

CONFIGS = {
    "Fixed top-6": (lambda question: 6, False),
    "Fixed top-3": (lambda question: 3, False),
    "Adaptive": (choose_k, False),
    "Adaptive + compression": (choose_k, True),
}


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def run() -> list[dict]:

    samples = json.loads(
        (HERE / "dataset.json").read_text(encoding="utf-8")
    )

    embedder = Embedder()
    tokenizer = embedder.model.tokenizer
    rows = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:

        database = VectorDatabase(folder)

        IngestionPipeline(embedder, database).ingest_folder(
            str(HERE / "corpus")
        )

        retriever = Retriever(embedder, database)

        for name, (pick_k, compress) in CONFIGS.items():

            found, tokens, counts, rejected = [], [], [], []

            for sample in samples:

                question = sample["question"]
                chunks = retriever.retrieve(question, k=pick_k(question))

                if compress:
                    chunks = compress_chunks(chunks)

                if sample["evidence"] is None:
                    rejected.append(not chunks)
                    continue

                evidence = normalize(sample["evidence"])

                found.append(
                    any(evidence in normalize(c["text"]) for c in chunks)
                )
                counts.append(len(chunks))
                tokens.append(
                    len(
                        tokenizer.encode(
                            PromptBuilder.build_prompt(question, chunks),
                            verbose=False,
                        )
                    )
                )

            rows.append({
                "setting": name,
                "answer_in_prompt": f"{sum(found)}/{len(found)}",
                "avg_chunks": round(mean(counts), 1),
                "avg_prompt_tokens": round(mean(tokens)),
                "off_topic_rejected": f"{sum(rejected)}/{len(rejected)}",
            })

    return rows


if __name__ == "__main__":

    logging.disable(logging.INFO)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

    results = run()

    print("| " + " | ".join(results[0]) + " |")
    print("|" + "---|" * len(results[0]))

    for row in results:
        print("| " + " | ".join(str(value) for value in row.values()) + " |")
