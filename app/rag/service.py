import time

from app.cache.query_cache import QueryCache
from app.logger import logger
from app.optimization.adaptive_retrieval import choose_k
from app.optimization.prompt_optimizer import compress_chunks
from app.rag.generator import Generator
from app.rag.prompt import PromptBuilder
from app.retrieval import Retriever


class RAGService:
    """
    Complete Retrieval-Augmented Generation pipeline.
    """

    def __init__(self):

        self.retriever = Retriever()

        self.generator = Generator()

        self.cache = QueryCache()

    def ask(
        self,
        question: str,
        k: int | None = None,
        source: str | None = None,
    ) -> dict:

        question = question.strip()

        cached_response = self.cache.get(question, k, source)

        if cached_response:

            logger.info(
                "Returning cached response."
            )

            return cached_response

        retrieval_start = time.perf_counter()

        chunks = self.retriever.retrieve(
            query=question,
            k=k or choose_k(question),
            source=source,
        )

        chunks = compress_chunks(chunks)

        retrieval_time = (
            time.perf_counter() - retrieval_start
        ) * 1000

        if not chunks:

            response = {

                "answer": "No relevant context found.",

                "citations": [],

                "retrieved_chunk_count": 0,

                "model_name": None,

                "token_usage": 0,

                "retrieval_latency": retrieval_time,

                "generation_latency": 0,

                "total_latency": retrieval_time,
            }

            self.cache.set(
                question,
                response,
                k,
                source,
            )

            return response

        prompt = PromptBuilder.build_prompt(
            question,
            chunks,
        )

        generation_start = time.perf_counter()

        response = self.generator.generate(
            prompt
        )

        generation_time = (
            time.perf_counter() - generation_start
        ) * 1000

        total_time = retrieval_time + generation_time


        citations = []

        for chunk in chunks:

            citations.append({

                "source": chunk["source"],

                "chunk_number": chunk["chunk_number"],
            })

        final_response = {

            "answer": response["answer"],

            "citations": citations,

            "retrieved_chunk_count": len(chunks),

            "model_name": response["model"],

            "token_usage": response["token_usage"],

            "retrieval_latency": retrieval_time,

            "generation_latency": generation_time,

            "total_latency": total_time,
        }

        # A failed call must not be served from cache once Gemini recovers.
        if not response.get("failed"):

            self.cache.set(
                question,
                final_response,
                k,
                source,
            )

        return final_response