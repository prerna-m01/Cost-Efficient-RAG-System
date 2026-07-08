from math import log2


class RetrievalMetrics:
    """
    Computes retrieval metrics for RAG evaluation.
    """

    @staticmethod
    def recall_at_k(
        retrieved_sources: list[str],
        relevant_sources: list[str],
    ) -> float:

        if not relevant_sources:
            return 1.0

        retrieved = set(retrieved_sources)
        relevant = set(relevant_sources)

        hits = len(retrieved & relevant)

        return hits / len(relevant)

    @staticmethod
    def precision_at_k(
        retrieved_sources: list[str],
        relevant_sources: list[str],
    ) -> float:

        if not retrieved_sources:
            return 0.0

        retrieved = set(retrieved_sources)
        relevant = set(relevant_sources)

        hits = len(retrieved & relevant)

        return hits / len(retrieved_sources)

    @staticmethod
    def hit_rate(
        retrieved_sources: list[str],
        relevant_sources: list[str],
    ) -> int:

        retrieved = set(retrieved_sources)
        relevant = set(relevant_sources)

        return int(
            len(retrieved & relevant) > 0
        )

    @staticmethod
    def reciprocal_rank(
        retrieved_sources: list[str],
        relevant_sources: list[str],
    ) -> float:

        for rank, source in enumerate(
            retrieved_sources,
            start=1,
        ):

            if source in relevant_sources:

                return 1 / rank

        return 0.0

    @staticmethod
    def ndcg_at_k(
        retrieved_sources: list[str],
        relevant_sources: list[str],
    ) -> float:

        dcg = 0.0

        for rank, source in enumerate(
            retrieved_sources,
            start=1,
        ):

            if source in relevant_sources:

                dcg += 1 / log2(rank + 1)

        ideal_hits = min(
            len(relevant_sources),
            len(retrieved_sources),
        )

        idcg = sum(

            1 / log2(rank + 1)

            for rank in range(
                1,
                ideal_hits + 1,
            )
        )

        if idcg == 0:

            return 1.0

        return dcg / idcg