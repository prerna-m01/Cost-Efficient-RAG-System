import json

import pandas as pd

from app.retrieval.retriever import Retriever

from evaluation.metrics import RetrievalMetrics


class RetrievalEvaluator:

    def __init__(self):

        self.retriever = Retriever()

        with open(
            "evaluation/dataset.json",
            "r",
            encoding="utf-8",
        ) as file:

            self.dataset = json.load(file)

    def evaluate(self):

        rows = []

        for sample in self.dataset:

            retrieved = self.retriever.retrieve(

                query=sample["question"],

                k=3,
            )

            retrieved_sources = [

                chunk["source"]

                for chunk in retrieved
            ]

            recall = RetrievalMetrics.recall_at_k(

                retrieved_sources,

                sample["expected_sources"],
            )

            precision = RetrievalMetrics.precision_at_k(

                retrieved_sources,

                sample["expected_sources"],
            )

            hit_rate = RetrievalMetrics.hit_rate(

                retrieved_sources,

                sample["expected_sources"],
            )

            mrr = RetrievalMetrics.reciprocal_rank(

                retrieved_sources,

                sample["expected_sources"],
            )

            ndcg = RetrievalMetrics.ndcg_at_k(

                retrieved_sources,

                sample["expected_sources"],
            )

            rows.append({

                "Question": sample["question"],

                "Recall@3": round(recall, 3),

                "Precision@3": round(precision, 3),

                "HitRate": hit_rate,

                "MRR": round(mrr, 3),

                "nDCG": round(ndcg, 3),
            })

        dataframe = pd.DataFrame(rows)

        dataframe.to_csv(

            "evaluation/results.csv",

            index=False,
        )

        print()

        print("=" * 70)

        print(dataframe)

        print("=" * 70)

        print()

        print("Saved evaluation/results.csv")


if __name__ == "__main__":

    evaluator = RetrievalEvaluator()

    evaluator.evaluate()