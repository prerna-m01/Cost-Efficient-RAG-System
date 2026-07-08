import json

import pandas as pd

from app.rag.service import RAGService


class Benchmark:

    def __init__(self):

        self.rag = RAGService()

        with open(
            "evaluation/dataset.json",
            "r",
            encoding="utf-8",
        ) as file:

            self.dataset = json.load(file)

    def run(self):

        rows = []

        retrieval_times = []

        generation_times = []

        total_times = []

        tokens = []

        for sample in self.dataset:

            response = self.rag.ask(
                sample["question"]
            )

            retrieval_times.append(
                response["retrieval_latency"]
            )

            generation_times.append(
                response["generation_latency"]
            )

            total_times.append(
                response["total_latency"]
            )

            tokens.append(
                response["token_usage"]
            )

            rows.append({

                "Question": sample["question"],

                "Retrieval(ms)": round(
                    response["retrieval_latency"],
                    2,
                ),

                "Generation(ms)": round(
                    response["generation_latency"],
                    2,
                ),

                "Total(ms)": round(
                    response["total_latency"],
                    2,
                ),

                "Tokens": response["token_usage"],
            })

        dataframe = pd.DataFrame(rows)

        dataframe.to_csv(

            "evaluation/benchmark.csv",

            index=False,
        )

        print("\n==============================")

        print("BENCHMARK RESULTS")

        print("==============================")

        print(
            f"Queries: {len(self.dataset)}"
        )

        print()

        print(
            f"Average Retrieval : {sum(retrieval_times)/len(retrieval_times):.2f} ms"
        )

        print(
            f"Average Generation: {sum(generation_times)/len(generation_times):.2f} ms"
        )

        print(
            f"Average Total     : {sum(total_times)/len(total_times):.2f} ms"
        )

        print()

        print(
            f"P50 Total Latency : {pd.Series(total_times).quantile(0.50):.2f} ms"
        )

        print(
            f"P95 Total Latency : {pd.Series(total_times).quantile(0.95):.2f} ms"
        )

        print()

        print(
            f"Average Tokens    : {sum(tokens)/len(tokens):.2f}"
        )

        print()

        print(
            "Saved evaluation/benchmark.csv"
        )


if __name__ == "__main__":

    benchmark = Benchmark()

    benchmark.run()