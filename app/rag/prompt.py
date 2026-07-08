from typing import List


class PromptBuilder:
    """
    Builds a grounded prompt for Retrieval-Augmented Generation.
    """

    @staticmethod
    def build_prompt(
        question: str,
        chunks: List[dict],
    ) -> str:
        """
        Builds a prompt using the retrieved document chunks.
        """

        context = ""

        for chunk in chunks:

            context += (

                f"Source: {chunk['source']}\n"

                f"Chunk: {chunk['chunk_number']}\n"

                f"{chunk['text']}\n\n"

            )

        prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, reply exactly:

"I couldn't find enough information in the provided documents."

Do not use outside knowledge.

Every sentence in your answer must be supported by the retrieved context.

======================
Context
======================

{context}

======================
Question
======================

{question}

======================
Answer
======================
"""

        return prompt.strip()