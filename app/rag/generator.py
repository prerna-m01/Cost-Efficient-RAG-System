import os

from dotenv import load_dotenv
from google import genai

from app.logger import logger

load_dotenv()


class Generator:
    """
    Stateless Gemini generator.
    """

    def __init__(self):
        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-2.5-flash",
        )

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables."
            )

        self.client = genai.Client(
            api_key=api_key
        )

    def generate(
        self,
        prompt: str,
    ) -> dict:
        """
        Sends the prompt to Gemini and returns
        the generated answer along with metadata.
        """

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )

        except Exception as error:
            logger.error(
                f"Gemini API Error: {error}"
            )

            return {
                "answer": "Failed to generate a response.",
                "model": self.model,
                "token_usage": 0,
                "failed": True,
            }

        logger.info(
            "Generated response using Gemini."
        )

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        total_tokens = 0

        if usage is not None:
            total_tokens = getattr(
                usage,
                "total_token_count",
                0,
            )

        logger.info(
            f"Token usage: {total_tokens}"
        )

        return {
            "answer": response.text,
            "model": self.model,
            "token_usage": total_tokens,
        }