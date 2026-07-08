from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """
    Request model for the RAG endpoint.
    """

    question: str = Field(
        ...,
        min_length=1,
        description="User question",
        examples=[
            "What is Artificial Intelligence?"
        ],
    )

    k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of chunks to retrieve",
    )

    source: str | None = Field(
        default=None,
        description="Optional source metadata filter",
    )