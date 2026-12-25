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

    k: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Number of chunks to retrieve; chosen from the question when omitted",
    )

    source: str | None = Field(
        default=None,
        description="Optional source metadata filter",
    )