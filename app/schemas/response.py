from pydantic import BaseModel


class Citation(BaseModel):

    source: str

    chunk_number: int


class QuestionResponse(BaseModel):

    answer: str

    citations: list[Citation]

    retrieved_chunk_count: int

    model_name: str | None

    token_usage: int

    latency_ms: float