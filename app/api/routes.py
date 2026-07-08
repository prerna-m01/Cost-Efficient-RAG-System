import time
from pathlib import Path

from fastapi import APIRouter, File, UploadFile

from app.config import EMBEDDING_MODEL
from app.ingestion.ingest import IngestionPipeline
from app.logger import logger
from app.rag.service import RAGService
from app.schemas.request import QuestionRequest
from app.schemas.response import QuestionResponse
from app.vectorstore.database import VectorDatabase

router = APIRouter()

rag = RAGService()

db = VectorDatabase()

db.open_table()

UPLOAD_DIRECTORY = Path("data/docs")

UPLOAD_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)


@router.get("/health")
def health():

    return {

        "status": "healthy",

        "service": "Cost Efficient RAG",
    }


@router.post(
    "/ask",
    response_model=QuestionResponse,
)
def ask_question(
    request: QuestionRequest,
):

    start = time.perf_counter()

    response = rag.ask(

        question=request.question,

        k=request.k,

        source=request.source,
    )

    latency = (
        time.perf_counter() - start
    ) * 1000

    response["latency_ms"] = round(
        latency,
        2,
    )

    logger.info(

        f"Question='{request.question}' | "

        f"Latency={latency:.2f} ms | "

        f"Chunks={response['retrieved_chunk_count']} | "

        f"Tokens={response['token_usage']}"
    )

    return response


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
):

    destination = (
        UPLOAD_DIRECTORY / file.filename
    )

    with open(destination, "wb") as buffer:

        buffer.write(
            await file.read()
        )

    pipeline = IngestionPipeline()

    pipeline.ingest_folder(
        str(UPLOAD_DIRECTORY)
    )

    logger.info(
        f"Uploaded {file.filename}"
    )

    return {

        "message": f"{file.filename} uploaded successfully."
    }


@router.get("/documents")
def list_documents():

    documents = db.list_documents()

    return {

        "count": len(documents),

        "documents": documents,
    }


@router.delete("/documents/{filename}")
def delete_document(
    filename: str,
):

    deleted = db.delete_document(
        filename
    )

    return {

        "message": f"{filename} deleted.",

        "deleted_chunks": deleted,
    }


@router.get("/stats")
def stats():

    info = db.get_stats()

    info["embedding_model"] = EMBEDDING_MODEL

    return info