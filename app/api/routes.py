import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import EMBEDDING_MODEL
from app.ingestion.ingest import IngestionPipeline
from app.logger import logger
from app.rag.service import RAGService
from app.schemas.request import QuestionRequest
from app.schemas.response import QuestionResponse

router = APIRouter()

rag = RAGService()

# One shared connection, so searches see uploads and deletions at once.
db = rag.retriever.database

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

    # Keep only the name, so an upload cannot write outside the folder.
    filename = Path((file.filename or "").replace("\\", "/")).name

    if Path(filename).suffix.lower() not in {".pdf", ".html", ".md"}:

        raise HTTPException(
            status_code=400,
            detail="Upload a .pdf, .html or .md file.",
        )

    destination = UPLOAD_DIRECTORY / filename

    with open(destination, "wb") as buffer:

        buffer.write(
            await file.read()
        )

    # Reuse the loaded model instead of loading it on every upload.
    pipeline = IngestionPipeline(
        embedder=rag.retriever.embedder,
        database=db,
    )

    pipeline.ingest_folder(
        str(UPLOAD_DIRECTORY)
    )

    # Cached answers may be out of date now.
    rag.cache.clear()

    logger.info(
        f"Uploaded {filename}"
    )

    return {

        "message": f"{filename} uploaded successfully."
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

    rag.cache.clear()

    return {

        "message": f"{filename} deleted.",

        "deleted_chunks": deleted,
    }


@router.get("/stats")
def stats():

    info = db.get_stats()

    info["embedding_model"] = EMBEDDING_MODEL

    return info