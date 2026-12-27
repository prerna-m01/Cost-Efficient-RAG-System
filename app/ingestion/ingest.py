import time
from pathlib import Path

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import TextChunker
from app.ingestion.utils import generate_chunk_id
from app.embeddings.embedder import Embedder
from app.vectorstore.database import VectorDatabase
from app.logger import logger


class IngestionPipeline:

    def __init__(
        self,
        embedder: Embedder | None = None,
        database: VectorDatabase | None = None,
    ):

        self.parser = DocumentParser()

        self.chunker = TextChunker()

        self.embedder = embedder or Embedder()

        self.database = database or VectorDatabase()

        try:
            self.database.open_table()
            logger.info("Opened existing vector table.")

        except Exception as error:
            logger.warning(
                f"Table not found ({error}). Creating a new one."
            )

            self.database.create_table()

    def ingest_folder(
        self,
        folder_path: str
    ) -> list[dict]:
        """
        Reads all supported documents from a folder,
        splits them into chunks, generates embeddings,
        and stores only new chunks in the vector database.
        """

        start_time = time.perf_counter()

        folder = Path(folder_path)

        if not folder.exists():
            raise FileNotFoundError(
                f"Folder '{folder_path}' does not exist."
            )

        supported_files = [
            ".pdf",
            ".html",
            ".md",
        ]

        all_chunks = []

        existing_ids = self.database.get_existing_ids()

        for file in folder.iterdir():

            if file.suffix.lower() not in supported_files:
                continue

            logger.info(f"Reading file: {file.name}")

            text = self.parser.parse(file)

            chunks = self.chunker.chunk_text(text)

            logger.info(
                f"{file.name} produced {len(chunks)} chunks."
            )

            for chunk_index, chunk in enumerate(chunks):

                chunk = chunk.strip()

                if not chunk:
                    continue

                chunk_id = generate_chunk_id(chunk)

                if chunk_id in existing_ids:
                    continue

                embedding = self.embedder.embed_text(chunk)

                chunk_data = {

                    "id": chunk_id,

                    "text": chunk,

                    "source": file.name,

                    "chunk_number": chunk_index,

                    "embedding": embedding,
                }

                all_chunks.append(chunk_data)

                # Prevent duplicates within the same ingestion run
                existing_ids.add(chunk_id)

        if all_chunks:

            self.database.add_chunks(all_chunks)

            logger.info(
                f"Stored {len(all_chunks)} new chunks."
            )

        else:

            logger.info(
                "No new chunks found."
            )

        elapsed_time = time.perf_counter() - start_time

        logger.info(
            f"Ingestion completed in {elapsed_time:.2f} seconds."
        )

        return all_chunks


if __name__ == "__main__":

    logger.info("Starting ingestion pipeline...")

    pipeline = IngestionPipeline()

    chunks = pipeline.ingest_folder("data/docs")

    logger.info(f"Total New Chunks: {len(chunks)}")

    if chunks:

        logger.info("First stored chunk:")

        logger.info(chunks[0])

    logger.info("Ingestion completed successfully.")