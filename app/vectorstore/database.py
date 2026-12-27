from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from app.config import VECTOR_DATABASE_PATH
from app.logger import logger

VECTOR_DIMENSION = 384


class VectorDatabase:
    """
    Wrapper around LanceDB for storing and retrieving
    document embeddings.
    """

    TABLE_NAME = "documents"

    def __init__(self, path: str = VECTOR_DATABASE_PATH):

        db_path = Path(path)

        db_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info(
            f"Database path: {db_path.resolve()}"
        )

        logger.info(
            "Opening vector database..."
        )

        self.db = lancedb.connect(str(db_path))

        self.table = None

        try:

            self.table = self.db.open_table(
                self.TABLE_NAME
            )

            logger.info(
                "Opened existing vector table."
            )

            logger.info(
                f"Rows in table: {self.table.count_rows()}"
            )

        except Exception:

            logger.info(
                "Vector table does not exist. Creating..."
            )

            self.create_table()

    @staticmethod
    def _source_filter(source: str) -> str:

        escaped = source.replace("'", "''")

        return f"source = '{escaped}'"

    def create_table(self):
        """
        Creates an empty LanceDB table using
        a PyArrow schema.
        """

        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("source", pa.string()),
            pa.field("chunk_number", pa.int32()),
            pa.field(
                "embedding",
                pa.list_(
                    pa.float32(),
                    VECTOR_DIMENSION,
                ),
            ),
        ])

        self.table = self.db.create_table(
            self.TABLE_NAME,
            schema=schema,
            mode="overwrite",
        )

        logger.info(
            "Vector table created."
        )

    def open_table(self):

        self.table = self.db.open_table(
            self.TABLE_NAME
        )

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
    ):

        if not chunks:

            logger.info(
                "No chunks to insert."
            )

            return

        self.table.add(chunks)

        logger.info(
            f"Inserted {len(chunks)} chunks."
        )

    def get_existing_ids(self):
        """
        Returns all chunk ids currently stored
        in the database.
        """

        dataframe = self.table.to_pandas()

        if dataframe.empty:
            return set()

        return set(
            dataframe["id"].tolist()
        )

    def search(
        self,
        embedding: list[float],
        k: int = 5,
        source: str | None = None,
    ):

        if self.table is None:

            self.open_table()

        logger.info(
            f"Rows in table: {self.table.count_rows()}"
        )

        logger.info(
            f"Embedding length: {len(embedding)}"
        )

        query = self.table.search(
            embedding
        )

        if source:

            logger.info(
                f"Filtering by source: {source}"
            )

            query = query.where(
                self._source_filter(source)
            )

        results = (
            query
            .limit(k)
            .to_list()
        )

        logger.info(
            f"LanceDB returned {len(results)} rows."
        )

        for row in results:

            logger.info(
                f"{row['source']} | "
                f"distance={row['_distance']:.4f}"
            )

        return results

    def list_documents(self):
        """
        Returns all documents stored
        in the vector database.
        """

        dataframe = self.table.to_pandas()

        if dataframe.empty:
            return []

        grouped = (

            dataframe

            .groupby("source")

            .size()

            .reset_index(
                name="chunks"
            )
        )

        return grouped.to_dict(
            orient="records"
        )

    def delete_document(
        self,
        filename: str,
    ):
        """
        Deletes every chunk belonging
        to a document.
        """

        before = self.table.count_rows()

        self.table.delete(
            self._source_filter(filename)
        )

        after = self.table.count_rows()

        deleted = before - after

        logger.info(
            f"Deleted {deleted} chunks "
            f"from {filename}."
        )

        return deleted

    def get_stats(self):
        """
        Returns database statistics.
        """

        dataframe = self.table.to_pandas()

        return {

            "documents": dataframe[
                "source"
            ].nunique(),

            "chunks": len(
                dataframe
            ),

            "embedding_dimension":
                VECTOR_DIMENSION,
        }