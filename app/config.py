import os

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# Gemini Configuration

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)


# Embedding Configuration

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5",
)

# BAAI/bge-small-en-v1.5 produces
# 384-dimensional embeddings.
EMBEDDING_DIMENSION = 384


# Chunking Configuration
CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", 500)
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", 100)
)

# Retrieval Configuration
TOP_K = int(
    os.getenv("TOP_K", 5)
)

RETRIEVAL_DISTANCE_THRESHOLD = float(
    os.getenv("RETRIEVAL_DISTANCE_THRESHOLD", 0.80)
)

# Chunks further than this from the best match are left out of the prompt.
COMPRESSION_MARGIN = float(
    os.getenv("COMPRESSION_MARGIN", 0.15)
)

# Vector Store
VECTOR_DATABASE_PATH = os.getenv(
    "VECTOR_DATABASE_PATH",
    "data/database",
)

VECTOR_TABLE_NAME = "documents"