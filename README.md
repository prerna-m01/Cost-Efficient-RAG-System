# Cost-Efficient RAG System

A **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **LanceDB**, **Sentence Transformers**, and **Google Gemini**. The system retrieves relevant document chunks from a vector database and generates grounded responses while minimizing token usage and API costs through caching and adaptive retrieval.

---

## Features

- Document ingestion pipeline
- Automatic text chunking
- Semantic embeddings using BAAI/bge-small-en-v1.5
- LanceDB vector database
- Semantic retrieval
- Metadata-based filtering
- Google Gemini integration
- Grounded prompt generation
- Source citations
- Query caching
- Embedding caching
- Adaptive Top-K retrieval
- Prompt compression
- Token usage tracking
- Latency benchmarking
- Evaluation framework
- FastAPI REST API
- Automated unit and integration tests

---

# Architecture

```
                        User
                          │
                          ▼
                    FastAPI API
                          │
                          ▼
                     RAG Service
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
   Query Cache                       Retriever
                                          │
                                          ▼
                                   Embed Query
                                          │
                                          ▼
                                     LanceDB
                                          │
                                          ▼
                                Retrieved Chunks
                                          │
                                          ▼
                                   Prompt Builder
                                          │
                                          ▼
                                     Gemini LLM
                                          │
                                          ▼
                         Answer + Citations + Metadata
```

---

# Project Structure

```
cost-efficient-rag/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── cache/
│   │   ├── embedding_cache.py
│   │   └── query_cache.py
│   │
│   ├── document_loader/
│   │   ├── loader.py
│   │   └── parser.py
│   │
│   ├── embeddings/
│   │   └── embedder.py
│   │
│   ├── rag/
│   │   ├── generator.py
│   │   ├── prompt.py
│   │   └── service.py
│   │
│   ├── schemas/
│   │   ├── request.py
│   │   └── response.py
│   │
│   ├── vectorstore/
│   │   └── database.py
│   │
│   ├── retrieval.py
│   ├── config.py
│   └── logger.py
│
├── data/
│   ├── database/
│   └── documents/
│
├── evaluation/
│   ├── benchmark.py
│   ├── dataset.json
│   ├── evaluate.py
│   ├── metrics.py
│   ├── results.csv
│   └── README.md
│
├── tests/
│
├── main.py
│
├── pyproject.toml
│
└── README.md
```

---

# Technology Stack

| Component | Technology |
|------------|------------|
| Backend | FastAPI |
| Vector Database | LanceDB |
| Embeddings | Sentence Transformers |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| LLM | Google Gemini |
| Evaluation | Python |
| Testing | Pytest |

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/cost-efficient-rag.git

cd cost-efficient-rag
```

Install dependencies

```bash
uv sync
```

or

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env`

```
GEMINI_API_KEY=your_api_key

GEMINI_MODEL=gemini-2.5-flash

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

---

# Running the Application

Start FastAPI

```bash
uv run uvicorn main:app --reload
```

Open

```
http://127.0.0.1:8000/docs
```

---

# Ingest Documents

Place documents inside

```
data/documents/
```

Run

```bash
uv run python -m app.ingestion
```

---

# Ask Questions

POST

```
/ask
```

Example

```json
{
    "question": "What is Artificial Intelligence?",
    "k": 3
}
```

Example Response

```json
{
    "answer": "Artificial Intelligence is a branch of computer science that focuses on building intelligent systems capable of learning.",
    "citations": [
        {
            "source": "sample.md",
            "chunk_number": 0
        }
    ],
    "retrieved_chunk_count": 1,
    "model_name": "gemini-2.5-flash",
    "token_usage": 224,
    "latency_ms": 950
}
```

---

# API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | /health | Health Check |
| POST | /ask | Ask Questions |
| POST | /upload | Upload Documents |
| GET | /documents | List Documents |
| GET | /stats | Database Statistics |

---

# Cost Optimization

The project minimizes LLM costs using several strategies.

## Query Cache

Previously answered questions are served directly from cache.

---

## Embedding Cache

Repeated embedding generation is avoided.

---

## Adaptive Retrieval

Simple queries retrieve fewer chunks.

```
Simple Query

↓

Top-2
```

Medium complexity

↓

Top-4

Complex

↓

Top-6

---

## Prompt Compression

Only highly relevant chunks are sent to the LLM.

---

## Token Tracking

Every response records

- model name
- token usage
- latency

---

# Evaluation

Implemented Metrics

- Precision@K
- Recall@K
- Hit Rate
- Mean Reciprocal Rank (MRR)

Benchmarking

- Retrieval Latency
- Generation Latency
- Total Latency
- Token Usage

Run

```bash
uv run python -m evaluation.evaluate
```

Benchmark

```bash
uv run python -m evaluation.benchmark
```

---

# Testing

Run all tests

```bash
uv run pytest -v
```

Example Output

```
13 passed
```

Covered Modules

- Embedder
- Vector Store
- Retriever
- Generator
- RAG Service
- FastAPI

---

# Example Workflow

```
Upload Documents

↓

Chunking

↓

Embedding

↓

LanceDB Storage

↓

User Question

↓

Embedding Query

↓

Semantic Search

↓

Prompt Builder

↓

Gemini

↓

Grounded Answer

↓

Citations
```

---

# Future Improvements

- Hybrid Retrieval (BM25 + Dense Retrieval)
- Cross-Encoder Re-ranking
- Multi-document summarization
- Streaming responses
- Authentication
- Conversation memory
- OCR support
- PDF image extraction

---

# Performance

The system records

- Retrieval latency
- Generation latency
- Total latency
- Token usage
- Cache hits

for every request.

---

# License

MIT License

---

# Author

**Your Name**

GitHub:

https://github.com/prerna-m01

LinkedIn:

www.linkedin.com/in/prernamishra01
