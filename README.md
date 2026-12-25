# Cost-Efficient RAG System

**A question-answering API over your own documents that sends fewer tokens to the LLM.** It retrieves only as much text as a question needs, trims it before the call, and never pays twice for the same answer.

Built with FastAPI, LanceDB, Sentence Transformers and Google Gemini.

## Results

Prompt size and retrieval quality on 26 answerable and 4 off-topic questions over four technical documents:

| Setting | Answer text reached the prompt | Avg. chunks | Avg. prompt tokens | Off-topic questions rejected |
|---|---|---|---|---|
| Fixed top-6 | 24 / 26 | 4.8 | 795 | 4 / 4 |
| Fixed top-3 | 22 / 26 | 2.8 | 551 | 4 / 4 |
| Adaptive | 23 / 26 | 2.9 | 565 | 4 / 4 |
| **Adaptive + compression** (default) | 22 / 26 | 2.2 | **475** | 4 / 4 |

The default sends **40% fewer prompt tokens than top-6**, at the cost of 2 of 26 answers, and 14% fewer than top-3 with the same number of answers found. Off-topic questions and repeated questions cost nothing, because Gemini is not called.

Reproduce it without an API key: `uv run python -m evaluation.evaluate`

<details>
<summary>How it is measured, and its limits</summary>

- Each question has an evidence phrase copied from the source document. It counts as found when a retrieved chunk contains that phrase.
- This measures retrieval, not the wording or correctness of Gemini's final answer.
- Tokens are counted with the embedding model's tokenizer. Gemini's own counts will differ somewhat.
- The set is small, and the questions were written for this project. Treat the results as a comparison between settings, not a general benchmark.
- The documents in `evaluation/corpus` are a snapshot from [Strategix AI](https://github.com/prerna-m01/Strategix-AI).

</details>

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{In query cache?}
    C -- yes --> A[Answer + citations]
    C -- no --> K[Choose k: 2, 4 or 6]
    K --> R[LanceDB vector search]
    R --> T{Anything relevant?}
    T -- no --> N[No relevant context found]
    T -- yes --> P[Compress chunks]
    P --> G[Gemini]
    G --> A
```

| Step | What it does | Code |
|---|---|---|
| **Query cache** | Returns a repeated question's answer from memory. Failed calls are never cached, and changing the documents clears it. | `app/cache/query_cache.py` |
| **Adaptive retrieval** | Picks 2, 4 or 6 chunks from the wording of the question, using rules rather than an extra model call. | `app/optimization/adaptive_retrieval.py` |
| **Relevance threshold** | Ignores distant matches. If nothing is left, it answers without calling Gemini. | `app/retrieval/retriever.py` |
| **Prompt compression** | Drops chunks much weaker than the best match, and removes the text that neighbouring chunks repeat. | `app/optimization/prompt_optimizer.py` |
| **Grounded prompt** | Tells Gemini to answer only from the retrieved text, and returns citations. | `app/rag/prompt.py` |

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/prerna-m01/Cost-Efficient-RAG-System.git
cd Cost-Efficient-RAG-System
uv sync
```

Create a `.env` file:

```
GEMINI_API_KEY=your_api_key
```

Load the sample documents from `data/docs`, then start the API:

```bash
uv run python -m app.ingestion.ingest
uv run uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs to try it. The embedding model is downloaded on first use.

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/ask` | Ask a question. Optional: `k` (fixed number of chunks) and `source` (search one document). |
| POST | `/upload` | Add a PDF, HTML or Markdown document |
| GET | `/documents` | List documents |
| DELETE | `/documents/{filename}` | Remove a document from the index |
| GET | `/stats` | Index statistics |
| GET | `/health` | Health check |

```json
POST /ask
{ "question": "Where did pizza originate?" }
```

The response contains `answer`, `citations`, `retrieved_chunk_count`, `model_name`, `token_usage` and `latency_ms`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | required | Gemini access |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model that writes answers |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 500, 100 | Chunking, in characters |
| `RETRIEVAL_DISTANCE_THRESHOLD` | 0.80 | Matches further than this are ignored |
| `COMPRESSION_MARGIN` | 0.15 | How much weaker than the best match a chunk may be |

## Tests

```bash
uv run pytest -q
```

The tests use a fake embedding model and a fake Gemini, so they need no API key or network access.

## Limitations

- The caches live in memory: they reset on restart and are not shared between processes.
- There is no authentication or rate limiting, so don't expose the API publicly as it is.
- Chunks are cut by character count, which can split a sentence across two chunks.
- Deleting a document removes it from the index but leaves the file in `data/docs`, so the next upload indexes it again.

## Author

**Prerna Mishra** · [GitHub](https://github.com/prerna-m01) · [LinkedIn](https://linkedin.com/in/prernamishra01)

Licensed under the [MIT License](LICENSE).
