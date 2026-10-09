# doc-rag

A Retrieval-Augmented Generation (RAG) API that answers questions from your own documents. Upload a text file, ask a question, and get an answer grounded only in that file, with numbered citations back to the source passages.

Originally built from scratch (v0.1.0) to keep every step visible, then refactored to LangChain (v0.2.0) with the same API.

## How it works

**Ingestion** (`POST /documents`)

```
file → read text → chunk (token-based) → embed → store in Qdrant
```

**Question answering** (`POST /ask`)

```
question → embed → vector search in Qdrant
         → if best score < threshold: return "not found" (no LLM call)
         → else: numbered context + question → Claude → answer with citations
```

## Features

- **Token-based chunking** with two strategies: `recursive` (splits on paragraphs, then sentences, then falls back to fixed windows) and `fixed` (sliding window with overlap). Chunk size is validated against the embedding model's maximum sequence length at startup.
- **Multilingual embeddings** (`intfloat/multilingual-e5-small`) with the required `query:` / `passage:` prefixes, so Arabic and English documents both work.
- **Grounded answers**: the system prompt restricts Claude to the retrieved context, asks it to cite sources as `[1]`, `[2]`, and to answer in the language of the question.
- **Relevance threshold**: if the best match scores below `MIN_SCORE`, the API returns "not found" without calling the LLM, which avoids cost and hallucination on out-of-scope questions.
- **Re-upload safe**: uploading a file with the same name replaces its previous chunks instead of duplicating them.
- **Non-blocking server**: the LLM call is fully async, and CPU-bound embedding work runs in a threadpool so it does not block the event loop.

## Tech stack

- FastAPI, Pydantic, pydantic-settings
- Qdrant (vector database)
- sentence-transformers (embeddings)
- Anthropic SDK (Claude)
- uv (package management)

## Project structure

```
doc-rag/
├── app/
│   ├── main.py              # FastAPI app and lifespan (loads models once)
│   ├── config.py            # Settings loaded from .env
│   ├── prompts.py           # System prompt and user template
│   ├── dependencies.py      # FastAPI dependencies
│   ├── routes/
│   │   ├── documents.py     # POST /documents
│   │   └── ask.py           # POST /ask
│   ├── schemas/
│   │   ├── ask.py
│   │   └── documents.py
│   └── services/
│       ├── embeddings.py    # Embedding model wrapper
│       ├── chunking.py      # Token-based chunking strategies
│       ├── vector_store.py  # Qdrant operations
│       ├── llm.py           # Claude client and context formatting
│       └── rag.py           # Orchestrates ingest and ask
├── .env.example
└── pyproject.toml
```

Services contain the logic and know nothing about HTTP. Routes only validate input, call services, and shape output. This separation means the internals (for example, swapping to LangChain) can change without touching the API layer.

## Getting started

### 1. Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment

```bash
cp .env.example .env
```

Then set your `ANTHROPIC_API_KEY` in `.env`.

### 4. Run the server

```bash
uv run uvicorn app.main:app --reload
```

Interactive docs are available at `http://localhost:8000/docs`.

## API usage

### Upload a document

```bash
curl -X POST http://localhost:8000/documents/ \
  -F "file=@article.txt"
```

```json
{ "source": "article.txt", "chunks": 5 }
```

Only UTF-8 `.txt` files are accepted for now.

### Ask a question

```bash
curl -X POST http://localhost:8000/ask/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What sources should I use for a Wikipedia article?"}'
```

```json
{
  "answer": "You should use high-quality, published sources [1] ...",
  "sources": [
    { "source": "article.txt", "score": 0.906 }
  ]
}
```

A question outside the scope of the uploaded documents:

```json
{ "answer": "I don't have this information", "sources": [] }
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Claude API key |
| `QDRANT_URL` | required | Qdrant server URL |
| `COLLECTION_NAME` | required | Qdrant collection name |
| `EMBEDDING_MODEL` | required | sentence-transformers model name |
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Claude model used for answers |
| `CHUNKING_STRATEGY` | `recursive` | `recursive` or `fixed` |
| `CHUNK_SIZE` | `200` | Max tokens per chunk |
| `CHUNK_OVERLAP` | `20` | Overlapping tokens between fixed chunks |
| `TOP_K` | `3` | Number of chunks retrieved per question |
| `MIN_SCORE` | `0.80` | Minimum similarity to call the LLM |

`CHUNK_SIZE` and `MIN_SCORE` are provisional values chosen from manual tests. With e5 models, cosine scores cluster high (unrelated text can still score around 0.7), so the threshold must be calibrated per model. Both will be tuned with a proper retrieval evaluation set.

Changing `CHUNK_SIZE`, `CHUNKING_STRATEGY`, or `EMBEDDING_MODEL` requires re-uploading documents. Changing `MIN_SCORE` or `TOP_K` does not.

## Roadmap

- [x] LangChain implementation of the services (same API)
- [ ] Hybrid search (dense + BM25) and cross-encoder reranking
- [ ] PDF and DOCX loaders
- [ ] Multimodal support: describe images in PDFs and index the descriptions
- [ ] Async Qdrant client
- [ ] Retrieval evaluation set to tune chunk size and threshold
- [ ] Return cited passage text alongside each source