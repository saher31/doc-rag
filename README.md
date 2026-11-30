# doc-rag

A Retrieval-Augmented Generation (RAG) API that answers questions from your own documents. Upload a text or PDF file, ask a question, and get an answer grounded only in that file, with numbered citations back to the source passages.

Originally built from scratch (v0.1.0) to keep every step visible, then refactored to LangChain (v0.2.0) with the same API.

## How it works

**Ingestion** (`POST /documents`)

```
file (.txt / .pdf) → load pages (+ describe PDF images with Claude) → chunk (token-based) → embed → store in Qdrant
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
- **PDF support**: PDFs are read page by page, and every chunk keeps its page number, so sources point to the exact page (e.g. `"page": 35`).
- **Image understanding**: images inside PDFs (screenshots, diagrams) are described by Claude vision and indexed with the same page number as the text, so questions about content that only appears in an image can still be answered. Small images (icons, lines) are skipped, and up to 5 images are described in parallel.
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
│       ├── loaders.py       # Turns uploaded .txt/.pdf files into page Documents
│       ├── vision.py        # Describes PDF images with Claude vision
│       ├── embeddings.py    # Embedding model wrapper
│       ├── chunking.py      # Token-based chunking strategies
│       ├── vector_store.py  # Qdrant operations
│       ├── llm.py           # Claude client and context formatting
│       └── rag.py           # Orchestrates ingest and ask
├── samples/                 # Example documents to try the API
├── tests/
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
  -F "file=@samples/article.txt"
```

```json
{ "source": "article.txt", "chunks": 5 }
```

Accepted files: `.txt` (UTF-8) and `.pdf`.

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
    { "source": "article.pdf", "page": 35, "score": 0.906 }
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
| `TOP_K` | `3` | Number of top reranked chunks passed to LLM |
| `SEARCH_MODE` | `hybrid` | `dense` or `hybrid` (dense + BM25 via RRF) |
| `RERANK_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder model for two-stage retrieval |
| `RERANK_CANDIDATES` | `10` | Number of candidate chunks retrieved before reranking |
| `MIN_RERANK_SCORE` | `0.0` | Minimum cross-encoder logit score to call LLM |
| `DESCRIBE_IMAGES` | `true` | Describe PDF images with Claude during upload |
| `VISION_MODEL` | `claude-haiku-4-5-20251001` | Claude model used to describe images |
| `MIN_IMAGE_BYTES` | `5000` | Images smaller than this are skipped (icons, lines) |

`CHUNK_SIZE` and `MIN_RERANK_SCORE` are provisional values chosen from manual tests. Cross-encoder scores are raw logits where values above `0.0` indicate positive relevance (sigmoid probability > 0.5).

Changing `CHUNK_SIZE`, `CHUNKING_STRATEGY`, `EMBEDDING_MODEL`, `DESCRIBE_IMAGES`, `VISION_MODEL`, or `MIN_IMAGE_BYTES` requires re-uploading documents. Changing `MIN_RERANK_SCORE`, `RERANK_CANDIDATES`, or `TOP_K` does not.

## Roadmap

- [x] LangChain implementation of the services (same API)
- [x] Hybrid search (dense + BM25) and cross-encoder reranking
- [x] PDF loader with page numbers
- [x] Multimodal support: describe images in PDFs and index the descriptions
- [ ] DOCX loader
- [ ] Agentic RAG: the model decides when to search and rewrites weak queries
- [ ] "Not found" message in the language of the question
- [ ] Async Qdrant client
- [ ] Retrieval evaluation set to tune chunk size and thresholds
- [ ] Return cited passage text alongside each source
