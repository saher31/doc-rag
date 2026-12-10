# doc-rag

A Retrieval-Augmented Generation (RAG) API that answers questions from your own documents. Upload a text or PDF file, ask a question, and get an answer grounded only in that file, with citations back to the source pages. Questions can go through a fixed RAG pipeline (`/ask`) or through an agent that decides how to search (`/agent`).

Originally built from scratch (v0.1.0) to keep every step visible, then refactored to LangChain (v0.2.0) with the same API.

## How it works

**Ingestion** (`POST /documents`)

```
file (.txt / .pdf) → load pages (+ describe PDF images with Claude) → chunk (token-based) → embed → store in Qdrant
```

**Question answering** (`POST /ask`)

```
question → hybrid search in Qdrant (dense + BM25) → rerank with a cross-encoder
         → if best score < threshold: return "not found" (no LLM call)
         → else: numbered context + question → Claude → answer with citations
```

**Agent** (`POST /agent`)

```
question → Claude decides what to search → search tool (same retrieval as /ask, in the question's language and in English)
         → Claude reads the results, searches again with different words if needed
         → answer from the results only, or "not found"
```

## Features

- **Token-based chunking** with two strategies: `recursive` (splits on paragraphs, then sentences, then falls back to fixed windows) and `fixed` (sliding window with overlap). Chunk size is validated against the embedding model's maximum sequence length at startup.
- **Multilingual embeddings** (`intfloat/multilingual-e5-small`) with the required `query:` / `passage:` prefixes, so Arabic and English documents both work.
- **Hybrid search and reranking**: dense vectors and BM25 are fused with RRF, then a multilingual cross-encoder reranks the candidates and keeps the best `TOP_K`.
- **Relevance threshold**: if the best reranked chunk scores below `MIN_RERANK_SCORE`, the API returns "not found" without calling the LLM, which avoids cost and hallucination on out-of-scope questions.
- **Grounded answers**: the system prompt restricts Claude to the retrieved context, asks it to cite sources as `[1]`, `[2]`, and to answer in the language of the question.
- **PDF support**: PDFs are read page by page, and every chunk keeps its page number, so sources point to the exact page (e.g. `"page": 35`).
- **Image understanding**: images inside PDFs (screenshots, diagrams) are described by Claude vision and indexed with the same page number as the text, so questions about content that only appears in an image can still be answered. Small images (icons, lines) are skipped, and up to 5 images are described in parallel.
- **Agentic RAG**: on `/agent`, Claude uses retrieval as a tool. It always searches before answering, can search again with different words, and stops after `AGENT_MAX_STEPS`. The response lists every query it searched with.
- **Cross-language search**: the agent's search tool takes the query in the question's language and in English, runs both, and keeps the best results, so an Arabic question can find an answer in an English document and the other way around.
- **Re-upload safe**: uploading a file with the same name replaces its previous chunks instead of duplicating them.
- **Non-blocking server**: LLM calls are fully async, and CPU-bound work (PDF parsing, embedding, reranking) runs in a threadpool so it does not block the event loop.

## Tech stack

- FastAPI, Pydantic, pydantic-settings
- LangChain (chat models, text splitters, vector store, tools)
- Qdrant (vector database) with FastEmbed BM25 for sparse vectors
- sentence-transformers (embeddings and cross-encoder reranker)
- Anthropic Claude (answers, agent, and image descriptions)
- pypdf (PDF text and images)
- uv (package management)

## Project structure

```
doc-rag/
├── app/
│   ├── main.py              # FastAPI app and lifespan (loads models once)
│   ├── config.py            # Settings loaded from .env
│   ├── prompts.py           # System, agent, and vision prompts
│   ├── dependencies.py      # FastAPI dependencies
│   ├── routes/
│   │   ├── documents.py     # POST /documents
│   │   ├── ask.py           # POST /ask
│   │   └── agent.py         # POST /agent
│   ├── schemas/
│   │   ├── ask.py
│   │   └── documents.py
│   └── services/
│       ├── loaders.py       # Turns uploaded .txt/.pdf files into page Documents
│       ├── vision.py        # Describes PDF images with Claude vision
│       ├── embeddings.py    # Embedding model wrapper
│       ├── chunking.py      # Token-based chunking strategies
│       ├── vector_store.py  # Qdrant operations and hybrid search
│       ├── reranker.py      # Cross-encoder reranking
│       ├── llm.py           # Claude client and context formatting
│       ├── rag.py           # Orchestrates ingest, retrieve, and ask
│       └── agent.py         # Agent loop with the search tool
├── evals/                   # Retrieval and answer evaluation scripts and the eval set
├── samples/                 # Example documents to try the API
├── tests/
├── .env.example
└── pyproject.toml
```

Services contain the logic and know nothing about HTTP. Routes only validate input, call services, and shape output. This separation means the internals (for example, swapping to LangChain, or adding the agent on top of the same retrieval) can change without touching the API layer.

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
  -d '{"question": "What does the tail command do?"}'
```

```json
{
  "answer": "The `tail` command is used to display the last ten lines of a file [1].\n\nThe basic syntax is:\n```\ntail <file name>\n```\n\nYou can also use the `-n` option to display a specified number of lines:\n```\ntail –n <file name>\n```",
  "sources": [
    {
      "source": "OS Lab2.pdf",
      "page": 35,
      "score": 0.96
    },
    {
      "source": "OS Lab2.pdf",
      "page": 34,
      "score": -2.48
    },
    {
      "source": "OS Lab2.pdf",
      "page": 3,
      "score": -3.95
    }
  ]
}
```

A question outside the scope of the uploaded documents:

```json
{ "answer": "I don't have this information", "sources": [] }
```

### Ask the agent

```bash
curl -X POST http://localhost:8000/agent/ \
  -H "Content-Type: application/json" \
  -d '{"question": "إزاي أشوف آخر سطور في ملف؟"}'
```

```json
{
  "answer": "لعرض آخر سطور في ملف، تستخدم أمر **tail** في Linux:\n\n**الاستخدام الأساسي:**\n```bash\ntail <file name>\n```\n\nهذا الأمر يعرض آخر 10 سطور من الملف بشكل افتراضي.\n\n**لتحديد عدد السطور:**\n```bash\ntail -n <number> <file name>\n```\n\nعلى سبيل المثال، لعرض آخر 3 سطور فقط:\n```bash\ntail -n 3 newcreate.txt\n```",
  "sources": [
    {
      "source": "OS Lab2.pdf",
      "page": 35,
      "score": 3.0
    },
    {
      "source": "OS Lab2.pdf",
      "page": 35,
      "score": 1.34
    },
    {
      "source": "OS Lab2.pdf",
      "page": 35,
      "score": 0.88
    }
  ],
  "queries": [
    "last lines in file",
    "آخر سطور في الملف"
  ]
}
```

`queries` shows every search the agent ran, which makes it easy to see how it rewrote the question.

## Evaluation

The eval set has 25 English questions on `OS Lab2.pdf` (an operating systems lab): 20 with an answer in the document, each labeled with its page, and 5 with no answer in the document. Run from the project folder:

```bash
uv run python -m evals.retrieval_eval   # local models only, no API cost
uv run python -m evals.answer_eval      # calls Claude, costs a few cents
```

### Retrieval (page-level, no LLM)

| Metric | Value |
|---|---|
| Hit@3 | 0.95 |
| MRR@3 | 0.84 |

Threshold sweep on the best reranker score:

| `MIN_RERANK_SCORE` | Answered (20 with an answer) | Refused (5 with no answer) |
|---|---|---|
| 0.0 (old) | 11/20 | 5/5 |
| -3.0 | 15/20 | 5/5 |
| **-3.5** | **18/20** | **5/5** |
| -4.0 | 19/20 | 2/5 |

`-3.5` answers the most questions while still refusing every question with no answer, so it is the default.

### Answers (Faithfulness by Ragas, judge: Claude Haiku 5.5)

| Endpoint | Before | After | Refused correctly (5) |
|----------|--------|-------|-----------------------|
| /ask     | 0.76   | 0.92  | 5/5                   |
| /agent   | 0.73   | 0.97  | 5/5                   |

/ask fix: stricter system prompt.
/agent fix: the same rule placed inside every search result, where Claude reads it while answering.

The answer eval uses 15 of the 25 questions (10 with an answer and the 5 with none) to keep runs cheap. These numbers come from one small, single-document, English-only set, so they show the direction of each change rather than general accuracy.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Claude API key |
| `QDRANT_URL` | required | Qdrant server URL |
| `COLLECTION_NAME` | required | Qdrant collection name |
| `EMBEDDING_MODEL` | required | sentence-transformers model name |
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Claude model used for answers and the agent |
| `CHUNKING_STRATEGY` | `recursive` | `recursive` or `fixed` |
| `CHUNK_SIZE` | `200` | Max tokens per chunk |
| `CHUNK_OVERLAP` | `20` | Overlapping tokens between fixed chunks |
| `TOP_K` | `3` | Number of top reranked chunks passed to LLM |
| `SEARCH_MODE` | `hybrid` | `dense` or `hybrid` (dense + BM25 via RRF) |
| `RERANK_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder model for two-stage retrieval |
| `RERANK_CANDIDATES` | `10` | Number of candidate chunks retrieved before reranking |
| `MIN_RERANK_SCORE` | `-3.5` | Minimum cross-encoder logit score to call LLM (chosen with the retrieval eval) |
| `DESCRIBE_IMAGES` | `true` | Describe PDF images with Claude during upload |
| `VISION_MODEL` | `claude-haiku-4-5-20251001` | Claude model used to describe images |
| `MIN_IMAGE_BYTES` | `5000` | Images smaller than this are skipped (icons, lines) |
| `AGENT_MAX_STEPS` | `5` | Maximum search rounds the agent can run before it must answer |

`MIN_RERANK_SCORE` was chosen with the retrieval eval (see [Evaluation](#evaluation)). `CHUNK_SIZE` is still a provisional value from manual tests. Cross-encoder scores are raw logits, so the threshold can be negative.

Changing `CHUNK_SIZE`, `CHUNKING_STRATEGY`, `EMBEDDING_MODEL`, `DESCRIBE_IMAGES`, `VISION_MODEL`, or `MIN_IMAGE_BYTES` requires re-uploading documents. Changing `MIN_RERANK_SCORE`, `RERANK_CANDIDATES`, `TOP_K`, or `AGENT_MAX_STEPS` does not.

## Versions

| Version | What it added |
|---|---|
| v0.1.0 | RAG pipeline built from scratch: chunking, embeddings, Qdrant, Claude |
| v0.2.0 | Services refactored to LangChain with the same API |
| v0.3.0 | Hybrid search (dense + BM25 with RRF) |
| v0.4.0 | Cross-encoder reranking, relevance threshold on the reranker score |
| v0.5.0 | PDF loader with page numbers in sources |
| v0.6.0 | Image descriptions with Claude vision |
| v0.7.0 | Agentic RAG with cross-language search |
| v0.8.0 | Retrieval and answer evals, threshold tuned to -3.5, stricter prompts against added facts |
