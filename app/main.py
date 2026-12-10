from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.services import (EmbeddingsService,
ChunkingService,VectorStoreService,
LLMService,RAGService,RerankerService,LoaderService)
from app.services.vision import VisionService
from app.routes import ask_router, document_router
from app.services.agent import AgentService
from app.routes.agent import agent_router

@asynccontextmanager
async def lifespan(app:FastAPI):
    loader = LoaderService()
    embeddings = EmbeddingsService()
    store = VectorStoreService(embeddings)
    await store.ensure_collection(vector_size=embeddings.get_dimension())
    chunker= ChunkingService(embeddings.get_tokenizer(),embeddings.get_max_tokens())
    reranker = RerankerService()
    llm = LLMService()
    vision = VisionService()

    # state -> place inside FastAPI application for store data or objects during its life
    app.state.rag =  RAGService(loader,chunker,store,reranker,llm,vision) # you can reach it in the endpoint
    app.state.agent = AgentService(app.state.rag)
    yield

app = FastAPI(title="doc-rag", version="0.8.0", lifespan=lifespan)
app.include_router(ask_router)
app.include_router(document_router)
app.include_router(agent_router)