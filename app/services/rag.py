from app.services import LLMService, VectorStoreService, ChunkingService, RerankerService
from app.config import settings 
from fastapi.concurrency import run_in_threadpool # blocking calls  on CPU-bound tasks) in a separate thread pool so they don't block the uvicorn event loop   
from app.services.loaders import LoaderService
from app.services.vision import VisionService
from langchain_core.documents import Document
import asyncio
   
class RAGService:
    def __init__(self,loader:LoaderService,chunker:ChunkingService,store:VectorStoreService, reranker: RerankerService,llm:LLMService, vision:VisionService):
        self.loader = loader
        self.chunker = chunker
        self.store = store
        self.reranker = reranker
        self.llm = llm
        self.vision = vision


    # adding and save documents
    async def ingest(self, filename: str, content: bytes) -> int:
        pages = await run_in_threadpool(self.loader.load, filename, content)  # bytes → list[Document]
        if settings.describe_images:
            images = await run_in_threadpool(self.loader.extract_images, filename, content)
            pages += await self._describe_images(filename, images)
        docs = self.chunker.split(pages)
        if not docs:
            return 0
        await self.store.delete_source(source=filename)                      # امسح النسخة القديمة
        await self.store.add_documents(docs)
        return len(docs)

    # each image description becomes a Document with the same source and page as the image
    async def _describe_images(self, filename: str, images: list[dict]) -> list[Document]:
        semaphore = asyncio.Semaphore(5)   
        
        async def describe_one(img: dict) -> Document:
            async with semaphore:
                description = await self.vision.describe(img["data"], img["media_type"])
            return Document(
                page_content=description,
                metadata={"source": filename, "page": img["page"], "type": "image"},
            )
        return await asyncio.gather(*(describe_one(img) for img in images))

    # for retrive information
    async def retrieve(self, query : str) -> list[dict]:
        candidates = await self.store.search(query, top_k=settings.rerank_candidates)
        context = await run_in_threadpool(self.reranker.rerank, query, candidates, settings.top_k)

        if not context or context[0]["score"] < settings.min_rerank_score:
            return []
        return context    
        
    @staticmethod
    def to_sources(context: list[dict]) -> list[dict]:
        return [
        {"source": chunk["source"], "page": chunk["page"], "score": chunk["score"]}
        for chunk in context
                ]
        
    async def ask(self, question: str) -> dict:
        context = await self.retrieve(question)
        if not context:
            return {"answer": "I don't have this information", "sources": []}

        response = await self.llm.answer(question, context)
        return {"answer": response, "sources": self.to_sources(context)}