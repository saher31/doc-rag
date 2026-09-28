from app.services import LLMService, VectorStoreService, EmbeddingsService, ChunkingService
from app.config import settings 
from fastapi.concurrency import run_in_threadpool # blocking calls  on CPU-bound tasks) in a separate thread pool so they don't block the uvicorn event loop         

class RAGService:
    def __init__(self,chunker:ChunkingService,embeddings:EmbeddingsService,store:VectorStoreService,llm:LLMService):
        self.chunker = chunker
        self.embeddings = embeddings
        self.store = store
        self.llm = llm

    # adding and save documents
    async def ingest(self,text: str, source: str) -> int:
        await self.store.delete_source(source=source)
        chunks = self.chunker.split(text=text) 
        if not chunks:
            return 0
        # run blocking func(use you cpu not o/i) in threadpool so event loop not blocked    
        vectors = await run_in_threadpool(self.embeddings.embed_documents, chunks)
        await self.store.add_chunks(chunks=chunks,vectors=vectors,source=source)
        return len(chunks) 

    # for retrive information
    async def ask(self,question:str) -> dict:
        vector = await run_in_threadpool(self.embeddings.embed_query,question)
        context = await self.store.search(vector,top_k=settings.top_k)
        # [0] -> because it the best score
        if not context or context[0]["score"]<settings.min_score:
            return {"answer": "I don't have this information", "sources": []}
        response = await self.llm.answer(question,context)
        return {
            "answer": response,
            "sources":[
                 {
                    'source':chunk['source'],
                    "score": chunk["score"]
                 }
                for chunk in context
            ]
        } 