from app.services import LLMService, VectorStoreService, ChunkingService, RerankerService
from app.config import settings 
from fastapi.concurrency import run_in_threadpool # blocking calls  on CPU-bound tasks) in a separate thread pool so they don't block the uvicorn event loop   
from app.services.loaders import LoaderService
   
class RAGService:
    def __init__(self,loader:LoaderService,chunker:ChunkingService,store:VectorStoreService, reranker: RerankerService,llm:LLMService):
        self.loader = loader
        self.chunker = chunker
        self.store = store
        self.reranker = reranker
        self.llm = llm


    # adding and save documents
    async def ingest(self, filename: str, content: bytes) -> int:
         pages = await run_in_threadpool(self.loader.load, filename, content)  # bytes → list[Document]
         docs = self.chunker.split(pages) 
         if not docs:
            return 0
         await self.store.delete_source(source=filename)                      # امسح النسخة القديمة
         await self.store.add_documents(docs)
         return len(docs)    
    
    # for retrive information
    async def ask(self,question:str) -> dict:
        candidates = await self.store.search(question, top_k=settings.rerank_candidates)
        
        context = await run_in_threadpool(self.reranker.rerank, question, candidates, settings.top_k)

        # [0] -> because it the best score 
        if not context or context[0]["score"]<settings.min_rerank_score:
            return {"answer": "I don't have this information", "sources": []}
        response = await self.llm.answer(question,context)
        return {
            "answer": response,
            "sources":[
                 {
                    'source':chunk['source'],
                    "page": chunk["page"],
                    "score": chunk["score"]
                 }
                for chunk in context
            ]
        } 