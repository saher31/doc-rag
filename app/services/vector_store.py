from qdrant_client import QdrantClient, models ,AsyncQdrantClient
from app import settings
from uuid import uuid4
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore,FastEmbedSparse,RetrievalMode

class VectorStoreService:
    def __init__(self,embeddings):
        self.client = AsyncQdrantClient(url = settings.qdrant_url) # for create, delete
        self.sync_client = QdrantClient(url=settings.qdrant_url)   # langchain
        self.embeddings = embeddings
        self.sparse_embedder = FastEmbedSparse(model_name= "Qdrant/bm25")
        self.store = None # we make it after insure the collection exist


    async def  ensure_collection(self,vector_size:int):
        if not await self.client.collection_exists(settings.collection_name):
             await self.client.create_collection(
                collection_name=settings.collection_name,
                vectors_config={
                    "dense":models.VectorParams(
                    size=vector_size, # embeddings.get_dimension()
                    distance=models.Distance.COSINE,
                ),},
                sparse_vectors_config={
                    "sparse":models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                }

            )
        self.store=QdrantVectorStore(
            client=self.sync_client,
            collection_name=settings.collection_name,
            embedding=self.embeddings,
            # sparse vector
            sparse_embedding=self.sparse_embedder,
            # Hybrid search mode
            retrieval_mode=RetrievalMode(settings.search_mode),
            vector_name="dense",     
            sparse_vector_name="sparse",   
            )   
    
    async def add_documents(self,  docs: list[Document])->None:
        ids = [str(uuid4()) for _ in docs]
        await self.store.aadd_documents(docs, ids=ids)

    async def search(self, query: str, top_k: int = settings.top_k) -> list[dict]:
        results = await self.store.asimilarity_search_with_score(query=query, k=top_k) # return list[(Document,score)]
        return [{
           "text": doc.page_content,
           "source": doc.metadata["source"],
           "page": doc.metadata.get("page"),
           "score": score,
        }  
            for doc, score in results]

        
    async def delete_source(self, source: str) -> None:
        await self.client.delete(
            collection_name=settings.collection_name, 
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.source", # langchain store it inside payload -> metadata -> source
                            match=models.MatchValue(value=source)
                        )
                    ]
                )
            )
        )


    
