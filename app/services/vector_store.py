from qdrant_client import QdrantClient, models ,AsyncQdrantClient
from app import settings
from uuid import uuid4

class VectorStoreService:
    def __init__(self):
        self.client = AsyncQdrantClient(url = settings.qdrant_url)
    
    async def  ensure_collection(self,vector_size:int):
        if not await self.client.collection_exists(settings.collection_name):
             await self.client.create_collection(
                collection_name=settings.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size, # embeddings.get_dimension()
                    distance=models.Distance.COSINE,
                ),
            )
    
    async def add_chunks(self, chunks:list[str],vectors:list[list[float]],source:str)->None:
        points = [

             models.PointStruct(
               id = str(uuid4()), # int or str(uuid) 
               vector=vector,
               payload={
                   "text": chunk,
                   "source": source,
               }
            )

           for chunk , vector in zip(chunks,vectors)
        ] 
        await self.client.upsert(collection_name=settings.collection_name, points=points)

    async def search(self, query_vector: list[float], top_k: int = settings.top_k) -> list[dict]:
        results = await self.client.query_points(
            collection_name=settings.collection_name,
            query=query_vector,
            limit=top_k,
        )  
        return [{
           "text": point.payload["text"],
           "source": point.payload["source"],
           "score": point.score,
        }  
        for point in results.points]

        
    async def delete_source(self, source: str) -> None:
        await self.client.delete(
            collection_name=settings.collection_name, 
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source)
                        )
                    ]
                )
            )
        )


    
