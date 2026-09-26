from qdrant_client import QdrantClient, models 
from app import settings
from uuid import uuid4

class VectorStoreService:
    def __init__(self):
        self.client = QdrantClient(url = settings.qdrant_url)
    
    def  ensure_collection(self,vector_size:int):
        if not self.client.collection_exists(settings.collection_name):
             self.client.create_collection(
                collection_name=settings.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
    
    def add_chunks(self, chunks:list[str],vectors:list[list[float]],source:str)->None:
        points = [

             models.PointStruct(
               id = str(uuid4()),
               vector=vector,
               payload={
                   "text": chunk,
                   "source": source,
               }
            )

           for chunk , vector in zip(chunks,vectors)
        ] 
        self.client.upsert(collection_name=settings.collection_name, points=points)

    def search(self, query_vector: list[float], top_k: int = settings.top_k) -> list[dict]:
        results = self.client.query_points(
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

        
         