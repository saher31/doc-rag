from sentence_transformers import CrossEncoder
from app.config import settings

class RerankerService:
    def __init__(self):
        self.model = CrossEncoder(settings.rerank_model)

    def rerank(self, query: str, results: list[dict], top_k: int= settings.top_k) -> list[dict]:
        if not results:
            return []
            
        texts = [r["text"] for r in results]
        ranked = self.model.rank(query=query, documents=texts, top_k=top_k)
         
        return [
            {**results[r["corpus_id"]], "score": float(r["score"])}
            for r in ranked
        ]

         
        