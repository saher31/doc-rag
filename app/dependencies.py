from fastapi import Request
from  app.services import RAGService

def get_rag(request: Request) -> RAGService:
    return request.app.state.rag
 