from fastapi import Request
from  app.services import RAGService
from app.services.agent import AgentService

def get_rag(request: Request) -> RAGService:
    return request.app.state.rag
 
def get_agent(request: Request) -> AgentService:
    return request.app.state.agent