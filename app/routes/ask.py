from fastapi import APIRouter, Depends, HTTPException
from app.services import RAGService
from app.dependencies import get_rag
from app.schemas.ask import AskRequest, AskResponse

ask_router = APIRouter(prefix="/ask", tags=["ask"])

@ask_router.post("/", response_model=AskResponse)
async def ask(body: AskRequest, rag: RAGService = Depends(get_rag)):
    return await rag.ask(body.question)
 