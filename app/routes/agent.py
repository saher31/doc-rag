from fastapi import APIRouter, Depends
from app.services.agent import AgentService
from app.dependencies import get_agent
from app.schemas.ask import AskRequest, AgentResponse

agent_router = APIRouter(prefix="/agent", tags=["agent"])

@agent_router.post("/", response_model=AgentResponse)
async def ask_agent(body: AskRequest, agent: AgentService = Depends(get_agent)):
    return await agent.ask(body.question)