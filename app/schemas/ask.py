from pydantic import BaseModel, Field ,ConfigDict

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    model_config = ConfigDict(
       str_strip_whitespace=True
    )

class Source(BaseModel):
    score: float
    page: int | None = None 
    source: str

class AskResponse(BaseModel):
    answer:str
    sources:list[Source] 

class AgentResponse(AskResponse):
    queries: list[str] = []