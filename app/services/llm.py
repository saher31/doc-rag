from anthropic import AsyncAnthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.config import settings
from app.prompts import SYSTEM_PROMPT , USER_TAMPLETE


class LLMService:
    def __init__(self):
        self.llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=1000,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system",SYSTEM_PROMPT),
            ("human",USER_TAMPLETE)
        ])
        self.chain = self.prompt | self.llm |  StrOutputParser()

    async def answer(self,question:str , contexts:list[dict]) ->str:
        return await self.chain.ainvoke({"context":self._format_context(contexts),"question":question}) 
 
    # from search function 
    def _format_context(self,contexts:list[dict]) -> str:
        parts=[]
        for i , c in enumerate(contexts,start=1):
            page = f", page {c['page']}" if c.get("page") else "" # txt files have no page
            parts.append(f"[{i}] (source: {c['source']}{page})\n{c['text']}")
        return "\n\n".join(parts)  