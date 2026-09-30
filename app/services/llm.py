from anthropic import AsyncAnthropic
from app.config import settings
from app.prompts import SYSTEM_PROMPT , USER_TAMPLETE

class LLMService:
    def __init__(self):
        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    async def answer(self,question:str , contexts:list[dict]) ->str:
        formatted_contexts = self._format_context(contexts)
        response = await self.client.messages.create(  # aysnc with await
            model=settings.llm_model,
            max_tokens=500,
            system=SYSTEM_PROMPT, 
            messages=[ 
                {"role": "user", "content": USER_TAMPLETE.format(context=formatted_contexts, question=question)}
            ]
        ) 
        return "".join(block.text for block in response.content if block.type == "text")
    # from search function 
    def _format_context(self,contexts:list[dict]) -> str:
        parts=[]
        for i , c in enumerate(contexts,start=1):
            parts.append(f"[{i}] (source: {c['source']})\n{c['text']}")
        return "\n\n".join(parts)    