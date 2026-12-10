from typing import Annotated
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import Field

from app.config import settings
from app.prompts import AGENT_PROMPT
from app.services.rag import RAGService


class AgentService:
    def __init__(self, rag: RAGService):
        self.rag = rag
        self.llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
        )

    async def ask(self, question: str) -> dict:
        found = []     # every chunk the tool returned -> for the sources
        seen = set()   # (source, page, text) of chunks already in found
        queries = []   # every query Claude searched with

        @tool
        async def search_documents(
            query: Annotated[str, Field(description="Search keywords in the language of the question.")],
            english_query: Annotated[str, Field(description="The same keywords translated to English.")],
        ) -> str:
            """Search the user's uploaded documents. Always use it before answering a question."""
            context = []
            for q in {query, english_query}:  # a set: if both are the same, search once
                queries.append(q)
                context += await self.rag.retrieve(q)

            if not context:
                return (
                    "No results found. Search again with different words. "
                    "If you already tried several times, tell the user you could not find it, "
                    "and do not answer from your own knowledge."
                )
            for chunk in context:
                key = (chunk["source"], chunk["page"], chunk["text"])
                if key not in seen:
                    seen.add(key)
                    found.append(chunk)
            # the rule comes right after the results, where Claude reads it before answering
            return (
                self._format(context)
                + "\n\nAnswer only from these results. "
                "Do not add commands or facts that are not written here, even if you know them."
            )

        llm_with_tools = self.llm.bind_tools([search_documents])
        # first step: "any" forces a search, so Claude can never answer without searching
        first_llm = self.llm.bind_tools([search_documents], tool_choice={"type": "any"})
        messages = [SystemMessage(AGENT_PROMPT), HumanMessage(question)]

        for step in range(settings.agent_max_steps):
            model = first_llm if step == 0 else llm_with_tools
            response = await model.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return self._result(response.text, found, queries)

            for tool_call in response.tool_calls:
                messages.append(await search_documents.ainvoke(tool_call))

        # steps are over: the last results were never read, so ask for an answer now
        messages.append(HumanMessage("Stop searching. Answer now using only the results above."))
        response = await llm_with_tools.ainvoke(messages)
        if not response.tool_calls:
            return self._result(response.text, found, queries)

        return self._result("I could not finish searching. Try a simpler question.", found, queries)

    @staticmethod
    def _result(answer: str, found: list[dict], queries: list[str]) -> dict:
        return {"answer": answer, "sources": RAGService.to_sources(found), "queries": queries}

    @staticmethod
    def _format(context: list[dict]) -> str:
        parts = []
        for chunk in context:
            where = f"source: {chunk['source']}"
            if chunk["page"] is not None:
                where += f", page {chunk['page']}"
            parts.append(f"({where})\n{chunk['text']}")
        return "\n\n".join(parts)