import base64
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from app.config import settings
from app.prompts import VISION_PROMPT


class VisionService:
    def __init__(self):
        self.llm = ChatAnthropic(
            model=settings.vision_model,
            api_key=settings.anthropic_api_key,
            max_tokens=500,
        )

    async def describe(self, image: bytes, media_type: str) -> str:
        data = base64.standard_b64encode(image).decode("utf-8")  # the API takes the image as base64 text
        message = HumanMessage(content=[
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
            {"type": "text", "text": VISION_PROMPT},
        ])
        response = await self.llm.ainvoke([message])
        return response.text  # always a str, unlike .content which can be a list of blocks
