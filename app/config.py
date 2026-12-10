from pydantic_settings import BaseSettings , SettingsConfigDict 
from typing import Literal  

class Settings(BaseSettings):
    anthropic_api_key : str
    qdrant_url : str 
    collection_name : str
    embedding_model : str

    chunk_size: int = 200 # in the evalutation
    chunk_overlap: int = 20
    top_k: int = 3
    chunking_strategy: Literal["fixed", "recursive"] = "recursive" # you don't need add it to .env beacuse its a default value
    search_mode: Literal["dense", "hybrid"] = "hybrid"
 
    # anthropic model
    llm_model: str = "claude-haiku-4-5-20251001"

    # Reranker model
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_candidates: int = 10 
    min_rerank_score: float = -3.5  # chosen with evals/retrieval_eval.py
    
    #Multimodal
    describe_images: bool = True
    vision_model: str = "claude-haiku-4-5-20251001"
    min_image_bytes: int = 5000

    # agentic 
    agent_max_steps: int = 5

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding= "utf-8", 
        extra="ignore"
    )
    
settings = Settings()  