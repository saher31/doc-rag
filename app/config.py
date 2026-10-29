from pydantic_settings import BaseSettings , SettingsConfigDict 
from typing import Literal  

class Settings(BaseSettings):
    anthropic_api_key : str
    qdrant_url : str 
    collection_name : str
    embedding_model : str

    chunk_size: int = 200 # in the evalutation
    chunk_overlap: int = 20
    min_score: float = 0.80
    top_k: int = 3
    chunking_strategy: Literal["fixed", "recursive"] = "recursive" # you don't need add it to .env beacuse its a default value
    search_mode: Literal["dense", "hybrid"] = "hybrid"
 
    # anthropic model
    llm_model: str = "claude-haiku-4-5-20251001"
 
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding= "utf-8", 
        extra="ignore"
    )
    
settings = Settings()  