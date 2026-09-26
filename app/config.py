from pydantic_settings import BaseSettings , SettingsConfigDict

class Settings(BaseSettings):
    anthropic_api_key : str
    qdrant_url : str 
    collection_name : str
    embedding_model : str

    chunk_size: int = 200
    chunk_overlap: int = 20
    top_k: int = 3
    
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding= "utf-8",
        extra="ignore"
    )
    
settings = Settings()