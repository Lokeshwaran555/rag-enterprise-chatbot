"""Configuration management for RAG Chatbot."""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # OpenAI
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4"
    LLM_TEMPERATURE: float = 0.1
    EMBEDDING_MODEL: str = "text-embedding-ada-002"
    
    # Vector Store
    FAISS_INDEX_PATH: str = "./faiss_index"
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    
    # Database
    DATABASE_URL: str = "postgresql://user:pass@localhost:5432/ragdb"
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    class Config:
        env_file = ".env"


settings = Settings()
