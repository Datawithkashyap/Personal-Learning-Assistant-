import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_ENV: str = os.getenv("APP_ENV", "local")  # "local" or "cloud"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5433/pla_db")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # Model routing switches automatically by environment
    FAST_MODEL: str = os.getenv("FAST_MODEL", "ollama/qwen2.5:7b" if os.getenv("APP_ENV", "local") == "local" else "gemini/gemini-2.5-flash")
    REASONING_MODEL: str = os.getenv("REASONING_MODEL", "ollama/deepseek-r1:8b" if os.getenv("APP_ENV", "local") == "local" else "gemini/gemini-2.5-pro")
    VISION_MODEL: str = os.getenv("VISION_MODEL", "gemini/gemini-2.5-pro")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

settings = Settings()
