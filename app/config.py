from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://internpilot:internpilot@localhost:5433/internpilot"

    gemini_api_key: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    # tried in order on 429 / 5xx; free-tier quotas are per model
    llm_fallback_models: str = "gemini-3.1-flash-lite,gemini-3.5-flash,gemini-3.7-flash"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_enabled: bool = True
    model_cache_dir: str | None = None

    chat_limit_per_user_per_hour: int = 30
    chat_limit_global_per_day: int = 800
    max_agent_steps: int = 6
    history_window: int = 12

    @field_validator("database_url")
    @classmethod
    def _use_psycopg3(cls, v: str) -> str:
        # Neon / Heroku style URLs come as postgres:// or postgresql://
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
