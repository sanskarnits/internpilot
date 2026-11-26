from functools import lru_cache

from sqlalchemy import Engine, create_engine

from app.config import get_settings


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    return create_engine(
        url or get_settings().database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def vec_literal(v) -> str:
    """pgvector text literal, e.g. '[0.1,0.2]'. Bound as a string and CAST in SQL."""
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"
