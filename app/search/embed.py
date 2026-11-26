"""Local embeddings + cross-encoder reranking with fastembed (ONNX, CPU, no API key)."""
from functools import lru_cache

import numpy as np

from app.config import get_settings


@lru_cache
def _embedder():
    from fastembed import TextEmbedding

    s = get_settings()
    return TextEmbedding(s.embed_model, cache_dir=s.model_cache_dir)


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    s = get_settings()
    return TextCrossEncoder(s.rerank_model, cache_dir=s.model_cache_dir)


def embed_passages(texts: list[str], batch_size: int = 64) -> list[np.ndarray]:
    return list(_embedder().passage_embed(texts, batch_size=batch_size))


def embed_query(text: str) -> np.ndarray:
    return next(iter(_embedder().query_embed(text)))


def rerank(query: str, documents: list[str]) -> list[float]:
    if not documents:
        return []
    return [float(s) for s in _reranker().rerank(query, documents)]


def rerank_text(title: str, company: str, location: str, skills: list[str], description: str) -> str:
    """Shorter than job_text: cross-encoder cost grows super-linearly with length
    (30 docs: ~4.1 s at 1500 chars vs ~0.6 s at 400 chars on a laptop CPU)."""
    return (
        f"{title} at {company}. Location: {location or 'unspecified'}. "
        f"Skills: {', '.join(skills[:12]) or 'n/a'}.\n{description[:500]}"
    )


def job_text(title: str, company: str, location: str, skills: list[str], description: str) -> str:
    """The text a job is embedded and reranked as. Title and skills first: they carry the signal."""
    return (
        f"{title} at {company}. Location: {location or 'unspecified'}. "
        f"Skills: {', '.join(skills) or 'n/a'}.\n{description[:1500]}"
    )
