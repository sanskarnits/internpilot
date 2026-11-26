"""Blend relevance with who the user is.

score = 0.60 * relevance      (cross-encoder or RRF, min-max normalised within the candidates)
      + 0.20 * profile match  (cosine(job, user vector), min-max normalised)
      + 0.15 * skill overlap  (share of the job's skills the user has)
      + 0.05 * recency        (exp decay, 45-day scale)

Without a user (anonymous / evals) it is relevance plus a small recency tie-breaker.
The user vector is the resume embedding nudged towards liked jobs and away from
disliked ones, so thumbs up/down changes future rankings without retraining anything.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

W_WITH_USER = {"relevance": 0.60, "profile": 0.20, "skills": 0.15, "recency": 0.05}
W_ANON = {"relevance": 0.95, "recency": 0.05}
RECENCY_DAYS = 45.0


@dataclass
class UserContext:
    vector: list[float] | None = None
    skills: list[str] = field(default_factory=list)
    disliked_ids: list[int] = field(default_factory=list)


def build_user_vector(profile_vec, liked: list, disliked: list) -> list[float] | None:
    base = np.asarray(profile_vec, dtype=np.float32) if profile_vec is not None else None
    if base is None and not liked:
        return None
    v = base if base is not None else np.zeros(len(liked[0]), dtype=np.float32)
    if liked:
        v = v + 0.5 * np.mean(np.asarray(liked, dtype=np.float32), axis=0)
    if disliked:
        v = v - 0.3 * np.mean(np.asarray(disliked, dtype=np.float32), axis=0)
    norm = float(np.linalg.norm(v))
    return (v / norm).tolist() if norm > 0 else None


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def _recency(posted_at: datetime | None, now: datetime) -> float:
    if posted_at is None:
        return 0.3
    days = max(0.0, (now - posted_at).total_seconds() / 86400)
    return math.exp(-days / RECENCY_DAYS)


def skill_overlap(user_skills: list[str], job_skills: list[str]) -> tuple[float, list[str], list[str]]:
    have = {s.lower() for s in user_skills}
    matched = [s for s in job_skills if s.lower() in have]
    missing = [s for s in job_skills if s.lower() not in have]
    score = len(matched) / len(job_skills) if job_skills else 0.0
    return score, matched, missing


def personalise(cands: list[dict], user: UserContext | None, now: datetime) -> list[dict]:
    if not cands:
        return []
    rel_raw = [c.get("rerank_score", c.get("retrieval_score", 0.0)) for c in cands]
    rel = _minmax([float(x) for x in rel_raw])
    has_user = user is not None and (user.vector is not None or user.skills)
    prof = _minmax([float(c.get("user_sim") or 0.0) for c in cands]) if has_user else []

    for i, c in enumerate(cands):
        rec = _recency(c.get("posted_at"), now)
        if has_user:
            overlap, matched, missing = skill_overlap(user.skills, c.get("skills") or [])
            c["matched_skills"], c["missing_skills"] = matched, missing
            p = prof[i] if user.vector is not None else 0.0
            c["score"] = (
                W_WITH_USER["relevance"] * rel[i]
                + W_WITH_USER["profile"] * p
                + W_WITH_USER["skills"] * overlap
                + W_WITH_USER["recency"] * rec
            )
        else:
            c["score"] = W_ANON["relevance"] * rel[i] + W_ANON["recency"] * rec
    return sorted(cands, key=lambda c: c["score"], reverse=True)
