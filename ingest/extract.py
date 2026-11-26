"""LLM structured extraction for internship / entry-level postings.

Rules already give level, remote and skills for every job. The LLM adds what rules can't
read reliably (stipend, duration, eligible graduation years, a one-line summary), only for the
postings students care about, and only when a posting is new or its text changed
(extracted_hash != content_hash). So a re-run costs zero LLM calls for unchanged postings.
"""
import json
import logging
import time
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import Engine, text

from app.llm.base import LLMError, get_llm
from ingest.skills import canonicalize

log = logging.getLogger(__name__)

SYSTEM = (
    "Extract facts from this job posting for a job-search app. Use only what the posting says; "
    "leave a field empty when it isn't stated."
)


class JobExtraction(BaseModel):
    is_internship: bool
    duration: str = Field(default="", description="e.g. '12 weeks', '6 months'; empty if not stated")
    stipend_or_salary: str = Field(default="", description="As written, with currency; empty if not stated")
    eligible_graduation_years: list[int] = Field(default_factory=list)
    remote_policy: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    skills: list[str] = Field(default_factory=list, description="Required or preferred technical skills")
    summary: str = Field(default="", description="One sentence: what the person would do")


def extract_pending(engine: Engine, limit: int, pause_s: float = 4.0) -> int:
    llm = get_llm()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT j.id, j.title, j.location, j.description, j.skills, j.content_hash, c.name AS company
                FROM jobs j JOIN companies c ON c.id = j.company_id
                WHERE j.is_active AND j.level IN ('internship', 'entry')
                  AND j.extracted_hash IS DISTINCT FROM j.content_hash
                ORDER BY j.posted_at DESC NULLS LAST
                LIMIT :n
                """
            ),
            {"n": limit},
        ).mappings().all()
    done = 0
    for r in rows:
        prompt = f"Title: {r['title']}\nCompany: {r['company']}\nLocation: {r['location']}\n\n{r['description'][:6000]}"
        try:
            ex = llm.structured(SYSTEM, prompt, JobExtraction)
        except LLMError as e:
            log.warning("extraction stopped at job %s: %s", r["id"], e)
            break
        skills = list(r["skills"])
        for s in canonicalize(ex.skills):
            if s not in skills:
                skills.append(s)
        details = ex.model_dump(exclude={"skills"})
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE jobs SET details = CAST(:d AS jsonb), skills = :s, extracted_hash = :h
                    WHERE id = :id AND content_hash = :h
                    """
                ),
                {"d": json.dumps(details), "s": skills[:30], "h": r["content_hash"], "id": r["id"]},
            )
        done += 1
        time.sleep(pause_s)
    return done
