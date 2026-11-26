"""Resume PDF -> text -> structured profile -> embedding.

The LLM extracts a structured Profile (validated with Pydantic). Skills are the union of the
LLM's list mapped onto our taxonomy and the deterministic matcher, so fit analysis against
jobs (which use the same matcher) stays consistent. If the LLM is unavailable the profile
still works from the rule-based skills alone.
"""
import io
import logging
import re
import uuid

from pydantic import BaseModel, Field
from pypdf import PdfReader
from sqlalchemy import Engine, text

from app.db.session import vec_literal
from app.llm.base import LLMError, LLMProvider
from app.search.embed import embed_query
from ingest.skills import canonicalize, extract_skills

log = logging.getLogger(__name__)
MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 15000


class Profile(BaseModel):
    degree: str = Field(default="", description="Degree and branch, e.g. 'B.Tech, Electronics and Instrumentation'.")
    institution: str = Field(default="")
    graduation_year: int = Field(default=0, description="Expected or actual graduation year; 0 if unknown.")
    skills: list[str] = Field(default_factory=list, description="Technical skills, tools, languages, frameworks.")
    experience_summary: str = Field(default="", description="2-3 sentences on projects/experience, no personal details.")
    target_roles: list[str] = Field(default_factory=list, description="Roles this person fits, e.g. 'Backend Engineer Intern'.")


EXTRACT_SYSTEM = (
    "Extract a structured profile from this resume for job matching. Do not include the person's "
    "name, email, phone or address. Only use facts present in the resume."
)


class ResumeError(Exception):
    pass


def pdf_to_text(data: bytes) -> str:
    if len(data) > MAX_PDF_BYTES:
        raise ResumeError("PDF is larger than 5 MB.")
    try:
        reader = PdfReader(io.BytesIO(data))
        txt = "\n".join((page.extract_text() or "") for page in reader.pages[:6])
    except Exception as e:  # pypdf raises many types for broken files
        raise ResumeError("Could not read that PDF.") from e
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    if len(txt) < 100:
        raise ResumeError("No text found in the PDF (is it a scanned image?).")
    return txt[:MAX_TEXT_CHARS]


def build_profile(resume_text: str, llm: LLMProvider | None) -> tuple[Profile, list[str]]:
    profile = Profile()
    if llm is not None:
        try:
            profile = llm.structured(EXTRACT_SYSTEM, resume_text, Profile)
        except LLMError as e:
            log.warning("profile extraction fell back to rules: %s", e)
    skills = canonicalize(profile.skills)
    for s in extract_skills(resume_text):
        if s not in skills:
            skills.append(s)
    return profile, skills


def profile_embedding_text(profile: Profile, skills: list[str]) -> str:
    """What the resume is embedded as. It plays the role of a query against job postings."""
    roles = ", ".join(profile.target_roles) or "software engineering internship"
    return f"{roles}. Skills: {', '.join(skills)}. {profile.experience_summary}"


def save_resume(engine: Engine, user_id: uuid.UUID, data: bytes, llm: LLMProvider | None) -> dict:
    resume_text = pdf_to_text(data)
    profile, skills = build_profile(resume_text, llm)
    vector = embed_query(profile_embedding_text(profile, skills))
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO users (id) VALUES (:u) ON CONFLICT DO NOTHING"), {"u": user_id})
        conn.execute(
            text(
                """
                INSERT INTO profiles (user_id, resume_text, profile, skills, embedding, updated_at)
                VALUES (:u, :t, CAST(:p AS jsonb), :s, CAST(:e AS vector), now())
                ON CONFLICT (user_id) DO UPDATE SET resume_text = EXCLUDED.resume_text,
                    profile = EXCLUDED.profile, skills = EXCLUDED.skills,
                    embedding = EXCLUDED.embedding, updated_at = now()
                """
            ),
            {"u": user_id, "t": resume_text, "p": profile.model_dump_json(), "s": skills, "e": vec_literal(vector)},
        )
    return {"profile": profile.model_dump(), "skills": skills}
