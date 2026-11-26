"""Agent tools. Each tool has a Pydantic argument model (validated before running) and the
JSON Schema the LLM sees is generated from that same model, so they can't drift apart."""
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import Engine

from app.db import queries
from app.llm.base import ToolSpec
from app.search.hybrid import Filters, search
from app.search.personalise import skill_overlap


class ToolError(Exception):
    """An error the model should see and can recover from (bad id, missing resume, ...)."""


@dataclass
class ToolContext:
    engine: Engine
    user_id: uuid.UUID
    seen_jobs: dict[int, dict] = field(default_factory=dict)  # job_id -> card, returned this turn
    prior_ids: set[int] = field(default_factory=set)  # jobs shown earlier in this conversation
    last_results: list[int] = field(default_factory=list)


def _date(d: datetime | None) -> str | None:
    return d.date().isoformat() if d else None


def card(row: dict) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "company": row["company"],
        "location": row["location"],
        "is_remote": row["is_remote"],
        "level": row["level"],
        "skills": list(row.get("skills") or [])[:10],
        "posted": _date(row.get("posted_at")),
        "apply_url": row["apply_url"],
        "matched_skills": row.get("matched_skills"),
        "missing_skills": row.get("missing_skills"),
        "also_in": (row.get("other_locations") or [])[:5] or None,
    }


def _remember(ctx: ToolContext, row: dict) -> dict:
    c = card(row)
    ctx.seen_jobs[c["id"]] = c
    return c


# ---- argument models -------------------------------------------------------------------
class SearchJobsArgs(BaseModel):
    query: str = Field(description="What the user is looking for, in natural language: role, domain, skills.")
    level: Literal["internship", "early_career", "not_senior", "any"] = Field(
        default="early_career",
        description="internship = internships only; early_career = internships + entry-level/new-grad; "
        "not_senior = excludes senior/staff/manager roles; any = no filter.",
    )
    remote_only: bool = Field(default=False, description="Only remote roles.")
    location: str = Field(default="", description="City or country, e.g. 'Bangalore', 'India'. Empty = anywhere.")
    company: str = Field(default="", description="Restrict to one company name. Empty = all companies.")
    limit: int = Field(default=6, ge=1, le=10, description="How many jobs to return.")


class JobIdArgs(BaseModel):
    job_id: int = Field(description="Job id exactly as returned by search_jobs or list_saved.")


class RememberArgs(BaseModel):
    preference: str = Field(
        description="A durable preference in one short sentence, e.g. 'Prefers remote roles' or "
        "'Not interested in frontend'."
    )


class FeedbackArgs(BaseModel):
    job_id: int = Field(description="Job id the user reacted to.")
    signal: Literal["like", "dislike"]


class NoArgs(BaseModel):
    pass


# ---- tool implementations ----------------------------------------------------------------
def search_jobs(ctx: ToolContext, a: SearchJobsArgs) -> dict:
    with ctx.engine.begin() as conn:
        user = queries.get_user_context(conn, ctx.user_id)
        filters = Filters(
            level=a.level,
            remote_only=a.remote_only,
            location=a.location or None,
            company=a.company or None,
            exclude_ids=user.disliked_ids,
        )
        rows = search(conn, a.query, filters, limit=a.limit, user=user)
    cards = [_remember(ctx, r) for r in rows]
    ctx.last_results = [c["id"] for c in cards]
    out: dict = {
        "count": len(cards),
        "jobs": [{k: v for k, v in c.items() if k != "apply_url" and v is not None} for c in cards],
    }
    if len(cards) < 3:
        out["hint"] = (
            "Few matches. If you haven't broadened yet in this turn, broaden ONCE (wider level or "
            "no location) and tell the user; otherwise answer with what you have."
        )
    return out


def get_job(ctx: ToolContext, a: JobIdArgs) -> dict:
    with ctx.engine.connect() as conn:
        row = queries.get_job(conn, a.job_id)
    if row is None:
        raise ToolError(f"No job with id {a.job_id}.")
    c = _remember(ctx, row)
    return {
        **{k: v for k, v in c.items() if v is not None},
        "department": row["department"],
        "still_open": row["is_active"],
        "extracted": row["details"] or None,  # stipend, duration, eligible years (LLM-extracted at ingest)
        "description": row["description"][:3000],
    }


def analyze_fit(ctx: ToolContext, a: JobIdArgs) -> dict:
    with ctx.engine.connect() as conn:
        row = queries.get_job(conn, a.job_id)
        profile = queries.get_profile(conn, ctx.user_id)
    if row is None:
        raise ToolError(f"No job with id {a.job_id}.")
    if profile is None:
        raise ToolError("The user has not uploaded a resume yet; ask them to upload one for a fit analysis.")
    _remember(ctx, row)
    score, matched, missing = skill_overlap(profile["skills"], row["skills"] or [])
    verdict = "strong" if score >= 0.6 else "partial" if score >= 0.3 else "stretch"
    return {
        "job_id": a.job_id,
        "title": row["title"],
        "company": row["company"],
        "verdict": verdict,
        "skill_coverage": round(score, 2),
        "matched_skills": matched,
        "missing_skills": missing,
        "job_level": row["level"],
        "candidate": {
            "graduation_year": profile["profile"].get("graduation_year"),
            "degree": profile["profile"].get("degree"),
        },
        "description_excerpt": row["description"][:1500],
    }


def save_job(ctx: ToolContext, a: JobIdArgs) -> dict:
    with ctx.engine.begin() as conn:
        row = queries.get_job(conn, a.job_id)
        if row is None:
            raise ToolError(f"No job with id {a.job_id}.")
        queries.save_job(conn, ctx.user_id, a.job_id)
    _remember(ctx, row)
    return {"saved": a.job_id, "title": row["title"], "company": row["company"]}


def list_saved(ctx: ToolContext, a: NoArgs) -> dict:
    with ctx.engine.connect() as conn:
        rows = queries.list_saved(conn, ctx.user_id)
    cards = [_remember(ctx, r) for r in rows]
    return {"count": len(cards), "jobs": [{k: v for k, v in c.items() if k != "apply_url"} for c in cards]}


def remember_preference(ctx: ToolContext, a: RememberArgs) -> dict:
    with ctx.engine.begin() as conn:
        queries.add_memory(conn, ctx.user_id, a.preference)
    return {"remembered": a.preference}


def give_feedback(ctx: ToolContext, a: FeedbackArgs) -> dict:
    with ctx.engine.begin() as conn:
        row = queries.get_job(conn, a.job_id)
        if row is None:
            raise ToolError(f"No job with id {a.job_id}.")
        queries.set_feedback(conn, ctx.user_id, a.job_id, 1 if a.signal == "like" else -1)
    _remember(ctx, row)
    return {"recorded": a.signal, "job_id": a.job_id, "title": row["title"]}


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[ToolContext, BaseModel], dict]


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("search_jobs", "Search the live jobs index (hybrid semantic + keyword search, "
             "personalised to the user's resume and feedback). Returns job ids, titles, companies, "
             "skills and the user's matched/missing skills.", SearchJobsArgs, search_jobs),
        Tool("get_job", "Full details and description of one job.", JobIdArgs, get_job),
        Tool("analyze_fit", "Compare the user's resume with one job: matched skills, missing "
             "skills and a verdict. Needs an uploaded resume.", JobIdArgs, analyze_fit),
        Tool("save_job", "Save a job to the user's shortlist.", JobIdArgs, save_job),
        Tool("list_saved", "List the user's saved jobs.", NoArgs, list_saved),
        Tool("remember_preference", "Store a durable preference about the user's job search so "
             "future conversations respect it.", RememberArgs, remember_preference),
        Tool("give_feedback", "Record that the user liked or disliked a job; disliked jobs are "
             "hidden and future rankings shift.", FeedbackArgs, give_feedback),
    ]
}


def _clean_schema(schema: dict) -> dict:
    """Pydantic adds 'title' everywhere; LLM tool schemas don't need it."""
    if isinstance(schema, dict):
        return {k: _clean_schema(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    return schema


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(t.name, t.description, _clean_schema(t.args.model_json_schema())) for t in TOOLS.values()
]


def execute(ctx: ToolContext, name: str, raw_args: dict) -> dict:
    """Run a tool call from the model. Never raises: errors go back to the model as data."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}"}
    try:
        args = tool.args.model_validate(raw_args or {})
    except ValidationError as e:
        return {"error": f"Invalid arguments: {e.errors(include_url=False)}"}
    try:
        return tool.fn(ctx, args)
    except ToolError as e:
        return {"error": str(e)}
