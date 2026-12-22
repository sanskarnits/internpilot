"""HTTP API + static chat UI.

Identity is an anonymous random UUID kept in the browser (X-User-Id header); no email or
password is collected, and DELETE /api/me removes everything stored for that id.
"""
import json
import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from app.agent.loop import check_rate_limit, run_turn
from app.config import get_settings
from app.db import queries
from app.db.session import get_engine
from app.llm.base import LLMError, get_llm
from app.profile.resume import ResumeError, save_resume
from app.search.hybrid import STRATEGIES, Filters, search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
for noisy in ("httpx", "google_genai", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

STATIC = Path(__file__).with_name("static")
app = FastAPI(title="InternPilot", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def user_id_header(x_user_id: str = Header(..., alias="X-User-Id")) -> uuid.UUID:
    try:
        return uuid.UUID(x_user_id)
    except ValueError:
        raise HTTPException(400, "X-User-Id must be a UUID")


def json_default(o):
    return o.isoformat() if hasattr(o, "isoformat") else str(o)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    with get_engine().connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"ok": True}


@app.post("/api/session")
def new_session():
    uid = uuid.uuid4()
    with get_engine().begin() as conn:
        queries.ensure_user(conn, uid)
    return {"user_id": str(uid)}


@app.get("/api/me")
def me(user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        queries.ensure_user(conn, user_id)
        profile = queries.get_profile(conn, user_id)
        return {
            "profile": profile["profile"] if profile else None,
            "skills": profile["skills"] if profile else [],
            "memories": queries.list_memories(conn, user_id),
            "saved": [c["id"] for c in queries.list_saved(conn, user_id)],
        }


@app.delete("/api/me")
def delete_me(user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": user_id})
    return {"deleted": True}


@app.post("/api/resume")
async def upload_resume(file: UploadFile = File(...), user_id: uuid.UUID = Depends(user_id_header)):
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(415, "Please upload a PDF.")
    data = await file.read()
    try:
        llm = get_llm()
    except LLMError:
        llm = None  # still works with rule-based skills
    try:
        return await run_in_threadpool(save_resume, get_engine(), user_id, data, llm)
    except ResumeError as e:
        raise HTTPException(422, str(e))


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: uuid.UUID | None = None


@app.post("/api/chat")
def chat(body: ChatIn, user_id: uuid.UUID = Depends(user_id_header)):
    engine = get_engine()

    def events():
        # Flush an SSE comment immediately so proxies/mobile browsers don't time out waiting for headers.
        yield ": connected\n\n"
        try:
            with engine.begin() as conn:
                queries.ensure_user(conn, user_id)
            limited = check_rate_limit(engine, user_id)
            try:
                llm = get_llm()
            except LLMError as e:
                limited = str(e)
            if limited:
                yield f"data: {json.dumps({'type': 'message', 'text': limited, 'jobs': [], 'error': True})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            for ev in run_turn(llm, engine, user_id, body.conversation_id, body.message):
                yield f"data: {json.dumps(ev, default=json_default)}\n\n"
        except Exception:
            logging.getLogger(__name__).exception("chat failed")
            err = {"type": "message", "text": "Something went wrong on our side. Please try again.", "jobs": [], "error": True}
            yield f"data: {json.dumps(err)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class JobAction(BaseModel):
    job_id: int


@app.post("/api/saved")
def save(body: JobAction, user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        if not queries.job_exists(conn, body.job_id):
            raise HTTPException(404, "job not found")
        queries.ensure_user(conn, user_id)
        queries.save_job(conn, user_id, body.job_id)
    return {"ok": True}


@app.delete("/api/saved/{job_id}")
def unsave(job_id: int, user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        queries.unsave_job(conn, user_id, job_id)
    return {"ok": True}


@app.get("/api/saved")
def saved(user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().connect() as conn:
        rows = queries.list_saved(conn, user_id)
    return json.loads(json.dumps(rows, default=json_default))


class FeedbackIn(BaseModel):
    job_id: int
    signal: Literal[1, -1]


@app.post("/api/feedback")
def feedback(body: FeedbackIn, user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        if not queries.job_exists(conn, body.job_id):
            raise HTTPException(404, "job not found")
        queries.ensure_user(conn, user_id)
        queries.set_feedback(conn, user_id, body.job_id, body.signal)
    return {"ok": True}


@app.delete("/api/memories/{memory_id}")
def forget(memory_id: int, user_id: uuid.UUID = Depends(user_id_header)):
    with get_engine().begin() as conn:
        if not queries.delete_memory(conn, user_id, memory_id):
            raise HTTPException(404, "memory not found")
    return {"ok": True}


@app.get("/api/search")
def search_debug(
    q: str = Query(..., min_length=1, max_length=300),
    strategy: str = Query("hybrid_rerank"),
    level: Literal["internship", "early_career", "not_senior", "any"] = "any",
    remote_only: bool = False,
    location: str | None = None,
    limit: int = Query(10, ge=1, le=30),
):
    """Search without the LLM: handy for debugging ranking and for comparing strategies."""
    if strategy not in STRATEGIES:
        raise HTTPException(400, f"strategy must be one of {STRATEGIES}")
    with get_engine().begin() as conn:
        rows = search(conn, q, Filters(level=level, remote_only=remote_only, location=location),
                      limit=limit, strategy=strategy)
    keep = ("id", "title", "company", "location", "is_remote", "level", "skills", "posted_at", "apply_url", "score")
    return json.loads(json.dumps([{k: r.get(k) for k in keep} for r in rows], default=json_default))


@app.get("/api/stats")
def stats():
    """Public usage numbers (also what goes on the README)."""
    with get_engine().connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT
                  (SELECT count(*) FROM jobs WHERE is_active) AS active_jobs,
                  (SELECT count(*) FROM jobs WHERE is_active AND level IN ('internship','entry')) AS early_career_jobs,
                  (SELECT count(DISTINCT company_id) FROM jobs WHERE is_active) AS companies,
                  (SELECT max(last_fetched_at) FROM companies) AS last_refresh,
                  (SELECT count(DISTINCT user_id) FROM agent_runs) AS users_chatted,
                  (SELECT count(*) FROM conversations) AS conversations,
                  (SELECT count(*) FROM agent_runs) AS agent_turns,
                  (SELECT count(*) FROM profiles) AS resumes,
                  (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FROM agent_runs WHERE error IS NULL) AS p50_latency_ms,
                  (SELECT count(*) FROM agent_runs WHERE cardinality(ungrounded_ids) > 0) AS turns_with_ungrounded_ids
                """
            )
        ).mappings().one()
    return json.loads(json.dumps(dict(row), default=json_default))


@app.get("/api/config")
def public_config():
    s = get_settings()
    return {"llm_ready": bool(s.gemini_api_key), "model": s.llm_model}
