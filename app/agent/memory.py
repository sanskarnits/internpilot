"""Short-term memory: the last N user/assistant messages + a rolling summary of older ones.
Long-term memory lives in the `memories` table (see tools.remember_preference)."""
import json
import logging
import uuid

from pydantic import BaseModel
from sqlalchemy import Engine, text

from app.agent.prompts import SUMMARIZE
from app.llm.base import LLMError, LLMProvider

log = logging.getLogger(__name__)
SUMMARIZE_EVERY = 6  # summarise once this many messages have fallen out of the window


def load_history(engine: Engine, conversation_id: uuid.UUID, window: int) -> tuple[list[dict], str | None]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = :c AND role IN ('user', 'assistant')
                ORDER BY id DESC LIMIT :n
                """
            ),
            {"c": conversation_id, "n": window},
        ).mappings().all()
        summary = conn.execute(
            text("SELECT summary FROM conversations WHERE id = :c"), {"c": conversation_id}
        ).scalar()
    history = [{"role": r["role"], "text": r["content"].get("text", "")} for r in reversed(rows)]
    while history and history[0]["role"] != "user":  # providers want a user turn first
        history.pop(0)
    return history, summary


def shown_job_ids(engine: Engine, conversation_id: uuid.UUID) -> set[int]:
    """Every job shown to the user earlier in this conversation (citable in later turns)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT DISTINCT CAST(x AS bigint) FROM messages m,
                     jsonb_array_elements_text(coalesce(m.content->'shown', '[]'::jsonb)) x
                WHERE m.conversation_id = :c AND m.role = 'assistant'
                """
            ),
            {"c": conversation_id},
        ).scalars().all()
    return set(rows)


class _Summary(BaseModel):
    summary: str


def maybe_summarize(llm: LLMProvider, engine: Engine, conversation_id: uuid.UUID, window: int) -> None:
    with engine.connect() as conn:
        conv = conn.execute(
            text("SELECT summary, summarized_upto FROM conversations WHERE id = :c"), {"c": conversation_id}
        ).mappings().first()
        if conv is None:
            return
        # messages older than the window that are not summarised yet
        rows = conn.execute(
            text(
                """
                SELECT id, role, content FROM messages
                WHERE conversation_id = :c AND role IN ('user', 'assistant') AND id > :upto
                  AND id < (SELECT min(id) FROM (
                        SELECT id FROM messages
                        WHERE conversation_id = :c AND role IN ('user', 'assistant')
                        ORDER BY id DESC LIMIT :n) w)
                ORDER BY id
                """
            ),
            {"c": conversation_id, "upto": conv["summarized_upto"], "n": window},
        ).mappings().all()
    if len(rows) < SUMMARIZE_EVERY:
        return
    transcript = "\n".join(f"{r['role']}: {r['content'].get('text', '')[:1500]}" for r in rows)
    prompt = f"Previous summary:\n{conv['summary'] or '(none)'}\n\nNew messages:\n{transcript}"
    try:
        out = llm.structured(SUMMARIZE, prompt, _Summary)
    except LLMError as e:
        log.warning("summary skipped: %s", e)
        return
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE conversations SET summary = :s, summarized_upto = :u WHERE id = :c"),
            {"s": out.summary, "u": rows[-1]["id"], "c": conversation_id},
        )


def dumps(obj) -> str:
    return json.dumps(obj, default=str)
