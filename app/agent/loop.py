"""The agent loop, written by hand (no framework) so every step is visible:

    load memory -> [LLM -> tool calls -> tool results]* -> final answer -> grounding check -> persist

It is a generator of UI events, so the API can stream progress over SSE.
"""
import logging
import re
import time
import uuid
from typing import Iterator

from sqlalchemy import Engine, text

from app.agent import memory
from app.agent.prompts import build_system
from app.agent.tools import TOOL_SPECS, ToolContext, execute
from app.agent.tools import card as tools_card
from app.config import get_settings
from app.db import queries
from app.llm.base import LLMError, LLMProvider

log = logging.getLogger(__name__)
CITE = re.compile(r"\[#(\d+)\]")


def ground(answer: str, seen) -> tuple[str, list[int], list[int]]:
    """Keep only job citations that a tool actually returned in this conversation.

    Returns (cleaned answer, cited ids in order, ungrounded ids that were removed)."""
    cited: list[int] = []
    ungrounded: list[int] = []
    for m in CITE.findall(answer):
        jid = int(m)
        target = cited if jid in seen else ungrounded
        if jid not in target:
            target.append(jid)
    for jid in ungrounded:
        answer = answer.replace(f"[#{jid}]", "")
    return answer, cited, ungrounded


def check_rate_limit(engine: Engine, user_id: uuid.UUID) -> str | None:
    s = get_settings()
    with engine.connect() as conn:
        mine, everyone = conn.execute(
            text(
                """
                SELECT count(*) FILTER (WHERE user_id = :u AND created_at > now() - interval '1 hour'),
                       count(*) FILTER (WHERE created_at > now() - interval '1 day')
                FROM agent_runs WHERE created_at > now() - interval '1 day'
                """
            ),
            {"u": user_id},
        ).one()
    if mine >= s.chat_limit_per_user_per_hour:
        return "You've hit the hourly message limit (this runs on a free LLM tier). Try again later."
    if everyone >= s.chat_limit_global_per_day:
        return "InternPilot has used today's free LLM quota. Please come back tomorrow."
    return None


def run_turn(
    llm: LLMProvider,
    engine: Engine,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID | None,
    user_text: str,
) -> Iterator[dict]:
    s = get_settings()
    t0 = time.monotonic()
    with engine.begin() as conn:
        queries.ensure_user(conn, user_id)
        conversation_id = queries.ensure_conversation(conn, user_id, conversation_id)
        profile = queries.get_profile(conn, user_id)
        memories = queries.list_memories(conn, user_id)
    yield {"type": "conversation", "id": str(conversation_id)}

    history, summary = memory.load_history(engine, conversation_id, s.history_window)
    prior_ids = memory.shown_job_ids(engine, conversation_id)
    with engine.begin() as conn:
        queries.add_message(conn, conversation_id, "user", {"text": user_text})

    system = build_system(profile, memories, summary)
    messages = history + [{"role": "user", "text": user_text}]
    ctx = ToolContext(engine=engine, user_id=user_id, prior_ids=prior_ids)
    trace: list[dict] = []
    steps = tokens_in = tokens_out = 0
    answer, error = "", None

    try:
        for step in range(s.max_agent_steps + 1):
            final_step = step == s.max_agent_steps
            # On the last step, forbid tool calls so the model has to answer with what it has.
            resp = llm.chat(system, messages, TOOL_SPECS, allow_tools=not final_step)
            steps += 1
            tokens_in += resp.input_tokens
            tokens_out += resp.output_tokens
            if not resp.tool_calls:
                answer = resp.text
                break
            messages.append(
                {
                    "role": "assistant",
                    "text": resp.text,
                    "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in resp.tool_calls],
                    "raw": resp.raw,
                }
            )
            results = []
            for call in resp.tool_calls:
                yield {"type": "tool", "name": call.name, "args": call.args}
                out = execute(ctx, call.name, call.args)
                trace.append({"name": call.name, "args": call.args, "error": out.get("error")})
                results.append({"id": call.id, "name": call.name, "response": out})
            messages.append({"role": "tool", "results": results})
    except LLMError as e:
        error = str(e)
        log.warning("agent turn failed: %s", e)

    answer, cited, ungrounded = ground(answer, set(ctx.seen_jobs) | ctx.prior_ids)
    if ungrounded:
        log.warning("removed ungrounded job ids %s", ungrounded)
    if error and not answer:
        answer = error
    card_ids = cited or ([] if error else ctx.last_results)
    missing = [i for i in card_ids if i not in ctx.seen_jobs]
    if missing:  # cited from an earlier turn: load their cards
        with engine.connect() as conn:
            for row in queries.get_cards(conn, missing):
                ctx.seen_jobs[row["id"]] = tools_card(row)
    cards = [ctx.seen_jobs[i] for i in card_ids if i in ctx.seen_jobs]

    with engine.begin() as conn:
        if trace:
            queries.add_message(conn, conversation_id, "tool", {"calls": trace})
        queries.add_message(
            conn, conversation_id, "assistant",
            {"text": answer, "cited": cited, "shown": [c["id"] for c in cards]},
        )
        conn.execute(
            text(
                """
                INSERT INTO agent_runs (user_id, conversation_id, model, steps, tool_calls,
                    input_tokens, output_tokens, latency_ms, ungrounded_ids, error)
                VALUES (:u, :c, :m, :steps, :tc, :ti, :to, :lat, :ug, :err)
                """
            ),
            {
                "u": user_id, "c": conversation_id, "m": llm.model, "steps": steps,
                "tc": len(trace), "ti": tokens_in, "to": tokens_out,
                "lat": int((time.monotonic() - t0) * 1000), "ug": ungrounded, "err": error,
            },
        )
    yield {"type": "message", "text": answer, "jobs": cards, "error": bool(error)}

    if not error:
        memory.maybe_summarize(llm, engine, conversation_id, s.history_window)
    yield {"type": "done", "trace": trace}
