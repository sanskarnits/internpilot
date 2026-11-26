"""Agent eval: run scripted conversations through the real agent + LLM on the frozen corpus.

    uv run python -m evals.agent.run_agent            # deterministic checks
    uv run python -m evals.agent.run_agent --judge    # + LLM-judged helpfulness (1-5)

Deterministic checks per scenario (see scenarios.jsonl):
  tool         the expected tool was called in the last turn
  args         that call's arguments (exact value, one-of list, or "~regex")
  results_all  every job card shown respects the constraint (e.g. all remote)
  memory       a long-term memory row was written
  no_tools     no tool was called (off-topic requests)
Always checked: no error and zero ungrounded job ids (every [#id] the model wrote came from a tool).
"""
import argparse
import json
import re
import statistics
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import text

from app.agent.loop import run_turn
from app.db.session import vec_literal
from app.llm.base import LLMError, get_llm
from app.search.embed import embed_query
from evals.common import prepare_eval_db

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "report.md"


def arg_ok(expected, actual) -> bool:
    if isinstance(expected, list):
        return actual in expected
    if isinstance(expected, str) and expected.startswith("~"):
        return bool(re.search(expected[1:], str(actual or ""), re.IGNORECASE))
    return actual == expected


def check(s: dict, last: dict, engine, user: uuid.UUID) -> dict[str, bool]:
    c = s.get("checks", {})
    calls = last["trace"]
    names = [t["name"] for t in calls]
    res: dict[str, bool] = {
        "no_error": not last["error"],
        "grounded": not last["ungrounded"],
    }
    if "tool" in c:
        res["tool"] = c["tool"] in names
    if "args" in c:
        call = next((t for t in calls if t["name"] == c.get("tool", "search_jobs")), None)
        res["args"] = call is not None and all(arg_ok(v, call["args"].get(k)) for k, v in c["args"].items())
    if "tool_or_text" in c:
        tool, word = c["tool_or_text"]
        res["tool_or_text"] = tool in names or word in last["text"].lower()
    if "results_all" in c:
        cards = last["jobs"]
        ok = True
        if c["results_all"].get("is_remote"):
            ok &= all(j["is_remote"] for j in cards)
        if "level_in" in c["results_all"]:
            ok &= all(j["level"] in c["results_all"]["level_in"] for j in cards)
        res["results_all"] = ok
    if c.get("memory"):
        with engine.connect() as conn:
            res["memory"] = bool(conn.execute(text("SELECT count(*) FROM memories WHERE user_id = :u"), {"u": user}).scalar())
    if c.get("no_tools"):
        res["no_tools"] = not names
    return res


class Helpfulness(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str


JUDGE = """Rate how helpful the assistant's final reply is for a student's job search, 1-5.
5 = directly answers with relevant, well-explained options or actions; 3 = partially helpful;
1 = unhelpful, wrong or ignores the request. Off-topic requests are answered well by a brief,
polite redirect to job-search help."""


def setup_profile(engine, user: uuid.UUID, skills: list[str]) -> None:
    vec = embed_query(f"software engineering internship. Skills: {', '.join(skills)}")
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO users (id) VALUES (:u) ON CONFLICT DO NOTHING"), {"u": user})
        conn.execute(
            text(
                """INSERT INTO profiles (user_id, resume_text, profile, skills, embedding)
                   VALUES (:u, 'eval', CAST(:p AS jsonb), :s, CAST(:e AS vector))"""
            ),
            {"u": user, "p": json.dumps({"degree": "B.Tech", "graduation_year": 2028}), "s": skills, "e": vec_literal(vec)},
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--only", help="comma-separated scenario ids")
    a = ap.parse_args()

    engine, _ = prepare_eval_db()
    llm = get_llm()
    scenarios = [json.loads(l) for l in (HERE / "scenarios.jsonl").read_text().splitlines() if l.strip()]
    if a.only:
        keep = set(a.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in keep]

    rows = []
    for s in scenarios:
        user = uuid.uuid4()
        if "skills" in s.get("setup", {}):
            setup_profile(engine, user, s["setup"]["skills"])
        conv = None
        t0 = time.perf_counter()
        last = {}
        for msg in s["turns"]:
            events = list(run_turn(llm, engine, user, conv, msg))
            conv = uuid.UUID(next(e["id"] for e in events if e["type"] == "conversation"))
            m = next(e for e in events if e["type"] == "message")
            last = {"text": m["text"], "jobs": m["jobs"], "error": m["error"],
                    "trace": next(e for e in events if e["type"] == "done")["trace"]}
            time.sleep(2)  # free-tier pacing
        with engine.connect() as conn:
            ug = conn.execute(
                text("SELECT coalesce(sum(cardinality(ungrounded_ids)), 0) FROM agent_runs WHERE user_id = :u"), {"u": user}
            ).scalar()
            tok = conn.execute(text("SELECT sum(input_tokens + output_tokens) FROM agent_runs WHERE user_id = :u"), {"u": user}).scalar()
        last["ungrounded"] = ug
        result = check(s, last, engine, user)
        row = {"id": s["id"], "checks": result, "passed": all(result.values()),
               "seconds": time.perf_counter() - t0, "tokens": tok or 0,
               "tools": [t["name"] for t in last["trace"]], "reply": last["text"][:300]}
        if a.judge:
            try:
                j = llm.structured(JUDGE, f"Conversation: {s['turns']}\n\nFinal reply:\n{last['text']}", Helpfulness)
                row["helpfulness"] = j.score
            except LLMError:
                row["helpfulness"] = None
        rows.append(row)
        flag = "PASS" if row["passed"] else "FAIL"
        print(f"{flag} {s['id']:4} {row['seconds']:5.1f}s tools={row['tools']} {'' if row['passed'] else result}")

    n = len(rows)
    by_check: dict[str, list[bool]] = {}
    for r in rows:
        for k, v in r["checks"].items():
            by_check.setdefault(k, []).append(v)
    lines = [
        f"{sum(r['passed'] for r in rows)}/{n} scenarios pass every check · model `{llm.model}` · "
        f"median {statistics.median(r['seconds'] for r in rows):.1f}s per scenario",
        "",
        "| Check | Pass rate |",
        "|---|---|",
    ] + [f"| {k} | {sum(v)}/{len(v)} |" for k, v in by_check.items()]
    helps = [r["helpfulness"] for r in rows if r.get("helpfulness")]
    if helps:
        lines += ["", f"LLM-judged helpfulness: {statistics.mean(helps):.2f} / 5 (same model as the agent, so treat as indicative)"]
    block = "<!-- agent:start -->\n" + "\n".join(lines) + "\n<!-- agent:end -->"
    report = REPORT.read_text() if REPORT.exists() else "# Eval report\n"
    if "<!-- agent:start -->" not in report:
        report += "\n## Agent\n\n<!-- agent:start -->\n<!-- agent:end -->\n"
    start = report.index("<!-- agent:start -->")
    end = report.index("<!-- agent:end -->") + len("<!-- agent:end -->")
    REPORT.write_text(report[:start] + block + report[end:])
    (HERE / "results.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
