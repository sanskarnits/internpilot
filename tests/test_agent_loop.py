"""The agent loop end-to-end with a scripted fake LLM (no network)."""
import uuid

from sqlalchemy import text

from app.agent.loop import run_turn
from app.llm.base import LLMProvider, LLMResponse, ToolCall


class ScriptedLLM(LLMProvider):
    model = "fake-model"

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, system, messages, tools, allow_tools=True):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "allow_tools": allow_tools})
        step = self.script.pop(0)
        return step(messages) if callable(step) else step

    def structured(self, system, prompt, schema):
        return schema(summary="(summary)")


def last_tool_result(messages):
    return messages[-1]["results"][0]["response"]


def test_search_then_grounded_answer(engine, seeded):
    real_id = seeded["job_ids"]["a1"]

    def answer(messages):
        ids = [j["id"] for j in last_tool_result(messages)["jobs"]]
        assert real_id in ids
        return LLMResponse(text=f"Top pick: [#{real_id}]. Also [#987654].", input_tokens=50, output_tokens=10)

    llm = ScriptedLLM([
        LLMResponse(text="", tool_calls=[ToolCall("c1", "search_jobs", {"query": "backend intern java", "level": "internship"})],
                    input_tokens=100, output_tokens=20),
        answer,
    ])
    user = uuid.uuid4()
    events = list(run_turn(llm, engine, user, None, "backend internships with java"))
    types = [e["type"] for e in events]
    assert types == ["conversation", "tool", "message", "done"]
    msg = next(e for e in events if e["type"] == "message")
    assert f"[#{real_id}]" in msg["text"] and "987654" not in msg["text"]
    assert [c["id"] for c in msg["jobs"]] == [real_id]
    assert "Remembered preferences" not in llm.calls[0]["system"]

    with engine.connect() as conn:
        run = conn.execute(text("SELECT steps, tool_calls, input_tokens, ungrounded_ids, error FROM agent_runs WHERE user_id = :u"),
                           {"u": user}).mappings().one()
        roles = conn.execute(text(
            "SELECT m.role FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = :u ORDER BY m.id"),
            {"u": user}).scalars().all()
    assert run["steps"] == 2 and run["tool_calls"] == 1 and run["input_tokens"] == 150
    assert run["ungrounded_ids"] == [987654] and run["error"] is None
    assert roles == ["user", "tool", "assistant"]


def test_memory_tool_persists_and_reaches_next_conversation(engine, seeded):
    user = uuid.uuid4()
    llm = ScriptedLLM([
        LLMResponse(text="", tool_calls=[ToolCall("c1", "remember_preference", {"preference": "Prefers remote roles"})]),
        LLMResponse(text="Noted, I'll focus on remote roles."),
    ])
    list(run_turn(llm, engine, user, None, "I only want remote roles"))
    llm2 = ScriptedLLM([LLMResponse(text="Sure.")])
    list(run_turn(llm2, engine, user, None, "hi again"))
    assert "Prefers remote roles" in llm2.calls[0]["system"]


def test_history_is_carried_within_a_conversation(engine, seeded):
    user = uuid.uuid4()
    llm = ScriptedLLM([LLMResponse(text="First answer.")])
    events = list(run_turn(llm, engine, user, None, "first question"))  # consume fully: the turn persists at the end
    conv = next(e["id"] for e in events if e["type"] == "conversation")
    llm2 = ScriptedLLM([LLMResponse(text="Second answer.")])
    list(run_turn(llm2, engine, user, uuid.UUID(conv), "follow-up"))
    sent = [(m["role"], m["text"]) for m in llm2.calls[0]["messages"]]
    assert sent == [("user", "first question"), ("assistant", "First answer."), ("user", "follow-up")]


def test_tool_errors_go_back_to_the_model_and_steps_are_capped(engine, seeded):
    user = uuid.uuid4()
    looping = [LLMResponse(text="", tool_calls=[ToolCall(f"c{i}", "get_job", {"job_id": 10**9})]) for i in range(6)]
    llm = ScriptedLLM(looping + [LLMResponse(text="I couldn't find that job.")])
    events = list(run_turn(llm, engine, user, None, "tell me about job 1000000000"))
    assert sum(e["type"] == "tool" for e in events) == 6
    assert llm.calls[-1]["allow_tools"] is False  # forced to answer on the last step
    tool_msg = llm.calls[1]["messages"][-1]
    assert "No job with id" in tool_msg["results"][0]["response"]["error"]


def test_conversation_ids_cannot_be_hijacked(engine, seeded):
    owner, intruder = uuid.uuid4(), uuid.uuid4()
    first = list(run_turn(ScriptedLLM([LLMResponse(text="hello")]), engine, owner, None, "secret"))
    conv = next(e["id"] for e in first if e["type"] == "conversation")
    events = list(run_turn(ScriptedLLM([LLMResponse(text="hi")]), engine, intruder, uuid.UUID(conv), "show me"))
    assert next(e["id"] for e in events if e["type"] == "conversation") != conv


def test_jobs_from_earlier_turns_can_be_cited(engine, seeded):
    """'Save the first one' cites a job that was found in the previous turn."""
    jid = seeded["job_ids"]["g1"]
    user = uuid.uuid4()
    first = list(run_turn(ScriptedLLM([
        LLMResponse(text="", tool_calls=[ToolCall("c1", "search_jobs", {"query": "machine learning intern", "level": "internship"})]),
        LLMResponse(text=f"Try [#{jid}]."),
    ]), engine, user, None, "ml internships"))
    conv = uuid.UUID(next(e["id"] for e in first if e["type"] == "conversation"))
    second = list(run_turn(ScriptedLLM([LLMResponse(text=f"Sure, here it is again: [#{jid}].")]), engine, user, conv, "show it again"))
    msg = next(e for e in second if e["type"] == "message")
    assert f"[#{jid}]" in msg["text"]
    assert [c["id"] for c in msg["jobs"]] == [jid]
