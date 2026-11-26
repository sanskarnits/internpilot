import uuid

from app.agent.loop import ground
from app.agent.tools import TOOL_SPECS, ToolContext, execute


def test_ground_removes_ids_no_tool_returned():
    seen = {12: {}, 40: {}}
    text, cited, bad = ground("Try [#12] and [#999], also [#40] and [#12] again.", seen)
    assert cited == [12, 40]
    assert bad == [999]
    assert "[#999]" not in text and "[#12]" in text


def test_tool_schemas_are_clean_objects():
    names = {t.name for t in TOOL_SPECS}
    assert {"search_jobs", "get_job", "analyze_fit", "save_job", "remember_preference"} <= names
    for t in TOOL_SPECS:
        assert t.parameters["type"] == "object"
        assert "title" not in t.parameters
    search = next(t for t in TOOL_SPECS if t.name == "search_jobs")
    assert search.parameters["required"] == ["query"]
    assert search.parameters["properties"]["level"]["enum"] == ["internship", "early_career", "not_senior", "any"]


def test_execute_reports_errors_as_data():
    ctx = ToolContext(engine=None, user_id=uuid.uuid4())
    assert "Unknown tool" in execute(ctx, "delete_everything", {})["error"]
    assert "Invalid arguments" in execute(ctx, "search_jobs", {"limit": 3})["error"]
    assert "Invalid arguments" in execute(ctx, "search_jobs", {"query": "x", "limit": 500})["error"]


def test_inline_refs_flattens_nested_models():
    from app.llm.gemini import inline_refs
    from evals.retrieval.label import Judgments

    flat = inline_refs(Judgments.model_json_schema())
    assert "$defs" not in str(flat) and "$ref" not in str(flat)
    assert flat["properties"]["grades"]["items"]["properties"]["grade"]["maximum"] == 2
