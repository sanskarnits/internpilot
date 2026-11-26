import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def session():
    return {"X-User-Id": client.post("/api/session").json()["user_id"]}


def test_health_and_stats(engine, seeded):
    assert client.get("/healthz").json() == {"ok": True}
    s = client.get("/api/stats").json()
    assert s["active_jobs"] >= 6 and s["companies"] >= 2


def test_search_endpoint(engine, seeded):
    r = client.get("/api/search", params={"q": "machine learning intern", "level": "internship"})
    assert r.status_code == 200
    assert r.json()[0]["title"] == "Machine Learning Intern"
    assert client.get("/api/search", params={"q": "x", "strategy": "nope"}).status_code == 400


def test_save_feedback_memory_and_delete(engine, seeded):
    h = session()
    jid = seeded["job_ids"]["a1"]
    assert client.post("/api/saved", json={"job_id": jid}, headers=h).status_code == 200
    assert client.post("/api/saved", json={"job_id": 10**9}, headers=h).status_code == 404
    assert [j["id"] for j in client.get("/api/saved", headers=h).json()] == [jid]
    assert client.post("/api/feedback", json={"job_id": jid, "signal": -1}, headers=h).status_code == 200
    assert client.post("/api/feedback", json={"job_id": jid, "signal": 5}, headers=h).status_code == 422
    me = client.get("/api/me", headers=h).json()
    assert me["saved"] == [jid] and me["profile"] is None
    assert client.delete("/api/me", headers=h).json() == {"deleted": True}
    assert client.get("/api/me", headers=h).json()["saved"] == []


def test_bad_user_header(engine):
    assert client.get("/api/me", headers={"X-User-Id": "not-a-uuid"}).status_code == 400


def test_chat_without_llm_key_explains_instead_of_crashing(engine, seeded):
    r = client.post("/api/chat", json={"message": "hi"}, headers=session())
    events = [json.loads(line[6:]) for line in r.text.split("\n\n") if line.startswith("data: ")]
    assert events[0]["type"] == "message" and events[0]["error"] and "GEMINI_API_KEY" in events[0]["text"]
    assert events[-1]["type"] == "done"
