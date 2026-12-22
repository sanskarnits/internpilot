import pytest

from app.search.hybrid import STRATEGIES, Filters, retrieve, search
from app.search.personalise import UserContext


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_finds_the_obvious_match(engine, seeded, strategy):
    with engine.begin() as conn:
        rows = retrieve(conn, "backend internship java spring boot", Filters(), strategy=strategy, n=5)
    assert rows, strategy
    assert rows[0]["id"] == seeded["job_ids"]["a1"], [r["title"] for r in rows]


def test_filters(engine, seeded):
    # Other tests add jobs to the same DB, so assert properties, not exact sets.
    j = seeded["job_ids"]
    with engine.begin() as conn:
        interns = search(conn, "engineer", Filters(level="internship"), limit=20)
        assert all(r["level"] == "internship" for r in interns)
        assert {j["a1"], j["a3"], j["g1"]} <= {r["id"] for r in interns}

        remote = search(conn, "engineer", Filters(remote_only=True, level="any"), limit=20)
        assert all(r["is_remote"] for r in remote)
        assert {j["a3"], j["g2"]} <= {r["id"] for r in remote}

        india = search(conn, "engineer", Filters(location="india", level="any"), limit=20)
        assert all(r["in_india"] for r in india)
        assert j["a1"] in {r["id"] for r in india} and j["g1"] not in {r["id"] for r in india}

        bangalore = search(conn, "engineer", Filters(location="Bangalore", level="any"), limit=20)
        assert {r["id"] for r in bangalore} == {j["a1"], j["a2"]}

        excluded = search(conn, "backend internship java", Filters(exclude_ids=[j["a1"]]), limit=20)
        assert j["a1"] not in {r["id"] for r in excluded}


def test_personalised_search_reports_matched_skills(engine, seeded):
    with engine.begin() as conn:
        rows = search(conn, "internship", Filters(level="internship"), limit=3,
                      user=UserContext(vector=None, skills=["Python", "PyTorch"]))
    ml = next(r for r in rows if r["id"] == seeded["job_ids"]["g1"])
    assert "Python" in ml["matched_skills"] and "PyTorch" in ml["matched_skills"]


def test_rerank_disabled_skips_cross_encoder(engine, seeded, monkeypatch):
    from app.config import get_settings
    from app.search import embed

    monkeypatch.setenv("RERANK_ENABLED", "false")
    get_settings.cache_clear()
    monkeypatch.setattr(embed, "rerank", lambda *a, **kw: pytest.fail("rerank should be skipped"))
    try:
        with engine.begin() as conn:
            rows = retrieve(conn, "backend internship java spring boot", Filters(), strategy="hybrid_rerank", n=5)
        assert rows and rows[0]["id"] == seeded["job_ids"]["a1"]
        assert "rerank_score" not in rows[0]
    finally:
        monkeypatch.delenv("RERANK_ENABLED", raising=False)
        get_settings.cache_clear()
