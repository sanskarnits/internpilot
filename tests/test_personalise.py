from datetime import datetime, timedelta, timezone

import numpy as np

from app.search.personalise import UserContext, build_user_vector, personalise, skill_overlap

NOW = datetime(2026, 11, 26, tzinfo=timezone.utc)


def cand(i, rel, skills, user_sim=0.5, days=1):
    return {"id": i, "rerank_score": rel, "skills": skills, "user_sim": user_sim,
            "posted_at": NOW - timedelta(days=days)}


def test_anonymous_ranking_follows_relevance():
    out = personalise([cand(1, 0.1, []), cand(2, 0.9, [])], None, NOW)
    assert [c["id"] for c in out] == [2, 1]


def test_skills_and_profile_can_reorder_close_candidates():
    user = UserContext(vector=[1.0, 0.0], skills=["Java", "SQL"])
    a = cand(1, 0.80, ["Python", "PyTorch"], user_sim=0.2)
    b = cand(2, 0.78, ["Java", "SQL"], user_sim=0.9)
    c = cand(3, 0.10, ["Go"], user_sim=0.1)
    out = personalise([a, b, c], user, NOW)
    assert out[0]["id"] == 2
    assert out[0]["matched_skills"] == ["Java", "SQL"]


def test_skill_overlap():
    score, matched, missing = skill_overlap(["java", "SQL"], ["Java", "Kafka"])
    assert score == 0.5 and matched == ["Java"] and missing == ["Kafka"]


def test_user_vector_moves_towards_likes_and_away_from_dislikes():
    v = build_user_vector([1.0, 0.0], liked=[[0.0, 1.0]], disliked=[])
    assert v[1] > 0 and abs(np.linalg.norm(v) - 1) < 1e-6
    w = build_user_vector([1.0, 0.0], liked=[], disliked=[[0.0, 1.0]])
    assert w[1] < 0
    assert build_user_vector(None, [], []) is None


def test_collapse_duplicates_merges_city_variants_only():
    from app.search.hybrid import collapse_duplicates

    rows = [
        {"title": "Software Engineering Intern (2027 Start) - Aarhus", "company": "Databricks", "location": "Aarhus, Denmark"},
        {"title": "Software Engineering Intern (2027)", "company": "Databricks", "location": "Bellevue, Washington"},
        {"title": "Software Engineer - Backend", "company": "Databricks", "location": "Amsterdam"},
        {"title": "Software Engineer - Frontend", "company": "Databricks", "location": "Amsterdam"},
        {"title": "Software Engineering Intern (2027)", "company": "Other Co", "location": "Pune"},
    ]
    out = collapse_duplicates(rows)
    assert [r["title"] for r in out] == [
        "Software Engineering Intern (2027 Start) - Aarhus",
        "Software Engineer - Backend",
        "Software Engineer - Frontend",
        "Software Engineering Intern (2027)",
    ]
    assert out[0]["other_locations"] == ["Bellevue, Washington"]
