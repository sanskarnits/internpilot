from sqlalchemy import text

from ingest.normalize import RawJob
from ingest.run import sync_company, upsert_company


def test_ingest_is_idempotent_and_deactivates_removed_jobs(engine):
    with engine.begin() as conn:
        cid = upsert_company(conn, {"name": "Initech", "source": "lever", "board_token": "initech"})
    raws = [
        RawJob("i1", "Backend Intern", "Pune, India", "Python and SQL", "https://example.com/i1"),
        RawJob("i2", "Data Intern", "Remote", "SQL dashboards", "https://example.com/i2", remote_hint=True),
    ]
    s1 = sync_company(engine, cid, "Initech", raws)
    assert (s1.inserted_or_changed, s1.unchanged, s1.deactivated) == (2, 0, 0)

    s2 = sync_company(engine, cid, "Initech", raws)
    assert (s2.inserted_or_changed, s2.unchanged, s2.deactivated) == (0, 2, 0)

    edited = [RawJob("i1", "Backend Intern", "Pune, India", "Python, SQL and Docker", "https://example.com/i1")]
    s3 = sync_company(engine, cid, "Initech", edited)
    assert (s3.inserted_or_changed, s3.unchanged, s3.deactivated) == (1, 0, 1)

    with engine.connect() as conn:
        rows = dict(conn.execute(text("SELECT external_id, is_active FROM jobs WHERE company_id = :c"), {"c": cid}).all())
        skills = conn.execute(text("SELECT skills FROM jobs WHERE company_id = :c AND external_id = 'i1'"), {"c": cid}).scalar()
    assert rows == {"i1": True, "i2": False}
    assert "Docker" in skills

    # the job comes back when the board lists it again
    s4 = sync_company(engine, cid, "Initech", raws)
    assert s4.deactivated == 0
    with engine.connect() as conn:
        assert conn.execute(text("SELECT bool_and(is_active) FROM jobs WHERE company_id = :c"), {"c": cid}).scalar()
