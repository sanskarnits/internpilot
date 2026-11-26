"""Integration tests run against a separate database (never the dev one) and a fake LLM."""
import os

TEST_DB = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://internpilot:internpilot@localhost:5433/internpilot_test"
)
os.environ["DATABASE_URL"] = TEST_DB
os.environ["GEMINI_API_KEY"] = ""

import pytest  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

from app.config import get_settings  # noqa: E402


def _create_db_if_missing(url: str) -> None:
    u = make_url(get_settings().database_url)
    admin = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": u.database}).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{u.database}"'))
    admin.dispose()


@pytest.fixture(scope="session")
def engine():
    try:
        _create_db_if_missing(TEST_DB)
    except Exception as e:  # pragma: no cover - no Postgres available
        pytest.skip(f"Postgres not available: {e}")
    from alembic import command
    from alembic.config import Config

    cfg = Config("alembic.ini")
    cfg.attributes["url"] = get_settings().database_url
    command.upgrade(cfg, "head")
    from app.db.session import get_engine

    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(text("TRUNCATE companies, jobs, users, agent_runs RESTART IDENTITY CASCADE"))
    return eng


@pytest.fixture(scope="session")
def seeded(engine):
    """A tiny but realistic corpus, ingested through the real pipeline."""
    from datetime import datetime, timezone

    from ingest.normalize import RawJob
    from ingest.run import sync_company, upsert_company

    now = datetime.now(timezone.utc)
    corpus = {
        "Acme": [
            RawJob("a1", "Software Engineer Intern - Backend", "Bengaluru, India",
                   "Build REST APIs in Java and Spring Boot with PostgreSQL. Internship for students.", "https://example.com/a1", posted_at=now),
            RawJob("a2", "Senior Backend Engineer", "Bengaluru, India",
                   "Lead backend teams. Java, Kafka, Kubernetes, distributed systems.", "https://example.com/a2", posted_at=now),
            RawJob("a3", "Frontend Engineering Intern", "Remote", "React, TypeScript, CSS.", "https://example.com/a3",
                   remote_hint=True, posted_at=now),
        ],
        "Globex": [
            RawJob("g1", "Machine Learning Intern", "San Francisco, CA",
                   "Train PyTorch models, LLMs and embeddings for recommender systems. Python.", "https://example.com/g1", posted_at=now),
            RawJob("g2", "New Grad Data Engineer", "Remote - India",
                   "SQL, Airflow, Spark and Python data pipelines.", "https://example.com/g2", remote_hint=True, posted_at=now),
            RawJob("g3", "Account Executive", "London, UK", "Sell our product to enterprises.", "https://example.com/g3", posted_at=now),
        ],
    }
    ids = {}
    for name, raws in corpus.items():
        with engine.begin() as conn:
            cid = upsert_company(conn, {"name": name, "source": "greenhouse", "board_token": name.lower()})
        sync_company(engine, cid, name, raws)
        ids[name] = cid
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT external_id, id FROM jobs")).all()
    return {"company_ids": ids, "job_ids": dict(rows), "corpus": corpus}
