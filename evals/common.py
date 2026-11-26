"""Shared eval plumbing: a separate eval database loaded from a frozen corpus snapshot,
so results are reproducible even though the live index changes every few hours."""
import gzip
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

EVALS = Path(__file__).resolve().parent
CORPUS = EVALS / "data" / "corpus.jsonl.gz"


def eval_db_url() -> str:
    if os.environ.get("EVAL_DATABASE_URL"):
        url = os.environ["EVAL_DATABASE_URL"]
    else:
        from app.config import get_settings

        url = str(make_url(get_settings().database_url).set(database="internpilot_eval").render_as_string(hide_password=False))
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg://" + url[len(prefix):]
    return url


def read_corpus() -> list[dict]:
    with gzip.open(CORPUS, "rt") as f:
        return [json.loads(line) for line in f]


def prepare_eval_db() -> tuple[Engine, dict[str, int]]:
    """Create/migrate the eval DB and make sure it holds exactly the frozen corpus.

    Returns the engine and a map corpus key -> jobs.id."""
    from alembic import command
    from alembic.config import Config

    from ingest.normalize import RawJob
    from ingest.run import sync_company, upsert_company

    url = eval_db_url()
    u = make_url(url)
    admin = create_engine(u.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": u.database}).scalar():
            conn.execute(text(f'CREATE DATABASE "{u.database}"'))
    admin.dispose()

    cfg = Config(str(EVALS.parent / "alembic.ini"))
    cfg.set_main_option("script_location", str(EVALS.parent / "migrations"))
    cfg.attributes["url"] = url
    command.upgrade(cfg, "head")

    engine = create_engine(url)
    corpus = read_corpus()
    with engine.connect() as conn:
        have = conn.execute(text("SELECT count(*) FROM jobs")).scalar()
    if have != len(corpus):
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE companies, jobs RESTART IDENTITY CASCADE"))
        by_company: dict[tuple, list[dict]] = defaultdict(list)
        for d in corpus:
            by_company[(d["source"], d["board_token"], d["company"])].append(d)
        for i, ((source, token, name), docs) in enumerate(by_company.items(), 1):
            with engine.begin() as conn:
                cid = upsert_company(conn, {"name": name, "source": source, "board_token": token})
            raws = [
                RawJob(
                    external_id=d["external_id"], title=d["title"], location=d["location"],
                    description=d["description"], apply_url=d["apply_url"], department=d.get("department"),
                    posted_at=datetime.fromisoformat(d["posted_at"]) if d.get("posted_at") else None,
                    remote_hint=d["is_remote"], employment_hint="Intern" if d["level"] == "internship" else None,
                )
                for d in docs
            ]
            sync_company(engine, cid, name, raws)
            print(f"  loaded {i}/{len(by_company)} companies", end="\r")
        print()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT c.source || ':' || c.board_token || ':' || j.external_id AS key, j.id
                FROM jobs j JOIN companies c ON c.id = j.company_id
                """
            )
        ).all()
    return engine, dict(rows)
