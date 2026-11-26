"""Ingest pipeline: fetch -> normalise -> embed what changed -> upsert -> deactivate stale.

    uv run python -m ingest.run                    # all companies in companies.yaml
    uv run python -m ingest.run --only stripe,notion
    uv run python -m ingest.run --extract 40       # + LLM extraction for up to 40 internship posts

Idempotent: re-running with unchanged postings re-embeds nothing and inserts nothing.
Safe: a company whose fetch fails keeps its jobs; only a successful fetch can deactivate.
"""
import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yaml
from sqlalchemy import Connection, Engine, text

from app.db.session import get_engine, vec_literal
from app.search.embed import embed_passages, job_text
from ingest.connectors import FETCHERS
from ingest.connectors.base import client
from ingest.normalize import NormalizedJob, RawJob, normalize

log = logging.getLogger("ingest")
COMPANIES_FILE = Path(__file__).with_name("companies.yaml")


@dataclass
class Stats:
    fetched: int = 0
    inserted_or_changed: int = 0
    unchanged: int = 0
    deactivated: int = 0


def load_companies(only: set[str] | None = None) -> list[dict]:
    companies = yaml.safe_load(COMPANIES_FILE.read_text())["companies"]
    if only:
        companies = [c for c in companies if c["board_token"] in only or c["name"].lower() in only]
    return companies


def upsert_company(conn: Connection, c: dict) -> int:
    return conn.execute(
        text(
            """
            INSERT INTO companies (name, source, board_token)
            VALUES (:name, :source, :board_token)
            ON CONFLICT (source, board_token) DO UPDATE SET name = EXCLUDED.name
            RETURNING id
            """
        ),
        c,
    ).scalar_one()


UPSERT_JOB = text(
    """
    INSERT INTO jobs (company_id, external_id, title, department, location, description,
                      apply_url, is_remote, in_india, level, skills, posted_at,
                      content_hash, embedding)
    VALUES (:company_id, :external_id, :title, :department, :location, :description,
            :apply_url, :is_remote, :in_india, :level, :skills, :posted_at,
            :content_hash, CAST(:embedding AS vector))
    ON CONFLICT (company_id, external_id) DO UPDATE SET
        title = EXCLUDED.title, department = EXCLUDED.department,
        location = EXCLUDED.location, description = EXCLUDED.description,
        apply_url = EXCLUDED.apply_url, is_remote = EXCLUDED.is_remote,
        in_india = EXCLUDED.in_india, level = EXCLUDED.level, skills = EXCLUDED.skills,
        posted_at = EXCLUDED.posted_at, content_hash = EXCLUDED.content_hash,
        embedding = EXCLUDED.embedding, last_seen_at = now(), is_active = TRUE
    """
)


def sync_company(engine: Engine, company_id: int, company_name: str, raws: list[RawJob]) -> Stats:
    stats = Stats(fetched=len(raws))
    jobs: dict[str, NormalizedJob] = {}
    for r in raws:
        if r.title and r.apply_url:
            n = normalize(r)
            jobs[n.external_id] = n  # a board can list the same id twice; keep one

    with engine.connect() as conn:
        existing = dict(
            conn.execute(
                text("SELECT external_id, content_hash FROM jobs WHERE company_id = :c"),
                {"c": company_id},
            ).all()
        )

    changed = [j for j in jobs.values() if existing.get(j.external_id) != j.content_hash]
    unchanged_ids = [j.external_id for j in jobs.values() if existing.get(j.external_id) == j.content_hash]

    vectors = embed_passages(
        [job_text(j.title, company_name, j.location, j.skills, j.description) for j in changed]
    ) if changed else []

    with engine.begin() as conn:
        if changed:
            conn.execute(
                UPSERT_JOB,
                [
                    {
                        "company_id": company_id,
                        "external_id": j.external_id,
                        "title": j.title,
                        "department": j.department,
                        "location": j.location,
                        "description": j.description,
                        "apply_url": j.apply_url,
                        "is_remote": j.is_remote,
                        "in_india": j.in_india,
                        "level": j.level,
                        "skills": j.skills,
                        "posted_at": j.posted_at,
                        "content_hash": j.content_hash,
                        "embedding": vec_literal(v),
                    }
                    for j, v in zip(changed, vectors)
                ],
            )
        if unchanged_ids:
            conn.execute(
                text(
                    """
                    UPDATE jobs SET last_seen_at = now(), is_active = TRUE
                    WHERE company_id = :c AND external_id = ANY(:ids)
                    """
                ),
                {"c": company_id, "ids": unchanged_ids},
            )
        stats.deactivated = conn.execute(
            text(
                """
                UPDATE jobs SET is_active = FALSE
                WHERE company_id = :c AND is_active AND NOT (external_id = ANY(:ids))
                """
            ),
            {"c": company_id, "ids": list(jobs.keys())},
        ).rowcount
        conn.execute(
            text(
                "UPDATE companies SET last_fetched_at = now(), last_fetch_error = NULL WHERE id = :c"
            ),
            {"c": company_id},
        )
    stats.inserted_or_changed = len(changed)
    stats.unchanged = len(unchanged_ids)
    return stats


def _fetch(company: dict) -> tuple[dict, list[RawJob] | None, str | None]:
    try:
        with client() as http:
            return company, FETCHERS[company["source"]](http, company["board_token"]), None
    except Exception as e:  # network errors, bad JSON, 404 for a removed board
        return company, None, f"{type(e).__name__}: {e}"[:500]


def run(engine: Engine, companies: list[dict], workers: int = 6) -> Stats:
    total = Stats()
    with engine.begin() as conn:
        ids = {(c["source"], c["board_token"]): upsert_company(conn, c) for c in companies}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch, c) for c in companies]
        for fut in as_completed(futures):
            company, raws, error = fut.result()
            cid = ids[(company["source"], company["board_token"])]
            if error is not None:
                log.warning("fetch failed for %s: %s", company["board_token"], error)
                with engine.begin() as conn:
                    conn.execute(
                        text("UPDATE companies SET last_fetch_error = :e WHERE id = :c"),
                        {"e": error, "c": cid},
                    )
                continue
            s = sync_company(engine, cid, company["name"], raws)
            log.info(
                "%-24s fetched=%4d new/changed=%4d unchanged=%4d deactivated=%3d",
                company["board_token"], s.fetched, s.inserted_or_changed, s.unchanged, s.deactivated,
            )
            for f in ("fetched", "inserted_or_changed", "unchanged", "deactivated"):
                setattr(total, f, getattr(total, f) + getattr(s, f))
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "fastembed"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="comma-separated board tokens")
    p.add_argument("--extract", type=int, default=0, help="LLM-extract up to N internship posts")
    args = p.parse_args()

    engine = get_engine()
    only = {s.strip().lower() for s in args.only.split(",")} if args.only else None
    t0 = time.time()
    total = run(engine, load_companies(only))
    log.info(
        "DONE in %.0fs: fetched=%d new/changed=%d unchanged=%d deactivated=%d",
        time.time() - t0, total.fetched, total.inserted_or_changed, total.unchanged, total.deactivated,
    )
    if args.extract:
        from app.llm.base import LLMError
        from ingest.extract import extract_pending

        try:
            n = extract_pending(engine, limit=args.extract)
            log.info("LLM-extracted %d postings", n)
        except LLMError as e:
            log.warning("skipping LLM extraction: %s", e)


if __name__ == "__main__":
    main()
