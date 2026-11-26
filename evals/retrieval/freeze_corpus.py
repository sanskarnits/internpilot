"""Snapshot part of the live index into evals/data/corpus.jsonl.gz (run rarely, commit the file).

All internship/entry-level jobs are kept (that's what users search for) plus a seeded random
sample of other roles as realistic distractors."""
import gzip
import json
import random
import sys

from sqlalchemy import text

from app.db.session import get_engine
from evals.common import CORPUS


def main(n_other: int = 2500, seed: int = 7) -> None:
    with get_engine().connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT c.source, c.board_token, c.name AS company, j.external_id, j.title, j.location,
                       left(j.description, 3000) AS description, j.apply_url, j.department,
                       j.is_remote, j.level, j.posted_at
                FROM jobs j JOIN companies c ON c.id = j.company_id
                WHERE j.is_active
                ORDER BY c.source, c.board_token, j.external_id
                """
            )
        ).mappings().all()
    early = [dict(r) for r in rows if r["level"] in ("internship", "entry")]
    other = [dict(r) for r in rows if r["level"] not in ("internship", "entry")]
    random.Random(seed).shuffle(other)
    docs = early + other[:n_other]
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CORPUS, "wt") as f:
        for d in docs:
            d["posted_at"] = d["posted_at"].isoformat() if d["posted_at"] else None
            d["key"] = f"{d['source']}:{d['board_token']}:{d['external_id']}"
            f.write(json.dumps(d) + "\n")
    print(f"froze {len(docs)} jobs ({len(early)} internship/entry + {min(n_other, len(other))} others) -> {CORPUS}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
