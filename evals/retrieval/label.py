"""Build relevance labels (qrels) by pooling + an LLM judge, then export a sample for a human check.

    uv run python -m evals.retrieval.label             # pool top-10 of every strategy, judge new pairs
    uv run python -m evals.retrieval.label --review 60 # write review_sample.csv to grade by hand
    uv run python -m evals.retrieval.label --agreement # judge-vs-human agreement on that sample

Pooling (TREC-style): every document any strategy ranks in its top 10 is judged, so all four
strategies are scored against the same complete-at-depth-10 labels. Judging is incremental:
pairs already in qrels.jsonl are never re-sent.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import text

from app.llm.base import LLMError, get_llm
from app.search.hybrid import STRATEGIES, Filters, retrieve
from evals.common import prepare_eval_db

HERE = Path(__file__).resolve().parent
QUERIES = HERE / "queries.jsonl"
QRELS = HERE / "qrels.jsonl"
REVIEW = HERE / "review_sample.csv"
DEPTH = 10

JUDGE_SYSTEM = """You grade search results for a job-search engine used by college students.
For each job, give a relevance grade for the query:
2 = the job is clearly what the searcher asked for (right kind of role and domain; respects any \
stated seniority, e.g. an internship query wants internships).
1 = related but a partial match (right domain but wrong seniority, or an adjacent role a searcher \
might still click).
0 = not what they asked for.
Judge only from the information shown. Return one grade for every job index."""


class Grade(BaseModel):
    index: int
    grade: int = Field(ge=0, le=2)


class Judgments(BaseModel):
    grades: list[Grade]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def describe(row: dict) -> str:
    snippet = " ".join(row["description"].split())[:350]
    return (
        f"{row['title']} | {row['company']} | {row['location'] or 'location n/a'} | level={row['level']}"
        f"{' | remote' if row['is_remote'] else ''} | skills: {', '.join(row['skills'][:8]) or 'n/a'}\n   {snippet}"
    )


def pool(engine, queries: list[dict]) -> dict[str, list[int]]:
    pools: dict[str, list[int]] = {}
    for q in queries:
        ids: list[int] = []
        for strategy in STRATEGIES:
            with engine.begin() as conn:
                for r in retrieve(conn, q["query"], Filters(**q["filters"]), strategy=strategy, n=DEPTH):
                    if r["id"] not in ids:
                        ids.append(r["id"])
        pools[q["qid"]] = ids
    return pools


def judge(engine, key_of: dict[int, str], queries, pools) -> int:
    llm = get_llm()
    done = {(r["qid"], r["key"]) for r in load_jsonl(QRELS)}
    added = 0
    for q in queries:
        todo = [jid for jid in pools[q["qid"]] if (q["qid"], key_of[jid]) not in done]
        if not todo:
            continue
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT j.id, j.title, c.name AS company, j.location, j.level, j.is_remote, j.skills,
                           left(j.description, 600) AS description
                    FROM jobs j JOIN companies c ON c.id = j.company_id WHERE j.id = ANY(:ids)
                    """
                ),
                {"ids": todo},
            ).mappings().all()
        by_id = {r["id"]: dict(r) for r in rows}
        listing = "\n".join(f"[{i}] {describe(by_id[jid])}" for i, jid in enumerate(todo))
        prompt = f'Query: "{q["query"]}" (filters: {json.dumps(q["filters"])})\n\nJobs:\n{listing}'
        try:
            out = llm.structured(JUDGE_SYSTEM, prompt, Judgments)
        except LLMError as e:
            print(f"{q['qid']}: judge failed ({e}); re-run later to continue")
            break
        grades = {g.index: g.grade for g in out.grades}
        with QRELS.open("a") as f:
            for i, jid in enumerate(todo):
                if i in grades:
                    f.write(json.dumps({"qid": q["qid"], "key": key_of[jid], "grade": grades[i], "judge": llm.model}) + "\n")
                    added += 1
        print(f"{q['qid']}: judged {len(grades)}/{len(todo)}")
        time.sleep(4)  # stay under free-tier requests/minute
    return added


def export_review(engine, key_of_inv: dict[str, int], n: int, seed: int = 1) -> None:
    qrels = load_jsonl(QRELS)
    queries = {q["qid"]: q for q in load_jsonl(QUERIES)}
    sample = random.Random(seed).sample(qrels, min(n, len(qrels)))
    with engine.connect() as conn, REVIEW.open("w", newline="") as f:
        w = csv.writer(f)
        # The judge's grade is deliberately NOT in the file, so it can't bias the human grader.
        w.writerow(["qid", "query", "key", "title", "company", "location", "level", "human_grade"])
        for r in sample:
            row = conn.execute(
                text("SELECT j.title, c.name, j.location, j.level FROM jobs j JOIN companies c ON c.id = j.company_id WHERE j.id = :i"),
                {"i": key_of_inv[r["key"]]},
            ).one()
            w.writerow([r["qid"], queries[r["qid"]]["query"], r["key"], *row, ""])
    print(f"wrote {REVIEW}: fill in human_grade (0 = not relevant, 1 = partial, 2 = clearly relevant), then run --agreement")


def agreement() -> None:
    judge = {(r["qid"], r["key"]): r["grade"] for r in load_jsonl(QRELS)}
    rows = [r for r in csv.DictReader(REVIEW.open()) if r["human_grade"].strip()]
    if not rows:
        print("no human grades yet")
        return
    pairs = [(int(r["human_grade"]), judge[(r["qid"], r["key"])]) for r in rows]
    exact = sum(h == j for h, j in pairs) / len(pairs)
    binary = sum((h > 0) == (j > 0) for h, j in pairs) / len(pairs)
    print(f"{len(rows)} pairs: exact agreement {exact:.0%}, relevant/not-relevant agreement {binary:.0%}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--review", type=int, default=0)
    p.add_argument("--agreement", action="store_true")
    a = p.parse_args()
    if a.agreement:
        return agreement()
    engine, id_of = prepare_eval_db()
    key_of = {v: k for k, v in id_of.items()}
    if a.review:
        return export_review(engine, id_of, a.review)
    queries = load_jsonl(QUERIES)
    pools = pool(engine, queries)
    print(f"pooled {sum(len(v) for v in pools.values())} (query, job) pairs")
    print(f"added {judge(engine, key_of, queries, pools)} judgments -> {QRELS}")


if __name__ == "__main__":
    main()
