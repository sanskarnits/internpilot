"""Score every retrieval strategy on the frozen corpus + labelled queries.

    uv run python -m evals.retrieval.run_retrieval

Metrics at depth 10 (graded labels 0/1/2):
  nDCG@10   gain 2^g - 1, ideal ranking from all judged docs for the query
  Recall@10 share of the query's highly relevant (grade 2) docs found in the top 10
  MRR       1 / rank of the first highly relevant doc
Queries with no highly relevant doc are left out of Recall/MRR (nothing to find).
"""
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from app.search.hybrid import STRATEGIES, Filters, retrieve
from evals.common import prepare_eval_db
from evals.retrieval.label import QRELS, QUERIES, load_jsonl

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
REPORT = HERE.parent / "report.md"
K = 10


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def score_query(ranked_keys: list[str], judged: dict[str, int]) -> dict:
    grades = [judged.get(k, 0) for k in ranked_keys[:K]]
    ideal = dcg(sorted(judged.values(), reverse=True)[:K])
    rel = {k for k, g in judged.items() if g == 2}
    first = next((i for i, k in enumerate(ranked_keys[:K]) if k in rel), None)
    return {
        "ndcg": dcg(grades) / ideal if ideal > 0 else None,
        "recall": len(rel & set(ranked_keys[:K])) / len(rel) if rel else None,
        "mrr": (1 / (first + 1) if first is not None else 0.0) if rel else None,
        "unjudged": sum(k not in judged for k in ranked_keys[:K]),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true", help="exit 1 if hybrid+rerank is worse than vector-only")
    args = ap.parse_args()
    queries = load_jsonl(QUERIES)
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for r in load_jsonl(QRELS):
        qrels[r["qid"]][r["key"]] = r["grade"]
    if not qrels:
        raise SystemExit("No labels yet: run `python -m evals.retrieval.label` first.")
    engine, id_of = prepare_eval_db()
    key_of = {v: k for k, v in id_of.items()}

    # warm up models so the first strategy isn't charged for loading them
    with engine.begin() as conn:
        retrieve(conn, "warm up", Filters(), strategy="hybrid_rerank", n=5)

    summary, per_query = {}, defaultdict(dict)
    for strategy in STRATEGIES:
        scores, latencies = [], []
        for q in queries:
            t0 = time.perf_counter()
            with engine.begin() as conn:
                rows = retrieve(conn, q["query"], Filters(**q["filters"]), strategy=strategy, n=K)
            latencies.append((time.perf_counter() - t0) * 1000)
            s = score_query([key_of[r["id"]] for r in rows], qrels.get(q["qid"], {}))
            scores.append(s)
            per_query[q["qid"]][strategy] = s["ndcg"]
        summary[strategy] = {
            "ndcg@10": mean(s["ndcg"] for s in scores),
            "recall@10": mean(s["recall"] for s in scores),
            "mrr": mean(s["mrr"] for s in scores),
            "p50_ms": statistics.median(latencies),
            "unjudged_in_top10": sum(s["unjudged"] for s in scores),
        }

    n_labels = sum(len(v) for v in qrels.values())
    meta = {"queries": len(queries), "labels": n_labels, "corpus_jobs": len(id_of)}
    RESULTS.write_text(json.dumps({"meta": meta, "summary": summary, "per_query_ndcg": per_query}, indent=2))

    lines = [
        "| Strategy | nDCG@10 | Recall@10 | MRR | p50 latency |",
        "|---|---|---|---|---|",
    ]
    names = {"keyword": "Keyword only (Postgres FTS)", "vector": "Vector only (pgvector, bge-small)",
             "hybrid": "Hybrid (RRF of both)", "hybrid_rerank": "Hybrid + cross-encoder rerank"}
    for s in STRATEGIES:
        m = summary[s]
        lines.append(f"| {names[s]} | {m['ndcg@10']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} | {m['p50_ms']:.0f} ms |")
    table = "\n".join(lines)
    print(table)
    print(f"\n{meta['queries']} queries, {meta['labels']} graded labels, {meta['corpus_jobs']} jobs in the frozen corpus")

    block = (
        "<!-- retrieval:start -->\n"
        f"{meta['queries']} queries · {meta['labels']} graded (query, job) labels · "
        f"{meta['corpus_jobs']:,} jobs in the frozen corpus\n\n{table}\n<!-- retrieval:end -->"
    )
    text = REPORT.read_text() if REPORT.exists() else "# Eval report\n\n## Retrieval\n\n<!-- retrieval:start -->\n<!-- retrieval:end -->\n"
    start, end = text.index("<!-- retrieval:start -->"), text.index("<!-- retrieval:end -->") + len("<!-- retrieval:end -->")
    REPORT.write_text(text[:start] + block + text[end:])

    if args.gate and summary["hybrid_rerank"]["ndcg@10"] < summary["vector"]["ndcg@10"]:
        raise SystemExit("quality gate failed: hybrid_rerank nDCG@10 is below vector-only")


if __name__ == "__main__":
    main()
