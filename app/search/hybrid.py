"""Hybrid retrieval in a single Postgres round-trip.

    vector top-K (pgvector HNSW, cosine)  ─┐
                                           ├─ Reciprocal Rank Fusion ─► cross-encoder rerank ─► personalise
    keyword top-K (tsvector, OR-query)    ─┘

Strategies exist separately so the eval can compare them on the same queries:
keyword | vector | hybrid | hybrid_rerank (default).
"""
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import Connection, text

from app.config import get_settings
from app.db.session import vec_literal
from app.search import embed
from app.search.personalise import UserContext, personalise
from ingest.normalize import location_patterns

STRATEGIES = ("keyword", "vector", "hybrid", "hybrid_rerank")
RRF_K = 60


@dataclass
class Filters:
    level: str = "any"  # internship | early_career | not_senior | any
    remote_only: bool = False
    location: str | None = None
    company: str | None = None
    exclude_ids: list[int] = field(default_factory=list)


def _where(f: Filters, params: dict) -> str:
    clauses = ["j.is_active"]
    if f.level == "internship":
        clauses.append("j.level = 'internship'")
    elif f.level == "early_career":
        clauses.append("j.level IN ('internship', 'entry')")
    elif f.level == "not_senior":
        clauses.append("j.level <> 'senior'")
    if f.remote_only:
        clauses.append("j.is_remote")
    if f.location:
        params["loc_patterns"] = [f"%{p}%" for p in location_patterns(f.location)]
        loc = "j.location ILIKE ANY(:loc_patterns)"
        if f.location.strip().lower() == "india":
            loc = f"(j.in_india OR {loc})"
        clauses.append(loc)
    if f.company:
        params["company"] = f"%{f.company.strip()}%"
        clauses.append("c.name ILIKE :company")
    if f.exclude_ids:
        params["exclude_ids"] = list(f.exclude_ids)
        clauses.append("NOT (j.id = ANY(:exclude_ids))")
    return " AND ".join(clauses)


# Rank inside a small LIMITed subquery, so the outer window function never forces a
# full sort of the table and the ORDER BY ... LIMIT can use the HNSW / GIN indexes.
_VEC = """
vec AS (
    SELECT id, row_number() OVER (ORDER BY dist) AS rnk FROM (
        SELECT j.id, j.embedding <=> CAST(:qvec AS vector) AS dist
        FROM jobs j JOIN companies c ON c.id = j.company_id
        WHERE {where}
        ORDER BY dist
        LIMIT :k
    ) s
)"""

# plainto_tsquery ANDs every term; a chatty query ("remote backend internship java")
# would then match almost nothing. Rewriting & -> | gives OR semantics, and ts_rank_cd
# still rewards documents that match more (and rarer, title-weighted) terms.
_KW = """
kw AS (
    SELECT id, row_number() OVER (ORDER BY rank DESC) AS rnk FROM (
        SELECT j.id, ts_rank_cd(j.tsv, q.query, 32) AS rank
        FROM jobs j JOIN companies c ON c.id = j.company_id,
             (SELECT CAST(replace(CAST(plainto_tsquery('english', :qtext) AS text), '&', '|')
                     AS tsquery) AS query) q
        WHERE {where} AND j.tsv @@ q.query
        ORDER BY rank DESC
        LIMIT :k
    ) s
)"""

_SELECT = """
SELECT j.id, j.title, c.name AS company, j.location, j.is_remote, j.in_india, j.level,
       j.skills, j.posted_at, j.apply_url, left(j.description, 1200) AS snippet,
       f.score AS retrieval_score
       {user_sim}
FROM fused f
JOIN jobs j ON j.id = f.id
JOIN companies c ON c.id = j.company_id
ORDER BY f.score DESC
LIMIT :n
"""


def _sql(strategy: str, where: str, with_user: bool) -> str:
    parts, sources = [], []
    if strategy in ("vector", "hybrid", "hybrid_rerank"):
        parts.append(_VEC.format(where=where))
        sources.append("vec")
    if strategy in ("keyword", "hybrid", "hybrid_rerank"):
        parts.append(_KW.format(where=where))
        sources.append("kw")
    union = " UNION ALL ".join(f"SELECT id, rnk FROM {s}" for s in sources)
    fused = f"""
fused AS (
    SELECT id, SUM(1.0 / (:rrf_k + rnk)) AS score
    FROM ({union}) u
    GROUP BY id
)"""
    user_sim = ", 1 - (j.embedding <=> CAST(:uvec AS vector)) AS user_sim" if with_user else ""
    return "WITH " + ",".join(parts + [fused]) + _SELECT.format(user_sim=user_sim)


def retrieve(
    conn: Connection,
    query: str,
    filters: Filters | None = None,
    strategy: str = "hybrid_rerank",
    n: int = 30,
    k: int = 50,
    user: UserContext | None = None,
    rerank_pool: int = 20,
) -> list[dict]:
    """Top-n candidates before personalisation, ordered by the chosen strategy.

    hybrid_rerank fuses, then lets the cross-encoder re-order a pool of max(n, rerank_pool)
    so it can pull in documents fusion ranked just below the cut."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if strategy == "hybrid_rerank" and not get_settings().rerank_enabled:
        strategy = "hybrid"
    filters = filters or Filters()
    fetch = max(n, rerank_pool) if strategy == "hybrid_rerank" else n
    params: dict = {"qtext": query, "k": k, "n": fetch, "rrf_k": RRF_K}
    where = _where(filters, params)
    if strategy != "keyword":
        params["qvec"] = vec_literal(embed.embed_query(query))
    with_user = user is not None and user.vector is not None
    if with_user:
        params["uvec"] = vec_literal(user.vector)

    # Filtered HNSW scans can return fewer than k rows; iterative scans (pgvector >= 0.8)
    # keep walking the graph until enough rows pass the WHERE clause.
    conn.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
    conn.execute(text("SET LOCAL hnsw.ef_search = 100"))
    rows = conn.execute(text(_sql(strategy, where, with_user)), params).mappings().all()
    cands = [dict(r) for r in rows]

    if strategy == "hybrid_rerank" and cands:
        docs = [
            embed.rerank_text(c["title"], c["company"], c["location"], c["skills"], c["snippet"])
            for c in cands
        ]
        for c, s in zip(cands, embed.rerank(query, docs)):
            c["rerank_score"] = s
        cands.sort(key=lambda c: c["rerank_score"], reverse=True)
    return cands[:n]


def _family(c: dict) -> tuple[str, str]:
    """Same company + same title (ignoring "(2027 Start)" and a trailing "- <city>") = one role."""
    title = re.sub(r"\(.*?\)|\[.*?\]", " ", c["title"])
    parts = re.split(r"\s+[-–|]\s+", title)
    if len(parts) > 1 and parts[-1].strip().lower() in (c.get("location") or "").lower():
        parts = parts[:-1]
    return c["company"].lower(), re.sub(r"[^a-z0-9]+", " ", " ".join(parts).lower()).strip()


def collapse_duplicates(ranked: list[dict]) -> list[dict]:
    """Many companies post one role per city; show it once and list the other locations."""
    out: list[dict] = []
    first: dict[tuple, dict] = {}
    for c in ranked:
        key = _family(c)
        if key in first:
            first[key].setdefault("other_locations", []).append(c["location"])
            continue
        first[key] = c
        out.append(c)
    return out


def search(
    conn: Connection,
    query: str,
    filters: Filters | None = None,
    limit: int = 8,
    user: UserContext | None = None,
    strategy: str = "hybrid_rerank",
) -> list[dict]:
    # more than `limit`: personalisation needs room to re-order, and duplicates get collapsed
    cands = retrieve(conn, query, filters, strategy=strategy, n=max(24, limit * 3), user=user)
    ranked = personalise(cands, user, now=datetime.now(timezone.utc))
    return collapse_duplicates(ranked)[:limit]
