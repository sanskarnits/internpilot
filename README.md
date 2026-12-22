# InternPilot

**Chat to find internships.** InternPilot is a conversational agent that searches a live index of
real job postings, ranks them for *you* (your resume and your 👍/👎), explains fit and skill gaps,
and remembers your preferences across chats.

<!-- live-link -->
**Live demo:** [internpilot-mzyl.onrender.com](https://internpilot-mzyl.onrender.com/) · **Eval report:** [evals/report.md](evals/report.md)

| | |
|---|---|
| **Index** | 16,500+ live postings from 148 companies (Greenhouse, Lever, Ashby public job-board APIs), refreshed every 6 h |
| **Search** | hybrid retrieval in Postgres: pgvector HNSW + full-text search, fused with Reciprocal Rank Fusion, cross-encoder rerank, personalisation |
| **Agent** | hand-written tool-calling loop (7 tools), Pydantic-validated arguments, long- and short-term memory, grounding check on every answer |
| **Evals** | retrieval (nDCG@10 / Recall@10 / MRR over 40 labelled queries, 4 strategies) + agent (25 scripted conversations, deterministic checks) |
| **Stack** | Python 3.13, FastAPI, PostgreSQL 17 + pgvector, fastembed (ONNX), Gemini, Docker, GitHub Actions |

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest · every 6h (GitHub Actions)"]
        GH[Greenhouse API] --> N
        LV[Lever API] --> N
        AB[Ashby API] --> N
        N[normalise<br/>level · remote · India · skills] --> H{content_hash<br/>changed?}
        H -- yes --> E[embed<br/>bge-small 384-d] --> U[(upsert)]
        H -- no --> T[(touch last_seen)]
        U --> X[LLM extraction<br/>stipend · duration · eligibility]
    end

    subgraph PG["PostgreSQL + pgvector"]
        J[(jobs<br/>HNSW · GIN tsvector · GIN skills)]
        P[(profiles · memories · feedback<br/>conversations · messages · agent_runs)]
    end

    U --> J
    X --> J

    subgraph App["FastAPI"]
        UI[Chat UI · SSE] --> A[Agent loop]
        A <--> LLM[Gemini<br/>tool calls · structured output]
        A --> TL[tools: search_jobs · get_job · analyze_fit<br/>save_job · list_saved · remember_preference · give_feedback]
        TL --> S[hybrid search]
        S --> J
        TL --> P
        R[Resume PDF] --> RP[profile extraction<br/>+ embedding] --> P
    end
```

## How it works

### 1. A live, constantly changing index
`ingest/` pulls the **public** job-board APIs that companies publish for embedding their own
careers pages (`scripts/discover_companies.py` only keeps boards that actually answer).
Each posting is normalised into one shape. Rules label the level (internship / entry / mid /
senior), whether it is remote, whether it is in India, and the skills it needs (a 92-skill
taxonomy with guards against false positives such as "the *rest* of", "you will *excel*" or "*go*-to-market").

* **Idempotent.** Every posting has a `content_hash`. Unchanged postings are never re-embedded or re-sent
  to the LLM, so a re-run that finds no changes makes zero embedding or LLM calls.
* **Safe deactivation.** A job that disappears from its board is marked `is_active = false`, but
  only after a *successful* fetch of that board, so an API outage never wipes a company's jobs.
* **LLM extraction where rules fail.** For internship and entry-level postings, a structured-output call
  pulls stipend, duration and eligible graduation years. It is also gated by the content hash.

### 2. Tables and queries ([`migrations/versions/0001_init.py`](migrations/versions/0001_init.py))
The schema is written as plain SQL. Some highlights:
* `jobs.tsv` is a **generated column** (title weighted A, skills B, description C). Postgres keeps
  it in sync, with an `IMMUTABLE` wrapper around `array_to_string` so it is allowed in a generated column.
* Index choices follow the queries: **HNSW** (cosine) for vectors, **GIN** for `tsv` and `skills`,
  and a **partial index** `WHERE is_active` on `(level, is_remote)`, because nearly every query filters on those.
* `UNIQUE (company_id, external_id)` makes ingest an `INSERT … ON CONFLICT DO UPDATE`.
* `agent_runs` logs every turn (latency, tokens, tool calls, ungrounded ids). `/api/stats` reads from it.

### 3. Hybrid search ([`app/search/hybrid.py`](app/search/hybrid.py))
One SQL round-trip:

```
vector top-50  (embedding <=> query, HNSW)      ─┐
                                                 ├─ Reciprocal Rank Fusion (k=60) ─► cross-encoder rerank (top 20) ─► personalise
keyword top-50 (ts_rank_cd over an OR-tsquery)  ─┘
```

* **Why hybrid?** Each method fails differently. Keyword search on "intern" also matches
  *internal*, because the English stemmer maps both to `intern`. Vector search handles meaning but can
  miss exact tokens such as "Rust" or "Kafka". RRF merges the two rankings using ranks only, so
  their incomparable scores never need calibrating.
* **OR-tsquery.** `plainto_tsquery` ANDs every word, so a chatty query matches almost nothing.
  Rewriting `&` to `|` gives recall, and `ts_rank_cd` still rewards documents that match more terms.
* **Filtered HNSW.** Filters (level, remote, location) run in the same `WHERE` as the ANN scan.
  `hnsw.iterative_scan = relaxed_order` (pgvector 0.8) keeps the scan going until enough rows
  pass the filter, instead of silently returning fewer than *k*.
* **Rerank.** A cross-encoder (`ms-marco-MiniLM-L-6`) reads query and job together. It is
  more accurate than comparing two separate embeddings, but slower. Its cost grows faster than linearly with text length
  (30 docs: about 4.1 s at 1,500 characters vs about 0.6 s at 400 characters on a laptop CPU), so it sees a shortened
  card and only the top 20 fused results.
* **Personalisation** ([`personalise.py`](app/search/personalise.py)):
  `0.60·relevance + 0.20·profile similarity + 0.15·skill overlap + 0.05·recency`. The profile vector
  is the resume embedding moved towards liked jobs and away from disliked ones, so thumbs up and down change
  future rankings straight away. Disliked jobs are filtered out.

### 4. The agent ([`app/agent/loop.py`](app/agent/loop.py))
The loop is written by hand, without a framework, so every step can be explained:

1. Load memory: the last 12 messages, a rolling LLM summary of older ones, long-term `memories`, and the resume profile.
2. Call the LLM with 7 tools. Tool schemas are **generated from the same Pydantic models that
   validate the arguments**, so the schema the model sees cannot drift from what the code accepts.
3. Execute the tool calls. Bad arguments, unknown ids or a missing resume go back to the model **as data**
   so it can recover; they never crash the turn.
4. Stop at 6 steps. The final step forbids tool calls, so the model must answer with what it has.
5. **Grounding check.** The model cites jobs as `[#id]`. Any id that no tool returned in this turn is removed
   from the answer and logged in `agent_runs.ungrounded_ids`. The UI turns real ids into cards with apply links.
6. Everything is persisted and progress is streamed to the browser over SSE.

The LLM sits behind a 2-method interface ([`app/llm/base.py`](app/llm/base.py)). Gemini is used because its
free tier makes a public demo affordable. Swapping providers means writing one file. The Gemini adapter replays
"thought signatures" within a turn, retries 429/5xx with backoff, and repairs structured outputs once.

### 5. Evals ([`evals/`](evals))
* **Retrieval.** A frozen corpus snapshot (so results are reproducible while the live index changes), 40
  realistic student queries with the same filters the agent passes, and TREC-style pooling: the top 10
  of every strategy are graded 0/1/2 by an LLM judge. A random sample is hand-checked to measure
  judge/human agreement (`label.py --review` / `--agreement`). CI re-runs this eval and **fails if
  hybrid + rerank scores below vector-only**.
* **Agent.** 25 scripted conversations through the real loop and LLM. Deterministic checks: the right tool,
  the right arguments (for example `remote_only` when the user says "remote"), every shown job respects the
  constraint, memory written, no tools for off-topic requests, and **zero ungrounded job ids**.
  Optionally, an LLM judge rates helpfulness.

<!-- results:start -->
**Retrieval** (40 queries · 781 graded labels · 2,928-job frozen corpus):

| Strategy | nDCG@10 | Recall@10 | MRR | p50 latency |
|---|---|---|---|---|
| Keyword only (Postgres FTS) | 0.674 | 0.617 | 0.657 | 7 ms |
| Vector only (pgvector, bge-small) | 0.746 | 0.668 | 0.823 | 9 ms |
| Hybrid (RRF of both) | 0.793 | 0.739 | 0.792 | 14 ms |
| **Hybrid + cross-encoder rerank** | **0.874** | **0.872** | **0.941** | 339 ms |

**Agent** (25 scripted conversations, `gemini-3.5-flash-lite`): 25/25 pass every check: right tool
21/21, right arguments 11/11, filters respected 4/4, memory 2/2, no tools when off-topic 2/2,
**0 ungrounded job ids**. LLM-judged helpfulness 4.84/5 (same model family, so only indicative).

Caveats: relevance labels come from an LLM judge (a hand-checked sample measures agreement), and
recall is measured against the depth-10 pool. The scenarios cover the main flows; passing them all
means the basics are solid, not that the agent never fails. Full details: [evals/report.md](evals/report.md).
<!-- results:end -->

### 6. Privacy
There are no accounts. A random id is kept in the browser. The resume extractor is told not to keep name,
email, phone or address. **Delete my data** removes everything stored for that id (`ON DELETE CASCADE`).

---

## Run it locally

```bash
docker compose up -d                       # Postgres 17 + pgvector on :5433
cp .env.example .env                       # add a free GEMINI_API_KEY (https://aistudio.google.com/apikey)
uv sync
uv run alembic upgrade head
uv run python -m ingest.run                # first run embeds everything (takes a while on CPU)
uv run python -m scripts.check_llm         # verifies the key + model and makes one tool call
uv run uvicorn app.main:app --reload       # http://localhost:8000
```

Tests (unit + integration tests, a fake LLM, and a separate test database):
```bash
uv run pytest
```

Evals:
```bash
uv run python -m evals.retrieval.freeze_corpus     # once: snapshot the index
uv run python -m evals.retrieval.label             # pool + LLM-judge (incremental)
uv run python -m evals.retrieval.run_retrieval     # metrics table -> evals/report.md
uv run python -m evals.agent.run_agent --judge     # agent checks -> evals/report.md
```

## Deploy (free)
* **Database:** [Neon](https://neon.tech) Postgres (pgvector is built in). Load it once with
  `scripts/push_db.sh`, then the GitHub Actions cron keeps it fresh.
* **App:** [Render](https://render.com) free web service via [`render.yaml`](render.yaml) and the [`Dockerfile`](Dockerfile)
  (with `RERANK_ENABLED=false` to stay under the 512 MB free-tier RAM limit; the cross-encoder reranker stays enabled
  locally and on any host with >= 1 GB RAM). Secrets: `DATABASE_URL` and `GEMINI_API_KEY`.
* **Ingest cron:** `.github/workflows/ingest.yml`. Repository secrets: `DATABASE_URL` and `GEMINI_API_KEY`.

## Limitations and next steps
* Internships are a small share of what companies post on these boards. More Indian-startup boards
  and other sources (for example Workday or SmartRecruiters APIs) would help most.
* Personalisation weights are hand-set. Logged 👍/👎 and saves could train them (learning-to-rank).
* The anonymous id is a bearer token. Real accounts would need auth.
* Remote roles restricted to another country ("Remote, US") are labelled remote. Region extraction
  would make the India filter stricter.
