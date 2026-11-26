"""Initial schema.

Written as plain SQL on purpose: the schema is part of the design, so it should be
readable without knowing an ORM.

Revision ID: 0001
Revises:
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

UPGRADE = r"""
CREATE EXTENSION IF NOT EXISTS vector;

-- array_to_string is only STABLE, but a generated column needs IMMUTABLE.
-- For text[] it is safe to promise immutability.
CREATE OR REPLACE FUNCTION skills_text(text[]) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$ SELECT array_to_string($1, ' ') $$;

CREATE TABLE companies (
    id               BIGSERIAL PRIMARY KEY,
    name             TEXT NOT NULL,
    source           TEXT NOT NULL CHECK (source IN ('greenhouse', 'lever', 'ashby')),
    board_token      TEXT NOT NULL,
    last_fetched_at  TIMESTAMPTZ,
    last_fetch_error TEXT,
    UNIQUE (source, board_token)
);

CREATE TABLE jobs (
    id             BIGSERIAL PRIMARY KEY,
    company_id     BIGINT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    external_id    TEXT NOT NULL,
    title          TEXT NOT NULL,
    department     TEXT,
    location       TEXT NOT NULL DEFAULT '',
    description    TEXT NOT NULL DEFAULT '',
    apply_url      TEXT NOT NULL,
    is_remote      BOOLEAN NOT NULL DEFAULT FALSE,
    in_india       BOOLEAN NOT NULL DEFAULT FALSE,
    level          TEXT NOT NULL DEFAULT 'unknown'
                   CHECK (level IN ('internship', 'entry', 'mid', 'senior', 'unknown')),
    skills         TEXT[] NOT NULL DEFAULT '{}',
    details        JSONB NOT NULL DEFAULT '{}',      -- LLM-extracted extras (stipend, duration, ...)
    posted_at      TIMESTAMPTZ,
    first_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    content_hash   TEXT NOT NULL,                    -- changes => re-embed / re-extract
    extracted_hash TEXT,                             -- content_hash at last LLM extraction
    embedding      vector(384),
    tsv            tsvector GENERATED ALWAYS AS (
                       setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                       setweight(to_tsvector('english', skills_text(skills)), 'B') ||
                       setweight(to_tsvector('english', left(coalesce(description, ''), 20000)), 'C')
                   ) STORED,
    UNIQUE (company_id, external_id)
);

-- Approximate nearest-neighbour search (cosine distance).
CREATE INDEX jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);
-- Keyword search.
CREATE INDEX jobs_tsv_gin ON jobs USING gin (tsv);
-- "jobs that need skill X" / skill overlap.
CREATE INDEX jobs_skills_gin ON jobs USING gin (skills);
-- Almost every query filters on active jobs by level.
CREATE INDEX jobs_active_level ON jobs (level, is_remote) WHERE is_active;
CREATE INDEX jobs_company ON jobs (company_id);

CREATE TABLE users (
    id         UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE profiles (
    user_id     UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    resume_text TEXT NOT NULL,
    profile     JSONB NOT NULL,
    skills      TEXT[] NOT NULL DEFAULT '{}',
    embedding   vector(384),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Long-term memory: durable preferences the agent decided to remember.
CREATE TABLE memories (
    id         BIGSERIAL PRIMARY KEY,
    user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    content    TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, content)
);

CREATE TABLE conversations (
    id              UUID PRIMARY KEY,
    user_id         UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    summary         TEXT,                 -- rolling summary of turns older than the window
    summarized_upto BIGINT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX conversations_user ON conversations (user_id, updated_at DESC);

CREATE TABLE messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content         JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX messages_conversation ON messages (conversation_id, id);

CREATE TABLE saved_jobs (
    user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id     BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, job_id)
);

CREATE TABLE feedback (
    user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id     BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    signal     SMALLINT NOT NULL CHECK (signal IN (-1, 1)),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, job_id)
);

-- One row per agent turn: latency, tokens, tool calls, errors. Powers /api/stats.
CREATE TABLE agent_runs (
    id                BIGSERIAL PRIMARY KEY,
    user_id           UUID REFERENCES users(id) ON DELETE SET NULL,
    conversation_id   UUID REFERENCES conversations(id) ON DELETE SET NULL,
    model             TEXT NOT NULL,
    steps             INT NOT NULL DEFAULT 0,
    tool_calls        INT NOT NULL DEFAULT 0,
    input_tokens      INT NOT NULL DEFAULT 0,
    output_tokens     INT NOT NULL DEFAULT 0,
    latency_ms        INT NOT NULL DEFAULT 0,
    ungrounded_ids    BIGINT[] NOT NULL DEFAULT '{}',
    error             TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX agent_runs_user_time ON agent_runs (user_id, created_at);
CREATE INDEX agent_runs_time ON agent_runs (created_at);
"""

DOWNGRADE = r"""
DROP TABLE IF EXISTS agent_runs, feedback, saved_jobs, messages, conversations,
    memories, profiles, users, jobs, companies CASCADE;
DROP FUNCTION IF EXISTS skills_text(text[]);
"""


def upgrade() -> None:
    op.execute(UPGRADE)


def downgrade() -> None:
    op.execute(DOWNGRADE)
