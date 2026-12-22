#!/usr/bin/env bash
# Copy the jobs index from the local Postgres (already ingested + embedded) to a hosted one
# such as Neon, so the first deploy doesn't have to re-embed everything in CI.
# User data (sessions, resumes, chats) is never copied.
# Pass a direct (non-pooler) Neon URL so migrations and pg_restore run cleanly.
#
#   scripts/push_db.sh "postgresql://USER:PASSWORD@HOST/DB?sslmode=require"
set -euo pipefail
TARGET="${1:?usage: scripts/push_db.sh <target-postgres-url>}"
cd "$(dirname "$0")/.."

DATABASE_URL="$TARGET" uv run alembic upgrade head
docker compose exec -T db psql "$TARGET" -v ON_ERROR_STOP=1 -c "TRUNCATE companies, jobs RESTART IDENTITY CASCADE"
docker compose exec -T db sh -c '
  pg_dump -U internpilot -d internpilot -Fc --data-only --no-owner --no-privileges \
    -t companies -t jobs \
  | pg_restore --data-only --no-owner --no-privileges -d "$0"
' "$TARGET"
echo "done: $(docker compose exec -T db psql "$TARGET" -Atc 'SELECT count(*) FROM jobs') jobs on the target"
