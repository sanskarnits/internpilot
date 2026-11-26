#!/usr/bin/env bash
# Copy the jobs index from the local Postgres (already ingested + embedded) to a hosted one
# such as Neon, so the first deploy doesn't have to re-embed everything in CI.
# User data (sessions, resumes, chats) is never copied.
#
#   scripts/push_db.sh "postgresql://USER:PASSWORD@HOST/DB?sslmode=require"
set -euo pipefail
TARGET="${1:?usage: scripts/push_db.sh <target-postgres-url>}"
cd "$(dirname "$0")/.."

docker compose exec -T db sh -c '
  pg_dump -U internpilot -d internpilot -Fc --no-owner --no-privileges \
    --exclude-table-data=users --exclude-table-data=profiles --exclude-table-data=memories \
    --exclude-table-data=conversations --exclude-table-data=messages \
    --exclude-table-data=saved_jobs --exclude-table-data=feedback --exclude-table-data=agent_runs \
  | pg_restore --no-owner --no-privileges --clean --if-exists -d "$0"
' "$TARGET"
echo "done: $(docker compose exec -T db psql "$TARGET" -Atc 'SELECT count(*) FROM jobs') jobs on the target"
