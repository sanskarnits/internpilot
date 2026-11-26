"""Small, explicit SQL helpers shared by the API and the agent tools."""
import json
import uuid

from sqlalchemy import Connection, text

from app.search.personalise import UserContext, build_user_vector

CARD_COLUMNS = """
    j.id, j.title, c.name AS company, j.location, j.is_remote, j.level, j.skills,
    j.posted_at, j.apply_url, j.is_active
"""


def ensure_user(conn: Connection, user_id: uuid.UUID) -> None:
    conn.execute(
        text("INSERT INTO users (id) VALUES (:u) ON CONFLICT (id) DO NOTHING"), {"u": user_id}
    )


def ensure_conversation(conn: Connection, user_id: uuid.UUID, conversation_id: uuid.UUID | None) -> uuid.UUID:
    if conversation_id is not None:
        owner = conn.execute(
            text("SELECT user_id FROM conversations WHERE id = :c"), {"c": conversation_id}
        ).scalar()
        if owner == user_id:
            return conversation_id
    cid = uuid.uuid4()
    conn.execute(
        text("INSERT INTO conversations (id, user_id) VALUES (:c, :u)"), {"c": cid, "u": user_id}
    )
    return cid


def add_message(conn: Connection, conversation_id: uuid.UUID, role: str, content: dict) -> int:
    mid = conn.execute(
        text(
            """
            INSERT INTO messages (conversation_id, role, content)
            VALUES (:c, :r, CAST(:content AS jsonb)) RETURNING id
            """
        ),
        {"c": conversation_id, "r": role, "content": json.dumps(content, default=str)},
    ).scalar_one()
    conn.execute(text("UPDATE conversations SET updated_at = now() WHERE id = :c"), {"c": conversation_id})
    return mid


def get_profile(conn: Connection, user_id: uuid.UUID) -> dict | None:
    row = conn.execute(
        text("SELECT profile, skills, updated_at FROM profiles WHERE user_id = :u"), {"u": user_id}
    ).mappings().first()
    return dict(row) if row else None


def list_memories(conn: Connection, user_id: uuid.UUID) -> list[dict]:
    rows = conn.execute(
        text("SELECT id, content FROM memories WHERE user_id = :u ORDER BY id"), {"u": user_id}
    ).mappings().all()
    return [dict(r) for r in rows]


def add_memory(conn: Connection, user_id: uuid.UUID, content: str) -> None:
    conn.execute(
        text(
            """
            INSERT INTO memories (user_id, content) VALUES (:u, :c)
            ON CONFLICT (user_id, content) DO NOTHING
            """
        ),
        {"u": user_id, "c": content.strip()[:300]},
    )


def delete_memory(conn: Connection, user_id: uuid.UUID, memory_id: int) -> bool:
    return bool(
        conn.execute(
            text("DELETE FROM memories WHERE id = :m AND user_id = :u"), {"m": memory_id, "u": user_id}
        ).rowcount
    )


def job_exists(conn: Connection, job_id: int) -> bool:
    return bool(conn.execute(text("SELECT 1 FROM jobs WHERE id = :j"), {"j": job_id}).scalar())


def save_job(conn: Connection, user_id: uuid.UUID, job_id: int) -> None:
    conn.execute(
        text(
            """
            INSERT INTO saved_jobs (user_id, job_id) VALUES (:u, :j)
            ON CONFLICT (user_id, job_id) DO NOTHING
            """
        ),
        {"u": user_id, "j": job_id},
    )


def unsave_job(conn: Connection, user_id: uuid.UUID, job_id: int) -> None:
    conn.execute(
        text("DELETE FROM saved_jobs WHERE user_id = :u AND job_id = :j"), {"u": user_id, "j": job_id}
    )


def list_saved(conn: Connection, user_id: uuid.UUID) -> list[dict]:
    rows = conn.execute(
        text(
            f"""
            SELECT {CARD_COLUMNS}
            FROM saved_jobs s JOIN jobs j ON j.id = s.job_id JOIN companies c ON c.id = j.company_id
            WHERE s.user_id = :u ORDER BY s.created_at DESC
            """
        ),
        {"u": user_id},
    ).mappings().all()
    return [dict(r) for r in rows]


def set_feedback(conn: Connection, user_id: uuid.UUID, job_id: int, signal: int) -> None:
    conn.execute(
        text(
            """
            INSERT INTO feedback (user_id, job_id, signal) VALUES (:u, :j, :s)
            ON CONFLICT (user_id, job_id) DO UPDATE SET signal = EXCLUDED.signal, created_at = now()
            """
        ),
        {"u": user_id, "j": job_id, "s": signal},
    )


def get_job(conn: Connection, job_id: int) -> dict | None:
    row = conn.execute(
        text(
            f"""
            SELECT {CARD_COLUMNS}, j.description, j.department, j.details
            FROM jobs j JOIN companies c ON c.id = j.company_id WHERE j.id = :j
            """
        ),
        {"j": job_id},
    ).mappings().first()
    return dict(row) if row else None


def get_cards(conn: Connection, job_ids: list[int]) -> list[dict]:
    if not job_ids:
        return []
    rows = conn.execute(
        text(
            f"""
            SELECT {CARD_COLUMNS}
            FROM jobs j JOIN companies c ON c.id = j.company_id WHERE j.id = ANY(:ids)
            """
        ),
        {"ids": job_ids},
    ).mappings().all()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in job_ids if i in by_id]


def get_user_context(conn: Connection, user_id: uuid.UUID) -> UserContext:
    """Resume vector + liked/disliked job vectors -> one personalisation vector."""
    prof = conn.execute(
        text("SELECT embedding::text AS emb, skills FROM profiles WHERE user_id = :u"), {"u": user_id}
    ).mappings().first()
    fb = conn.execute(
        text(
            """
            SELECT f.job_id, f.signal, j.embedding::text AS emb
            FROM feedback f JOIN jobs j ON j.id = f.job_id
            WHERE f.user_id = :u AND j.embedding IS NOT NULL
            ORDER BY f.created_at DESC LIMIT 50
            """
        ),
        {"u": user_id},
    ).mappings().all()

    def parse(v: str | None):
        return json.loads(v) if v else None

    liked = [parse(r["emb"]) for r in fb if r["signal"] == 1]
    disliked = [parse(r["emb"]) for r in fb if r["signal"] == -1]
    vector = build_user_vector(parse(prof["emb"]) if prof else None, liked, disliked)
    return UserContext(
        vector=vector,
        skills=list(prof["skills"]) if prof else [],
        disliked_ids=[r["job_id"] for r in fb if r["signal"] == -1],
    )
