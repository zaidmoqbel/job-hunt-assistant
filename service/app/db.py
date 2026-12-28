"""Database access: one short-lived connection per call, plain SQL, no ORM (easier to learn from)."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .normalize import dedupe_key, url_hash
from .schemas import CVStructured, NormalizedJob


@contextmanager
def connect(database_url: str) -> Iterator[psycopg.Connection]:
    """Yields a connection that commits on success and rolls back on error."""
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        yield conn


def vec(embedding: list[float]) -> str:
    """pgvector accepts a text literal like '[0.1,0.2]' that we cast with ::vector."""
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


# ---- jobs ---------------------------------------------------------------------------

def insert_job(conn: psycopg.Connection, job: NormalizedJob) -> tuple[str, bool]:
    """Insert a job unless it is a duplicate. Returns (job_id, created)."""
    key = dedupe_key(job)
    uh = url_hash(job)
    # Secondary duplicate check (same company+title+location from another source or URL).
    # Only trusted when company AND location are known: "Software Engineer||" would otherwise
    # merge unrelated postings that happen to share a title.
    if job.company and job.location:
        existing = conn.execute(
            "SELECT id FROM jobs WHERE url_hash = %s OR dedupe_key = %s", (uh, key)
        ).fetchone()
    else:
        existing = conn.execute("SELECT id FROM jobs WHERE url_hash = %s", (uh,)).fetchone()
    if existing:
        if job.description_is_full:
            # The full posting arrived for a job known only from an email snippet: keep the text
            # and score it again. Jobs already applied to, skipped or filtered keep their status.
            conn.execute(
                """UPDATE jobs SET description = %s, description_is_full = true,
                          status = CASE WHEN status IN ('scored', 'sent') THEN 'new' ELSE status END
                   WHERE id = %s AND NOT description_is_full""",
                (job.description, existing["id"]),
            )
        return str(existing["id"]), False
    row = conn.execute(
        """INSERT INTO jobs (source, source_job_id, url, url_hash, dedupe_key, title, company, location,
                             employment_type, description, description_is_full, posted_at, raw_email_id)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (url_hash) DO NOTHING RETURNING id""",
        (job.source, job.source_job_id, job.url, uh, key, job.title, job.company, job.location,
         job.employment_type, job.description, job.description_is_full, job.posted_at, job.raw_email_id),
    ).fetchone()
    if row is None:  # lost a race with a concurrent insert
        again = conn.execute("SELECT id FROM jobs WHERE url_hash = %s", (uh,)).fetchone()
        return str(again["id"]), False
    return str(row["id"]), True


def get_job(conn: psycopg.Connection, job_id: str) -> dict | None:
    return conn.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()


def list_jobs(conn: psycopg.Connection, status: str | None, limit: int) -> list[dict]:
    if status:
        return conn.execute(
            "SELECT * FROM jobs WHERE status = %s ORDER BY created_at DESC LIMIT %s", (status, limit)
        ).fetchall()
    return conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()


def jobs_to_score(conn: psycopg.Connection, limit: int) -> list[dict]:
    return conn.execute(
        "SELECT * FROM jobs WHERE status = 'new' ORDER BY created_at LIMIT %s", (limit,)
    ).fetchall()


def mark_filtered(conn: psycopg.Connection, job_id: str, reason: str) -> None:
    conn.execute("UPDATE jobs SET status='filtered', filter_reason=%s WHERE id=%s", (reason, job_id))


# ---- CV profile ---------------------------------------------------------------------

def get_active_profile(conn: psycopg.Connection) -> dict | None:
    return conn.execute("SELECT * FROM cv_profile WHERE is_active").fetchone()


def save_profile(
    conn: psycopg.Connection,
    structured: CVStructured,
    chunks: list[tuple[str, str, list[float]]],
) -> dict:
    """Deactivate the old profile, insert a new version with its embedded chunks."""
    prev = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM cv_profile").fetchone()["v"]
    conn.execute("UPDATE cv_profile SET is_active = false WHERE is_active")
    row = conn.execute(
        "INSERT INTO cv_profile (version, structured) VALUES (%s, %s) RETURNING *",
        (prev + 1, Jsonb(structured.model_dump())),
    ).fetchone()
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO cv_chunks (profile_id, section, text, embedding) VALUES (%s, %s, %s, %s::vector)",
            [(row["id"], section, text, vec(emb)) for section, text, emb in chunks],
        )
    return row


def top_chunk_sims(conn: psycopg.Connection, profile_id: str, job_vec: list[float], k: int = 3) -> list[float]:
    """Cosine similarity of the k most similar CV chunks (pgvector: <=> is cosine DISTANCE)."""
    rows = conn.execute(
        """SELECT 1 - (embedding <=> %s::vector) AS sim FROM cv_chunks
           WHERE profile_id = %s ORDER BY embedding <=> %s::vector LIMIT %s""",
        (vec(job_vec), profile_id, vec(job_vec), k),
    ).fetchall()
    return [float(r["sim"]) for r in rows]


# ---- scores -------------------------------------------------------------------------

def save_score(conn: psycopg.Connection, job_id: str, profile_id: str, s: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO scores (job_id, profile_id, embedding_sim, llm_score, matched_skills, missing_skills,
                               seniority_fit, location_ok, reasoning, final_score, confidence, model, prompt_version)
           VALUES (%(job_id)s, %(profile_id)s, %(embedding_sim)s, %(llm_score)s, %(matched)s, %(missing)s,
                   %(seniority_fit)s, %(location_ok)s, %(reasoning)s, %(final_score)s, %(confidence)s,
                   %(model)s, %(prompt_version)s)
           ON CONFLICT (job_id, profile_id, prompt_version) DO UPDATE SET
             embedding_sim=EXCLUDED.embedding_sim, llm_score=EXCLUDED.llm_score,
             matched_skills=EXCLUDED.matched_skills, missing_skills=EXCLUDED.missing_skills,
             seniority_fit=EXCLUDED.seniority_fit, location_ok=EXCLUDED.location_ok,
             reasoning=EXCLUDED.reasoning, final_score=EXCLUDED.final_score,
             confidence=EXCLUDED.confidence, model=EXCLUDED.model, scored_at=now()""",
        {
            "job_id": job_id, "profile_id": profile_id,
            "embedding_sim": s["embedding_sim"], "llm_score": s["llm_score"],
            "matched": Jsonb(s["matched_skills"]), "missing": Jsonb(s["missing_skills"]),
            "seniority_fit": s["seniority_fit"], "location_ok": s["location_ok"],
            "reasoning": s["reasoning"], "final_score": s["final_score"], "confidence": s["confidence"],
            "model": s["model"], "prompt_version": s["prompt_version"],
        },
    )
    conn.execute("UPDATE jobs SET status='scored' WHERE id=%s AND status='new'", (job_id,))


def get_latest_score(conn: psycopg.Connection, job_id: str) -> dict | None:
    return conn.execute(
        "SELECT * FROM scores WHERE job_id = %s ORDER BY scored_at DESC LIMIT 1", (job_id,)
    ).fetchone()


def top_unsent(conn: psycopg.Connection, limit: int, min_score: float) -> list[dict]:
    """Best scored jobs not yet sent. Returns job columns plus a nested 'score' dict."""
    rows = conn.execute(
        """SELECT j.*, to_jsonb(s.*) AS score
           FROM jobs j JOIN LATERAL (
               SELECT * FROM scores WHERE job_id = j.id ORDER BY scored_at DESC LIMIT 1
           ) s ON true
           WHERE j.status = 'scored' AND s.final_score >= %s
           ORDER BY s.final_score DESC LIMIT %s""",
        (min_score, limit),
    ).fetchall()
    return rows


def set_full_description(conn: psycopg.Connection, job_id: str, text: str) -> None:
    """The owner pasted the full posting for a known job. Its status does not change."""
    conn.execute("UPDATE jobs SET description=%s, description_is_full=true WHERE id=%s", (text, job_id))


def mark_sent(conn: psycopg.Connection, job_id: str) -> None:
    conn.execute("UPDATE jobs SET status='sent' WHERE id=%s AND status='scored'", (job_id,))


# ---- feedback -----------------------------------------------------------------------

_ACTION_STATUS = {"apply": "applied", "skip": "skipped"}


def add_feedback(conn: psycopg.Connection, job_id: str, action: str) -> bool:
    """Record a button click. Returns False if the job does not exist."""
    if get_job(conn, job_id) is None:
        return False
    conn.execute("INSERT INTO feedback (job_id, action) VALUES (%s, %s)", (job_id, action))
    if action in _ACTION_STATUS:
        conn.execute("UPDATE jobs SET status=%s WHERE id=%s", (_ACTION_STATUS[action], job_id))
    return True


# ---- key/value state ----------------------------------------------------------------

def kv_get(conn: psycopg.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM app_state WHERE key = %s", (key,)).fetchone()
    return row["value"] if row else None


def kv_set(conn: psycopg.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO app_state (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
        (key, value),
    )


def today_in_amman(conn: psycopg.Connection) -> str:
    return conn.execute("SELECT (now() AT TIME ZONE 'Asia/Amman')::date::text AS d").fetchone()["d"]


def json_default(o: Any) -> str:
    """For json.dumps of rows containing datetimes/UUIDs."""
    return str(o)


def row_to_json(row: dict) -> dict:
    return json.loads(json.dumps(row, default=json_default))
