"""FastAPI entry point. n8n (and the helper scripts) talk to the service through these endpoints."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException

from . import db, ingest, scoring
from .config import Settings, get_settings
from .cv import build_profile
from .digest import build_digest
from .letter import draft_cover_letter, format_summary
from .ollama import LLMOutputError, OllamaClient, OllamaError
from .schemas import CVIn, EmailIn, FeedbackIn, NormalizedJob, PasteIn
from .telegram import TelegramBot, poll_forever, send_digest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs full request URLs at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("jobhunt")


def get_client(settings: Settings = Depends(get_settings)) -> OllamaClient:
    return OllamaClient(settings)


def get_conn(settings: Settings = Depends(get_settings)):
    with db.connect(settings.database_url) as conn:
        yield conn


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    task = None
    if settings.telegram_enabled:
        task = asyncio.create_task(poll_forever(settings, OllamaClient(settings)))
    else:
        log.info("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID); button handling is off")
    yield
    if task:
        task.cancel()


app = FastAPI(title="Job-Hunt Assistant service", lifespan=lifespan)


def _ollama_errors(e: Exception) -> HTTPException:
    if isinstance(e, OllamaError):
        return HTTPException(502, f"Ollama is unreachable or failed: {e}. Is it running, and are the models pulled?")
    return HTTPException(502, f"The model returned invalid output: {e}")


# ---- health -------------------------------------------------------------------------

@app.get("/health")
def health(settings: Settings = Depends(get_settings), client: OllamaClient = Depends(get_client)):
    try:
        with db.connect(settings.database_url) as conn:
            conn.execute("SELECT 1")
        database = True
    except Exception:  # noqa: BLE001
        database = False
    return {"database": database, "ollama": client.ping(), "telegram_configured": settings.telegram_enabled}


# ---- CV (M2) ------------------------------------------------------------------------

@app.post("/cv")
def upload_cv(body: CVIn, conn=Depends(get_conn), client: OllamaClient = Depends(get_client)):
    """Build the structured profile and embedded chunks from the CV text and make them active."""
    try:
        structured, chunks = build_profile(client, body.text)
    except (OllamaError, LLMOutputError) as e:
        raise _ollama_errors(e)
    except ValueError as e:
        raise HTTPException(422, str(e))
    row = db.save_profile(conn, structured, chunks)
    return {"profile_id": str(row["id"]), "version": row["version"], "chunks": len(chunks),
            "structured": structured.model_dump()}


@app.get("/cv")
def get_cv(conn=Depends(get_conn)):
    row = db.get_active_profile(conn)
    if row is None:
        raise HTTPException(404, "no CV profile yet")
    return {"profile_id": str(row["id"]), "version": row["version"], "structured": row["structured"]}


# ---- ingestion (M1) -----------------------------------------------------------------

@app.post("/ingest/email")
def ingest_email(body: EmailIn, conn=Depends(get_conn), client: OllamaClient = Depends(get_client)):
    try:
        return ingest.ingest_email(conn, client, body).as_dict()
    except (OllamaError, LLMOutputError) as e:
        raise _ollama_errors(e)


@app.post("/ingest/paste")
def ingest_paste(body: PasteIn, conn=Depends(get_conn), client: OllamaClient = Depends(get_client)):
    """Manual path: paste a full job posting (and optionally its URL)."""
    try:
        return ingest.ingest_paste(conn, client, body.text, body.url).as_dict()
    except (OllamaError, LLMOutputError) as e:
        raise _ollama_errors(e)


@app.post("/ingest/batch")
def ingest_batch(jobs: list[NormalizedJob], conn=Depends(get_conn)):
    """Already-normalized jobs, e.g. mapped from an RSS feed inside n8n (no LLM involved)."""
    return ingest.save_jobs(conn, jobs).as_dict()


@app.get("/jobs")
def list_jobs(status: str | None = None, limit: int = 50, conn=Depends(get_conn)):
    return [db.row_to_json(r) for r in db.list_jobs(conn, status, min(limit, 200))]


# ---- scoring (M3) -------------------------------------------------------------------

@app.post("/score/run")
def run_scoring(
    limit: int = 20,
    conn=Depends(get_conn),
    client: OllamaClient = Depends(get_client),
    settings: Settings = Depends(get_settings),
):
    try:
        outcomes = scoring.score_pending(conn, client, settings, min(limit, 100))
    except LookupError as e:
        raise HTTPException(409, str(e))
    except (OllamaError, LLMOutputError) as e:
        raise _ollama_errors(e)
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    return {"counts": counts, "results": [o.__dict__ for o in outcomes]}


# ---- digest + feedback (M4) ---------------------------------------------------------

@app.get("/digest")
def preview_digest(conn=Depends(get_conn), settings: Settings = Depends(get_settings)):
    """Preview what would be sent. Changes nothing."""
    return build_digest(db.top_unsent(conn, settings.digest_size, settings.digest_min_score))


@app.post("/digest/send")
def send_digest_now(once_per_day: bool = False, conn=Depends(get_conn), settings: Settings = Depends(get_settings)):
    """Send the top unsent matches.

    With once_per_day (used by the n8n schedule, which calls often because the PC is not always on)
    nothing is sent if a digest already went out today or if there is nothing new.
    """
    if not settings.telegram_enabled:
        raise HTTPException(503, "Telegram is not configured: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")
    today = db.today_in_amman(conn)
    if once_per_day:
        if db.kv_get(conn, "last_digest_date") == today:
            return {"sent": 0, "skipped": "already sent today"}
        if not db.top_unsent(conn, 1, settings.digest_min_score):
            return {"sent": 0, "skipped": "no new matches"}
    try:
        sent = send_digest(conn, TelegramBot(settings), settings)
        if sent:
            db.kv_set(conn, "last_digest_date", today)
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    return {"sent": sent}


@app.post("/feedback")
def feedback(body: FeedbackIn, conn=Depends(get_conn)):
    try:
        ok = db.add_feedback(conn, body.job_id, body.action)
    except Exception:  # an invalid UUID string
        raise HTTPException(422, "invalid job_id")
    if not ok:
        raise HTTPException(404, "job not found")
    return {"ok": True}


# ---- on-demand outputs (M5) ---------------------------------------------------------

@app.get("/jobs/{job_id}/summary")
def job_summary(job_id: str, conn=Depends(get_conn)):
    job = db.get_job(conn, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {"summary": format_summary(job, db.get_latest_score(conn, job_id))}


@app.post("/jobs/{job_id}/letter")
def job_letter(job_id: str, conn=Depends(get_conn), client: OllamaClient = Depends(get_client)):
    job = db.get_job(conn, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    profile = db.get_active_profile(conn)
    if profile is None:
        raise HTTPException(409, "no CV profile yet: POST /cv first")
    try:
        return draft_cover_letter(client, profile["structured"], job)
    except (OllamaError, LLMOutputError) as e:
        raise _ollama_errors(e)
