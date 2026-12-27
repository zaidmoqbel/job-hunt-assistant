"""Ingestion (M1): email/paste/batch -> normalized jobs -> dedupe -> Postgres."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import psycopg

from . import db
from .adapters import ADAPTERS
from .extract import email_to_text, extract_jobs
from .normalize import detect_source
from .ollama import OllamaClient
from .schemas import EmailIn, NormalizedJob

log = logging.getLogger("jobhunt.ingest")


@dataclass
class IngestResult:
    found: int = 0
    created: int = 0
    duplicates: int = 0
    job_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"found": self.found, "created": self.created, "duplicates": self.duplicates, "job_ids": self.job_ids}


def save_jobs(conn: psycopg.Connection, jobs: list[NormalizedJob]) -> IngestResult:
    result = IngestResult(found=len(jobs))
    # One save at a time (released at commit). n8n can post many alerts at once, and two emails
    # listing the same jobs in a different order made Postgres abort one of them (deadlock).
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('jobhunt-save-jobs'))")
    for job in jobs:
        job_id, created = db.insert_job(conn, job)
        result.job_ids.append(job_id)
        if created:
            result.created += 1
        else:
            result.duplicates += 1
    return result


def parse_email(client: OllamaClient, email: EmailIn) -> list[NormalizedJob]:
    """Use the source's hand-written adapter if it finds jobs, otherwise the generic LLM extractor."""
    source = detect_source(sender=email.sender)
    adapter = ADAPTERS.get(source)
    if adapter is not None:
        jobs = adapter(email)
        if jobs:
            return jobs
        log.warning("the %s adapter found no jobs (layout change?); using the LLM extractor", source)
    return extract_jobs(
        client,
        email_to_text(email),
        sender=email.sender,
        raw_email_id=email.id,
        received_at=email.received_at,
    )


def ingest_email(conn: psycopg.Connection, client: OllamaClient, email: EmailIn) -> IngestResult:
    return save_jobs(conn, parse_email(client, email))


def ingest_paste(conn: psycopg.Connection, client: OllamaClient, text: str, url: str | None) -> IngestResult:
    """A posting the owner pasted. The text is the full posting, so it is marked as complete."""
    jobs = extract_jobs(client, text, forced_url=url)
    for job in jobs:
        job.description = job.description if len(job.description) > len(text) // 2 else text
        job.description_is_full = True
    return save_jobs(conn, jobs[:1] if url else jobs)
