"""Shared test helpers.

Unit tests need nothing. Database tests run only when TEST_DATABASE_URL points at a
disposable Postgres that has the pgvector extension available (the tests wipe its public schema!).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

import pytest

from app.config import Settings
from app.schemas import CVStructured, ExtractionResult, LetterPlan, LLMJudgement, Role

MIGRATION = Path(__file__).resolve().parents[2] / "db" / "migrations" / "001_init.sql"


class FakeOllama:
    """Stands in for OllamaClient. Embeddings are bag-of-words hashes, so texts that share
    words really are closer together, which makes similarity tests meaningful."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.extraction = ExtractionResult(jobs=[])
        self.judgement = LLMJudgement(
            score=80, matched_skills=["python"], missing_skills=["kubernetes"],
            seniority_fit="good", location_ok=True, reasoning="Good fit.",
        )
        self.profile = CVStructured(full_name="Test Person", skills=["python", "sql"], years_experience=0.5,
                                    roles=[Role(title="Intern", company="Bank", highlights=["Built a REST API"])])
        self.plan = LetterPlan(fact_numbers=[1], skills=["python"])

    def embed(self, texts, kind="document"):
        out = []
        for t in texts:
            v = [0.0] * 768
            for w in re.findall(r"\w+", t.casefold()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 768] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def chat_validated(self, model_cls, system, user, retries=1, max_tokens=4096):
        self.calls.append((model_cls.__name__, user))
        if model_cls is ExtractionResult:
            return self.extraction, 1
        if model_cls is LLMJudgement:
            return self.judgement, 1
        if model_cls is CVStructured:
            return self.profile, 1
        if model_cls is LetterPlan:
            return self.plan, 1
        raise AssertionError(model_cls)

    def ping(self):
        return True


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def settings():
    return Settings(
        database_url=os.environ.get("TEST_DATABASE_URL", ""), ollama_url="http://x", llm_model="m",
        embed_model="nomic-embed-text", num_ctx=8192, telegram_token="", telegram_chat_id="",
        weight_embedding=0.3, weight_llm=0.7, snippet_penalty=0.85, digest_size=5, digest_min_score=50,
    )


@pytest.fixture
def pg_url():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run database tests")
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        conn.execute(MIGRATION.read_text(encoding="utf-8"))
    return url
