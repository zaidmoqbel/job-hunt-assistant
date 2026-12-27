"""Settings, read from environment variables (docker-compose passes them in from .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    database_url: str
    ollama_url: str
    llm_model: str
    embed_model: str
    num_ctx: int
    # Telegram is optional: without a token the service still works, it just cannot send.
    telegram_token: str
    telegram_chat_id: str
    # Scoring weights. They are starting points; M6 (eval) is where they get tuned.
    weight_embedding: float
    weight_llm: float
    snippet_penalty: float   # multiplier when only an email snippet (not the full posting) was scored
    digest_size: int
    digest_min_score: float

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)


@lru_cache
def get_settings() -> Settings:
    env = os.environ.get
    return Settings(
        database_url=env("DATABASE_URL", "postgresql://jobhunt:jobhunt@localhost:5432/jobhunt"),
        ollama_url=env("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/"),
        llm_model=env("LLM_MODEL", "qwen3:8b"),
        embed_model=env("EMBED_MODEL", "nomic-embed-text"),
        num_ctx=_int("OLLAMA_NUM_CTX", 8192),
        telegram_token=env("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=env("TELEGRAM_CHAT_ID", ""),
        weight_embedding=_float("WEIGHT_EMBEDDING", 0.3),
        weight_llm=_float("WEIGHT_LLM", 0.7),
        snippet_penalty=_float("SNIPPET_PENALTY", 0.85),
        digest_size=_int("DIGEST_SIZE", 10),
        digest_min_score=_float("DIGEST_MIN_SCORE", 50),
    )
