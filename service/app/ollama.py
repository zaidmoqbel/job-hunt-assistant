"""Thin client for the local Ollama server, plus the "ask for JSON, validate it, retry once" loop."""
from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings

log = logging.getLogger("jobhunt.ollama")

T = TypeVar("T", bound=BaseModel)


class OllamaError(RuntimeError):
    """Ollama is unreachable or returned an error."""


class LLMOutputError(RuntimeError):
    """The model kept returning invalid JSON after the retry."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """qwen3 can emit <think>...</think> blocks; we never want them in outputs."""
    return _THINK.sub("", text).strip()


def strict_schema(model_cls: type[BaseModel]) -> dict:
    """JSON schema with EVERY property required.

    Pydantic leaves fields that have a default out of `required`, and constrained decoding then
    lets the model skip them: the real qwen3 returned a CV profile with no name, roles or
    education that way. Nullable fields still accept null, but the model has to say so.
    """
    def walk(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                node["required"] = list(node["properties"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    schema = model_cls.model_json_schema()
    walk(schema)
    return schema


class OllamaClient:
    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        # Generous timeout: the first call after idle loads the model into VRAM.
        self.http = http or httpx.Client(base_url=settings.ollama_url, timeout=300)

    # ---- embeddings -------------------------------------------------------------
    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        """Embed texts. nomic-embed-text was trained with task prefixes, so we add them."""
        if self.s.embed_model.startswith("nomic"):
            prefix = "search_query: " if kind == "query" else "search_document: "
            texts = [prefix + t for t in texts]
        try:
            r = self.http.post("/api/embed", json={"model": self.s.embed_model, "input": texts})
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise OllamaError(f"embedding call failed: {e}") from e
        vectors = r.json().get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise OllamaError("embedding response had an unexpected shape")
        return vectors

    # ---- chat -------------------------------------------------------------------
    def _chat(self, messages: list[dict], fmt: dict | None, max_tokens: int, temperature: float = 0) -> str:
        payload: dict = {
            "model": self.s.llm_model,
            "messages": messages,
            "stream": False,
            "think": False,  # skip qwen3's reasoning phase: faster, and JSON output stays clean
            # num_predict stops runaway answers: a real posting once made the model write until the timeout.
            "options": {"temperature": temperature, "num_ctx": self.s.num_ctx, "num_predict": max_tokens},
        }
        if fmt is not None:
            payload["format"] = fmt  # a JSON schema: Ollama constrains decoding to it
        try:
            r = self.http.post("/api/chat", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise OllamaError(f"chat call failed: {e}") from e
        return strip_think(r.json()["message"]["content"])

    def chat_validated(self, model_cls: type[T], system: str, user: str, retries: int = 1,
                       max_tokens: int = 4096) -> tuple[T, int]:
        """Ask for JSON matching `model_cls`, validate it, retry once with the error fed back.

        Returns (parsed object, attempts used). Raises LLMOutputError if every attempt fails,
        so callers can log the failure and carry on (the JSON validity rate is an eval metric).
        """
        schema = strict_schema(model_cls)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = ""
        for attempt in range(1, retries + 2):
            # At temperature 0 a retry tends to repeat the same mistake, so retries get a little randomness.
            raw = self._chat(messages, schema, max_tokens, temperature=0 if attempt == 1 else 0.4)
            try:
                return model_cls.model_validate(json.loads(raw)), attempt
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = str(e)[:500]
                log.warning("invalid LLM JSON (attempt %d): %s", attempt, last_error)
                messages = messages + [
                    {"role": "assistant", "content": raw[:2000]},
                    {"role": "user", "content": f"That was invalid: {last_error}\nReturn only corrected JSON that matches the schema."},
                ]
        raise LLMOutputError(f"no valid JSON after {retries + 1} attempts: {last_error}")

    # ---- health -----------------------------------------------------------------
    def ping(self) -> bool:
        try:
            return self.http.get("/api/tags", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False
