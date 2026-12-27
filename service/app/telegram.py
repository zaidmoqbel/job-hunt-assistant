"""Telegram delivery (M4): send digest messages and handle button clicks by long polling.

Long polling (getUpdates) needs no public URL, so it works from a home PC behind a router.
The bot token lives only in the service's environment, never in n8n workflows or the repo.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

import httpx

from . import db
from .config import Settings
from .digest import build_digest
from .letter import draft_cover_letter, format_summary
from .ollama import LLMOutputError, OllamaClient, OllamaError

log = logging.getLogger("jobhunt.telegram")

ALLOWED_ACTIONS = {"apply", "skip", "draft"}
OFFSET_KEY = "telegram_offset"


def parse_callback_data(data: str | None) -> tuple[str, str] | None:
    """'draft:<uuid>' -> ('draft', '<uuid>'). Anything malformed returns None (never trust input)."""
    if not data or ":" not in data:
        return None
    action, _, job_id = data.partition(":")
    if action not in ALLOWED_ACTIONS:
        return None
    try:
        uuid.UUID(job_id)
    except ValueError:
        return None
    return action, job_id


class TelegramBot:
    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.s = settings
        self.base = f"https://api.telegram.org/bot{settings.telegram_token}"
        self.http = http or httpx.Client(timeout=40)

    def _call(self, method: str, payload: dict) -> dict:
        r = self.http.post(f"{self.base}/{method}", json=payload)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {data.get('description')}")
        return data

    def send(self, text: str, keyboard: dict | None = None) -> None:
        payload: dict = {"chat_id": self.s.telegram_chat_id, "text": text, "disable_web_page_preview": True}
        if keyboard:
            payload["reply_markup"] = keyboard
        self._call("sendMessage", payload)

    def answer_callback(self, callback_id: str, text: str) -> None:
        self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:190]})

    def get_updates(self, offset: int | None) -> list[dict]:
        payload: dict = {"timeout": 25, "allowed_updates": ["callback_query"]}
        if offset is not None:
            payload["offset"] = offset
        return self._call("getUpdates", payload)["result"]


def send_digest(conn, bot: TelegramBot, settings: Settings) -> int:
    """Send the top unsent jobs; mark each as 'sent' only after Telegram accepted it."""
    rows = db.top_unsent(conn, settings.digest_size, settings.digest_min_score)
    items = build_digest(rows)
    if not items:
        bot.send("No new matches today.")
        return 0
    bot.send(f"Job digest: {len(items)} new match{'es' if len(items) != 1 else ''}")
    for item in items:
        bot.send(item["text"], item["keyboard"])
        db.mark_sent(conn, item["job_id"])
        conn.commit()
    return len(items)


def handle_callback(update: dict, settings: Settings, bot: TelegramBot, client: OllamaClient, conn) -> None:
    """React to one button click. Ignores clicks from any chat other than the owner's."""
    cq = update.get("callback_query")
    if not cq:
        return
    chat_id = str(((cq.get("message") or {}).get("chat") or {}).get("id", ""))
    if chat_id != str(settings.telegram_chat_id):
        log.warning("ignored callback from unknown chat %s", chat_id)
        return
    parsed = parse_callback_data(cq.get("data"))
    if parsed is None:
        bot.answer_callback(cq["id"], "Unknown action")
        return
    action, job_id = parsed

    job = db.get_job(conn, job_id)
    if job is None:
        bot.answer_callback(cq["id"], "Job not found")
        return

    if action in ("apply", "skip"):
        db.add_feedback(conn, job_id, action)
        conn.commit()
        bot.answer_callback(cq["id"], "Marked as applied" if action == "apply" else "Skipped")
        return

    # action == "draft": acknowledge immediately (letters take a while on an 8B model).
    bot.answer_callback(cq["id"], "Drafting your letter...")
    db.add_feedback(conn, job_id, "draft")
    conn.commit()
    profile = db.get_active_profile(conn)
    if profile is None:
        bot.send("No CV profile yet. Ingest your CV first (POST /cv).")
        return
    try:
        result = draft_cover_letter(client, profile["structured"], job)
    except (OllamaError, LLMOutputError) as e:
        bot.send(f"Could not draft the letter: {e}")
        return
    summary = format_summary(job, db.get_latest_score(conn, job_id))
    note = ("\n\nCheck before sending:\n- " + "\n- ".join(result["warnings"])) if result["warnings"] else ""
    bot.send(f"{summary}\n\n---\n\n{result['letter']}{note}"[:4000])


async def poll_forever(settings: Settings, client: OllamaClient) -> None:
    """Background task started with the app. Survives errors with a backoff."""
    bot = TelegramBot(settings)
    log.info("Telegram polling started")
    while True:
        try:
            with db.connect(settings.database_url) as conn:
                stored = db.kv_get(conn, OFFSET_KEY)
                offset = int(stored) if stored else None
                updates = await asyncio.to_thread(bot.get_updates, offset)
                for update in updates:
                    try:
                        await asyncio.to_thread(handle_callback, update, settings, bot, client, conn)
                    except Exception:  # noqa: BLE001 - one bad click must not kill the loop
                        conn.rollback()
                        log.exception("failed handling update %s", update.get("update_id"))
                    db.kv_set(conn, OFFSET_KEY, str(update["update_id"] + 1))
                    conn.commit()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("polling error; retrying in 10s")
            await asyncio.sleep(10)
