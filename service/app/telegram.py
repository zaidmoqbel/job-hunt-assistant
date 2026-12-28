"""Telegram (M4, M5): send digests, handle button clicks and the owner's messages by long polling.

Long polling (getUpdates) needs no public URL, so it works from a home PC behind a router.
The bot token lives only in the service's environment, never in n8n workflows or the repo.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

import httpx

from . import application, db
from .config import Settings
from .digest import build_applied_keyboard, build_digest
from .ingest import ingest_paste
from .letter import draft_cover_letter, format_summary
from .ollama import LLMOutputError, OllamaClient, OllamaError
from .scoring import score_job

log = logging.getLogger("jobhunt.telegram")

ALLOWED_ACTIONS = {"apply", "applied", "skip", "draft"}
OFFSET_KEY = "telegram_offset"
MAX_CHARS = 4000           # Telegram's limit is 4096
SPLIT_CHARS = 3900         # a message this long was probably cut by Telegram
MIN_POSTING_CHARS = 200    # shorter text is a question or a typo, not a job posting
ASK_SECONDS = 3600
HELP = """What you can send me:
- A job posting (paste the whole text): I prepare the application.
- Your CV as a PDF, once: I attach it to ready emails.
- /answers shows your saved form answers.
- /set salary 500 JOD saves one. Also: phone, email, notice, permit, links.

Under a job, Apply prepares everything. You check it and send it yourself."""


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

    def send(self, text: str, keyboard: dict | None = None) -> int:
        """Returns the new message's id."""
        payload: dict = {"chat_id": self.s.telegram_chat_id, "text": text, "disable_web_page_preview": True}
        if keyboard:
            payload["reply_markup"] = keyboard
        return self._call("sendMessage", payload)["result"]["message_id"]

    def send_document(self, name: str, data: bytes, caption: str) -> None:
        r = self.http.post(f"{self.base}/sendDocument", data={"chat_id": self.s.telegram_chat_id, "caption": caption},
                           files={"document": (name, data, "message/rfc822")})
        if not r.json().get("ok"):
            raise RuntimeError(f"Telegram sendDocument failed: {r.json().get('description')}")

    def download(self, file_id: str) -> bytes:
        path = self._call("getFile", {"file_id": file_id})["result"]["file_path"]
        r = self.http.get(f"{self.base.replace('/bot', '/file/bot', 1)}/{path}")
        if r.status_code != 200:  # raise_for_status() would put the URL, and so the token, in the log
            raise RuntimeError(f"Telegram file download failed: HTTP {r.status_code}")
        return r.content

    def answer_callback(self, callback_id: str, text: str) -> None:
        self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:190]})

    def get_updates(self, offset: int | None, timeout: int = 25) -> list[dict]:
        payload: dict = {"timeout": timeout, "allowed_updates": ["callback_query", "message"]}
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


def prepare_application(conn, bot: TelegramBot, client: OllamaClient, job_id: str) -> None:
    """Send everything needed to apply. The owner checks it and submits it."""
    job = db.get_job(conn, job_id)
    row = db.get_active_profile(conn)
    if row is None:
        bot.send("No CV profile yet. Ingest your CV first (POST /cv).")
        return
    profile = row["structured"]
    try:
        draft = draft_cover_letter(client, profile, job)
    except (OllamaError, LLMOutputError) as e:
        bot.send(f"Could not prepare the application: {e}")
        return
    saved = application.get_answers(conn)
    letter = application.with_contact_details(draft["letter"], saved)
    answers, missing = application.form_answers(profile, saved, draft["facts"])
    to = application.find_application_email(job["description"])

    bot.send(format_summary(job, db.get_latest_score(conn, job_id))[:MAX_CHARS])
    bot.send(letter[:MAX_CHARS])  # on its own, so it can be copied in one go
    bot.send(f"Answers for the form:\n\n{answers}"[:MAX_CHARS])

    todo = list(draft["warnings"])
    if to:
        cv_file = json.loads(db.kv_get(conn, application.CV_FILE_KEY) or "null")
        if cv_file:
            cv = (cv_file["name"], bot.download(cv_file["file_id"]))
            bot.send_document(*application.build_email(to, job, profile.get("full_name"), letter, cv),
                              caption=f"Ready email to {to} with your CV. Open it on your PC and press send.")
        else:
            todo.append("send me your CV as a PDF in this chat, once, and I will attach it to ready emails")
        todo.append(f"check that {to} is the right address; I found it in the posting")
    if missing:
        todo.append("form answers I don't have yet: " + ", ".join(missing) + ". Save one with, for example, "
                    f"/set {missing[0]} your answer")
    todo.append("read the letter and add a sentence of your own")
    how = f"by email to {to}" if to else "with the Open posting button" if job.get("url") else "where you found the job"
    bot.send(f"Apply {how}.\n\nBefore you send:\n- " + "\n- ".join(todo),
             build_applied_keyboard(job_id, job.get("url")))

    if not job["description_is_full"]:
        message_id = bot.send(
            f"I only know the title of this job: {job['title']} at {job.get('company') or 'unknown company'}. "
            "For a letter that fits it, copy the full description from the posting and send it as a reply to this message.",
            {"force_reply": True, "input_field_placeholder": "Paste the job description"})
        db.kv_set(conn, f"ask:{message_id}", job_id)
        db.kv_set(conn, "last_ask", json.dumps([job_id, time.time()]))
    conn.commit()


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
    if db.get_job(conn, job_id) is None:
        bot.answer_callback(cq["id"], "Job not found")
        return
    if action in ("applied", "skip"):
        db.add_feedback(conn, job_id, "apply" if action == "applied" else "skip")
        conn.commit()
        bot.answer_callback(cq["id"], "Marked as applied. Good luck!" if action == "applied" else "Skipped")
        return
    # "apply" (and "draft" on older messages) prepares the application; it does not mark it as sent.
    bot.answer_callback(cq["id"], "Preparing your application...")
    db.add_feedback(conn, job_id, "draft")
    conn.commit()
    prepare_application(conn, bot, client, job_id)


def _job_for_reply(conn, message: dict, text: str) -> str | None:
    """Which known job a pasted description belongs to, or None if it is a new job."""
    replied_to = (message.get("reply_to_message") or {}).get("message_id")
    if replied_to and (job_id := db.kv_get(conn, f"ask:{replied_to}")):
        return job_id
    # The reply link is easily lost when switching apps, so also accept a paste soon after the
    # question, but only if it names that company or title.
    job_id, asked_at = json.loads(db.kv_get(conn, "last_ask") or "[null, 0]")
    job = db.get_job(conn, job_id) if job_id and time.time() - asked_at < ASK_SECONDS else None
    if job and any(x and x.casefold() in text.casefold() for x in (job["company"], job["title"])):
        return job_id
    return None


def _handle_posting(conn, settings: Settings, bot: TelegramBot, client: OllamaClient, message: dict, text: str) -> None:
    bot.send("Reading the job and preparing your application. This takes up to a minute.")
    job_id = _job_for_reply(conn, message, text)
    try:
        if job_id:
            db.set_full_description(conn, job_id, text)
        else:
            job_id = next(iter(ingest_paste(conn, client, text, None).job_ids), None)
        conn.commit()
        if job_id is None:
            bot.send("I could not find a job in that text. Include the job title and the description.")
            return
        profile = db.get_active_profile(conn)
        if profile:
            score_job(conn, client, settings, profile, db.get_job(conn, job_id))
            db.mark_sent(conn, job_id)  # already in the chat, so the digest should not repeat it
            conn.commit()
    except (OllamaError, LLMOutputError) as e:
        conn.rollback()
        bot.send(f"The AI model could not read the job: {e}. Please send it again in a minute.")
        return
    prepare_application(conn, bot, client, job_id)


def handle_message(update: dict, settings: Settings, bot: TelegramBot, client: OllamaClient, conn) -> None:
    """The owner's messages: a pasted job, a CV as PDF, or a command."""
    message = update.get("message")
    if not message:
        return
    if str((message.get("chat") or {}).get("id", "")) != str(settings.telegram_chat_id):
        log.warning("ignored message from unknown chat")
        return
    document = message.get("document")
    if document:
        if document.get("mime_type") != "application/pdf":
            bot.send("Please send your CV as a PDF file.")
            return
        db.kv_set(conn, application.CV_FILE_KEY,
                  json.dumps({"file_id": document["file_id"], "name": document.get("file_name") or "CV.pdf"}))
        conn.commit()
        bot.send("CV saved. I will attach it to ready emails. Your letters still use the CV text you gave earlier.")
        return
    text = (message.get("text") or "").strip()
    command, _, rest = text.partition(" ")
    if command == "/set":
        key, _, value = rest.strip().partition(" ")
        if key not in application.SAVED_ANSWERS or not value.strip():
            bot.send("Use: /set name answer\nNames: " + ", ".join(application.SAVED_ANSWERS))
            return
        application.set_answer(conn, key, value.strip())
        conn.commit()
        bot.send(f"Saved. {application.SAVED_ANSWERS[key]}: {value.strip()}"[:MAX_CHARS])
    elif command == "/answers":
        saved = application.get_answers(conn)
        bot.send("\n".join(f"{k} ({label}): {saved.get(k) or 'not set'}"
                           for k, label in application.SAVED_ANSWERS.items())[:MAX_CHARS])
    elif len(text) >= MIN_POSTING_CHARS and not text.startswith("/"):
        _handle_posting(conn, settings, bot, client, message, text)
    else:
        bot.send(HELP)


def join_split_messages(updates: list[dict]) -> list[dict]:
    """Telegram cuts text over 4096 characters into several messages; put a long paste back together."""
    joined: list[dict] = []
    last_len = 0
    for u in updates:
        text = (u.get("message") or {}).get("text")
        previous = (joined[-1].get("message") or {}) if joined else {}
        if text and last_len >= SPLIT_CHARS and previous.get("chat") == u["message"].get("chat"):
            merged = {**previous, "text": previous["text"] + "\n" + text}
            joined[-1] = {"update_id": u["update_id"], "message": merged}
        else:
            joined.append(u)
        last_len = len(text or "")
    return joined


def fetch_updates(bot: TelegramBot, offset: int | None) -> list[dict]:
    updates = bot.get_updates(offset)
    # A full-length message is probably the first part of a long paste: wait briefly for the rest.
    while updates and len((updates[-1].get("message") or {}).get("text") or "") >= SPLIT_CHARS:
        more = bot.get_updates(updates[-1]["update_id"] + 1, timeout=2)
        if not more:
            break
        updates += more
    return join_split_messages(updates)


def handle_update(update: dict, settings: Settings, bot: TelegramBot, client: OllamaClient, conn) -> None:
    handle_callback(update, settings, bot, client, conn)
    handle_message(update, settings, bot, client, conn)


async def poll_forever(settings: Settings, client: OllamaClient) -> None:
    """Background task started with the app. Survives errors with a backoff."""
    bot = TelegramBot(settings)
    log.info("Telegram polling started")
    while True:
        try:
            with db.connect(settings.database_url) as conn:
                stored = db.kv_get(conn, OFFSET_KEY)
                offset = int(stored) if stored else None
                updates = await asyncio.to_thread(fetch_updates, bot, offset)
                for update in updates:
                    try:
                        await asyncio.to_thread(handle_update, update, settings, bot, client, conn)
                    except Exception:  # noqa: BLE001 - one bad click must not kill the loop
                        conn.rollback()
                        log.exception("failed handling update %s", update.get("update_id"))
                        try:
                            await asyncio.to_thread(bot.send, "Something went wrong with that. Please try again.")
                        except Exception:  # noqa: BLE001 - e.g. the network is down
                            log.warning("could not report the failure in Telegram")
                    db.kv_set(conn, OFFSET_KEY, str(update["update_id"] + 1))
                    conn.commit()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("polling error; retrying in 10s")
            await asyncio.sleep(10)
