"""Digest (M4): format the best unsent jobs as Telegram messages with inline buttons."""
from __future__ import annotations

MAX_TELEGRAM_CHARS = 3800  # Telegram's limit is 4096; leave headroom


def format_job_message(job: dict, score: dict) -> str:
    """Plain text (no Markdown), so titles containing _ or * can never break parsing."""
    matched = ", ".join(score.get("matched_skills") or []) or "-"
    missing = ", ".join(score.get("missing_skills") or []) or "-"
    emb = score.get("embedding_sim")
    llm = score.get("llm_score")
    parts = [
        f"{job['title']}",
        f"{job.get('company') or 'Unknown company'}  |  {job.get('location') or 'Location not stated'}",
        f"Score {score['final_score']:.0f}/100  (LLM {llm if llm is not None else 'n/a'}, "
        f"similarity {emb:.2f})" if emb is not None else f"Score {score['final_score']:.0f}/100",
        f"Matches: {matched}",
        f"Not in your CV: {missing}",
    ]
    if score.get("reasoning"):
        parts.append(score["reasoning"])
    if not job.get("description_is_full"):
        parts.append("(email snippet only; press Apply to add the full posting)")
    text = "\n".join(parts)
    return text[:MAX_TELEGRAM_CHARS]


def build_keyboard(job_id: str, url: str | None) -> dict:
    """Inline keyboard. callback_data is 'action:job_id' (42 bytes, under Telegram's 64-byte cap)."""
    rows: list[list[dict]] = [[
        {"text": "Apply", "callback_data": f"apply:{job_id}"},
        {"text": "Skip", "callback_data": f"skip:{job_id}"},
    ]]
    if url and url.startswith(("http://", "https://")):
        rows.append([{"text": "Open posting", "url": url}])
    return {"inline_keyboard": rows}


def build_applied_keyboard(job_id: str, url: str | None) -> dict:
    """Shown under a prepared application: only the owner knows whether it was really sent."""
    keyboard = build_keyboard(job_id, url)
    keyboard["inline_keyboard"][0][0] = {"text": "I applied", "callback_data": f"applied:{job_id}"}
    return keyboard


def build_digest(rows: list[dict]) -> list[dict]:
    """rows come from db.top_unsent(). Returns [{job_id, text, keyboard}]."""
    return [
        {
            "job_id": str(r["id"]),
            "text": format_job_message(r, r["score"]),
            "keyboard": build_keyboard(str(r["id"]), r.get("url")),
        }
        for r in rows
    ]
