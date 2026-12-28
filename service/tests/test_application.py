"""Prepared applications: nothing guessed, nothing sent, and a valid draft email."""
from email import message_from_bytes
from email.policy import default

import httpx
import pytest

from app.application import build_email, find_application_email, form_answers
from app.telegram import TelegramBot, fetch_updates, join_split_messages


@pytest.mark.parametrize("text,expected", [
    ("Send your CV to careers@acme.com.", "careers@acme.com"),
    ("Questions: ali@acme.com. Apply: hr@acme.com.jo", "hr@acme.com.jo"),
    ("Contact ali.h@acme.com", "ali.h@acme.com"),
    ("noreply@linkedin.com or privacy@acme.com", None),
    ("Apply on our website @acme", None),
    ("", None),
])
def test_find_application_email(text, expected):
    assert find_application_email(text) == expected


def test_unknown_answers_are_listed_not_guessed():
    profile = {"full_name": "Test Person", "years_experience": 0.5, "languages": ["Arabic", "English"]}
    text, missing = form_answers(profile, {"salary": "500 JOD"}, ["Built a REST API"])
    assert "Expected salary: 500 JOD" in text and "Experience: 6 months" in text and "- Built a REST API" in text
    assert "Notice" not in text and "Education" not in text and "None" not in text
    assert missing == ["phone", "email", "notice", "permit", "links"]


def test_email_is_an_unsent_draft_with_the_cv():
    job = {"title": "Dev\r\nBcc: evil@example.com", "company": "Acme / Co"}
    name, data = build_email("hr@acme.com", job, "Zoë Test", "Dear Hiring Team,\n\nمرحبا", ("CV.pdf", b"%PDF-1"))
    msg = message_from_bytes(data, policy=default)
    assert msg["To"] == "hr@acme.com" and msg["X-Unsent"] == "1" and msg["Bcc"] is None
    assert msg["Subject"] == "Application for Dev Bcc: evil@example.com - Zoë Test"
    assert "مرحبا" in msg.get_body().get_content()
    attachment = next(msg.iter_attachments())
    assert attachment.get_filename() == "CV.pdf" and attachment.get_content() == b"%PDF-1"
    assert name.endswith(".eml") and "/" not in name


def _msg(i, text, chat=42):
    return {"update_id": i, "message": {"message_id": i, "chat": {"id": chat}, "text": text}}


def test_long_paste_is_joined():
    a, b, c = _msg(1, "x" * 4096), _msg(2, "y" * 4096), _msg(3, "end")
    joined = join_split_messages([a, b, c, _msg(4, "separate")])
    assert [u["update_id"] for u in joined] == [3, 4]
    assert joined[0]["message"]["text"].endswith("\nend") and joined[0]["message"]["message_id"] == 1
    assert len(join_split_messages([a, _msg(2, "other chat", chat=7)])) == 2


def test_rest_of_a_long_paste_is_fetched():
    class Bot:
        batches = [[_msg(1, "x" * 4096)], [_msg(2, "rest")]]
        offsets = []

        def get_updates(self, offset, timeout=25):
            self.offsets.append((offset, timeout))
            return self.batches.pop(0) if self.batches else []

    bot = Bot()
    assert len(fetch_updates(bot, None)) == 1 and bot.offsets == [(None, 25), (2, 2)]


def test_file_download_error_does_not_reveal_the_token(settings):
    from dataclasses import replace

    def handler(request):
        if request.url.path.endswith("getFile"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "documents/a.pdf"}})
        assert request.url.path == "/file/botSECRET/documents/a.pdf"
        return httpx.Response(404)

    bot = TelegramBot(replace(settings, telegram_token="SECRET", telegram_chat_id="42"),
                      httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(RuntimeError) as e:
        bot.download("f")
    assert "SECRET" not in str(e.value)
