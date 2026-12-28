# Job-Hunt Assistant

A local-first assistant that ranks job postings in Amman, Jordan against my CV and sends the best matches to Telegram, with a "why you match / what's missing" summary and a prepared application (letter, form answers, ready email) on demand. It never applies by itself.

Everything runs on my own machine: **n8n** orchestrates, **Ollama** (`qwen3:8b` + `nomic-embed-text`) does the language work, **Postgres + pgvector** stores jobs and CV embeddings, and a small **FastAPI service** holds the matching logic so it can be unit-tested and evaluated outside n8n.

```
Gmail alerts (label) -> n8n -> POST /ingest/email -> LLM extraction -> normalize -> dedupe -> Postgres
Manual paste (scripts/add_job.py) ---------^                                   |
                                                                                v
n8n (once a day) -> POST /score/run:  hard filters -> embedding similarity (pgvector) -> LLM judgement (JSON)
                  -> POST /digest/send -> Telegram: [Apply] [Skip]
                                              ^ button clicks handled by the service (long polling)
```

## Status: what is verified and what is not

| Part | State |
|---|---|
| Service logic (normalizing, dedupe, filters, scoring maths, JSON validation, Telegram parsing, letter assembly) | Unit-tested |
| Database schema + the full API flow (CV -> ingest -> dedupe -> score -> digest -> feedback -> summary/letter) | Tested end to end against real Postgres 16 + pgvector, with a **fake** Ollama |
| Real `qwen3:8b` / `nomic-embed-text` behaviour | Run through the live service with a real CV and **fake** postings: profile, extraction, scores and letters checked by hand. Score calibration still needs real labels |
| Docker Compose, Dockerfile | Running on Windows 11 with Docker Desktop (WSL 2); all services healthy |
| n8n workflows | Both import into n8n 3.4.1. 02 runs end to end when started by hand; 01's steps ran on real LinkedIn alerts read from Gmail; both workflows are active, and the automatic Gmail check was seen running |
| Telegram delivery and buttons | Digest and buttons tested live. Prepared applications: one sent live for a real job (title only), full postings and the ready email run with the real model on a **fake** posting; a digest of real LinkedIn jobs was sent by running workflow 02 by hand |
| Per-source email parsers | LinkedIn: written and tested against one real alert. Others: none until a real sample exists, see "Adding a source" |

Real LinkedIn alerts were read from Gmail through n8n and scored. Still to be tested: the scheduled runs, other job sites, and score quality on labelled real postings.

## Quick start (Windows, PowerShell)

Prerequisites: Docker Desktop (needs WSL 2: `wsl --install --no-distribution`, then restart), Ollama running on the host, Python 3.11+ (only for the helper scripts and eval).

To have it run after every sign-in, turn on **Start Docker Desktop when you sign in** in Docker Desktop's settings. Start Docker Desktop for the first time from the Start menu, not from inside a packaged (Microsoft Store style) app: Windows can hide such an app's files and startup entries from everything else.

```powershell
# 1. Models
ollama pull qwen3:8b
ollama pull nomic-embed-text

# 2. Config: generates .env with random secrets and a pinned n8n version (refuses to overwrite)
powershell -ExecutionPolicy Bypass -File scripts\make_env.ps1
# (manual alternative: copy .env.example .env, then fill in every value by hand)

# 3. Start everything
docker compose up -d --build
docker compose ps    # postgres: healthy, service: healthy, n8n: running

# 4. Check the service can reach the database and Ollama
Invoke-RestMethod http://localhost:8000/health    # expect database=True, ollama=True
```

If `ollama` is `False`: Docker reaches the host through `host.docker.internal`. If it still fails, set the environment variable `OLLAMA_HOST=0.0.0.0` for Ollama (Windows: System Environment Variables, then restart Ollama) so it listens beyond localhost.

```powershell
# 5. Your CV: save it as data/cv.md (Markdown with # headings; see examples/cv_sample.md), then
python scripts/ingest_cv.py
```

Read the printed profile carefully. Every score and letter trusts it. Fix `data/cv.md` and re-run if something is wrong.

```powershell
# 6. Try the pipeline without email: paste one real posting into a .txt file
python scripts/add_job.py data/posting.txt --url https://example.com/job/123
Invoke-RestMethod -Method Post "http://localhost:8000/score/run"
Invoke-RestMethod http://localhost:8000/digest     # preview of what Telegram would receive
```

### Telegram (M4)

1. In Telegram, message **@BotFather**, send `/newbot`, copy the token into `TELEGRAM_BOT_TOKEN` in `.env`.
2. Send any message to your new bot. Leave `TELEGRAM_CHAT_ID` empty for now and open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser. Your chat id is `result[0].message.chat.id`. (Do this *before* setting the chat id: once both values are set the service starts polling and a second `getUpdates` caller would conflict.)
3. Put the id in `TELEGRAM_CHAT_ID`, then `docker compose up -d` to apply.
4. `Invoke-RestMethod -Method Post http://localhost:8000/digest/send` sends the digest. **Apply** prepares the application: summary, cover letter, form answers and, if the posting gives an email address, a ready email (`.eml`) with your CV attached. You check it, send it yourself and press **I applied**. **Skip** hides the job.

You can also write to the bot:
- Paste a whole job posting to get an application for a job you found yourself, or reply to the bot's question with a known job's description.
- Send your CV once as a PDF, so it can be attached to ready emails.
- `/set salary 500 JOD` saves a form answer (also `phone`, `email`, `notice`, `permit`, `links`); `/answers` lists them. Unknown answers are shown as missing, never guessed.

Only clicks from your chat id are honoured.

### n8n (M1 + M4 automation)

Open <http://localhost:5678>, create the owner account, then **Workflows -> Import from file** for each file in `n8n/workflows/`:

- `01_gmail_ingest.json`: polls Gmail every 15 minutes and sends each job alert to `/ingest/email`. It only picks up emails from LinkedIn's alert address or with the label `job-alerts`, read or unread; nothing else in the inbox is touched. After importing, create a Gmail OAuth credential (redirect URL `http://localhost:5678/rest/oauth2-credential/callback`; the read-only scope `https://www.googleapis.com/auth/gmail.readonly` is enough). While the Google app is in "Testing", Google expires the credential after 7 days. To avoid that, publish the app (it needs a homepage and a privacy page, no verification for personal use) and then sign in again in n8n. For other job sites, add a Gmail filter that applies the `job-alerts` label.
- `02_score_and_digest.json`: every 30 minutes from 09:00 to 23:30 (Amman) scores new jobs and calls `/digest/send?once_per_day=true`. That sends at most one digest a day, as soon as there are new matches, so the PC does not have to be on at a fixed time. On days without matches it stays quiet.

Test 02 with its **Run now (manual)** trigger (it fails at the digest step until Telegram is configured), then activate each workflow when you are happy. **Before exporting workflows back into git, check that no credentials or tokens are embedded.**

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | database, Ollama, Telegram configured? |
| `POST /cv` / `GET /cv` | build / read the active CV profile |
| `POST /ingest/email` | alert email -> jobs (adapter if one exists, else LLM extraction) |
| `POST /ingest/paste` | one pasted posting (+ optional URL) |
| `POST /ingest/batch` | already-normalized jobs, e.g. mapped from an RSS feed in n8n |
| `GET /jobs?status=` | inspect stored jobs |
| `POST /score/run?limit=` | score jobs with status `new` |
| `GET /digest` / `POST /digest/send` | preview / send the top unsent matches |
| `POST /feedback` | record apply / skip / save / draft |
| `GET /jobs/{id}/summary`, `POST /jobs/{id}/letter` | why-you-match summary, cover letter |

Interactive docs: <http://localhost:8000/docs>.

## How scoring works

1. **Hard filters** (no model): location must be Amman or unknown; titles with senior/lead/manager/etc. are dropped. A bare "Jordan" is treated as unknown and left to the LLM.
2. **Embedding similarity**: the job text is embedded and compared (pgvector cosine) with the CV chunks; the mean of the 3 closest chunks is mapped to 0-100.
3. **LLM judgement**: `qwen3:8b` returns strict JSON (score, matched/missing skills, seniority fit, location check, reasoning). Output is validated with Pydantic and retried once; on a second failure the job is scored on embeddings alone, marked low confidence, and the failure is logged.
4. **Final score** = `0.3 * embedding + 0.7 * LLM`, times `0.85` when only an email snippet (not the full posting) was available. The weights are starting estimates and the similarity band (`SIM_LOW`/`SIM_HIGH` in `scoring.py`) was measured on invented postings; tune both with the evaluation.

Prompts are versioned (`judge-v4`) and every score row stores the model and prompt version, so results stay comparable.

Cover letters cannot invent facts: the model only chooses which CV bullets and skills fit the posting, and code writes the letter with those bullets word for word. The result is plain, so treat it as a draft and add your own voice.

## Adding a source (M1)

The generic LLM extractor handles any email, but a hand-written parser is faster and more exact. LinkedIn is done (`adapters/linkedin.py`). For each remaining source (Indeed, Bayt, Akhtaboot, OpenSooq):

1. Save one real alert email, sanitized, in `examples/emails/<source>/`.
2. Write `service/app/adapters/<source>.py` against that file.
3. Add a test that parses the sample.
4. Register it in `ADAPTERS` (`service/app/adapters/__init__.py`).

Parsers are never written from assumptions about a site's layout. No site is scraped: only emails I already receive, RSS feeds (via `/ingest/batch`), and text I paste.

## Tests

```powershell
cd service
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest                      # unit tests; database tests are skipped
```

Database tests need a disposable Postgres with pgvector (they wipe the `public` schema):

```powershell
$env:TEST_DATABASE_URL = "postgresql://user:pass@127.0.0.1:5434/scratch"   # not "localhost": its IPv6 attempt makes each connection slow
pytest
```

## Evaluation (M6)

Replace the six fake rows in `eval/labels.csv` with 30-50 real postings you label `good`, `maybe` or `bad`, then:

```powershell
pip install -r service/requirements.txt
python eval/run_eval.py
```

It compares embeddings only, LLM only and the combined score on precision@5 and rank correlation with your labels, reports the JSON validity rate and any `good` jobs the hard filters wrongly removed, and writes `eval/results.md`. Paste that table below once you have real numbers.

**Results:** _not run yet._

## Privacy

`.env` and `data/` (real CV, real postings) are gitignored. `examples/` holds only fake or sanitized material. The service and Postgres ports are bound to `127.0.0.1`. The Telegram token never enters n8n or git. Nothing leaves the machine except Telegram messages and Gmail polling. See [PRIVACY.md](PRIVACY.md).

## Layout

```
docker-compose.yml   postgres (pgvector) + service + n8n
db/migrations/       SQL schema, applied on first start
service/app/         FastAPI app: ingest, extract, scoring, letter, digest, telegram, db
service/tests/       unit + end-to-end tests
n8n/workflows/       importable workflows (Gmail ingest, daily score + digest)
scripts/             ingest_cv.py, add_job.py
eval/                labels.csv, run_eval.py, results.md
examples/            fake CV, sanitized sample emails
SKILLS.md            project spec, decisions, milestone status
```
