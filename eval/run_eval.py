"""M6: compare scoring strategies against your own labels.

Usage (from the repo root, in a venv with service/requirements.txt installed):

    python eval/run_eval.py

Needs Ollama running on this machine (http://localhost:11434 by default). It does NOT need
Docker or Postgres. It reads:
  - your CV:      data/cv.md   (falls back to examples/cv_sample.md, which is fake)
  - your labels:  eval/labels.csv   columns: id,title,company,location,description,label
                  label is one of: good, maybe, bad

It compares three strategies and writes eval/results.md:
  embeddings only | LLM only | combined (weights from WEIGHT_EMBEDDING / WEIGHT_LLM)
"""
from __future__ import annotations

import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "service"))

from app.config import get_settings  # noqa: E402
from app.cv import build_profile  # noqa: E402
from app.metrics import LABEL_VALUE, cosine, precision_at_k, spearman  # noqa: E402
from app.normalize import hard_filter  # noqa: E402
from app.ollama import LLMOutputError, OllamaClient  # noqa: E402
from app.schemas import NormalizedJob  # noqa: E402
from app.scoring import embedding_to_score, final_score, job_text, judge  # noqa: E402


def load_cv() -> tuple[str, Path]:
    for path in (ROOT / "data" / "cv.md", ROOT / "examples" / "cv_sample.md"):
        if path.exists():
            return path.read_text(encoding="utf-8"), path
    raise SystemExit("No CV found: put yours at data/cv.md")


def load_labels() -> list[dict]:
    path = ROOT / "eval" / "labels.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r["id"] for r in rows if r["label"] not in LABEL_VALUE]
    if bad:
        raise SystemExit(f"labels must be good/maybe/bad; check rows: {bad}")
    return rows


def main() -> None:
    os.environ.setdefault("OLLAMA_URL", "http://localhost:11434")
    settings = get_settings()
    client = OllamaClient(settings)
    if not client.ping():
        raise SystemExit(f"Ollama is not reachable at {settings.ollama_url}")

    cv_text, cv_path = load_cv()
    rows = load_labels()
    print(f"CV: {cv_path.name} | labelled jobs: {len(rows)} | model: {settings.llm_model}")

    structured, chunks = build_profile(client, cv_text)
    profile = structured.model_dump()
    chunk_vecs = [emb for _, _, emb in chunks]

    emb_scores, llm_scores, combined, labels = [], [], [], []
    valid = 0
    dropped_good: list[str] = []
    for r in rows:
        job = {"title": r["title"], "company": r["company"], "location": r["location"],
               "description": r["description"], "description_is_full": True}
        if not hard_filter(NormalizedJob(source="manual", title=r["title"], location=r["location"] or None)).passed \
                and r["label"] == "good":
            dropped_good.append(r["id"])

        vec = client.embed([job_text(job)], kind="query")[0]
        sims = sorted((cosine(vec, c) for c in chunk_vecs), reverse=True)[:3]
        sim = sum(sims) / len(sims)
        try:
            llm = judge(client, profile, job).score
            valid += 1
        except LLMOutputError:
            llm = None
        emb_scores.append(embedding_to_score(sim))
        llm_scores.append(float(llm) if llm is not None else 0.0)
        combined.append(final_score(sim, llm, complete=True, w_emb=settings.weight_embedding,
                                    w_llm=settings.weight_llm, snippet_penalty=1.0)[0])
        labels.append(r["label"])
        print(f"  {r['id']:>4} {r['label']:<6} emb={emb_scores[-1]:5.1f} llm={llm_scores[-1]:5.1f} combined={combined[-1]:5.1f}")

    truth = [float(LABEL_VALUE[x]) for x in labels]
    table = ["| Strategy | precision@5 | Spearman vs your labels |", "|---|---|---|"]
    for name, scores in (("Embeddings only", emb_scores), ("LLM only", llm_scores), ("Combined", combined)):
        rho = spearman(scores, truth)
        table.append(f"| {name} | {precision_at_k(scores, labels, 5):.2f} | {'n/a' if rho is None else f'{rho:.2f}'} |")

    report = "\n".join([
        "# Evaluation results", "",
        f"Jobs labelled: {len(rows)} (good={labels.count('good')}, maybe={labels.count('maybe')}, bad={labels.count('bad')})",
        f"Model: `{settings.llm_model}`, embeddings: `{settings.embed_model}`, "
        f"weights: embedding {settings.weight_embedding} / LLM {settings.weight_llm}", "",
        *table, "",
        f"JSON validity rate (judgement): {valid}/{len(rows)} = {valid / len(rows):.0%}",
        f"'Good' jobs wrongly removed by the hard filters: {len(dropped_good)}"
        + (f" ({', '.join(dropped_good)})" if dropped_good else ""),
        "",
    ])
    (ROOT / "eval" / "results.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
