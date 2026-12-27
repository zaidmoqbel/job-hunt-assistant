"""Per-source email adapters.

An adapter is a function `(EmailIn) -> list[NormalizedJob]` registered under a source name.

IMPORTANT (SKILLS.md section 8): do NOT write an adapter from memory of what a site's
alert email "usually" looks like. Layouts change. The workflow is:

  1. Save a real, sanitized alert email to examples/emails/<source>/sample1.html (or .txt).
  2. Write the adapter against that file.
  3. Add a test in service/tests/ that parses the sample.
  4. Register it in ADAPTERS below.

Until a source has an adapter, ingest.py falls back to the generic LLM extraction, which
works on any layout but is slower and less exact.
"""
from __future__ import annotations

from collections.abc import Callable

from ..schemas import EmailIn, NormalizedJob
from . import linkedin

Adapter = Callable[[EmailIn], list[NormalizedJob]]

# source name -> adapter. Only sources with a real sample in examples/emails/ belong here.
ADAPTERS: dict[str, Adapter] = {"linkedin": linkedin.parse}
