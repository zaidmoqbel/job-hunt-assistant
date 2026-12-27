"""Send your CV to the service so it can build the profile and embed the chunks.

Usage (from the repo root):   python scripts/ingest_cv.py [path-to-cv.md]

Defaults to data/cv.md (gitignored). Uses only the standard library, so no install needed.
Run it again whenever your CV changes: each run creates a new profile version.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://localhost:8000/cv"

path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "cv.md"
if not path.exists():
    sys.exit(f"CV not found: {path}\nSave your CV as Markdown at data/cv.md (see examples/cv_sample.md).")

body = json.dumps({"text": path.read_text(encoding="utf-8")}).encode("utf-8")
request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
except urllib.error.HTTPError as e:
    sys.exit(f"Service returned {e.code}: {e.read().decode('utf-8', 'replace')}")
except urllib.error.URLError as e:
    sys.exit(f"Cannot reach {URL}: {e.reason}. Is `docker compose up -d` running?")

print(f"Profile v{result['version']} saved with {result['chunks']} chunks.")
print(json.dumps(result["structured"], indent=2, ensure_ascii=False))
print("\nCheck this profile carefully: everything downstream (scores, letters) trusts it.")
