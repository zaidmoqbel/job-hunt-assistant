"""Add a job you pasted by hand (the manual source).

Usage (from the repo root):
    python scripts/add_job.py posting.txt --url https://example.com/job/123

Save the full text of the posting into a .txt file first. --url is optional but helps
duplicate detection and lets you open the posting from Telegram.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("file", help="text file containing the pasted job posting")
parser.add_argument("--url", help="link to the original posting")
args = parser.parse_args()

text = Path(args.file).read_text(encoding="utf-8")
body = json.dumps({"text": text, "url": args.url}).encode("utf-8")
request = urllib.request.Request("http://localhost:8000/ingest/paste", body, {"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=600) as response:
        print(json.dumps(json.load(response), indent=2))
except urllib.error.HTTPError as e:
    sys.exit(f"Service returned {e.code}: {e.read().decode('utf-8', 'replace')}")
except urllib.error.URLError as e:
    sys.exit(f"Cannot reach the service: {e.reason}. Is `docker compose up -d` running?")
