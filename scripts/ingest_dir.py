"""Bulk-ingest a folder through the API.

    python scripts/ingest_dir.py ./docs --url http://localhost:8000 --acl public
    python scripts/ingest_dir.py ./hr --acl hr,people-ops

Re-running is cheap: unchanged files are skipped by content hash.
"""
import argparse
import os
import sys
from pathlib import Path

import httpx

SUPPORTED = {".md", ".markdown", ".txt", ".pdf", ".docx", ".html", ".htm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--acl", default="public")
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    a = ap.parse_args()

    root = Path(a.folder).resolve()
    files = [p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED and p.is_file()]
    stats: dict[str, int] = {}
    with httpx.Client(base_url=a.url, timeout=300, headers={"x-api-key": a.api_key}) as c:
        for p in files:
            rel = str(p.relative_to(root))
            r = c.post("/ingest", files={"file": (p.name, p.read_bytes())},
                       data={"source": rel, "acl": a.acl})
            if r.status_code != 200:
                print(f"FAIL {rel}: {r.status_code} {r.text[:200]}", file=sys.stderr)
                stats["failed"] = stats.get("failed", 0) + 1
                continue
            res = r.json()
            stats[res["status"]] = stats.get(res["status"], 0) + 1
            print(f"{res['status']:>9}  {res['chunks']:>4} chunks  {rel}")
    print(stats)


if __name__ == "__main__":
    main()
