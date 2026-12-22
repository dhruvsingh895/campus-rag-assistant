"""Upload the fictional sample corpus to a running API instance.

Works against local Docker Compose, a local uvicorn server, or a deployed backend:

    backend/.venv/Scripts/python.exe scripts/seed_docs.py \
        --base-url http://localhost:8000 --admin-key <ADMIN_API_KEY>

Existing files (HTTP 409 duplicate) are reported and skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCS_DIR = ROOT / "sample_docs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--admin-key", required=True)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    docs_dir: Path = args.docs_dir
    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in {".pdf", ".txt"})
    if not files:
        print(f"No PDF/TXT files found in {docs_dir}")
        return 1

    headers = {"X-Admin-Key": args.admin_key}
    uploaded = skipped = failed = 0
    with httpx.Client(base_url=base_url, timeout=args.timeout) as client:
        try:
            health = client.get("/api/health")
        except httpx.HTTPError as exc:
            print(f"Cannot reach {base_url}: {exc}")
            return 2
        if health.status_code != 200:
            print(f"Health check failed: HTTP {health.status_code} {health.text[:200]}")
            return 2
        print(f"API online: {health.json()}")

        for path in files:
            try:
                with path.open("rb") as handle:
                    response = client.post(
                        "/api/documents",
                        headers=headers,
                        files={"file": (path.name, handle)},
                    )
            except httpx.HTTPError as exc:
                failed += 1
                print(f"  FAIL {path.name}: {exc}")
                continue
            if response.status_code == 201:
                data = response.json()
                uploaded += 1
                print(
                    f"  uploaded {path.name}: {data['page_count']} pages, "
                    f"{data['chunk_count']} chunks, {data['flagged_chunks']} flagged"
                )
            elif response.status_code == 409:
                skipped += 1
                print(f"  skipped  {path.name}: {response.json().get('detail', 'already uploaded')}")
            else:
                failed += 1
                print(f"  FAIL {path.name}: HTTP {response.status_code} {response.text[:200]}")

    print(f"\nDone: {uploaded} uploaded, {skipped} skipped, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
