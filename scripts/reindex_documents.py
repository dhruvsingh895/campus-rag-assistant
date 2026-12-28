"""Re-chunk and re-embed already stored documents with the current backend settings.

Run from the repository root after changing chunking code or settings:

    backend/.venv/Scripts/python.exe scripts/reindex_documents.py --dry-run
    backend/.venv/Scripts/python.exe scripts/reindex_documents.py

The script updates chunks in place, keeping document ids, filenames and upload timestamps. It
does not change the embedding provider/model; do not use it to switch embedding spaces (start a
fresh database and re-upload instead).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--document-id",
        action="append",
        default=None,
        help="Only reindex this document id (repeatable). Default: every stored document.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report current/new chunk counts without embedding or writing to the database.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from sqlalchemy import select

    from app.ai import build_provider
    from app.chunking import chunk_pages
    from app.config import get_settings
    from app.db import SessionLocal
    from app.extraction import extract_document
    from app.ingestion import reindex_document
    from app.models import Document

    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    if not upload_dir.is_absolute():
        candidate = BACKEND_DIR / upload_dir
        if candidate.exists() or not upload_dir.exists():
            upload_dir = candidate.resolve()
            settings = settings.model_copy(update={"upload_dir": upload_dir})
    selected_ids: list[UUID] | None = None
    if args.document_id:
        try:
            selected_ids = [UUID(value) for value in args.document_id]
        except ValueError:
            print("Invalid --document-id: expected a UUID.")
            return 2

    provider = build_provider(settings) if not args.dry_run else None
    failures = 0
    try:
        with SessionLocal() as db:
            query = select(Document).order_by(Document.created_at, Document.id)
            if selected_ids is not None:
                query = query.where(Document.id.in_(selected_ids))
            documents = list(db.scalars(query).all())
            if not documents:
                print("No matching documents to reindex.")
                return 0

            for document in documents:
                stored_file = Path(settings.upload_dir) / Path(document.storage_path).name
                if not stored_file.is_file():
                    failures += 1
                    print(f"FAIL {document.filename}: stored file missing ({stored_file})")
                    continue
                try:
                    if args.dry_run:
                        stored_extension = (
                            Path(document.storage_path).suffix.lower()
                            or Path(document.filename).suffix.lower()
                        )
                        extracted = extract_document(
                            stored_file.read_bytes(), stored_extension, settings.max_pdf_pages
                        )
                        drafts = chunk_pages(
                            extracted.pages,
                            settings.chunk_size_tokens,
                            settings.chunk_overlap_tokens,
                        )
                        tokens = sum(draft.token_count for draft in drafts)
                        flagged = sum(1 for draft in drafts if draft.flagged)
                        print(
                            f"DRY  {document.filename}: {document.chunk_count} -> {len(drafts)} "
                            f"chunks, {extracted.page_count} pages, {tokens} tokens, "
                            f"{flagged} flagged"
                        )
                    else:
                        assert provider is not None
                        old_chunks = document.chunk_count
                        updated = reindex_document(db, provider, settings, document.id)
                        print(
                            f"OK   {updated.filename}: {old_chunks} -> {updated.chunk_count} "
                            f"chunks, {updated.page_count} pages, "
                            f"{updated.flagged_chunks} flagged"
                        )
                except Exception as exc:
                    db.rollback()
                    failures += 1
                    print(f"FAIL {document.filename}: {type(exc).__name__}: {exc}")
    finally:
        if provider is not None and hasattr(provider, "close"):
            provider.close()
    print(f"Done: {len(documents) - failures} succeeded, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
