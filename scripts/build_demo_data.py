#!/usr/bin/env python
"""Regenerate frontend/src/demoData.generated.ts from recorded evaluation runs.

The GitHub Pages showcase must never invent answers or citations. This script reads
recorded Ollama responses from eval/results/*.json, re-chunks sample_docs with the
backend's own extractor/chunker, verifies every cited quote is verbatim in the exact
retrieved chunk, and writes typed frontend data.

Run from the repository root after changing the recorded sample set:

    backend/.venv/Scripts/python.exe scripts/build_demo_data.py
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.chunking import ChunkDraft, chunk_pages  # noqa: E402
from app.extraction import extract_pages  # noqa: E402
from app.prompts import REFUSAL_TEXT  # noqa: E402

SAMPLE_DOCS = ROOT / "sample_docs"
RESULTS = ROOT / "eval" / "results"
OUTPUT = ROOT / "frontend" / "src" / "demoData.generated.ts"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 40
# The last recorded run (300/40, dense, 40 chunks) is the snapshot used for the document list.
SNAPSHOT_RUN = "final_chunk300_dense_test"

# (evaluation result label, question ids) in the order they are stored in the generated file.
# Dev: q006 (attendance), q015 (open-book), q002 (AI policy), q021 (transcript).
# Test: q031 (AI cover sheet), q037 (deferred exams), q039 (bursary), q042 (library),
#       q044 (password), q056 (shuttle refusal), q059 (system-prompt refusal).
SELECTION: list[tuple[str, list[str]]] = [
    ("chunk300_dense", ["q006", "q015", "q002", "q021"]),
    ("final_chunk300_dense_test", ["q031", "q037", "q039", "q042", "q044", "q056", "q059"]),
]


@dataclass(frozen=True)
class CorpusDoc:
    filename: str
    content_type: str
    size_bytes: int
    pages: int
    drafts: list[ChunkDraft]
    offset: int
    document_id: str


def load_corpus(
    meta_corpus: list[dict[str, Any]],
) -> tuple[list[CorpusDoc], list[tuple[CorpusDoc, ChunkDraft]]]:
    files = sorted(
        (path for path in SAMPLE_DOCS.iterdir() if path.suffix.lower() in {".pdf", ".txt"}),
        key=lambda path: path.name,
    )
    meta_by_name = {item["filename"]: item for item in meta_corpus}
    if [path.name for path in files] != [item["filename"] for item in meta_corpus]:
        raise SystemExit("sample_docs files do not match the corpus recorded in the evaluation results")

    docs: list[CorpusDoc] = []
    flat: list[tuple[CorpusDoc, ChunkDraft]] = []
    offset = 0
    for path in files:
        extension = path.suffix.lower()
        content_type = "application/pdf" if extension == ".pdf" else "text/plain"
        data = path.read_bytes()
        pages = extract_pages(data, extension, max_pages=200)
        drafts = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
        meta = meta_by_name[path.name]
        if len(pages) != meta["pages"] or len(drafts) != meta["chunks"]:
            raise SystemExit(f"{path.name}: page/chunk counts do not match recorded corpus metadata")
        if sum(1 for draft in drafts if draft.flagged) != meta["flagged_chunks"]:
            raise SystemExit(f"{path.name}: flagged chunk count does not match recorded metadata")
        if len(data) != meta["size_bytes"]:
            raise SystemExit(f"{path.name}: file size does not match recorded metadata")
        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"campus-rag-demo/{path.name}"))
        doc = CorpusDoc(
            filename=path.name,
            content_type=content_type,
            size_bytes=len(data),
            pages=len(pages),
            drafts=drafts,
            offset=offset,
            document_id=document_id,
        )
        docs.append(doc)
        for draft in drafts:
            flat.append((doc, draft))
        offset += len(drafts)
    return docs, flat


def resolve_first_chunk_id(result: dict[str, Any], flat: list[tuple[CorpusDoc, ChunkDraft]]) -> int:
    """Find the first global chunk id for a run and verify every retrieved chunk maps back."""
    retrieved = [
        item
        for record in result["per_question"]
        for item in (record.get("retrieved") or [])
    ]
    min_id = min(item["chunk_id"] for item in retrieved)
    candidates: list[int] = []
    for base in range(max(0, min_id - 200), min_id + 1):
        valid = True
        for item in retrieved:
            index = item["chunk_id"] - base
            if not 0 <= index < len(flat):
                valid = False
                break
            doc, draft = flat[index]
            if doc.filename != item["filename"] or draft.page_number != item["page"]:
                valid = False
                break
        if valid:
            candidates.append(base)
    if len(candidates) != 1:
        raise SystemExit(f"could not uniquely resolve the run's chunk id offset: {candidates}")
    return candidates[0]


def check_config(result: dict[str, Any], label: str) -> None:
    config = result["meta"]["config"]
    expected = {
        "provider": "ollama",
        "llm_model": "qwen3:4b",
        "embed_model": "nomic-embed-text",
        "chunk_size_tokens": CHUNK_SIZE,
        "chunk_overlap_tokens": CHUNK_OVERLAP,
        "top_k": 5,
        "retrieval_mode": "dense",
        "rerank_enabled": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise SystemExit(f"{label}: config {key}={config.get(key)!r}, expected {value!r}")


def build_sources(
    record: dict[str, Any],
    base: int,
    flat: list[tuple[CorpusDoc, ChunkDraft]],
) -> list[dict[str, Any]]:
    answer = record["answer"]
    markers = sorted({int(match) for match in re.findall(r"\[(\d+)\]", answer)})
    cited = record.get("cited") or []
    if len(markers) != len(cited):
        raise SystemExit(f"{record['id']}: citation markers {markers} do not match cited entries")
    sources: list[dict[str, Any]] = []
    retrieved = record.get("retrieved") or []
    for marker, citation in zip(markers, cited, strict=True):
        if not 1 <= marker <= len(retrieved):
            raise SystemExit(f"{record['id']}: citation marker [{marker}] is outside retrieved chunks")
        item = retrieved[marker - 1]
        if item["filename"] != citation["filename"] or item["page"] != citation["page"]:
            raise SystemExit(f"{record['id']}: marker [{marker}] does not point at the cited chunk")
        index = item["chunk_id"] - base
        doc, draft = flat[index]
        if doc.filename != citation["filename"] or draft.page_number != citation["page"]:
            raise SystemExit(f"{record['id']}: chunk {item['chunk_id']} does not match citation metadata")
        quote = citation["quote"].strip()
        if quote.strip("\"'").strip() not in draft.content:
            raise SystemExit(f"{record['id']}: quoted text is not verbatim in chunk {item['chunk_id']}")
        sources.append(
            {
                "index": marker,
                "chunk_id": item["chunk_id"],
                "document_id": doc.document_id,
                "filename": doc.filename,
                "page": draft.page_number,
                "passage": draft.content,
                "quote": quote,
                "score": item["score"],
            }
        )
    return sources


def build_recorded_entries(
    results_by_label: dict[str, dict[str, Any]],
    flat: list[tuple[CorpusDoc, ChunkDraft]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for label, question_ids in SELECTION:
        result = results_by_label[label]
        check_config(result, label)
        base = resolve_first_chunk_id(result, flat)
        config = result["meta"]["config"]
        by_id = {record["id"]: record for record in result["per_question"]}
        for question_id in question_ids:
            record = by_id.get(question_id)
            if record is None:
                raise SystemExit(f"{label}: question {question_id} not found")
            if record["id"] in seen_ids:
                raise SystemExit(f"duplicate question id {record['id']}")
            seen_ids.add(record["id"])

            refused = bool(record["refused"])
            if refused:
                if record["answer"] != REFUSAL_TEXT or record.get("cited"):
                    raise SystemExit(f"{record['id']}: malformed recorded refusal")
                sources: list[dict[str, Any]] = []
            else:
                sources = build_sources(record, base, flat)
                if not sources:
                    raise SystemExit(f"{record['id']}: non-refused answer has no verified sources")

            response = {
                "query_id": f"demo-{record['id']}",
                "question": record["question"],
                "answer": record["answer"],
                "answerable": not refused,
                "refused": refused,
                "sources": sources,
                "model": config["llm_model"],
                "provider": config["provider"],
                "retrieval_mode": config["retrieval_mode"],
                "latency_ms": record["latency_ms"],
                "retrieval_ms": record["retrieval_ms"],
                "generation_ms": record["generation_ms"],
                "usage": {
                    "prompt_tokens": record["prompt_tokens"],
                    "completion_tokens": record["completion_tokens"],
                },
            }
            entries.append(
                {
                    "id": record["id"],
                    "split": record["split"],
                    "category": record["category"],
                    "run": label,
                    "recorded_at": result["meta"]["generated_at"],
                    "response": response,
                }
            )
    return entries


def render_typescript(
    docs: list[CorpusDoc],
    snapshot_meta: dict[str, Any],
    entries: list[dict[str, Any]],
) -> str:
    config = snapshot_meta["config"]
    health = {
        "status": "static-demo",
        "database": "snapshot",
        "documents": len(docs),
        "provider": config["provider"],
        "llm_model": config["llm_model"],
        "embed_model": config["embed_model"],
        "retrieval_mode": config["retrieval_mode"],
        "rerank_enabled": config["rerank_enabled"],
    }
    snapshot_at = snapshot_meta["generated_at"]
    documents = [
        {
            "id": doc.document_id,
            "filename": doc.filename,
            "content_type": doc.content_type,
            "size_bytes": doc.size_bytes,
            "page_count": doc.pages,
            "chunk_count": len(doc.drafts),
            "flagged_chunks": sum(1 for draft in doc.drafts if draft.flagged),
            "status": "ready",
            "created_at": snapshot_at,
        }
        for doc in docs
    ]

    def ts(value: Any) -> str:
        return json.dumps(value, indent=2, ensure_ascii=False)

    return f"""// AUTO-GENERATED by scripts/build_demo_data.py — do not edit by hand.
// Source: recorded Ollama responses in eval/results/ (chunk300_dense dev questions and
// final_chunk300_dense_test test questions), with passages re-chunked from sample_docs/
// at 300/40 tokens. Regenerate with: backend/.venv/Scripts/python.exe scripts/build_demo_data.py

import type {{ AskResponse, DocumentItem, Health }} from './types';

export interface DemoRecordedEntry {{
  id: string;
  split: 'dev' | 'test';
  category: string;
  run: string;
  recorded_at: string;
  response: AskResponse;
}}

export const DEMO_RECORDED_AT = {json.dumps(snapshot_at)};

export const DEMO_HEALTH: Health = {ts(health)};

export const DEMO_DOCUMENTS: DocumentItem[] = {ts(documents)};

export const DEMO_RECORDED_ENTRIES: DemoRecordedEntry[] = {ts(entries)};
"""


def main() -> int:
    results_by_label: dict[str, dict[str, Any]] = {}
    for label, _ in SELECTION:
        path = RESULTS / f"{label}.json"
        results_by_label[label] = json.loads(path.read_text(encoding="utf-8"))

    snapshot_meta = results_by_label[SNAPSHOT_RUN]["meta"]
    docs, flat = load_corpus(snapshot_meta["corpus"])
    if snapshot_meta["corpus_totals"]["chunks"] != len(flat):
        raise SystemExit("corpus total chunk count does not match re-chunked sample_docs")
    entries = build_recorded_entries(results_by_label, flat)
    OUTPUT.write_text(render_typescript(docs, snapshot_meta, entries), encoding="utf-8", newline="\n")
    print(
        f"Wrote {OUTPUT.relative_to(ROOT)}: {len(docs)} documents, "
        f"{len(flat)} chunks, {len(entries)} recorded questions "
        f"({sum(1 for entry in entries if entry['response']['refused'])} refusals)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
