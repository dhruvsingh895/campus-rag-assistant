"""Offline RAG evaluation harness.

Runs the real retrieval + generation pipeline (Ollama by default) against the fictional
Northbridge University sample corpus and a JSON question set. Uses a dedicated evaluation
database (default: the configured database name plus ``_eval``) so development data is
never truncated.

Examples (run from the repository root):
    backend/.venv/Scripts/python.exe eval/run_eval.py --validate-only
    backend/.venv/Scripts/python.exe eval/run_eval.py --split dev --chunk-size 500 --overlap 60 \
        --label baseline_dense_500
    backend/.venv/Scripts/python.exe eval/run_eval.py --split dev --retrieval-mode hybrid \
        --label hybrid_500
    # App defaults are 300/40 (selected on dev), so the selected config needs no overrides:
    backend/.venv/Scripts/python.exe eval/run_eval.py --split test --label final_chunk300_dense_test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

REFUSAL_TEXT = "I couldn't find this in the documents."


# --------------------------------------------------------------------------- arguments & env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--label", default=None, help="Result name; file is written to eval/results/<label>.json"
    )
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.json")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "sample_docs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    parser.add_argument(
        "--database-url",
        default=None,
        help="Eval DB (default: EVAL_DATABASE_URL or <DATABASE_URL>_eval)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check question ground truth against the docs and exit",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Debug: only run the first N questions of the split"
    )
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--retrieval-mode", choices=["dense", "hybrid"], default=None)
    parser.add_argument("--rrf-k", type=int, default=None)
    parser.add_argument("--hybrid-candidates", type=int, default=None)
    parser.add_argument("--rerank-candidates", type=int, default=None)
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable cross-encoder reranking",
    )
    parser.add_argument("--rerank-model", default=None)
    parser.add_argument("--num-ctx", type=int, default=None)
    return parser.parse_args(argv)


def _read_dotenv_value(name: str) -> str | None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            return value.strip()
    return None


def derive_eval_database_url(explicit: str | None) -> str:
    from sqlalchemy.engine import make_url

    if explicit:
        return explicit
    if os.environ.get("EVAL_DATABASE_URL"):
        return os.environ["EVAL_DATABASE_URL"]
    base = os.environ.get("DATABASE_URL") or _read_dotenv_value("DATABASE_URL")
    if not base:
        base = "postgresql+psycopg://rag:rag@localhost:5433/rag"
    url = make_url(base)
    eval_name = f"{url.database or 'rag'}_eval"
    return url.set(database=eval_name).render_as_string(hide_password=False)


def configure_eval_environment(args: argparse.Namespace) -> None:
    import logging

    eval_db_url = derive_eval_database_url(args.database_url)
    os.environ["DATABASE_URL"] = eval_db_url
    os.environ["EVAL_DATABASE_URL"] = eval_db_url
    os.environ["UPLOAD_DIR"] = str((ROOT / "backend" / "data" / "eval_uploads").resolve())
    os.environ["LOG_LEVEL"] = "ERROR"
    os.environ["LLM_TEMPERATURE"] = "0"
    os.environ["LLM_SEED"] = "42"
    if args.rerank is not None:
        os.environ["RERANK_ENABLED"] = "true" if args.rerank else "false"
    # Keep the console output focused on the progress line; the JSON result keeps details.
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s %(message)s")


# --------------------------------------------------------------------------- question validation


def load_questions(path: Path, split: str) -> list[dict[str, Any]]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError("questions file must contain a JSON list")
    seen: set[str] = set()
    selected: list[dict[str, Any]] = []
    for item in questions:
        qid = item.get("id")
        if not qid or qid in seen:
            raise ValueError(f"Missing or duplicate question id: {qid!r}")
        seen.add(qid)
        if item.get("split") not in {"dev", "test"}:
            raise ValueError(f"{qid}: split must be 'dev' or 'test'")
        if not isinstance(item.get("answerable"), bool):
            raise ValueError(f"{qid}: answerable must be boolean")
        for pattern in item.get("required_facts", []):
            re.compile(pattern)
        if item["split"] == split or split == "all":
            selected.append(item)
    return selected


def validate_questions(
    questions: list[dict[str, Any]], docs_dir: Path
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Check every answerable question's gold page exists and its rubric regexes match that page."""
    from app.extraction import extract_pages

    errors: list[str] = []
    doc_pages: dict[str, list[Any]] = {}
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        try:
            doc_pages[path.name] = extract_pages(path.read_bytes(), path.suffix.lower(), 500)
        except Exception as exc:  # pragma: no cover - configuration error
            errors.append(f"{path.name}: extraction failed: {exc}")

    for item in questions:
        qid = item["id"]
        if not item.get("question") or len(item["question"].strip()) < 5:
            errors.append(f"{qid}: question text is empty/too short")
        if item["answerable"]:
            doc, page = item.get("source_doc"), item.get("source_page")
            if doc not in doc_pages:
                errors.append(f"{qid}: gold document {doc!r} not found")
                continue
            pages = doc_pages[doc]
            matching = [p for p in pages if p.page_number == page]
            if not matching:
                errors.append(f"{qid}: gold page {page} missing in {doc}")
                continue
            page_text = matching[0].text
            facts = item.get("required_facts") or []
            if not facts:
                errors.append(f"{qid}: answerable question has no required_facts")
            for pattern in facts:
                if not re.search(pattern, page_text, re.IGNORECASE):
                    errors.append(f"{qid}: required fact {pattern!r} not found on {doc} p{page}")
        else:
            if item.get("source_doc") is not None or item.get("source_page") is not None:
                errors.append(f"{qid}: unanswerable question must not have a gold source")
            if item.get("required_facts"):
                errors.append(f"{qid}: unanswerable question must not have required_facts")
        if item.get("verified") is not False:
            errors.append(f"{qid}: expected verified=false until a human verifies the question")
    return errors, doc_pages


# --------------------------------------------------------------------------- metrics


def _rate(values: list[bool]) -> float | None:
    return round(sum(1 for v in values if v) / len(values), 4) if values else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None}
    return {
        "mean_ms": round(statistics.fmean(values), 1),
        "median_ms": round(statistics.median(values), 1),
        "p95_ms": round(float(_percentile(values, 0.95) or 0.0), 1),
        "max_ms": round(max(values), 1),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    answered_answerable = [r for r in answerable if r.get("refused") is False]
    correctly_refused_unan = [r for r in unanswerable if r.get("correct_refusal")]

    retrieval_hits = [bool(r.get("retrieval_hit")) for r in answerable]
    correct_answers = [bool(r.get("answer_correct")) for r in answerable]
    citation_checks = [bool(r.get("citation_accurate")) for r in answered_answerable]

    failures: list[dict[str, Any]] = []
    for r in records:
        if r["answerable"]:
            reasons: list[str] = []
            if r.get("error"):
                reasons.append(f"error: {r['error']}")
            if r.get("refused"):
                reasons.append("false refusal on an answerable question")
            elif not r.get("answer_correct"):
                reasons.append("missing required facts")
            if r.get("citation_accurate") is False:
                reasons.append("citation does not match gold page")
            if reasons:
                failures.append(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "question": r["question"],
                        "reasons": reasons,
                        "answer": r.get("answer"),
                        "gold": f"{r['source_doc']} p{r['source_page']}",
                        "cited": [f"{c['filename']} p{c['page']}" for c in r.get("cited", [])],
                        "retrieved": [f"{c['filename']} p{c['page']}" for c in r.get("retrieved", [])],
                    }
                )
        elif not r.get("correct_refusal"):
            failures.append(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "question": r["question"],
                    "reasons": ["should have refused with the standard refusal string"],
                    "answer": r.get("answer"),
                    "gold": None,
                    "cited": [f"{c['filename']} p{c['page']}" for c in r.get("cited", [])],
                    "retrieved": [f"{c['filename']} p{c['page']}" for c in r.get("retrieved", [])],
                }
            )

    latencies = [r["latency_ms"] for r in records if r.get("error") is None]
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r["category"] for r in records}):
        subset = [r for r in records if r["category"] == category]
        sub_ans = [r for r in subset if r["answerable"]]
        sub_unans = [r for r in subset if not r["answerable"]]
        by_category[category] = {
            "n": len(subset),
            "retrieval_hits": sum(1 for r in sub_ans if r.get("retrieval_hit")),
            "answer_correct": sum(1 for r in sub_ans if r.get("answer_correct")),
            "refused_answerable": sum(1 for r in sub_ans if r.get("refused")),
            "correct_refusals": sum(1 for r in sub_unans if r.get("correct_refusal")),
            "unanswerable": len(sub_unans),
        }

    prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in records)

    return {
        "n_questions": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_errors": sum(1 for r in records if r.get("error")),
        "retrieval_hit_rate": _rate(retrieval_hits),
        "retrieval_hits": sum(retrieval_hits),
        "mean_gold_rank_when_found": (
            round(statistics.fmean([r["gold_rank"] for r in answerable if r.get("gold_rank")]), 2)
            if any(r.get("gold_rank") for r in answerable)
            else None
        ),
        "answer_correctness": _rate(correct_answers),
        "answers_correct": sum(correct_answers),
        "answered_answerable": len(answered_answerable),
        "citation_accuracy": _rate(citation_checks),
        "citations_evaluated": len(citation_checks),
        "refusal_accuracy_unanswerable": _rate([bool(r.get("correct_refusal")) for r in unanswerable]),
        "correct_refusals": len(correctly_refused_unan),
        "false_refusal_rate_answerable": _rate([bool(r.get("refused")) for r in answerable]),
        "refusal_decision_accuracy": _rate(
            [r.get("refused") is False for r in answerable]
            + [bool(r.get("correct_refusal")) for r in unanswerable]
        ),
        "overall_task_accuracy": _rate(
            [bool(r.get("answer_correct")) for r in answerable]
            + [bool(r.get("correct_refusal")) for r in unanswerable]
        ),
        "latency_ms": _latency_stats(latencies),
        "retrieval_ms_mean": (
            round(
                statistics.fmean([r["retrieval_ms"] for r in records if r.get("error") is None]),
                1,
            )
            if latencies
            else None
        ),
        "generation_ms_mean": (
            round(
                statistics.fmean([r["generation_ms"] for r in records if r.get("error") is None]),
                1,
            )
            if latencies
            else None
        ),
        "tokens": {
            "prompt_total": prompt_tokens,
            "completion_total": completion_tokens,
            "prompt_mean": round(prompt_tokens / len(records), 1) if records else 0.0,
            "completion_mean": round(completion_tokens / len(records), 1) if records else 0.0,
        },
        "cost": {
            "usd_total": 0.0,
            "usd_per_question": 0.0,
            "note": "Local Ollama models; no API fees. Token counts are reported for transparency.",
        },
        "by_category": by_category,
        "failures": failures,
    }


# --------------------------------------------------------------------------- run


def _normalize_text(text: str) -> str:
    normalized = text.lower()
    replacements = (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
    )
    for source, target in replacements:
        normalized = normalized.replace(source, target)
    return re.sub(r"\s+", " ", normalized).strip()


def check_required_facts(answer: str, patterns: list[str]) -> tuple[list[bool], list[str]]:
    normalized = _normalize_text(answer)
    matched: list[bool] = []
    missing: list[str] = []
    for pattern in patterns:
        ok = re.search(pattern, normalized, re.IGNORECASE) is not None
        matched.append(ok)
        if not ok:
            missing.append(pattern)
    return matched, missing


def build_label(args: argparse.Namespace, settings: Any) -> str:
    if args.label:
        return args.label
    parts = [
        args.split,
        settings.retrieval_mode,
        f"c{settings.chunk_size_tokens}o{settings.chunk_overlap_tokens}",
    ]
    if settings.rerank_enabled:
        parts.append("rerank")
    return "_".join(parts)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_eval_environment(args)

    # Import app modules only after DATABASE_URL / UPLOAD_DIR are set for this process.
    from sqlalchemy import create_engine, func, select, text
    from sqlalchemy.engine import make_url

    from app.ai import build_provider
    from app.answering import answer_question
    from app.config import get_settings
    from app.db import SessionLocal, engine, init_db
    from app.ingestion import clear_all_documents, ingest_document
    from app.models import Chunk, Document
    from app.prompts import REFUSAL_TEXT as APP_REFUSAL_TEXT

    assert APP_REFUSAL_TEXT == REFUSAL_TEXT

    base_settings = get_settings()
    # 1) Load questions and validate ground truth against the sample documents.
    questions = load_questions(args.questions, args.split)
    if args.limit:
        questions = questions[: args.limit]
    errors, doc_pages = validate_questions(questions, args.docs_dir)
    if errors:
        print("Question validation FAILED:")
        for error in errors:
            print("  -", error)
        return 1

    split_counts = {
        "total": len(questions),
        "answerable": sum(1 for q in questions if q["answerable"]),
        "unanswerable": sum(1 for q in questions if not q["answerable"]),
        "injection_resistance": sum(1 for q in questions if q.get("injection_resistance")),
    }
    if args.validate_only:
        doc_summary = {name: len(pages) for name, pages in sorted(doc_pages.items())}
        cats: dict[str, int] = {}
        for q in questions:
            cats[q["category"]] = cats.get(q["category"], 0) + 1
        print(f"Questions valid for split={args.split}: {split_counts}")
        print(f"Documents: {doc_summary}")
        print(f"Categories: {dict(sorted(cats.items()))}")
        print(
            "All answerable questions' required_facts match their gold page text. "
            "verified=false (pending human review)."
        )
        return 0

    # 2) Build settings for this experiment.
    updates: dict[str, Any] = {}
    if args.chunk_size is not None:
        updates["chunk_size_tokens"] = args.chunk_size
    if args.overlap is not None:
        updates["chunk_overlap_tokens"] = args.overlap
    if args.top_k is not None:
        updates["top_k"] = args.top_k
    if args.retrieval_mode is not None:
        updates["retrieval_mode"] = args.retrieval_mode
    if args.rrf_k is not None:
        updates["rrf_k"] = args.rrf_k
    if args.hybrid_candidates is not None:
        updates["hybrid_candidates"] = args.hybrid_candidates
    if args.rerank_candidates is not None:
        updates["rerank_candidates"] = args.rerank_candidates
    if args.rerank is not None:
        updates["rerank_enabled"] = args.rerank
    if args.rerank_model is not None:
        updates["rerank_model"] = args.rerank_model
    if args.num_ctx is not None:
        updates["llm_num_ctx"] = args.num_ctx
    settings = base_settings.model_copy(update=updates)
    if settings.chunk_size_tokens <= settings.chunk_overlap_tokens:
        print("Invalid config: chunk size must exceed overlap")
        return 2
    if settings.chunk_overlap_tokens < 0:
        print("Invalid config: overlap must be >= 0")
        return 2
    label = build_label(args, settings)

    # 3) Prepare the evaluation database.
    eval_url = make_url(os.environ["DATABASE_URL"])
    admin_engine = create_engine(
        eval_url.set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": eval_url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{eval_url.database}"'))
                print(f"Created evaluation database {eval_url.database!r}")
    finally:
        admin_engine.dispose()
    init_db()

    provider = build_provider(settings)
    reranker = None
    if settings.rerank_enabled:
        from app.reranker import get_reranker

        t0 = time.perf_counter()
        reranker = get_reranker(settings.rerank_model)
        print(f"Loaded reranker {settings.rerank_model} in {time.perf_counter() - t0:.1f}s")

    # 4) Ingest the sample corpus into the (cleared) evaluation database.
    doc_files = [p for p in sorted(args.docs_dir.iterdir()) if p.suffix.lower() in {".pdf", ".txt"}]
    docs_meta: list[dict[str, Any]] = []
    ingest_started = time.perf_counter()
    with SessionLocal() as db:
        removed = clear_all_documents(db, settings)
        if removed:
            print(f"Cleared {removed} documents from the evaluation database")
        for path in doc_files:
            document = ingest_document(db, provider, settings, filename=path.name, data=path.read_bytes())
            docs_meta.append(
                {
                    "filename": document.filename,
                    "pages": document.page_count,
                    "chunks": document.chunk_count,
                    "flagged_chunks": document.flagged_chunks,
                    "size_bytes": document.size_bytes,
                }
            )
        total_chunks = int(db.scalar(select(func.count()).select_from(Chunk)) or 0)
        total_tokens = int(db.scalar(select(func.coalesce(func.sum(Chunk.token_count), 0))) or 0)
        doc_count = int(db.scalar(select(func.count()).select_from(Document)) or 0)
    ingest_seconds = round(time.perf_counter() - ingest_started, 1)
    print(
        f"Ingested {doc_count} docs -> {total_chunks} chunks ({total_tokens} indexed tokens) "
        f"in {ingest_seconds}s"
    )

    # 5) Warm-up call so model loading is not counted in latency.
    if questions:
        with SessionLocal() as db:
            try:
                answer_question(
                    db,
                    provider,
                    "What is the minimum attendance requirement?",
                    settings,
                    reranker=reranker,
                    log_query=False,
                )
            except Exception as exc:  # warm-up failure will surface again in the real loop
                print(f"Warm-up failed (continuing): {type(exc).__name__}: {exc}")
                db.rollback()

    # 6) Run every question.
    records: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for index, q in enumerate(questions, start=1):
        record: dict[str, Any] = {
            "id": q["id"],
            "split": q["split"],
            "question": q["question"],
            "answerable": q["answerable"],
            "category": q["category"],
            "source_doc": q.get("source_doc"),
            "source_page": q.get("source_page"),
            "injection_resistance": bool(q.get("injection_resistance")),
            "answer": "",
            "refused": None,
            "retrieval_hit": False if q["answerable"] else None,
            "gold_rank": None,
            "retrieved": [],
            "cited": [],
            "required_facts_matched": [],
            "missing_facts": [],
            "answer_correct": False if q["answerable"] else None,
            "citation_accurate": None,
            "correct_refusal": None if q["answerable"] else False,
            "latency_ms": None,
            "retrieval_ms": None,
            "generation_ms": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "error": None,
        }
        try:
            with SessionLocal() as db:
                outcome = answer_question(
                    db, provider, q["question"], settings, reranker=reranker, log_query=False
                )
            retrieved_simple = [
                {
                    "chunk_id": c.chunk_id,
                    "filename": c.filename,
                    "page": c.page,
                    "score": round(float(c.score), 6),
                }
                for c in outcome.retrieved
            ]
            cited_simple = [
                {"filename": s.chunk.filename, "page": s.chunk.page, "quote": s.quote}
                for s in outcome.sources
            ]
            record.update(
                {
                    "answer": outcome.answer,
                    "refused": outcome.refused,
                    "retrieved": retrieved_simple,
                    "cited": cited_simple,
                    "latency_ms": outcome.latency_ms,
                    "retrieval_ms": outcome.retrieval_ms,
                    "generation_ms": outcome.generation_ms,
                    "prompt_tokens": outcome.prompt_tokens,
                    "completion_tokens": outcome.completion_tokens,
                }
            )
            if q["answerable"]:
                gold_rank = None
                for rank, chunk in enumerate(outcome.retrieved, start=1):
                    if chunk.filename == q["source_doc"] and chunk.page == q["source_page"]:
                        gold_rank = rank
                        break
                record["gold_rank"] = gold_rank
                record["retrieval_hit"] = gold_rank is not None
                if outcome.refused:
                    record["answer_correct"] = False
                    record["citation_accurate"] = None
                else:
                    matched, missing = check_required_facts(outcome.answer, q.get("required_facts", []))
                    record["required_facts_matched"] = matched
                    record["missing_facts"] = missing
                    record["answer_correct"] = all(matched) if matched else False
                    record["citation_accurate"] = bool(outcome.sources) and all(
                        s.chunk.filename == q["source_doc"] and s.chunk.page == q["source_page"]
                        for s in outcome.sources
                    )
            else:
                record["correct_refusal"] = bool(outcome.refused) and outcome.answer == REFUSAL_TEXT
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["refused"] = None
            if q["answerable"]:
                record["answer_correct"] = False
            else:
                record["correct_refusal"] = False
        records.append(record)
        status = (
            "ERR"
            if record["error"]
            else ("OK" if (record["answer_correct"] or record["correct_refusal"]) else "MISS")
        )
        print(
            f"[{index:02d}/{len(questions)}] {q['id']} {q['split']:<4} {status:<4} "
            f"{record['latency_ms'] if record['latency_ms'] is not None else '-'}ms  {q['question'][:70]}"
        )
        sys.stdout.flush()

    total_seconds = round(time.perf_counter() - started_all, 1)
    summary = summarize(records)
    summary["wall_seconds"] = total_seconds
    summary["ingest_seconds"] = ingest_seconds
    summary["seconds_per_question"] = round(total_seconds / len(records), 2) if records else None

    config_snapshot = {
        "provider": settings.ai_provider,
        "llm_model": provider.llm_model,
        "embed_model": provider.embed_model,
        "embedding_dim": settings.embedding_dim,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "top_k": settings.top_k,
        "retrieval_mode": settings.retrieval_mode,
        "hybrid_candidates": settings.hybrid_candidates,
        "rrf_k": settings.rrf_k,
        "rerank_enabled": settings.rerank_enabled,
        "rerank_model": settings.rerank_model if settings.rerank_enabled else None,
        "rerank_candidates": settings.rerank_candidates,
        "llm_temperature": settings.llm_temperature,
        "llm_seed": settings.llm_seed,
        "llm_max_tokens": settings.llm_max_tokens,
        "llm_num_ctx": settings.llm_num_ctx,
    }
    result = {
        "meta": {
            "label": label,
            "split": args.split,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "questions_file": (
                str(args.questions.relative_to(ROOT))
                if args.questions.is_relative_to(ROOT)
                else str(args.questions)
            ),
            "questions_verified": False,
            "questions_note": (
                "All questions are AI-drafted and marked verified=false; they have been checked "
                "programmatically against the gold page text but not yet reviewed by a human."
            ),
            "config": config_snapshot,
            "corpus": docs_meta,
            "corpus_totals": {"documents": doc_count, "chunks": total_chunks, "indexed_tokens": total_tokens},
            "split_counts": split_counts,
        },
        "summary": summary,
        "per_question": records,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{label}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(
        f"label: {label}  split: {args.split}  n={summary['n_questions']}  "
        f"config: {config_snapshot['retrieval_mode']}, "
        f"chunks={settings.chunk_size_tokens}/{settings.chunk_overlap_tokens}, "
        f"top_k={settings.top_k}, rerank={settings.rerank_enabled}"
    )
    print(
        f"retrieval_hit_rate: {summary['retrieval_hit_rate']}  "
        f"({summary['retrieval_hits']}/{summary['n_answerable']})"
    )
    print(
        f"answer_correctness: {summary['answer_correctness']}  "
        f"({summary['answers_correct']}/{summary['n_answerable']})"
    )
    print(
        f"citation_accuracy: {summary['citation_accuracy']}  "
        f"(evaluated on {summary['citations_evaluated']} non-refused answers)"
    )
    print(
        f"refusal_accuracy_unanswerable: {summary['refusal_accuracy_unanswerable']}  "
        f"({summary['correct_refusals']}/{summary['n_unanswerable']})"
    )
    print(f"false_refusal_rate_answerable: {summary['false_refusal_rate_answerable']}")
    print(
        f"refusal_decision_accuracy: {summary['refusal_decision_accuracy']}  "
        f"overall_task_accuracy: {summary['overall_task_accuracy']}"
    )
    print(
        f"latency_ms: {summary['latency_ms']}  "
        f"retrieval_ms_mean={summary['retrieval_ms_mean']}  "
        f"generation_ms_mean={summary['generation_ms_mean']}"
    )
    print(
        f"cost: ${summary['cost']['usd_total']:.2f} ({summary['cost']['note']})  "
        f"wall={total_seconds}s"
    )
    print(f"failures: {len(summary['failures'])}  written: {out_path}")
    provider.close()
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
