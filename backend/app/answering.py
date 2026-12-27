"""Grounded answer generation with strict server-side citation validation and safe refusal."""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.ai.base import AIProvider
from app.config import Settings
from app.models import QueryLog
from app.prompts import ANSWER_JSON_SCHEMA, REFUSAL_TEXT, SYSTEM_PROMPT, build_user_prompt
from app.reranker import Reranker
from app.retrieval import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")


class InvalidModelOutput(RuntimeError):
    """The model did not return JSON matching the required answer shape."""


@dataclass
class ParsedAnswer:
    answerable: bool
    answer: str
    citations: list[dict[str, object]]


@dataclass
class CitedSource:
    index: int
    chunk: RetrievedChunk
    quote: str


@dataclass
class AnswerOutcome:
    query_id: UUID
    question: str
    answer: str
    answerable: bool
    refused: bool
    sources: list[CitedSource]
    retrieved: list[RetrievedChunk]
    model: str
    provider: str
    retrieval_mode: str
    latency_ms: int
    retrieval_ms: int
    generation_ms: int
    prompt_tokens: int
    completion_tokens: int
    embed_tokens: int = 0
    reranked: bool = False
    raw_answer: str | None = None
    warnings: list[str] = field(default_factory=list)


def parse_model_json(raw: str) -> ParsedAnswer:
    """Parse and shape-check the model's JSON output (tolerates code fences/free text around it)."""
    candidate = raw.strip()
    candidate = _CODE_FENCE_RE.sub("", candidate).strip()
    data: object
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise InvalidModelOutput("Model output did not contain a JSON object.") from None
        try:
            data = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise InvalidModelOutput("Model output was not valid JSON.") from exc

    if not isinstance(data, dict):
        raise InvalidModelOutput("Model output JSON was not an object.")
    answerable = data.get("answerable")
    answer = data.get("answer")
    citations = data.get("citations", [])
    if not isinstance(answerable, bool) or not isinstance(answer, str):
        raise InvalidModelOutput("Model output is missing boolean 'answerable' or string 'answer'.")
    if not isinstance(citations, list):
        raise InvalidModelOutput("Model output 'citations' is not a list.")
    clean_citations = [item for item in citations if isinstance(item, dict)]
    return ParsedAnswer(answerable=answerable, answer=answer.strip(), citations=clean_citations)


def normalize_for_match(value: str) -> str:
    """Normalize case, unicode punctuation and whitespace for verbatim-quote verification."""
    normalized = unicodedata.normalize("NFKC", value)
    for source, target in (
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201a", "'"),
        ("\u201b", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u2212", "-"),
        ("\u00a0", " "),
    ):
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
    return normalized


def _quote_is_verbatim(quote: str, normalized_content: str) -> bool:
    cleaned = quote.strip().strip("\"'").strip()
    if not cleaned:
        return False
    normalized_quote = normalize_for_match(cleaned)
    if len(normalized_quote) < 8:
        return False
    if normalized_quote in normalized_content:
        return True
    # Allow the model to join several verbatim snippets with an ellipsis.
    parts = [normalize_for_match(part) for part in _ELLIPSIS_RE.split(cleaned) if part.strip()]
    if len(parts) > 1 and all(len(part) >= 4 and part in normalized_content for part in parts):
        return True
    return False


def validate_answer(
    parsed: ParsedAnswer, chunks: list[RetrievedChunk]
) -> tuple[bool, str, list[tuple[int, str]]]:
    """Return (answerable, answer, [(source_index, quote)]). Invalid or missing citations force refusal."""
    if not parsed.answerable:
        return False, REFUSAL_TEXT, []

    valid_quotes: dict[int, str] = {}
    for raw_citation in parsed.citations[:25]:
        source = raw_citation.get("source")
        quote = raw_citation.get("quote")
        if isinstance(source, bool) or not isinstance(source, int):
            continue
        if not 1 <= source <= len(chunks):
            continue
        if not isinstance(quote, str):
            continue
        cleaned_quote = quote.strip().strip("\"'").strip()
        if not cleaned_quote:
            continue
        if _quote_is_verbatim(cleaned_quote, normalize_for_match(chunks[source - 1].content)):
            valid_quotes.setdefault(source, cleaned_quote)

    answer = parsed.answer.strip()
    used_markers = {int(match.group(1)) for match in _CITATION_RE.finditer(answer)}
    kept_sources = sorted(set(valid_quotes) & used_markers)
    if not kept_sources or not answer:
        return False, REFUSAL_TEXT, []

    # Remove dangling [n] markers that have no verified citation.
    cleaned = _CITATION_RE.sub(
        lambda match: match.group(0) if int(match.group(1)) in valid_quotes else "", answer
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()
    # An answer that is only citation markers/punctuation carries no content.
    if not cleaned or not re.search(r"[A-Za-z0-9]", _CITATION_RE.sub("", cleaned)):
        return False, REFUSAL_TEXT, []

    citations = [(source, valid_quotes[source]) for source in kept_sources]
    return True, cleaned, citations


def _serialize_sources(sources: list[CitedSource]) -> list[dict[str, object]]:
    return [
        {
            "index": source.index,
            "chunk_id": source.chunk.chunk_id,
            "document_id": str(source.chunk.document_id),
            "filename": source.chunk.filename,
            "page": source.chunk.page,
            "quote": source.quote,
        }
        for source in sources
    ]


def answer_question(
    db: Session,
    provider: AIProvider,
    question: str,
    settings: Settings,
    *,
    reranker: Reranker | None = None,
    document_id: UUID | None = None,
    log_query: bool = True,
) -> AnswerOutcome:
    """Retrieve, generate, validate citations, and persist a query log row."""
    started = time.perf_counter()

    retrieval_result = retrieve(
        db,
        provider,
        question,
        settings,
        reranker=reranker,
        document_id=document_id,
        expand_context=True,
    )
    chunks = retrieval_result.chunks
    retrieval_ms = round((time.perf_counter() - started) * 1000)

    refused = True
    answerable = False
    answer = REFUSAL_TEXT
    cited: list[CitedSource] = []
    prompt_tokens = 0
    completion_tokens = 0
    raw_answer: str | None = None
    warnings: list[str] = []
    generation_started = time.perf_counter()

    if chunks:
        user_prompt = build_user_prompt(question, chunks)
        generation_kwargs = {
            "json_schema": ANSWER_JSON_SCHEMA,
            "max_tokens": settings.llm_max_tokens,
            "temperature": settings.llm_temperature,
            "seed": settings.llm_seed,
            "num_ctx": settings.llm_num_ctx,
        }
        generation = provider.generate(SYSTEM_PROMPT, user_prompt, **generation_kwargs)
        try:
            parsed = parse_model_json(generation.text)
        except InvalidModelOutput as first_error:
            # Truncated or malformed JSON is usually caused by an over-long answer. Retry once
            # with an explicit instruction to return a shorter complete JSON object.
            retry_prompt = (
                user_prompt
                + "\n\nYour previous response was cut off or was not valid JSON. Return ONLY one "
                "complete, shorter JSON object matching the schema. Summarize long lists or omit "
                "extra details if needed; do not truncate the JSON."
            )
            retry_generation = provider.generate(SYSTEM_PROMPT, retry_prompt, **generation_kwargs)
            try:
                parsed = parse_model_json(retry_generation.text)
            except InvalidModelOutput:
                raise first_error from None
            generation = retry_generation
            warnings.append("invalid_model_output_retried")
        prompt_tokens = generation.prompt_tokens
        completion_tokens = generation.completion_tokens
        raw_answer = generation.text
        answerable, answer, validated = validate_answer(parsed, chunks)
        refused = not answerable
        if refused:
            warnings.append("model_refused_or_citations_invalid")
        else:
            cited = [
                CitedSource(index=index, chunk=chunks[index - 1], quote=quote)
                for index, quote in validated
            ]
    else:
        warnings.append("no_chunks_retrieved")

    generation_ms = round((time.perf_counter() - generation_started) * 1000)
    query_id = uuid4()
    latency_ms = round((time.perf_counter() - started) * 1000)

    if log_query:
        db.add(
            QueryLog(
                id=query_id,
                question=question,
                answer=answer,
                answerable=answerable,
                refused=refused,
                sources=_serialize_sources(cited),
                provider=provider.provider_name,
                model=provider.llm_model,
                retrieval_mode=retrieval_result.retrieval_mode,
                latency_ms=latency_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )
        db.commit()

    logger.info(
        "answer_completed",
        extra={
            "event": "answer_completed",
            "query_id": str(query_id),
            "refused": refused,
            "cited_sources": len(cited),
            "retrieved_chunks": len(chunks),
            "retrieval_mode": retrieval_result.retrieval_mode,
            "reranked": retrieval_result.reranked,
            "latency_ms": latency_ms,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    )
    return AnswerOutcome(
        query_id=query_id,
        question=question,
        answer=answer,
        answerable=answerable,
        refused=refused,
        sources=cited,
        retrieved=chunks,
        model=provider.llm_model,
        provider=provider.provider_name,
        retrieval_mode=retrieval_result.retrieval_mode,
        latency_ms=latency_ms,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        embed_tokens=retrieval_result.embed_tokens,
        reranked=retrieval_result.reranked,
        raw_answer=raw_answer,
        warnings=warnings,
    )
