"""Structure-aware, token-bounded chunking that never crosses PDF page boundaries.

Plain prose is split on sentence boundaries, while list items, table rows and headings are kept
intact as separate lines. Markdown headings are repeated as a prefix on every chunk of their
section so retrieved passages preserve context (for example "### Two Pointers").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.extraction import PageText
from app.security import detect_prompt_injection

ENCODING_NAME = "cl100k_base"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S")
_STRUCTURAL_LINE = re.compile(
    r"^(?:[-*+•]\s+.+|\d+[.)]\s+.+|[A-Za-z][.)]\s+.+|\|.*\||.*\s\|\s.*)$"
)


@dataclass(frozen=True)
class ChunkDraft:
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    flagged: bool
    injection_flags: tuple[str, ...]


@dataclass(frozen=True)
class _Unit:
    text: str
    tokens: int
    line: bool


@lru_cache(maxsize=1)
def get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    """Token count using cl100k_base (an approximation of Qwen's tokenizer, used consistently)."""
    return len(get_encoding().encode(text, disallowed_special=()))


def split_into_units(text: str) -> list[str]:
    """Flatten whitespace and split into sentence-like units."""
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT.split(flat) if part.strip()]


def _split_long_unit(unit: str, max_tokens: int) -> list[str]:
    """Split a single oversized sentence/line at token boundaries."""
    encoding = get_encoding()
    ids = encoding.encode(unit, disallowed_special=())
    if len(ids) <= max_tokens:
        return [unit]
    pieces: list[str] = []
    step = max(1, max_tokens)
    for start in range(0, len(ids), step):
        piece = encoding.decode(ids[start : start + max_tokens]).strip()
        if piece:
            pieces.append(piece)
        if start + max_tokens >= len(ids):
            break
    return pieces


def _is_structural_line(line: str) -> bool:
    return (
        bool(_MARKDOWN_HEADING.match(line))
        or bool(_STRUCTURAL_LINE.match(line))
        or (line.isupper() and len(line) <= 100)
    )


def _render(units: list[_Unit]) -> str:
    rendered = ""
    previous_line = False
    for index, unit in enumerate(units):
        if index > 0:
            rendered += "\n" if (unit.line or previous_line) else " "
        rendered += unit.text
        previous_line = unit.line
    return rendered


def _line_units(lines: list[str], max_unit_tokens: int) -> list[_Unit]:
    """Turn raw lines into sentence units for prose and whole-line units for structure."""
    units: list[_Unit] = []
    prose: list[str] = []

    def flush_prose() -> None:
        if not prose:
            return
        block = " ".join(prose)
        prose.clear()
        for sentence in split_into_units(block):
            tokens = count_tokens(sentence)
            if tokens <= max_unit_tokens:
                units.append(_Unit(sentence, tokens, False))
            else:
                for piece in _split_long_unit(sentence, max_unit_tokens):
                    units.append(_Unit(piece, count_tokens(piece), False))

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            flush_prose()
            continue
        if _is_structural_line(stripped):
            flush_prose()
            tokens = count_tokens(stripped)
            if tokens <= max_unit_tokens:
                units.append(_Unit(stripped, tokens, True))
            else:
                for piece in _split_long_unit(stripped, max_unit_tokens):
                    units.append(_Unit(piece, count_tokens(piece), True))
        else:
            prose.append(stripped)
    flush_prose()
    return units


def _pack_units(
    units: list[_Unit], body_limit: int, overlap_limit: int, prefix: str | None
) -> list[str]:
    """Pack units into chunks whose rendered text is at most body_limit + prefix budget."""
    if body_limit <= 0:
        return []
    total_limit = body_limit + _prefix_tokens(prefix) + (1 if prefix else 0)
    chunks: list[str] = []
    current: list[_Unit] = []

    def render_with_prefix(units_to_render: list[_Unit]) -> str:
        body = _render(units_to_render)
        return f"{prefix}\n{body}" if prefix and body else (prefix or body)

    for unit in units:
        if current and count_tokens(render_with_prefix([*current, unit])) > total_limit:
            chunks.append(render_with_prefix(current))
            overlap: list[_Unit] = []
            for previous in reversed(current):
                trial = [previous, *overlap]
                if count_tokens(_render(trial)) > overlap_limit:
                    break
                overlap = trial
            while overlap and (
                count_tokens(render_with_prefix([*overlap, unit])) > total_limit
            ):
                overlap.pop(0)
            current = [*overlap, unit]
        else:
            current.append(unit)

    if current:
        chunks.append(render_with_prefix(current))
    return chunks


def _prefix_tokens(prefix: str | None) -> int:
    return count_tokens(prefix) if prefix else 0


def _split_markdown_sections(lines: list[str]) -> list[tuple[str | None, list[str]]]:
    """Split lines into (heading, body lines) sections; markdown headings become prefixes."""
    sections: list[tuple[str | None, list[str]]] = []
    heading: str | None = None
    body: list[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if _MARKDOWN_HEADING.match(stripped):
            if heading is not None or any(line.strip() for line in body):
                sections.append((heading, body))
            heading = stripped
            body = []
        else:
            body.append(raw_line)
    if heading is not None or any(line.strip() for line in body):
        sections.append((heading, body))
    return sections


def _chunk_section(
    heading: str | None, body: list[str], chunk_size_tokens: int, overlap_tokens: int
) -> list[str]:
    if not body or not any(line.strip() for line in body):
        return [heading] if heading else []
    heading_tokens = _prefix_tokens(heading)
    separator_tokens = 1 if heading else 0
    available = chunk_size_tokens - heading_tokens - separator_tokens
    if heading and available <= max(overlap_tokens, 8):
        # A very large heading cannot be repeated within the token budget; treat it as body text.
        body = [heading, *body]
        heading = None
        available = chunk_size_tokens
    max_new = available - overlap_tokens
    if max_new <= 0:
        max_new = max(1, available)
    units = _line_units(body, max_new)
    return _pack_units(units, available, overlap_tokens, heading)


def chunk_text(text: str, chunk_size_tokens: int, chunk_overlap_tokens: int) -> list[str]:
    """Split one page's text into chunks of at most chunk_size_tokens (including overlap/prefix).

    Prose is split on sentence boundaries; list items, table rows and headings stay on their own
    lines. Markdown sections are chunked separately with the section heading repeated as a prefix.
    """
    if chunk_size_tokens <= chunk_overlap_tokens:
        raise ValueError("chunk_size_tokens must be greater than chunk_overlap_tokens")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens must be >= 0")

    lines = text.splitlines()
    if not lines:
        return []
    if not any(_MARKDOWN_HEADING.match(line.strip()) for line in lines):
        units = _line_units(lines, chunk_size_tokens - chunk_overlap_tokens)
        return _pack_units(units, chunk_size_tokens, chunk_overlap_tokens, None)

    chunks: list[str] = []
    for heading, body in _split_markdown_sections(lines):
        chunks.extend(_chunk_section(heading, body, chunk_size_tokens, chunk_overlap_tokens))
    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> list[ChunkDraft]:
    """Chunk every page independently so each chunk maps to exactly one page number."""
    drafts: list[ChunkDraft] = []
    chunk_index = 0
    for page in pages:
        for content in chunk_text(page.text, chunk_size_tokens, chunk_overlap_tokens):
            flags = tuple(detect_prompt_injection(content))
            drafts.append(
                ChunkDraft(
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    content=content,
                    token_count=count_tokens(content),
                    flagged=bool(flags),
                    injection_flags=flags,
                )
            )
            chunk_index += 1
    return drafts
