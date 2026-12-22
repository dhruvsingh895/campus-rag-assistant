"""Sentence-aware, token-bounded chunking that never crosses PDF page boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.extraction import PageText
from app.security import detect_prompt_injection

ENCODING_NAME = "cl100k_base"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class ChunkDraft:
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    flagged: bool
    injection_flags: tuple[str, ...]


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
    """Split a single oversized sentence at token boundaries."""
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


def chunk_text(text: str, chunk_size_tokens: int, chunk_overlap_tokens: int) -> list[str]:
    """Split one page's text into chunks of at most chunk_size_tokens (overlap included).

    Chunks end on sentence boundaries where possible. The overlap is built from trailing
    sentences of the previous chunk that fit within chunk_overlap_tokens.
    """
    if chunk_size_tokens <= chunk_overlap_tokens:
        raise ValueError("chunk_size_tokens must be greater than chunk_overlap_tokens")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens must be >= 0")

    encoding = get_encoding()
    max_new = chunk_size_tokens - chunk_overlap_tokens
    units: list[tuple[str, int]] = []
    for unit in split_into_units(text):
        tokens = len(encoding.encode(unit, disallowed_special=()))
        if tokens <= max_new:
            units.append((unit, tokens))
        else:
            for piece in _split_long_unit(unit, max_new):
                piece_tokens = len(encoding.encode(piece, disallowed_special=()))
                if piece_tokens:
                    units.append((piece, piece_tokens))

    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    current_tokens = 0

    for unit, unit_tokens in units:
        if current and current_tokens + unit_tokens > chunk_size_tokens:
            chunks.append(" ".join(text_part for text_part, _ in current))
            # Carry the trailing sentences that fit into the overlap budget.
            overlap: list[tuple[str, int]] = []
            overlap_tokens = 0
            for prev_text, prev_tokens in reversed(current):
                if overlap_tokens + prev_tokens > chunk_overlap_tokens:
                    break
                overlap.insert(0, (prev_text, prev_tokens))
                overlap_tokens += prev_tokens
            # Drop carried sentences if the next unit would not fit beside them.
            while overlap and overlap_tokens + unit_tokens > chunk_size_tokens:
                _, removed_tokens = overlap.pop(0)
                overlap_tokens -= removed_tokens
            current = overlap
            current_tokens = overlap_tokens

        current.append((unit, unit_tokens))
        current_tokens += unit_tokens

    if current:
        chunks.append(" ".join(text_part for text_part, _ in current))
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
