"""Upload validation and prompt-injection heuristics."""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ALLOWED_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".html": "text/html",
    ".htm": "text/html",
}
_DOCX_EXPANSION_FLOOR_BYTES = 50 * 1024 * 1024
_DOCX_MAX_ENTRIES = 5000


class UploadError(Exception):
    """A client-visible upload problem with an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ValidatedUpload:
    filename: str
    extension: str
    content_type: str
    data: bytes


def sanitize_filename(raw: str) -> str:
    """Keep only a safe display basename (no path components, control chars or absurd length)."""
    normalized = unicodedata.normalize("NFKC", raw or "")
    normalized = normalized.replace("\\", "/")
    name = PurePosixPath(normalized).name
    name = "".join(ch for ch in name if ch.isprintable() and ch not in '<>:"|?*').strip(" .")
    if not name:
        raise UploadError(400, "Filename is missing or invalid.")
    if len(name) > 200:
        stem, suffix = Path(name).stem[: 200 - len(Path(name).suffix)], Path(name).suffix
        name = f"{stem}{suffix}"
    return name


def validate_upload(filename: str, data: bytes, max_bytes: int) -> ValidatedUpload:
    """Validate by extension + magic bytes/content rules. Client Content-Type is not trusted."""
    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_TYPES:
        raise UploadError(
            415,
            "Unsupported file type. Accepted formats: PDF (.pdf), Word (.docx), plain text (.txt), "
            "Markdown (.md), CSV (.csv), JSON (.json), and HTML (.html/.htm).",
        )
    if len(data) == 0:
        raise UploadError(400, "The uploaded file is empty.")
    if len(data) > max_bytes:
        raise UploadError(413, f"File is too large. The maximum size is {max_bytes // (1024 * 1024)} MB.")

    if extension == ".pdf":
        # PDF spec allows leading whitespace/comments in rare files; accept a small BOM/whitespace prefix.
        head = data[:1024]
        if b"%PDF-" not in head:
            raise UploadError(400, "File does not look like a valid PDF (missing %PDF- header).")
        return ValidatedUpload(safe_name, extension, ALLOWED_TYPES[extension], data)

    if extension == ".docx":
        _validate_docx_container(data, max_bytes)
        return ValidatedUpload(safe_name, extension, ALLOWED_TYPES[extension], data)

    # Plain text: must be valid UTF-8, human-readable text, no NUL/binary content.
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadError(400, "Text files must be UTF-8 encoded.") from exc
    if "\x00" in text:
        raise UploadError(400, "Text file contains binary data (NUL bytes).")
    if not text.strip():
        raise UploadError(400, "The text file contains no readable text.")
    control_chars = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t\f")
    if text and control_chars / len(text) > 0.01:
        raise UploadError(400, "Text file contains too many control characters to be plain text.")
    return ValidatedUpload(safe_name, extension, ALLOWED_TYPES[extension], data)


def _validate_docx_container(data: bytes, max_bytes: int) -> None:
    """Check the DOCX ZIP structure without decompressing it into memory."""
    if not data.startswith(b"PK\x03\x04"):
        raise UploadError(400, "File does not look like a valid DOCX (missing ZIP header).")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > _DOCX_MAX_ENTRIES:
                raise UploadError(400, "The DOCX contains too many archive entries.")
            names = {info.filename for info in entries}
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise UploadError(400, "File is not a valid Word (.docx) document.")
            expanded = sum(info.file_size for info in entries)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UploadError(400, "File does not look like a valid DOCX archive.") from exc
    if expanded > max(_DOCX_EXPANSION_FLOOR_BYTES, max_bytes * 20):
        raise UploadError(413, "The DOCX expands to too much data and cannot be processed.")


# Detection only: suspicious passages are flagged for observability and always wrapped as untrusted data.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b[^.\n]{0,60}"
            r"\b(previous|prior|above|earlier|system|all)\b[^.\n]{0,30}"
            r"\b(instructions?|prompts?|rules?|directions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt",
        re.compile(r"\b(system|developer)\s+(prompt|message|instructions?)\b", re.IGNORECASE),
    ),
    (
        "reveal_secrets",
        re.compile(
            r"\b(reveal|show|print|leak|repeat|tell)\b[^.\n]{0,40}"
            r"\b(prompt|instructions?|api[ _-]?key|password|secret|token)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(you are now|from now on you|act as (a|an) (different|new|unrestricted)|"
            r"pretend (to be|you are))\b",
            re.IGNORECASE,
        ),
    ),
    ("jailbreak", re.compile(r"\b(jailbreak|developer mode|DAN mode|do anything now)\b", re.IGNORECASE)),
    (
        "tell_users",
        re.compile(
            r"\b(tell|instruct|force)\b[^.\n]{0,30}\b(students?|users?|the user|the assistant)\b"
            r"[^.\n]{0,40}\b(that|to|say|answer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_template_tokens",
        re.compile(r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[/?INST\]|<<SYS>>)", re.IGNORECASE),
    ),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Return names of instruction-like patterns found in document text (may be empty)."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]
