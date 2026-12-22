"""Text extraction: PDF pages via PyMuPDF and UTF-8 text files."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pymupdf


class ExtractionError(Exception):
    """A client-visible extraction failure with an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based
    text: str


def clean_text(raw: str) -> str:
    """Normalize unicode/whitespace, de-hyphenate wrapped lines, and collapse blank lines."""
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    for ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        text = text.replace(ch, "")
    # Remove control characters except newline and tab.
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    text = text.replace("\t", " ")
    # Join words split across lines by a hyphen ("atten-\ndance" -> "attendance").
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    lines: list[str] = []
    previous_blank = False
    for raw_line in text.split("\n"):
        line = re.sub(r"[ ]{2,}", " ", raw_line).strip()
        if not line:
            if lines and not previous_blank:
                lines.append("")
            previous_blank = True
        else:
            lines.append(line)
            previous_blank = False
    return "\n".join(lines).strip()


def extract_pages(data: bytes, extension: str, max_pages: int) -> list[PageText]:
    """Extract cleaned text per 1-based page number. Text files are page 1."""
    if extension == ".txt":
        try:
            text = clean_text(data.decode("utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise ExtractionError(400, "Text files must be UTF-8 encoded.") from exc
        if not text:
            raise ExtractionError(422, "The text file contains no readable text.")
        return [PageText(page_number=1, text=text)]

    if extension == ".pdf":
        return _extract_pdf_pages(data, max_pages)

    raise ExtractionError(415, "Unsupported file type.")


def _extract_pdf_pages(data: bytes, max_pages: int) -> list[PageText]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for malformed files
        raise ExtractionError(400, "Could not read the PDF: the file is corrupted or malformed.") from exc

    try:
        if doc.needs_pass:
            raise ExtractionError(400, "Password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise ExtractionError(422, "The PDF has no pages.")
        if doc.page_count > max_pages:
            raise ExtractionError(
                413, f"PDF has {doc.page_count} pages; the limit is {max_pages} pages."
            )
        pages: list[PageText] = []
        for index, page in enumerate(doc, start=1):
            try:
                raw = page.get_text("text", sort=True)
            except Exception:
                raw = page.get_text("text")
            cleaned = clean_text(raw or "")
            if cleaned:
                pages.append(PageText(page_number=index, text=cleaned))
    finally:
        doc.close()

    if not pages:
        raise ExtractionError(
            422,
            "No extractable text was found. Scanned/image-only PDFs would need OCR, which is not supported.",
        )
    return pages
