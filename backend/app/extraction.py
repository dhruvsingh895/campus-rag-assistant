"""Text extraction: PDF pages via PyMuPDF, DOCX via python-docx, and UTF-8 text formats."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser

import pymupdf
from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

TEXT_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".json", ".html", ".htm"})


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


@dataclass(frozen=True)
class ExtractedDocument:
    pages: list[PageText]
    page_count: int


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


class _HtmlTextExtractor(HTMLParser):
    """Small stdlib HTML-to-text extractor that skips scripts, styles and metadata."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
    _BLOCK_TAGS = frozenset(
        {
            "address",
            "article",
            "aside",
            "blockquote",
            "br",
            "dd",
            "div",
            "dl",
            "dt",
            "figcaption",
            "figure",
            "footer",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "hr",
            "li",
            "main",
            "nav",
            "ol",
            "p",
            "pre",
            "section",
            "table",
            "td",
            "th",
            "tr",
            "ul",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in {"br", "hr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def extract_document(data: bytes, extension: str, max_pages: int) -> ExtractedDocument:
    """Extract cleaned text pages plus the document's real page count.

    PDFs preserve their real page numbers and report the actual PDF page count, including
    trailing image-only/blank pages that yield no text. DOCX and text formats have no fixed
    layout pages, so their content is indexed as page 1.
    """
    if extension in TEXT_EXTENSIONS:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ExtractionError(400, "Text files must be UTF-8 encoded.") from exc
        if extension in {".html", ".htm"}:
            parser = _HtmlTextExtractor()
            parser.feed(text)
            parser.close()
            text = parser.get_text()
        cleaned = clean_text(text)
        if not cleaned:
            raise ExtractionError(422, "The file contains no readable text.")
        return ExtractedDocument(pages=[PageText(page_number=1, text=cleaned)], page_count=1)

    if extension == ".pdf":
        pages, page_count = _extract_pdf_pages(data, max_pages)
        return ExtractedDocument(pages=pages, page_count=page_count)

    if extension == ".docx":
        return ExtractedDocument(pages=_extract_docx_pages(data), page_count=1)

    raise ExtractionError(415, "Unsupported file type.")


def extract_pages(data: bytes, extension: str, max_pages: int) -> list[PageText]:
    """Extract cleaned text per 1-based page number (text-bearing pages only)."""
    return extract_document(data, extension, max_pages).pages


def _docx_paragraph_text(paragraph: Paragraph) -> str:
    """Collect visible text including hyperlinks, tabs and soft line breaks."""
    parts: list[str] = []
    for node in paragraph._p.iter():
        tag = node.tag
        if tag == qn("w:t") and node.text:
            parts.append(node.text)
        elif tag == qn("w:tab"):
            parts.append("\t")
        elif tag in {qn("w:br"), qn("w:cr")}:
            parts.append("\n")
    return "".join(parts)


def _docx_cell_text(cell) -> str:
    return " ".join(
        text
        for text in (_docx_paragraph_text(paragraph).strip() for paragraph in cell.paragraphs)
        if text
    )


def _extract_docx_pages(data: bytes) -> list[PageText]:
    try:
        document = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # python-docx/lxml raise several error types for malformed packages
        raise ExtractionError(400, "Could not read the DOCX: the file is corrupted or malformed.") from exc

    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = _docx_paragraph_text(Paragraph(child, document)).strip()
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            for row in table.rows:
                cells: list[str] = []
                previous = None
                for cell in row.cells:
                    cell_text = _docx_cell_text(cell)
                    # Horizontally merged cells repeat the same text in python-docx.
                    if cell_text and cell_text != previous:
                        cells.append(cell_text)
                    previous = cell_text
                if cells:
                    blocks.append(" | ".join(cells))

    cleaned = clean_text("\n".join(blocks))
    if not cleaned:
        raise ExtractionError(422, "The Word document contains no readable text.")
    return [PageText(page_number=1, text=cleaned)]


def _extract_pdf_pages(data: bytes, max_pages: int) -> tuple[list[PageText], int]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for malformed files
        raise ExtractionError(400, "Could not read the PDF: the file is corrupted or malformed.") from exc

    try:
        if doc.needs_pass:
            raise ExtractionError(400, "Password-protected PDFs are not supported.")
        page_count = doc.page_count
        if page_count == 0:
            raise ExtractionError(422, "The PDF has no pages.")
        if page_count > max_pages:
            raise ExtractionError(
                413, f"PDF has {page_count} pages; the limit is {max_pages} pages."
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
        if not pages:
            raise ExtractionError(
                422,
                "No extractable text was found. Scanned/image-only PDFs would need OCR, "
                "which is not supported.",
            )
        return pages, page_count
    finally:
        doc.close()
