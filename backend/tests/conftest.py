"""Shared pytest fixtures. Real PostgreSQL + pgvector is used; only the AI provider is faked."""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import shutil
from pathlib import Path

# Configure the test environment BEFORE importing app modules (settings are cached).
BACKEND_DIR = Path(__file__).resolve().parents[1]
os.environ["APP_ENV"] = "test"
os.environ["LOG_LEVEL"] = "CRITICAL"
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5433/rag_test"
)
os.environ["AI_PROVIDER"] = "ollama"
os.environ["EMBEDDING_BACKEND"] = "provider"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["RATE_LIMIT_ASK"] = "10/minute"
os.environ["RATE_LIMIT_FEEDBACK"] = "20/minute"
os.environ["RATE_LIMIT_DOCUMENTS"] = "30/minute"
os.environ["MAX_UPLOAD_MB"] = "1"
os.environ["UPLOAD_DIR"] = str((BACKEND_DIR / "data" / "test_uploads").resolve())
os.environ["CHUNK_SIZE_TOKENS"] = "300"
os.environ["CHUNK_OVERLAP_TOKENS"] = "40"
os.environ["TOP_K"] = "5"
os.environ["RETRIEVAL_MODE"] = "dense"
os.environ["RERANK_ENABLED"] = "false"
os.environ["LLM_NUM_CTX"] = "4096"

import pymupdf  # noqa: E402
import pytest  # noqa: E402
from docx import Document as DocxDocument  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

ATTENDANCE_SENTENCE = "Students must attend at least 80% of scheduled classes."
ATTENDANCE_TEXT = (
    "Northbridge University Sample Policy\n\n"
    f"{ATTENDANCE_SENTENCE} Students below 80% may be barred from the final exam.\n\n"
    "The library is open from 08:00 to 22:00 on weekdays and from 10:00 to 18:00 on Saturdays. "
    "Students may borrow up to five books for fourteen days.\n"
)


def _ensure_test_database() -> None:
    url = make_url(os.environ["DATABASE_URL"])
    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        admin_engine.dispose()


def make_pdf_bytes(pages: list[str], *, title: str = "") -> bytes:
    document = pymupdf.open()
    for index, page_text in enumerate(pages):
        page = document.new_page(width=595, height=842)
        if page_text:
            header = f"{title} | page {index + 1}" if title else f"Page {index + 1}"
            page.insert_text((56, 50), header, fontsize=9, fontname="helv")
            page.insert_textbox(
                pymupdf.Rect(56, 72, 539, 786), page_text, fontsize=11, fontname="helv"
            )
    data = document.tobytes()
    document.close()
    return data


def make_docx_bytes(
    paragraphs: list[str], table_rows: list[list[str]] | None = None
) -> bytes:
    document = DocxDocument()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=max(len(row) for row in table_rows))
        for row_index, row in enumerate(table_rows):
            for column_index, value in enumerate(row):
                table.cell(row_index, column_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session", autouse=True)
def prepared_database():
    _ensure_test_database()
    from app.db import init_db

    init_db()
    yield


@pytest.fixture(autouse=True)
def clean_state(prepared_database):
    from app.db import engine
    from app.rate_limit import limiter

    with engine.begin() as conn:
        conn.execute(
            text("TRUNCATE TABLE feedback, queries, chunks, documents RESTART IDENTITY CASCADE")
        )
    upload_dir = Path(os.environ["UPLOAD_DIR"])
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    limiter.reset()
    yield
    limiter.reset()
    limiter.enabled = False


class FakeProvider:
    """Deterministic provider for tests: hashed bag-of-words embeddings + scripted generation."""

    provider_name = "fake"
    llm_model = "fake-llm"
    embed_model = "fake-embed"
    embedding_dim = 768

    def __init__(self) -> None:
        self.response_builder = None
        self.generate_calls: list[dict] = []
        self.embed_calls: list[dict] = []

    def embed(self, texts: list[str], *, task: str = "document"):
        from app.ai.base import EmbeddingResult

        self.embed_calls.append({"texts": list(texts), "task": task})
        vectors: list[list[float]] = []
        for item in texts:
            vector = [0.0] * self.embedding_dim
            for word in re.findall(r"[a-z0-9]+", item.lower()):
                bucket = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % self.embedding_dim
                vector[bucket] += 1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return EmbeddingResult(
            vectors=vectors, prompt_tokens=sum(max(1, len(item.split())) for item in texts)
        )

    def generate(self, system_prompt, user_prompt, **kwargs):
        from app.ai.base import GenerationResult

        self.generate_calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, **kwargs}
        )
        if self.response_builder is not None:
            text = self.response_builder(system_prompt, user_prompt)
        else:
            text = (
                '{"answerable": false, "answer": "I couldn\'t find this in the documents.", '
                '"citations": []}'
            )
        return GenerationResult(text=text, prompt_tokens=120, completion_tokens=18)


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def client(fake_provider: FakeProvider):
    from app.ai import get_ai_provider
    from app.main import app

    app.dependency_overrides[get_ai_provider] = lambda: fake_provider
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
