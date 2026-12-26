# Build stages: plans, trade-offs, test steps, and interview questions

This document records how the project was built stage by stage. Every metric quoted here comes
from an actual run in this repository; nothing is estimated or invented.

Environment used for all local runs: Windows 11, Python 3.14.2, Node 24.14.0, Docker 29.6.2,
NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM, 14 GB RAM, local Ollama with `qwen3:4b` +
`nomic-embed-text`, pgvector/pgvector:pg17 in Docker on host port 5433.

---

## Stage 1 — Scope, budget, and architecture

**Goal.** A portfolio-ready, citation-first RAG assistant for university rules and syllabi that
runs for $0 locally and can later move to free-tier hosting.

**Plan.**
- Lock the product contract: answers must be grounded only in uploaded PDF/TXT files and carry
  source file + page + quoted passage; refusal string is exactly
  `I couldn't find this in the documents.`
- Pick a stack that is simple, common in job postings, and free: FastAPI + SQLAlchemy 2,
  PostgreSQL 17 + pgvector, React + Vite + TypeScript, Docker Compose.
- Choose local **Ollama** (`qwen3:4b` for generation, `nomic-embed-text` for 768-dim embeddings)
  as the measured provider; add an optional **Gemini** provider for GPU-less public hosting.
- Keep tunables in one `Settings` object so evaluation can vary chunk size, retrieval mode,
  top-k and reranking without code edits.

**Trade-offs.**
- *Local Ollama vs hosted API:* $0 and offline, but shares the 4 GB GPU with the desktop; model
  swaps between embedding and chat make latency seconds rather than sub-second. Chosen because
  the user's constraint was strictly $0.
- *`qwen3:4b` vs `qwen2.5:3b`:* `qwen2.5:3b` failed structured-output/citation checks in early
  smoke tests; `qwen3:4b` was reliable with `think: false`. Cost: larger model, slower on 4 GB.
- *pgvector + Postgres FTS in one database* instead of a separate search engine: fewer moving
  parts and free; loses advanced lexical features (no custom synonym pipeline).

**Test steps.**
1. `docker compose up -d db` and `docker compose ps` → `pro-db-1` healthy on 5433.
2. `curl http://localhost:11434/api/tags` → `qwen3:4b` and `nomic-embed-text` present.
3. `docker compose config` validates the Compose file.

**Interview questions.**
1. Why keep dense vectors and full-text indexes in the same PostgreSQL instance instead of
   adding a dedicated vector database or search engine? What would force you to split them?
2. How would you design the configuration so an evaluation harness can sweep retrieval settings
   without changing application code? What are the risks of caching settings?

---

## Stage 2 — Ingestion, retrieval, and grounded answering (backend core)

**Goal.** Upload → validate → extract → chunk → embed → retrieve → generate → validate
citations → persist query log, with a refusal-safe contract.

**Plan.**
- Tables: `documents` (metadata, SHA-256, storage path), `chunks` (`vector(768)` embedding,
  generated `content_tsv` for FTS, HNSW index), `queries` (logs), `feedback` (one row per query).
- Extraction: PyMuPDF text per page for PDFs, strict UTF-8 decode for TXT. Page number is kept
  on every chunk so citations point to a real page.
- Chunking: page-scoped, sentence-aware, `tiktoken cl100k_base` tokens; initial default was 500
  tokens with 60-token overlap, later changed to 300/40 after the Stage 5 dev experiments.
- Retrieval baseline: cosine dense top-k (k=5). Hybrid path (dense + `websearch_to_tsquery` +
  reciprocal rank fusion) and optional FastEmbed cross-encoder reranking are implemented behind
  settings for Stage 5.
- Generation: structured JSON (`answerable`, `answer`, `citations[{source, quote}]`) with
  `temperature=0`, fixed seed, XML-escaped `<source id file page>` wrappers and a worked example
  in the system prompt.
- Server-side validation: every `[n]` marker must have a citation whose quote is verbatim in
  that source chunk (normalized, or ellipsis-joined snippets); invalid/missing citations force
  the standard refusal. The model can never emit an uncited answer.

**Trade-offs.**
- *Page-scoped chunking* means a long page can yield two chunks and small pages are not merged;
  citations stay page-accurate at the cost of slightly uneven chunk sizes.
- *Sentence-aware token splitting* (tiktoken) is slower to import than character splitting but
  gives deterministic token budgets that line up with LLM context limits.
- *Synchronous ingestion* is simpler to reason about and fine for a handful of admin uploads; a
  public multi-tenant product would need a background queue.

**Test steps.**
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest tests/test_chunking.py tests/test_answering.py tests/test_retrieval.py -q
```
Also smoke-test ingestion against real Ollama via the API (see Stage 3 test steps).

**Interview questions.**
1. A model returns valid JSON with a made-up quote and a matching `[1]` marker. Walk through
   what your server does and why quote validation matters beyond prompt instructions.
2. What are the failure modes of page-scoped chunking for citations, and how would you preserve
   page accuracy when a single sentence or table spans pages?

---

## Stage 3 — Security, validation, and API hardening

**Goal.** Public demo is safe against cost/abuse, malformed uploads, and prompt injection hidden
in documents; admin operations are protected.

**Plan.**
- `X-Admin-Key` header for upload/delete, compared with `secrets.compare_digest`; strong key
  (≥ 24 chars) enforced when `APP_ENV=production`.
- Upload validation: extension whitelist `.pdf`/`.txt`, `%PDF-` magic bytes, strict UTF-8 TXT,
  control-character and empty checks, 10 MB default size cap (with early `Content-Length` 413),
  200-page cap, sanitized filenames, ignore client `Content-Type`; SHA-256 duplicates → 409.
- Rate limits via slowapi per client IP for `/api/ask`, `/api/feedback`, and admin routes;
  `TRUST_PROXY_HEADERS=false` by default, only reads the rightmost `X-Forwarded-For` hop when
  explicitly enabled.
- Prompt-injection defense in depth: sources are XML-escaped untrusted data, system prompt
  forbids following instructions inside documents, output is JSON-schema-constrained, and
  citation verification runs server-side. A heuristic detector flags suspicious chunks
  (`flagged_chunks`) and logs them without dropping legitimate content.
- Errors never leak stack traces; AI/provider failures map to clean 502 responses; uploads raise
  typed 400/413/415/422 errors; every request gets an ID and structured JSON log line.

**Trade-offs.**
- Heuristic injection flagging has both false positives and false negatives; it is telemetry,
  not a hard block. Hard-blocking flagged chunks would drop legitimate sections that merely
  mention "AI assistants" (as in the sample IT document).
- In-memory rate limits are simple and $0 but per-process and reset on restart; a multi-instance
  deployment needs Redis or a shared store.
- No OCR: scanned image PDFs are rejected rather than silently producing empty answers.

**Test steps.**
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q            # 170 tests (154 at Stage 7; NVIDIA/FastEmbed tests added later)
.\.venv\Scripts\ruff.exe check app tests           # lint
```
Manual: start the API, upload `sample_docs/library_services.txt` with and without
`X-Admin-Key` (201 vs 401), call `/api/ask` 11 times quickly (429 after limit), upload a renamed
EXE as `.pdf` (415).

**Interview questions.**
1. How do you defend a RAG system against instructions embedded in retrieved documents, and why
   is no single layer sufficient? Where can a "flagged chunk" approach produce false confidence?
2. When a FastAPI service runs behind a reverse proxy, how should rate limiting obtain the client
   IP, and what attack becomes possible if `X-Forwarded-For` is trusted unconditionally?

---

## Stage 4 — Evaluation baseline

**Goal.** Measure retrieval, answer quality, citations, refusals, latency, and cost honestly on a
fixed question set before changing retrieval.

**Plan.**
- Fictional sample corpus (`sample_docs/`, generated by `scripts/build_sample_docs.py`): 5 PDFs
  (17 pages) + 3 TXT files covering academic integrity, attendance/grading, examinations, fees &
  scholarships, registration/graduation, library, IT/AI tools (with a deliberate poison notice),
  and health/wellness.
- 60 questions in `eval/questions.json`: 40 dev / 20 test, 45 answerable / 15 unanswerable
  (out-of-scope, near-miss "not in documents", user prompt-injection). Each answerable question
  has a gold document + page and regex `required_facts` for deterministic correctness.
  **All questions are AI-drafted, marked `verified: false`, and checked programmatically against
  the gold page text — they have not been reviewed by a human yet.**
- Harness `eval/run_eval.py` uses a separate `rag_eval` database, ingests the corpus per config,
  makes one warm-up call (excluded), runs questions with `temperature=0` and `seed=42`, and
  writes JSON + console summary. Metrics:
  - **Retrieval hit rate** — gold doc + page appears in top-k retrieved chunks (answerable).
  - **Answer correctness** — all required-fact regexes match the answer (answerable, non-refused).
  - **Citation accuracy** — every cited source matches gold doc + page, evaluated on non-refused
    answerable answers.
  - **Refusal accuracy** — unanswerable questions returning the exact refusal string.
  - **False refusal rate** — answerable questions refused.
  - **Overall task accuracy** — correct answer or correct refusal across all questions.
  - **Latency** (mean/median/p95, retrieval vs generation) and **cost** ($0 local; token counts
    recorded).
- Baseline config: dense, 500/60 chunking, top_k=5, no reranker, `qwen3:4b` +
  `nomic-embed-text`.

**Results.** See [EVALUATION.md](EVALUATION.md) for the full table. Baseline dev (40 questions):
retrieval hit 29/30 (96.7%), answer correctness 27/30 (90.0%), citation accuracy 27/29 (93.1%),
refusal accuracy 8/10 (80.0%), false refusal 1/30 (3.3%), overall task accuracy 35/40 (87.5%).
Cost $0. Failure analysis in EVALUATION.md; failures included one poisoned-chunk answer
("final examinations are open-book"), one false refusal, and two hallucinated answers on
unanswerable near-misses (dental insurance, MBA credits).

**Trade-offs.**
- Regex required-facts are deterministic and free, but punish valid paraphrases; using an LLM
  judge would add cost/nondeterminism. Each question's regexes were checked against gold text.
- Retrieval hit uses exact gold page; a chunk overlapping the correct content but attached to the
  neighbouring page counts as a miss.
- Dev/test split is small (40/20); confidence intervals are wide — these are engineering
  baselines, not statistical proof.

**Test steps.**
```powershell
backend\.venv\Scripts\python.exe eval\run_eval.py --validate-only --split all
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --label baseline_dense_500
```

**Interview questions.**
1. Why evaluate retrieval hit rate separately from answer correctness? Give a failure case where
   retrieval succeeds but the final answer is still wrong, and one where retrieval fails but a
   model could still answer.
2. Your unanswerable questions are all refused except two near-misses where the model
   hallucinates a yes/answer. How would you change the prompt/validation/evaluation to reduce
   that without increasing false refusals?

---

## Stage 5 — Retrieval experiments on dev, then held-out test

**Goal.** Test chunk size, hybrid search, and reranking one at a time on the dev split; keep the
test split untouched until a single final check.

**Plan.** From the baseline (dense, 500/60, top_k=5), run on the 40 dev questions:
1. `chunk300_dense` — 300-token chunks, 40 overlap (dense).
2. `chunk800_dense` — 800-token chunks, 100 overlap (dense).
3. `hybrid_500` — dense + Postgres FTS + RRF, 500/60.
4. `rerank_dense_500` — dense top 15 → FastEmbed `Xenova/ms-marco-MiniLM-L-6-v2` → top 5.
5. Optionally `hybrid_rerank_500` — hybrid candidates → rerank, only if the individual signals
   are promising or informative.
Pick the best configuration using dev metrics (primary: overall task accuracy; tie-breakers:
answer correctness, citation accuracy, refusal accuracy, latency), then run that one config once
on the 20-question test split. Negative results are reported, not hidden.

**Results and final choice.** Full tables and failure analysis are in
[EVALUATION.md](EVALUATION.md).

| Dev run (40 questions) | Retrieval hit | Answer correct | Citation acc. | Refusal (unans.) | Overall | Retrieval ms mean |
| --- | --- | --- | --- | --- | --- | ---: |
| `baseline_dense_500` (500/60 dense) | 29/30 (96.7%) | 27/30 (90.0%) | 27/29 (93.1%) | 8/10 | 35/40 (87.5%) | 384.9 |
| `chunk300_dense` (300/40 dense) | 30/30 | 30/30 | 30/30 | 8/10 | **38/40 (95.0%)** | 853.6 |
| `chunk800_dense` (800/100 dense) | 28/30 (93.3%) | 28/30 (93.3%) | 27/29 (93.1%) | 8/10 | 36/40 (90.0%) | 254.2 |
| `hybrid_500` (dense+FTS+RRF, 500/60) | 29/30 (96.7%) | 28/30 (93.3%) | 27/29 (93.1%) | 8/10 | 36/40 (90.0%) | 670.6 |
| `rerank_dense_500` (dense+rerank, 500/60) | 30/30 | 30/30 | 29/30 (96.7%) | 8/10 | **38/40 (95.0%)** | 2,885.2 |

- **Selected: `chunk300_dense`** (dense, 300/40, top_k 5, no reranker): tied-best overall and
  answer correctness, best citation accuracy (30/30), zero false refusals, mean prompt tokens
  down from 2,273.8 to 1,604.3, no extra dependency. The combined hybrid+rerank run was skipped
  because neither individual change beat 300/40.
- **Held-out test (run once, 20 questions):** `final_chunk300_dense_test` — retrieval 15/15,
  answer correctness 15/15, citation accuracy 15/15, unanswerable refusals 5/5, false refusals
  0/15, overall **20/20 (100%)**, mean latency 10.3 s, cost $0.00. Caveats: small AI-drafted
  split, no poisoned-document answerable question on test, and the two near-miss failures
  (q049 dental insurance, q050 MBA credits) that persisted on dev were not in the test split —
  dev refusal accuracy stayed at 8/10 in every configuration.
- **Negative/neutral results reported honestly:** 800/100 chunks regressed retrieval and added
  two new answerable failures; hybrid search did not improve dev accuracy or gold rank and
  ranked the poisoned IT chunk first for q015 (the model still answered correctly); reranking
  produced the best gold rank (1.07) and tied 38/40 but lost on citation accuracy (29/30) and
  added ~2.5 s retrieval time, an ONNX download, and RAM. End-to-end latency across dev runs was
  noisy on the shared 4 GB GPU (17.4–34.2 s means); only retrieval-only means are indicative.
- **Defaults updated** to `CHUNK_SIZE_TOKENS=300`, `CHUNK_OVERLAP_TOKENS=40` in config,
  `.env.example`, Compose, and `render.yaml`; docs/DEPLOYMENT notes re-ingestion is required.

**Trade-offs.** Running every combination on 40 questions takes 12–23 minutes per run on the
4 GB GPU; one-at-a-time experiments isolate effects but cannot find interactions (the
combination was skipped). Hybrid FTS improves exact-term matching but also lexically matches
poisoned text; reranking adds another model download/RAM and latency. Smaller chunks (300/40)
cost 40 chunks instead of 22 (+5.7% indexed tokens) and lose cross-sentence context; 800/100
chunks keep more context per chunk but fit fewer distinct passages into top-5. Dev is small
(30 answerable questions), so a one-question difference is 3.3 points; the 20/20 held-out
result is encouraging but has wide uncertainty.

**Test steps.**
```powershell
backend\.venv\Scripts\python.exe eval\run_eval.py --validate-only --split all
# Baseline (app defaults are now 300/40, so pass baseline chunking explicitly):
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --chunk-size 500 --overlap 60 --label baseline_dense_500
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --chunk-size 300 --overlap 40 --label chunk300_dense
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --chunk-size 800 --overlap 100 --label chunk800_dense
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --retrieval-mode hybrid --label hybrid_500
backend\.venv\Scripts\python.exe eval\run_eval.py --split dev --rerank --label rerank_dense_500
# Held-out final check (run once):
backend\.venv\Scripts\python.exe eval\run_eval.py --split test --chunk-size 300 --overlap 40 --label final_chunk300_dense_test
backend\.venv\Scripts\python.exe eval\summarize_results.py
```

**Interview questions.**
1. You evaluate five retrieval configurations on the same 40-question dev set. How do you avoid
   overfitting the dev set, and what would you do with the held-out set afterwards?
2. Hybrid search improves recall on keyword-heavy questions but can promote an adversarial
   document that literally contains the query words. How would you detect and mitigate this?

---

## Stage 6 — React frontend

**Goal.** A clear, accessible UI that makes grounding visible: answer, numbered citations,
source cards with file/page/quote/passage, refusal state, feedback, document list, admin panel,
health badge.

**Plan.** Vite + React 19 + TypeScript (strict). Tabs: Ask, Documents, Admin. Ask keeps a
session thread; clicking `[n]` or a source card highlights it and reveals the full passage in a
`<details>` element. Feedback posts `helpful` + optional comment and handles upsert. Admin key is
kept only in `sessionStorage` and sent as `X-Admin-Key`; delete uses a two-step confirm. API origin
is build-time configurable (`VITE_API_BASE_URL`, empty = same origin through nginx proxy in
Docker Compose). Dev proxy in `vite.config.ts`; production served by `nginx:alpine` with `/api/`
proxying, gzip, security headers and a 12 MB body cap. Vitest + Testing Library cover the API
client, answer/citation/refusal/feedback rendering and an App-level flow with mocked `fetch`.

**Trade-offs.** No global state library or router: three tabs and one thread do not justify the
dependencies. No streaming (SSE) yet: the backend waits for the full validated JSON, which keeps
citation validation atomic; a slow local model shows a loading card for several seconds.
Markdown is not rendered; answers are plain text with citation chips to prevent injected HTML
from documents.

**Test steps.**
```powershell
cd frontend
npm ci
npm run typecheck
npm test          # 15 tests
npm run build
npm run dev       # http://localhost:5173 with /api proxied to 127.0.0.1:8000
```

**Interview questions.**
1. Why keep the admin API key in `sessionStorage` rather than `localStorage`, and what are the
   remaining risks of entering an admin key into a browser app at all?
2. The UI renders `[1]` markers as buttons tied to validated sources. How does the frontend
   behave if the backend ever returns an unknown marker, and why is that defensive handling
   useful even when the backend already validates citations?

---

## Stage 7 — Automated tests, lint, and CI/CD

**Goal.** Catch regressions cheaply and run checks on every push.

**Plan.**
- Backend: pytest against a real pgvector Postgres (`rag_test` database) with a fake AI provider
  only; 154 tests at this stage (170 after the NVIDIA/FastEmbed addenda), 95% line coverage
  excluding `app/main.py`; ruff (E,F,I,B,UP).
- Frontend: Vitest + Testing Library (33 tests), strict TypeScript typecheck, production build.
- GitHub Actions `.github/workflows/ci.yml`: three jobs — backend (service container
  `pgvector/pgvector:pg17`, ruff, pytest with coverage, evaluation-set validation), frontend
  (npm ci, typecheck, test, build), docker-build (builds both Dockerfiles after tests pass).

**Trade-offs.** Real Postgres in tests catches SQL/pgvector bugs that mocks miss, at the cost of
a service container in CI. LLM calls are faked in unit tests for speed/determinism; real
end-to-end behavior is covered by the evaluation harness (not run in CI, because CI has no GPU
or Ollama). Coverage thresholds are not enforced as a hard gate, just reported.

**Test steps.**
```powershell
cd backend; .\.venv\Scripts\ruff.exe check app tests; .\.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term-missing
cd ..\frontend; npm run typecheck; npm test; npm run build
```
Push to GitHub and watch the CI workflow finish green.

**Interview questions.**
1. Why run tests against a real pgvector database instead of mocking SQLAlchemy? What does the
   CI service container add, and what does it still not test?
2. Your frontend tests mock `fetch`. What failure modes can they not catch, and where would you
   draw the line between unit/component tests and end-to-end tests for this app?

---

## Stage 8 — Deployment, documentation, and limitations

**Goal.** Make the project reproducible and shareable without fabricating anything.

**Plan.**
- Dockerfiles for backend (python:3.12-slim, non-root user, healthcheck, single worker) and
  frontend (multi-stage node build → nginx with `/api/` proxy); `docker compose up --build` runs
  db + ollama + model puller + backend + frontend.
- `render.yaml` blueprint for API + pgvector Postgres on Render using Gemini; hosted Postgres
  URL normalization (`postgres://` → `postgresql+psycopg://`); `TRUST_PROXY_HEADERS=true` only
  behind Render; `ADMIN_API_KEY` generated, `GEMINI_API_KEY` and `CORS_ORIGINS` secret.
  (A third optional provider, NVIDIA NIM, was added in the addendum below.)
- `scripts/seed_docs.py` uploads the sample corpus to any running instance; `docs/DEPLOYMENT.md`
  walks through local Docker and cloud deployment with caveats.
- README with architecture diagram, quickstart, API, evaluation results, design decisions, and
  an explicit deployment status. At Stage 8 no live URL existed during the build because there were
  no hosting credentials or Gemini key in the environment; the later live Quick Tunnel deployment
  is documented in Addendum 2 below.

**Trade-offs.** Local Docker Compose has no GPU passthrough by default, so Ollama in Compose is
CPU-only and slow; the documented fast path runs Postgres in Docker and backend natively. Free
cloud hosting uses Gemini, whose provider path is only mock-tested; mixing Ollama and Gemini
embeddings in one database is invalid, so a provider switch requires a fresh database/re-ingest.
Cloud free tiers have cold starts, quotas, and ephemeral disks, all documented.

**Test steps.**
```powershell
docker compose up --build -d
docker compose ps
backend\.venv\Scripts\python.exe scripts\seed_docs.py --admin-key <ADMIN_API_KEY>
# open http://localhost:8080 and verify UI flows
```
Cloud: follow `docs/DEPLOYMENT.md`, then repeat the post-deploy checklist and record Gemini
metrics separately if desired.

**Interview questions.**
1. You switch from local Ollama embeddings to Gemini embeddings for cloud hosting. Why can't you
   reuse the existing rows in `chunks.embedding`, and how would you design a zero-downtime
   migration or guard against mixing embedding spaces?
2. Walk through the request path for `POST /api/ask` from browser to database and back
   (nginx proxy, FastAPI dependency, slowapi rate limit, retrieval, LLM call, validation,
   logging) and name the first place you would look if p95 latency doubled after a deploy.

---

## Addendum 1 — Optional NVIDIA NIM provider

**Goal.** Add NVIDIA NIM as a third `AI_PROVIDER=nvidia` option alongside Ollama and Gemini without
changing the citation/refusal contract, provider interface, or the 768-dimensional pgvector schema.

**Implementation.**
- `backend/app/ai/nvidia.py` implements `NvidiaProvider`:
  - `POST /chat/completions` with Bearer auth, `response_format={"type":"json_object"}`,
    `chat_template_kwargs.enable_thinking=false`, and schema instructions passed in the system
    prompt (the existing server-side JSON parser and verbatim-citation validator do the strict
    checks).
  - `POST /embeddings` with `input_type=query` or `passage`, `modality=text`,
    `embedding_type=float`, `encoding_format=float`, `dimensions=768`, `truncate=END`; batches up
    to 32 inputs and rejects responses whose vector length is not 768.
  - Retries 429/5xx responses and network/timeout errors with capped backoff; surfaces clean
    `AIProviderError` messages (no stack traces to clients, no keys logged).
- `Settings` fields: `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_LLM_MODEL`
  (`nvidia/nemotron-3.5-lightning-30b-a3b`), `NVIDIA_EMBED_MODEL`
  (`nvidia/nemotron-3.5-embed-1b`), and `NVIDIA_DISABLE_THINKING`; factory wiring in
  `backend/app/ai/__init__.py`, Compose env passthrough, and `.env.example` documentation.
- The key is server-side only; it is never exposed to the React build or the static GitHub Pages
  demo.

**Verification.**
- 12 new mocked provider tests cover payloads, auth header, `query` vs `passage` input types,
  batching, dimension mismatch, retries/backoff, error paths, and factory selection. Provider and
  config tests (44 including the later FastEmbed wrapper tests) pass locally without a database;
  the full backend suite collects 170 tests. Coverage of `app/ai/nvidia.py` (99 statements) is 100%.
- Live smoke test (25 Dec 2026): `nvidia/nemotron-3.5-lightning-30b-a3b` returned a valid cited
  attendance answer and the exact refusal for an out-of-scope question. NVIDIA's embedding endpoint
  returned HTTP 400 `DEGRADED function cannot be invoked` for `nvidia/nemotron-3.5-embed-1b` and
  HTTP 504 for the 8B model, so embeddings and the full ingest/retrieve pipeline remain
  mock-tested only. No NVIDIA quality or latency metrics are claimed.

**Trade-offs.**
- Dynamic-dimension embeddings preserve the existing `vector(768)` column and HNSW index without a
  schema migration, but NVIDIA vectors are in a different space from Ollama/Gemini vectors, so any
  provider switch still requires a fresh database or full re-ingest.
- A hosted API avoids needing a local GPU, at the cost of API-key management, rate limits, model
  availability risk (`DEGRADED`/504 observed during the smoke test), and no guarantee that the free
  tier remains $0.

**Test steps.**
```powershell
# Provider/config tests without a database
$env:PYTHONPATH = 'backend'
cd backend
.\.venv\Scripts\python.exe -m pytest tests\test_providers.py tests\test_config.py --noconftest -q
# Full suite in CI or with local pgvector Postgres
.\.venv\Scripts\ruff.exe check app tests
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term-missing
```

**Interview questions.**
1. Why does the NVIDIA adapter send `dimensions=768` instead of accepting the model's native 2048
   dimensions, and what breaks if someone changes `EMBEDDING_DIM` without migrating the database?
2. Why is the API key kept in the backend environment while the GitHub Pages demo has no key at
   all? What would go wrong if a `VITE_` variable contained the key?
3. How do retries interact with rate limits and idempotency for `/embeddings` and
   `/chat/completions`? Which failures should be retried versus surfaced immediately?

---

## Addendum 2 — Local FastEmbed embeddings and live Quick Tunnel Pages deployment

**Goal.** Make the NVIDIA chat provider usable end-to-end when NVIDIA's hosted embedding endpoint
is degraded, and connect the public GitHub Pages UI to the real backend without cloud credentials.

**Implementation.**
- `backend/app/ai/local_embeddings.py` adds `FastEmbedEmbeddingProvider`, selected by
  `EMBEDDING_BACKEND=fastembed` (default remains `provider`). It wraps any chat provider, keeps chat
  generation delegated to `AI_PROVIDER`, and embeds with local `nomic-ai/nomic-embed-text-v1.5-Q`
  (768 dims, FastEmbed/ONNX on CPU). It adds Nomic `search_query:`/`search_document:` prefixes,
  validates embedding count/dimension, reports 0 embedding tokens, and caches the loaded model. New
  settings: `EMBEDDING_BACKEND`, `FASTEMBED_EMBED_MODEL`, `FASTEMBED_CACHE_PATH`; Docker Compose
  passes them through and adds a `fastembed_data` volume for `/data/fastembed`.
- `.github/workflows/pages.yml` builds live mode (`VITE_DEMO_MODE=false`, `VITE_API_BASE_URL`) when
  the repository variable `VITE_API_BASE_URL` is set, otherwise the recorded static demo. No secret
  is ever placed in a `VITE_*` variable.
- `docs/DEPLOYMENT.md` and `README.md` document local live-mode setup, verification results, and
  the temporary nature of the Quick Tunnel.

**Verification.**
- Backend: ruff clean; 170 tests passing against real pgvector PostgreSQL, 95% coverage; provider/
  config/FastEmbed tests (44) pass without a database with a fake embedder. Frontend: typecheck,
  33 tests, and production build pass.
- Live (26 Dec 2026): local PostgreSQL 17 + pgvector on port 5433, 8 sample documents seeded;
  health returns `provider: nvidia+fastembed`; seeded question returns a cited answer; out-of-scope
  question returns exactly `I couldn't find this in the documents.`; through the Cloudflare Quick
  Tunnel, CORS preflight from the Pages origin passes, upload without admin key is 401, upload with
  admin key is 201, document-scoped question returns a cited verbatim quote, delete is 204 and the
  corpus returns to 8 documents. A live-mode production bundle embedded the tunnel origin and
  contained neither `NVIDIA_API_KEY` nor `ADMIN_API_KEY`.
- No evaluation metrics have been measured for NVIDIA chat + local FastEmbed embeddings; the saved
  evaluation numbers remain Ollama-only.

**Trade-offs and limitations.**
- Splitting chat from embeddings keeps NVIDIA's live chat model usable while hosted embeddings are
  unavailable, and preserves the `vector(768)` schema, but it is a custom hybrid (NVIDIA chat +
  local Nomic embeddings), not the complete NVIDIA NIM pipeline.
- Local embeddings need a one-time ~130 MB model download and CPU/RAM; they are not benchmarked for
  quality/latency.
- The live Pages backend depends on the development PC and an account-less Cloudflare Quick Tunnel:
  no uptime guarantee, URL rotates on restart, and live mode must be redeployed after updating the
  `VITE_API_BASE_URL` variable. This is documented as temporary, not permanent hosting.

**Test steps.**
```powershell
# Provider/config/FastEmbed unit tests without a database
$env:PYTHONPATH = 'backend'
cd backend
.\.venv\Scripts\python.exe -m pytest tests\test_providers.py tests\test_config.py tests\test_local_embeddings.py --noconftest -q
# Full backend suite with local pgvector Postgres
.\.venv\Scripts\ruff.exe check app tests
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term-missing
```

**Interview questions.**
1. Why is it valid to combine an NVIDIA chat model with local Nomic embeddings, and what must
   happen to existing rows when switching between two embedding models? What guardrail would you
   add to prevent accidentally mixing vector spaces?
2. What are the failure modes of pointing a static Pages build at an ephemeral Quick Tunnel URL,
   and how would you design deployment/health checks for a durable live deployment?
