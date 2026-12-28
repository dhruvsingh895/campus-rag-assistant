# Deployment guide (free tier)

**Current status (28 Dec 2026):** the GitHub Pages site at
<https://dhruvsingh895.github.io/campus-rag-assistant/> is deployed in **live mode**
(`VITE_DEMO_MODE=false` via the repository variable `VITE_API_BASE_URL`). It calls a FastAPI +
PostgreSQL/pgvector backend running on the development PC and exposed through a temporary Cloudflare
Quick Tunnel. Chat uses NVIDIA NIM (`qwen/qwen4-35b-a3b`); embeddings use local
FastEmbed (`nomic-ai/nomic-embed-text-v1.5-Q`, 768 dims) because NVIDIA's hosted embedding endpoint
returned `DEGRADED`/`404` errors. `NVIDIA_API_KEY` stays only in the backend `.env`; no API key or
credential is in the Pages bundle. Uploads and deletes are **public** (no sign-in or upload key) and
protect the shared index with validation, rate limits, and server-side citation checks. Supported
formats are PDF, Word (DOCX), TXT, Markdown, CSV, JSON, and HTML; PDFs keep real page numbers while
DOCX and text files are indexed as page 1.

This is **not permanent cloud hosting**: the PC and `cloudflared` process must stay online, a Quick
Tunnel has no uptime guarantee, and its URL changes on restart (update the repository variable and
redeploy). If `VITE_API_BASE_URL` is unset, the same workflow publishes the read-only **static demo**
with recorded Ollama answers and browser-only file preview. The exact live setup, verification
checks, and caveats are in
[section 0](#0-github-pages-live-quick-tunnel-mode--static-fallback).

No cloud hosting credentials (Render, etc.) or Gemini key were provided, so the Render/Gemini
walkthrough below is still written from provider documentation and has not been executed against a
cloud account. Everything in the "Local Docker Compose" and "Optional NVIDIA NIM provider" sections
uses images/config in this repo. The Gemini provider is unit-tested with mocks only. The NVIDIA chat
adapter works live, but NVIDIA's hosted embedding endpoint was degraded during verification, so the
live pipeline uses local FastEmbed embeddings rather than NVIDIA embeddings.

Five hosting shapes are supported:

| Path | LLM / embeddings | Cost | When to use |
| --- | --- | --- | --- |
| GitHub Pages live -> Quick Tunnel -> local backend (currently deployed) | NVIDIA NIM `qwen/qwen4-35b-a3b` + local FastEmbed `nomic-ai/nomic-embed-text-v1.5-Q` (768 dims) | NVIDIA free tier subject to rate limits/terms; local PC + tunnel; not guaranteed $0 | Live Pages demo without cloud credentials; requires this PC online |
| GitHub Pages static demo fallback | none (recorded Ollama responses + browser-only extractive file preview) | $0 | Public link showing the real UI, recorded citations/refusals, local file preview, no backend |
| Local + Docker Compose | Ollama `qwen3:4b` + `nomic-embed-text` | $0 (your CPU/GPU) | Live demo on your machine, offline |
| Local backend + NVIDIA NIM API | `qwen/qwen4-35b-a3b` + `nvidia/nemotron-3.5-embed-1b` (768 dims requested) | Free tier subject to NVIDIA rate limits and terms; not guaranteed to stay $0 | Trying NVIDIA hosted embeddings + chat without deploying the backend yourself |
| Public cloud | Gemini free tier `gemini-2.5-flash-lite` + `gemini-embedding-001` | $0 within free-tier quotas | Sharing a live link from a free host without a GPU |

> **Important:** dense embeddings from Ollama (`nomic-embed-text`), Gemini
> (`gemini-embedding-001`), NVIDIA (`nvidia/nemotron-3.5-embed-1b` truncated to 768 dims), and
> FastEmbed (`nomic-ai/nomic-embed-text-v1.5-Q`) live in different vector spaces even though all are
> 768-dimensional. Never mix them in one database. Start with a fresh database (or delete all
> documents and re-ingest) whenever `AI_PROVIDER`, `EMBEDDING_BACKEND`, or an embedding model
> changes.

---

## 0. GitHub Pages live (Quick Tunnel) mode + static fallback

**Live URL:** <https://dhruvsingh895.github.io/campus-rag-assistant/>

[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) picks the mode at build time from the
repository variable `VITE_API_BASE_URL` (never put API keys in `VITE_*` variables):

- **Variable set (current live mode):** builds with `VITE_API_BASE_URL=<origin>` and
  `VITE_DEMO_MODE=false`. The React UI calls the real API over HTTPS for health, documents, live
  questions, document-scoped questions, feedback, and public Ask-tab/Manage-tab uploads and deletes.
  No credential is stored in or entered through the browser; the NVIDIA key never reaches it.
- **Variable unset (static fallback):** builds with `VITE_DEMO_MODE=true`, so no live API calls are
  made. See [section 0.2](#02-static-demo-fallback).

### 0.1 Current live setup: local backend + Cloudflare Quick Tunnel

The public Pages build currently points at a local FastAPI server exposed by a temporary Cloudflare
Quick Tunnel. It uses PostgreSQL 17 + pgvector on localhost, NVIDIA NIM for chat, and local FastEmbed
ONNX embeddings (no NVIDIA embedding calls). This avoids needing Render/Gemini credentials, but it
is a temporary single-machine setup, not permanent hosting.

Verified live on 27-28 Dec 2026 through the tunnel:

- `GET /api/health` returned `status: ok`, `provider: nvidia+fastembed`; the corpus grew from the 8
  seeded sample documents to 11 documents (3 uploaded files) and all were reindexed in place.
- A seeded-corpus question returned a cited answer with filename, page, and verbatim quote; an
  out-of-scope question returned exactly `I couldn't find this in the documents.`
- CORS preflight and `POST /api/ask` succeeded with `Origin: https://dhruvsingh895.github.io`.
- Public upload without any authentication header returned 201 (including a DOCX upload and an
  11 MB PDF, cleaned up after the check); a document-scoped `/api/ask` returned a cited answer
  quoting the uploaded file; delete returned 204 and the document count was restored.
- A production live-mode frontend build embedded the tunnel origin, omitted the static-demo
  banner, and did not contain `NVIDIA_API_KEY` or any upload credential.
- After the 28 Dec audit restart with `TRUST_PROXY_HEADERS=true`, tunnel health and a cited
  `/api/ask` succeeded. A loopback probe with two distinct `CF-Connecting-IP` values confirmed
  per-visitor buckets: one value received 404 for 20 `/api/feedback` requests then 429, while the
  other still received 404 (not rate-limited).

Setup from the repo root on the PC (`.env` is gitignored):

1. Start PostgreSQL 17 + pgvector and point `DATABASE_URL` at it (this session used the default
   `postgresql+psycopg://rag:rag@localhost:5433/rag`).
2. Configure `.env`:

   ```dotenv
   APP_ENV=production
   DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5433/rag
   AI_PROVIDER=nvidia
   NVIDIA_API_KEY=<server-side secret>
   EMBEDDING_BACKEND=fastembed
   FASTEMBED_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5-Q
   FASTEMBED_CACHE_PATH=C:/path/to/backend/data/fastembed
   EMBEDDING_DIM=768
   RETRIEVAL_MODE=dense
   MAX_UPLOAD_MB=50
   TRUST_PROXY_HEADERS=true
   TRUSTED_HOSTS=*
   CORS_ORIGINS=http://localhost:5173,http://localhost:8080,https://dhruvsingh895.github.io
   ```

   Uploads and deletes need no browser credential; the public shared index is limited by the
   validation rules and per-IP rate limits. `TRUST_PROXY_HEADERS=true` is safe here because
   uvicorn binds only to `127.0.0.1` and all public traffic arrives through Cloudflare, which sets
   `CF-Connecting-IP`; a validated `CF-Connecting-IP` is preferred, then the rightmost valid
   `X-Forwarded-For` hop, so each visitor gets a separate rate-limit bucket. Rotate any
   `NVIDIA_API_KEY` that was ever pasted into chat or logs.

3. Start the backend on localhost only, then seed the sample corpus once:

   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   # second terminal, from the repo root:
   backend\.venv\Scripts\python.exe scripts\seed_docs.py
   ```

4. Expose `http://127.0.0.1:8000` with a Cloudflare Quick Tunnel (download `cloudflared` and run):

   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000 --protocol http2 --edge-ip-version 4
   # copy the https://<random>.trycloudflare.com URL printed in the log
   ```

   The `--protocol http2 --edge-ip-version 4` flags avoid flaky single-connection QUIC/IPv6
   behavior observed on the development network; check the printed URL is reachable before step 5.

5. Point Pages at the tunnel URL and deploy:

   ```powershell
   gh variable set VITE_API_BASE_URL --repo dhruvsingh895/campus-rag-assistant --body "https://<random>.trycloudflare.com"
   gh workflow run pages.yml --repo dhruvsingh895/campus-rag-assistant
   gh run list --repo dhruvsingh895/campus-rag-assistant --workflow pages.yml
   ```

   Once the Pages run finishes, the live site uses that backend. To revert to the static demo:

   ```powershell
   gh variable delete VITE_API_BASE_URL --repo dhruvsingh895/campus-rag-assistant
   gh workflow run pages.yml --repo dhruvsingh895/campus-rag-assistant
   ```

Caveats of this live setup:

- The PC must stay powered, awake, and online with both `uvicorn` and `cloudflared` running. A
  Quick Tunnel can also expire or stop resolving **without** a restart (observed 26 Dec 2026: the
  first tunnel returned `Unauthorized: Tunnel not found` and its hostname no longer resolved after
  about an hour, while the `cloudflared` process was still running). Any restart or expiry assigns a
  new URL, so live requests fail until steps 4-5 are repeated and Pages is redeployed. On the
  development PC, the out-of-repo `CampusRAGLiveWatchdog` scheduled task checks the backend and
  tunnel every 30 seconds and automatically restarts them, updates `VITE_API_BASE_URL`, and
  redeploys Pages when the tunnel rotates; it reduces downtime but is still a local mitigation, not
  monitoring-grade hosting.
- Quick Tunnels are account-less, have no uptime guarantee, and are subject to Cloudflare's terms;
  for a durable URL, deploy the backend on a cloud host (section 3) or use a named tunnel/domain
  with your own Cloudflare account.
- Uploads and deletes are public on the shared index: any visitor can add or remove documents, so
  do not treat the live demo as private storage. Rate limits still apply.
- `TRUST_PROXY_HEADERS=true` in the local `.env` lets slowapi derive the visitor IP from a validated
  `CF-Connecting-IP` header (sent by Cloudflare) or, failing that, the rightmost valid
  `X-Forwarded-For` hop, so rate limits apply per visitor rather than globally to the tunnel
  connection. This is safe only because uvicorn binds to `127.0.0.1`, so the tunnel is the only
  public path in; never enable it on a backend directly reachable by clients that can spoof those
  headers. The local `.env` uses `20/minute` for ask and `30/minute` for document uploads/deletes.
  `TRUSTED_HOSTS` is left at its `*` default here because Quick Tunnel hostnames rotate (Docker
  Compose sets `localhost,127.0.0.1,backend`).
- Documents and embeddings live in the local PostgreSQL database and uploads in
  `backend/data/uploads`; they are not backed up to cloud storage. Re-run `seed_docs.py` on a fresh
  database.
- No evaluation metrics have been measured for NVIDIA chat + local FastEmbed embeddings. Do not
  present the saved Ollama evaluation results as NVIDIA numbers.

### 0.2 Static demo fallback

When `VITE_API_BASE_URL` is unset, GitHub Pages deploys the real React UI as a deliberately
read-only static showcase with recorded answers and a browser-only file preview:

- [`frontend/src/demoData.generated.ts`](../frontend/src/demoData.generated.ts) is generated by
  [`scripts/build_demo_data.py`](../scripts/build_demo_data.py) from the recorded
  `eval/results/chunk300_dense.json` (dev) and `eval/results/final_chunk300_dense_test.json` (test)
  runs. The generator re-chunks `sample_docs/` at 300/40 tokens with the backend's extractor and
  chunker, verifies every cited quote is verbatim in the exact retrieved chunk, and verifies the
  document list and flagged-chunk counts before writing TypeScript.
- When the variable is unset, `.github/workflows/pages.yml` runs `npm ci`, typecheck, and the 38
  frontend tests, then builds with `VITE_DEMO_MODE=true`, `VITE_API_BASE_URL=` (empty), and
  `VITE_BASE_PATH=/campus-rag-assistant/`, copies `dist/index.html` to `dist/404.html`, and deploys
  `frontend/dist` with GitHub Pages Actions (`configure-pages`, `upload-pages-artifact`,
  `deploy-pages`). It runs on `frontend/**` pushes, workflow-file pushes, and `workflow_dispatch`.
- The Pages API was configured once with `build_type=workflow`; repository **Settings → Pages →
  Source** is "GitHub Actions".
- In the browser, the health badge says **Static demo**, a banner explains that responses were
  recorded on 22 Dec 2026 from the local Ollama stack, and each recorded answer card is tagged
  `recorded`. Five suggested chips replay four cited answers and one refusal; typing any other
  question without a local file shows a blue "Static demo — live questions are disabled" notice
  (not the document refusal string). Server-side upload/delete and feedback are visibly disabled.
  No API keys or network requests are involved.
- **Ask about your own file:** the Ask tab also accepts a local PDF, DOCX, TXT, MD, CSV, JSON, or
  HTML file (up to 50 MB / 500 PDF pages). `pdfjs-dist` extracts PDF page text in the browser
  (lazy-loaded worker chunk), `fflate` reads DOCX paragraphs and tables in document order (page 1),
  and UTF-8 text/HTML files are read locally with scripts/styles stripped (page 1). A line-aware,
  section-scoped BM25-style keyword ranker selects verbatim extracts with file/page citations, or
  returns the exact refusal string. The browser preview also recognizes common
  personal-document intents (name, email/phone/profile links, and summary/experience/skills/
  education/projects/certifications sections) via transparent extractive lookups; it still quotes
  only text that appears in the file. These answers are tagged `browser preview` and labeled
  "Browser-only · extractive"; the file never leaves the browser and no LLM is called.
  Prompt-injection-like passages are skipped and counted. This is a transparent keyword preview,
  not the Ollama RAG pipeline.
- To regenerate the recorded data after changing the curated question list, run:

  ```powershell
  backend\.venv\Scripts\python.exe scripts\build_demo_data.py
  cd frontend; npm run typecheck; npm test
  ```

- To preview the static build locally:

  ```powershell
  cd frontend
  $env:VITE_API_BASE_URL=''
  $env:VITE_DEMO_MODE='true'
  $env:VITE_BASE_PATH='/campus-rag-assistant/'
  npm run build
  npm run preview
  # open http://localhost:4173/campus-rag-assistant/
  ```

The static fallback does **not** replace the live mode above: it cannot answer new questions about
the shared corpus, upload documents to the shared index, or accept feedback, and it does not
exercise NVIDIA, Gemini, or a hosted database. Its local-file Q&A is a browser-only extractive
preview.

---

## 1. Local Docker Compose (fully local, $0)

```bash
cp .env.example .env
docker compose up --build -d
# wait for the backend healthcheck, then:
backend/.venv/Scripts/python.exe scripts/seed_docs.py
```

- Frontend: <http://localhost:8080> (nginx serves the React build and proxies `/api/` to the backend)
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/health>

Notes:

- `ollama-pull` downloads `qwen3:4b` (~2.6 GB) and `nomic-embed-text` (~275 MB) on first start.
  Without an NVIDIA GPU passthrough, generation runs on CPU and is slow (minutes per answer on
  a laptop). Add a GPU block to the `ollama` service if you have one.
- `TRUST_PROXY_HEADERS` stays `false` because nginx on localhost is not a trusted client-IP
  boundary; the backend uses the socket peer address for rate limiting. Compose sets
  `TRUSTED_HOSTS=localhost,127.0.0.1,backend` so `Host` headers outside the local stack are
  rejected.
- The reranker (`RERANK_ENABLED=true`) is optional and downloads
  `Xenova/ms-marco-MiniLM-L-6-v2` into the `fastembed` cache on first use. It needs ~400 MB RAM.

---

## 2. Optional NVIDIA NIM provider (API key) + local FastEmbed embeddings

`AI_PROVIDER=nvidia` calls NVIDIA's OpenAI-compatible hosted API
(`https://integrate.api.nvidia.com/v1`). Put the key **only** in the backend's local `.env` or
server environment — never in a `VITE_*` frontend variable, a committed file, or browser storage:

```dotenv
AI_PROVIDER=nvidia
NVIDIA_API_KEY=<your NVIDIA API key>
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_LLM_MODEL=qwen/qwen4-35b-a3b
NVIDIA_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b
NVIDIA_DISABLE_THINKING=true
EMBEDDING_DIM=768

# Embeddings backend: provider (selected provider's API, default) | fastembed (local CPU ONNX).
# The current live Pages setup uses fastembed because NVIDIA's hosted embedding endpoint is degraded.
EMBEDDING_BACKEND=provider
FASTEMBED_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5-Q
FASTEMBED_CACHE_PATH=             # empty = FastEmbed default; Docker sets /data/fastembed
```

- **Chat:** `POST /chat/completions` with Bearer auth, `response_format={"type":"json_object"}`,
  and `chat_template_kwargs={"enable_thinking": false}` so NIM models that support it return the
  answer JSON directly instead of spending the token budget on hidden reasoning. The existing
  server-side parser and verbatim-citation validator are unchanged; malformed or truncated JSON
  output is retried once with a shorter-output instruction before surfacing a 502.
- **Embeddings (`EMBEDDING_BACKEND=provider`, default):** `POST /embeddings` with `input_type=query`
  for questions and `passage` for documents, `embedding_type=float`, `dimensions=768`,
  `truncate=END`, batched up to 32 inputs. Nemotron 3.5 Embed supports dynamic dimensions
  (128–2048 for the 1B model), which keeps the existing PostgreSQL `vector(768)` column and HNSW
  index schema intact. The adapter raises a clear dimension-mismatch error if a response does not
  contain 768 values.
- **Embeddings (`EMBEDDING_BACKEND=fastembed`):** `FastEmbedEmbeddingProvider` wraps any chat
  provider (Ollama, Gemini, or NVIDIA) and computes embeddings locally with FastEmbed/ONNX on CPU
  using `nomic-ai/nomic-embed-text-v1.5-Q` (768 dims). It adds Nomic's required `search_query: ` /
  `search_document: ` prefixes, batches inputs, validates vector count and 768 dimensions, reports
  0 embedding tokens, and makes no embedding API calls after the model is downloaded (~130 MB on
  first use; cache with `FASTEMBED_CACHE_PATH`; Docker Compose persists `/data/fastembed` in a named
  volume). Chat generation still goes to `AI_PROVIDER`, and no embedding API key is needed.
- **Vector spaces:** NVIDIA hosted embeddings, FastEmbed Nomic embeddings, Ollama, and Gemini
  embeddings are not compatible with one another. Start with a fresh database (or clear all
  documents and re-ingest) when switching any provider/embedding backend/model.
- **Live status (27 Dec 2026):** NVIDIA chat works live against the real API. The default model
  is now `qwen/qwen4-35b-a3b` (switched from `nvidia/nemotron-3.5-lightning-30b-a3b` after manual
  live checks on the uploaded documents gave better structured-output/citation compliance), with
  cited answers and exact refusals. NVIDIA's hosted
  embedding endpoint still returned HTTP 400 `DEGRADED function cannot be invoked` (and HTTP 404 for
  other listed models at verification time), so hosted NVIDIA embeddings and the full NVIDIA-hosted
  ingest/retrieve path remain mock-tested only. The working live pipeline therefore uses NVIDIA chat
  + local FastEmbed embeddings (`provider: nvidia+fastembed`): seeded 8 sample documents and verified
  a cited answer, the exact refusal, public upload (including DOCX), document-scoped cited answer,
  and delete through the public tunnel. No NVIDIA or NVIDIA+FastEmbed quality/latency metrics have
  been measured.
- **Costs and keys:** NVIDIA's API has free-tier rate limits and terms that can change; it is not
  guaranteed to remain $0. The key is sent only in the `Authorization` header and is never logged.
  Rotate any key that was pasted into chat, logs, or a commit, and keep `.env` gitignored.
- **Docker Compose:** passes `EMBEDDING_BACKEND`, `FASTEMBED_EMBED_MODEL`, and
  `FASTEMBED_CACHE_PATH` (default `/data/fastembed`) to the backend. The default remains `provider`,
  so existing Compose setups are unchanged unless you opt in.

---

## 3. Public cloud on Render (API + Postgres) with Gemini

The repository includes [`render.yaml`](../render.yaml) as a starting Blueprint for the backend
and a pgvector-enabled PostgreSQL database. The frontend is a static Vite build and can be hosted
on Render's static sites, Vercel, Netlify, or Cloudflare Pages.

### 3.1 Backend + database (Render Blueprint)

1. Push this repository to GitHub.
2. In Render: **New → Blueprint**, pick the repo. Render creates:
   - `campus-rag-db` (Postgres 17, free plan)
   - `campus-rag-api` (Docker web service from `backend/Dockerfile`)
3. Fill the secret env vars marked `sync: false` in `render.yaml`:
   - `GEMINI_API_KEY` — from Google AI Studio (free tier)
   - `CORS_ORIGINS` — the frontend origin from step 3.2, e.g. `https://campus-rag-web.onrender.com`
4. Wait for the health check `GET /api/health` to pass, then seed the sample corpus:

   ```bash
   backend/.venv/Scripts/python.exe scripts/seed_docs.py \
     --base-url https://<your-service>.onrender.com
   ```

`render.yaml` already sets `APP_ENV=production`, `AI_PROVIDER=gemini`, `EMBEDDING_DIM=768`,
`TRUST_PROXY_HEADERS=true`, and `RERANK_ENABLED=false`. `backend/app/config.py` rewrites Render's
`postgresql://` connection
string to `postgresql+psycopg://`. To try NVIDIA NIM instead, change `AI_PROVIDER` to `nvidia`, add
`NVIDIA_API_KEY` as a secret, and set the `NVIDIA_LLM_MODEL` / `NVIDIA_EMBED_MODEL` variables
described in section 2; NVIDIA's hosted embedding endpoint was degraded at verification time, so in
practice you would also need `EMBEDDING_BACKEND=fastembed` (not verified on Render's 512 MB free
instance). The blueprint keeps Gemini as its default, and switching providers/embedding backends
requires a fresh database or re-ingest.

### 3.2 Frontend (static hosting)

The frontend reads the API origin at **build time** from `VITE_API_BASE_URL` (see
`frontend/.env.example`). Empty means "same origin" (used by Docker Compose's nginx proxy). Keep
`VITE_DEMO_MODE=false` (the default) for a live build — `true` disables all API calls and replays
recorded demo data instead.

On Vercel / Netlify / Cloudflare Pages:

- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Output directory: `dist`
- Environment variable: `VITE_API_BASE_URL=https://<your-service>.onrender.com`

On Render static sites, use the same settings (`npm ci && npm run build`, publish `./dist`).
Then go back to the backend service and set `CORS_ORIGINS` to the frontend URL, exactly with
scheme and no trailing slash.

### 3.3 Post-deploy checklist

- [ ] `GET https://<api>/api/health` returns `"status":"ok"` with `"provider":"gemini"`.
- [ ] Frontend loads, health badge shows "API online".
- [ ] Sample documents appear in the Documents tab; the IT-services file shows flagged passages
      (2 at the default 300/40 chunking; 1 at 500/60).
- [ ] Asking "What is the minimum attendance requirement?" returns a cited answer.
- [ ] Asking an out-of-scope question returns exactly `I couldn't find this in the documents.`
- [ ] In the **Ask** tab, uploading a PDF, DOCX, or text file (no key/credential) scopes subsequent
      questions to that document (`document_id` in the `/api/ask` request) and the scope selector
      can switch back to all documents.
- [ ] Rapid `/api/ask` calls return 429, and rapid upload/delete calls are rate limited.
- [ ] Run the same evaluation questions against the cloud deployment if you want measured
      Gemini numbers. **Do not reuse the local Ollama metrics as Gemini metrics.**

### 3.4 Free-tier caveats to expect

- **Cold starts:** free web services spin down after inactivity; the first request can take
  30–60+ seconds.
- **Gemini quotas:** free-tier requests-per-minute and per-day limits change over time and are
  enforced by Google. The provider retries 429/5xx responses with backoff, then surfaces a clean
  503 from the API. The provider was unit-tested with mocked HTTP only; no live Gemini call was
  made while building this repo.
- **NVIDIA NIM quotas and availability:** NVIDIA's free tier has rate limits and terms that may
  change, and hosted models can be marked `DEGRADED` or return 504. The provider retries 429/5xx
  and network errors with backoff before surfacing a clean 503; the full ingest path was not
  live-verified because the embedding endpoint was degraded during the smoke test.
- **Ephemeral disk:** the container filesystem is wiped on deploy/restart. Document rows and
  chunks live in Postgres, so answers keep working after a restart, but the stored copies in
  `/data/uploads` do not. Re-run `scripts/seed_docs.py` after pointing at a fresh database.
- **Database lifecycle:** free Postgres instances on hobby hosts may expire or be removed after
  a trial window; check the provider's current terms.
- **Rate limiting:** slowapi keeps counters in memory and the backend runs one worker, so limits
  are per instance. `TRUST_PROXY_HEADERS=true` is only safe because Render's edge overwrites the
  client IP headers; enable it only behind a proxy you control that sets `CF-Connecting-IP` or
  overwrites `X-Forwarded-For`.
- **Memory:** `fastembed` + `onnxruntime` are installed in the backend image. The reranker stays
  disabled on the 512 MB free instance, and the opt-in FastEmbed embedding backend (a ~130 MB ONNX
  model loaded into memory) has not been tested on that instance size.

---

## 4. Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `value is not a valid URL` / connection refused to Postgres | `DATABASE_URL` still uses the local `localhost:5433` value; set the hosted URL |
| `Gemini request failed` / HTTP 503 | Missing or invalid `GEMINI_API_KEY`, or free-tier quota exhausted |
| `NVIDIA_API_KEY is required` / HTTP 503 | `AI_PROVIDER=nvidia` without a key, or invalid/restricted `NVIDIA_API_KEY` |
| `NVIDIA returned HTTP 400: ... DEGRADED function cannot be invoked` | NVIDIA's hosted embedding model is temporarily unavailable; set `EMBEDDING_BACKEND=fastembed` (local 768-dim embeddings) and re-ingest a fresh database, or retry later / switch provider |
| `Could not load local embedding model` / FastEmbed 503 | First run must download the ONNX model (needs outbound access to Hugging Face); pre-warm the cache and set `FASTEMBED_CACHE_PATH`, or check the model name and `EMBEDDING_DIM=768` |
| Pages live site shows "Could not reach the server" | Local backend or Quick Tunnel is stopped, or the tunnel URL rotated; restart and update `VITE_API_BASE_URL` then redeploy, or unset the variable to restore the static demo |
| `Embedding dimension mismatch: expected 768` | `NVIDIA_EMBED_MODEL` does not support `dimensions=768`; use `nvidia/nemotron-3.5-embed-1b` (or another dynamic-dimension model) |
| Browser shows CORS error | `CORS_ORIGINS` does not exactly match the frontend origin |
| Upload returns 415 | Unsupported file extension; use PDF, DOCX, TXT, MD, CSV, JSON, or HTML |
| Upload returns 400 | Fake/corrupt PDF or DOCX, malformed DOCX container, or non-UTF-8 text; see the JSON `detail` message |
| Answers cite wrong/irrelevant content after switching providers/embeddings | Old embeddings from another provider or embedding model remain in the DB; clear documents and re-ingest with the same embedding model used for queries |
| Answers missed long lists/summaries or existing documents still use old chunking | Re-chunk/re-embed stored files in place with `scripts/reindex_documents.py` (same embedding model only); check `LLM_NUM_CTX` leaves room for `LLM_MAX_TOKENS` + `MAX_CONTEXT_TOKENS` |
| Model JSON output was cut off (502 unreadable output) | The backend retries once with a shorter-output instruction; if it persists, raise `LLM_MAX_TOKENS`, lower `MAX_CONTEXT_TOKENS`, or ask a more specific question |
| 413 on upload | File exceeds `MAX_UPLOAD_MB` (default 50 MB); nginx also caps bodies at 60 MB |
| 429 on first request behind a proxy | `TRUST_PROXY_HEADERS` is wrong for the deployment |
