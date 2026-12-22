# Deployment guide (free tier)

**Status:** the repository is deployment-ready, but **no public URL exists yet**. This session
had no hosting account tokens or Gemini API key, so nothing below has been executed against a
real cloud account. Everything in the "Local Docker Compose" section uses images/config in this
repo; the cloud walkthrough is written from the provider documentation and should be treated as
instructions, not as a verified live deployment.

Two hosting shapes are supported:

| Path | LLM / embeddings | Cost | When to use |
| --- | --- | --- | --- |
| Local + Docker Compose | Ollama `qwen3:4b` + `nomic-embed-text` | $0 (your CPU/GPU) | Portfolio demo on your machine, offline |
| Public cloud | Gemini free tier `gemini-2.5-flash-lite` + `gemini-embedding-001` | $0 within free-tier quotas | Sharing a link from a free host without a GPU |

> **Important:** dense embeddings from Ollama (`nomic-embed-text`) and Gemini
> (`gemini-embedding-001`) live in different vector spaces even though both are 768-dimensional.
> Never mix them in one database. Start with a fresh database (or delete all documents and
> re-ingest) whenever `AI_PROVIDER` changes.

---

## 1. Local Docker Compose (fully local, $0)

```bash
cp .env.example .env          # set a long random ADMIN_API_KEY
docker compose up --build -d
# wait for the backend healthcheck, then:
backend/.venv/Scripts/python.exe scripts/seed_docs.py --admin-key <ADMIN_API_KEY>
```

- Frontend: <http://localhost:8080> (nginx serves the React build and proxies `/api/` to the backend)
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/health>

Notes:

- `ollama-pull` downloads `qwen3:4b` (~2.6 GB) and `nomic-embed-text` (~275 MB) on first start.
  Without an NVIDIA GPU passthrough, generation runs on CPU and is slow (minutes per answer on
  a laptop). Add a GPU block to the `ollama` service if you have one.
- `TRUST_PROXY_HEADERS` stays `false` because nginx on localhost is not a trusted client-IP
  boundary; the backend uses the socket peer address for rate limiting.
- The reranker (`RERANK_ENABLED=true`) is optional and downloads
  `Xenova/ms-marco-MiniLM-L-6-v2` into the `fastembed` cache on first use. It needs ~400 MB RAM.

---

## 2. Public cloud on Render (API + Postgres) with Gemini

The repository includes [`render.yaml`](../render.yaml) as a starting Blueprint for the backend
and a pgvector-enabled PostgreSQL database. The frontend is a static Vite build and can be hosted
on Render's static sites, Vercel, Netlify, or Cloudflare Pages.

### 2.1 Backend + database (Render Blueprint)

1. Push this repository to GitHub.
2. In Render: **New → Blueprint**, pick the repo. Render creates:
   - `campus-rag-db` (Postgres 17, free plan)
   - `campus-rag-api` (Docker web service from `backend/Dockerfile`)
3. Fill the secret env vars marked `sync: false` in `render.yaml`:
   - `GEMINI_API_KEY` — from Google AI Studio (free tier)
   - `CORS_ORIGINS` — the frontend origin from step 2.2, e.g. `https://campus-rag-web.onrender.com`
4. Copy the generated `ADMIN_API_KEY` from the service's Environment tab.
5. Wait for the health check `GET /api/health` to pass, then seed the sample corpus:

   ```bash
   backend/.venv/Scripts/python.exe scripts/seed_docs.py \
     --base-url https://<your-service>.onrender.com --admin-key <ADMIN_API_KEY>
   ```

`render.yaml` already sets `APP_ENV=production` (which forces an admin key of at least 24
characters), `AI_PROVIDER=gemini`, `EMBEDDING_DIM=768`, `TRUST_PROXY_HEADERS=true`, and
`RERANK_ENABLED=false`. `backend/app/config.py` rewrites Render's `postgresql://` connection
string to `postgresql+psycopg://`.

### 2.2 Frontend (static hosting)

The frontend reads the API origin at **build time** from `VITE_API_BASE_URL` (see
`frontend/.env.example`). Empty means "same origin" (used by Docker Compose's nginx proxy).

On Vercel / Netlify / Cloudflare Pages:

- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Output directory: `dist`
- Environment variable: `VITE_API_BASE_URL=https://<your-service>.onrender.com`

On Render static sites, use the same settings (`npm ci && npm run build`, publish `./dist`).
Then go back to the backend service and set `CORS_ORIGINS` to the frontend URL, exactly with
scheme and no trailing slash.

### 2.3 Post-deploy checklist

- [ ] `GET https://<api>/api/health` returns `"status":"ok"` with `"provider":"gemini"`.
- [ ] Frontend loads, health badge shows "API online".
- [ ] Sample documents appear in the Documents tab; the IT-services file shows flagged passages
      (2 at the default 300/40 chunking; 1 at 500/60).
- [ ] Asking "What is the minimum attendance requirement?" returns a cited answer.
- [ ] Asking an out-of-scope question returns exactly `I couldn't find this in the documents.`
- [ ] Upload without `X-Admin-Key` returns 401; rapid `/api/ask` calls return 429.
- [ ] Run the same evaluation questions against the cloud deployment if you want measured
      Gemini numbers. **Do not reuse the local Ollama metrics as Gemini metrics.**

### 2.4 Free-tier caveats to expect

- **Cold starts:** free web services spin down after inactivity; the first request can take
  30–60+ seconds.
- **Gemini quotas:** free-tier requests-per-minute and per-day limits change over time and are
  enforced by Google. The provider retries 429/5xx responses with backoff, then surfaces a clean
  502 from the API. The provider was unit-tested with mocked HTTP only; no live Gemini call was
  made while building this repo.
- **Ephemeral disk:** the container filesystem is wiped on deploy/restart. Document rows and
  chunks live in Postgres, so answers keep working after a restart, but the stored copies in
  `/data/uploads` do not. Re-run `scripts/seed_docs.py` after pointing at a fresh database.
- **Database lifecycle:** free Postgres instances on hobby hosts may expire or be removed after
  a trial window; check the provider's current terms.
- **Rate limiting:** slowapi keeps counters in memory and the backend runs one worker, so limits
  are per instance. `TRUST_PROXY_HEADERS=true` is only safe because Render overwrites
  `X-Forwarded-For`; leave it `false` elsewhere.
- **Memory:** `fastembed` + `onnxruntime` are installed in the backend image but the reranker
  stays disabled on the 512 MB free instance.

---

## 3. Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `value is not a valid URL` / connection refused to Postgres | `DATABASE_URL` still uses the local `localhost:5433` value; set the hosted URL |
| `Gemini request failed` / HTTP 502 | Missing or invalid `GEMINI_API_KEY`, or free-tier quota exhausted |
| Browser shows CORS error | `CORS_ORIGINS` does not exactly match the frontend origin |
| Upload returns 401 | `X-Admin-Key` header does not match `ADMIN_API_KEY` |
| Answers cite wrong/irrelevant content after switching providers | Old embeddings from another provider remain in the DB; clear documents and re-ingest |
| 413 on upload | File exceeds `MAX_UPLOAD_MB` (default 10 MB); nginx also caps bodies at 12 MB |
| 429 on first request behind a proxy | `TRUST_PROXY_HEADERS` is wrong for the deployment |
