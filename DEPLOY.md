# How to Deploy ThinkAlpha (No Coding Required)

This guide explains the easiest ways to put **ThinkAlpha** online or run the full stack locally with a database.

---

## Before You Start: 2 Decisions

1. **Demo mode vs. Live AI mode**
   - **Demo mode** needs **no API keys**. You can browse the sample Apple research report, signals, and backtest right away.
   - **Live AI mode** (real SEC 10-K/10-Q ingestion and real AI answers) requires:
     - `ALPHA_ANTHROPIC_API_KEY` (from [console.anthropic.com](https://console.anthropic.com)) or `ALPHA_OPENAI_API_KEY` (from [platform.openai.com](https://platform.openai.com))
     - A real `ALPHA_SEC_USER_AGENT` in `"Your Name your@email.com"` format (required by SEC EDGAR)
     - Optionally `ALPHA_VOYAGE_API_KEY` (for `voyage` semantic search; or leave `ALPHA_EMBEDDING_PROVIDER=hashing` / `openai`)
2. **Protect your public site**
   - If you deploy this on a public URL, **set `ALPHA_API_KEY`** to a strong secret password. Otherwise anyone on the internet could trigger expensive AI requests on your account.
   - When `ALPHA_API_KEY` is set, the web UI will automatically ask you for that key the first time you run research or add filings.

---

## Option 1: Fastest Cloud Deploy (Render Blueprint — Zero Terminal Commands)

This repository includes a ready-to-use `Dockerfile` and `render.yaml`.

1. Create a free GitHub account (if you do not have one) and upload/push the `alpha_pipeline` folder to a **private** GitHub repository.
   - Do **not** upload your `.env` file (it is already ignored in `.gitignore`).
2. Create an account on [Render](https://render.com).
3. In Render, click **New +** → **Blueprint**, connect your GitHub repository, and select `render.yaml`.
4. Render will ask you to fill in the secret environment variables:
   - `ALPHA_ANTHROPIC_API_KEY`: your Anthropic API key
   - `ALPHA_VOYAGE_API_KEY`: your Voyage API key (or change `ALPHA_EMBEDDING_PROVIDER` to `hashing` or `openai`)
   - `ALPHA_SEC_USER_AGENT`: e.g. `Jane Doe jane@yourdomain.com`
5. Click **Apply**. Render builds the frontend, installs the backend, attaches a 1 GB persistent disk at `/app/data`, auto-generates `ALPHA_API_KEY`, and gives you a live `https://...onrender.com` URL.
6. Find your auto-generated `ALPHA_API_KEY` inside your Render service's **Environment** tab so you can enter it in the web UI when prompted.

> Note: The default `Dockerfile` keeps the image compact (~400 MB) for standard cloud tiers. If you enable FinBERT or the Two-Tower PyTorch models, pass `--build-arg ALPHA_EXTRAS="llm,prices,store,graph,pdf,ml,dl"` in your Docker build settings.

---

## Option 2: Run the Full Stack with Docker (Postgres + Neo4j + App)

Use this on your own computer (with Docker Desktop) or any Linux cloud VM (AWS EC2, DigitalOcean Droplet, Hetzner, etc.):

1. Copy `.env.example` to `.env` and fill in your API keys, `ALPHA_SEC_USER_AGENT`, and `ALPHA_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Start everything in one command:
   ```bash
   docker compose up -d --build
   ```
3. Open **http://localhost:8000** in your browser (or `http://YOUR-SERVER-IP:8000` on a VM, placed behind HTTPS via Nginx/Caddy/Cloudflare).
4. Check health anytime:
   - Basic status: `GET /health`
   - Full readiness (providers + database): `GET /ready`

To stop everything safely while keeping saved data:
```bash
docker compose down
```

---

## Option 3: Local Quick Test (Without Docker)

```bash
pip install -r requirements.txt
cp .env.example .env
cd frontend && npm install && npm run build && cd ..
python scripts/run_server.py
```
Then open **http://127.0.0.1:8000**.

---

## Important Scaling Note

This service intentionally runs with `--workers 1` (`uvicorn ... --workers 1`) because the keyword search index (`BM25Index`) and background research tasks run in-process (restored from Postgres on startup). If you later scale to multiple backend replicas, move background jobs to an external worker queue (e.g., Celery/Redis or Prefect workers) and serve lexical search from Postgres (`pg_trgm`) directly.
