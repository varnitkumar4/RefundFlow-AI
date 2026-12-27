# Render Free Deployment Guide — RefundFlow AI (VIRA AI)

Deploy RefundFlow AI publicly on Render's **Free** tier using two separate Docker Web Services (`refundflow-api` and `refundflow-ui`) backed by external free-tier services.

> [!IMPORTANT]
> Render Free Web Services provide **512 MB RAM**, ephemeral container disks, and automatic spin-down after 15 minutes of inactivity. Cold wakes take ~30–60 seconds. Real payment execution and live Razorpay credentials MUST remain disabled (`PAYMENT_GATEWAY_PROVIDER=mock`).

---

## 1. Architecture & External Service Requirements

Local Docker services (`postgres`, local Chroma volume, local Keycloak `http://127.0.0.1:8080`) **will not work automatically on Render** when your laptop is off. You must provision external free-tier services:

1. **External Free PostgreSQL 16 (Required):**
   - Local PostgreSQL is unreachable from Render. Use a managed free PostgreSQL provider such as **Neon Free** (recommended, does not expire) or **Supabase Free**. Note: Render's own Free PostgreSQL expires after 30 days.
   - Because `src/database/connection.py` connects using discrete `POSTGRES_*` variables (`POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`) rather than `DATABASE_URL`, split your provider's PostgreSQL connection URI into those five environment variables and set `PGSSLMODE=require`.
2. **Vector Database / Policy RAG (`mock` embeddings on 512 MB RAM):**
   - `sentence-transformers` + PyTorch requires ~400–600 MB RAM alone and will OOM-kill a 512 MB Render Free container.
   - `Dockerfile.api` installs [requirements-api.txt](file:///c:/Users/Test/RefundFlow-AI/requirements-api.txt) (without `torch`/`sentence-transformers`) and runs `RAG_EMBEDDING_PROVIDER=mock` (`RAG_EMBEDDING_DIMENSION=128`) with single-worker Uvicorn (`--workers 1`).
   - Because Render Free containers have an **ephemeral filesystem**, `create_app()` automatically indexes the bundled policy Markdown files (`data/policies/*.md`) into `/app/chroma_db` on every container boot/wake. Persistent dynamic vector storage would require an external hosted vector database (not currently configured).
3. **External Free OIDC Identity Provider (Required for public login without dev tokens):**
   - Never set or expose `VIRA_DEV_TOKENS_JSON` on a public Render URL.
   - Configure a free public HTTPS OIDC provider (such as **Auth0 Free** or hosted **Keycloak** over HTTPS) with PKCE enabled (`S256`), public SPA/PKCE client, and your Streamlit Render URL (`https://<ui-service>.onrender.com`) registered as a valid Redirect URI and Post-Logout Redirect URI.

---

## 2. Service 1: FastAPI Backend (`refundflow-api`)

| Setting | Value |
| :--- | :--- |
| **Service Type** | Web Service (Docker) |
| **Plan** | `Free` (512 MB RAM, 0.1 CPU) |
| **Repository** | `https://github.com/varnitkumar4/RefundFlow-AI` |
| **Branch** | `main` |
| **Dockerfile Path** | `./Dockerfile.api` |
| **Docker Build Context** | `.` |
| **Health-Check Path** | `/health/ready` *(probes PostgreSQL + checkpointer + ChromaDB policy chunks)* |
| **Startup Command** | Defined in `Dockerfile.api` (`alembic upgrade head && exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-keep-alive 65`) |

### Backend Environment Variables

- **Runtime & Memory Tuning:**
  - `APP_ENV=staging` *(enforces non-localhost HTTPS for OIDC/external URLs while keeping mock payment/email gateways permitted; `APP_ENV=production` intentionally rejects mock payment/email adapters)*
  - `DEBUG=false`
  - `EXPOSE_API_DOCS=false`
  - `LOG_FORMAT=json`
  - `LOG_LEVEL=INFO`
  - `WORKFLOW_CHECKPOINTER_BACKEND=postgres`
  - `WORKFLOW_CHECKPOINTER_AUTO_SETUP=true`
  - `WORKFLOW_CHECKPOINTER_POOL_MIN_SIZE=1`
  - `WORKFLOW_CHECKPOINTER_POOL_MAX_SIZE=3`
  - `DB_POOL_SIZE=2`
  - `DB_MAX_OVERFLOW=3`
- **Mock Safety Guards (No Real Refunds):**
  - `PAYMENT_GATEWAY_PROVIDER=mock`
  - `EMAIL_PROVIDER=mock`
  - `DEMO_MODE=true` *(optional; defaults to `false` — enable **only** on `refundflow-api` in staging with `APP_ENV=staging` and `PAYMENT_GATEWAY_PROVIDER=mock`; forbidden when `APP_ENV=production` or with non-mock payment gateways)*
  - Leave `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, `RAZORPAY_WEBHOOK_SECRET`, `PAYMENT_GATEWAY_BASE_URL`, `VIRA_DEV_TOKENS_JSON` **unset**.
- **RAG & LLM:**
  - `RAG_EMBEDDING_PROVIDER=mock`
  - `RAG_EMBEDDING_DIMENSION=128`
  - `CHROMA_PERSIST_DIRECTORY=/app/chroma_db`
  - `CHROMA_POLICY_COLLECTION=refund_policies`
  - `LLM_PROVIDER=mock` *(or `groq` with `GROQ_API_KEY=<secret>`)*
  - `GROQ_API_KEY=placeholder` *(only when `LLM_PROVIDER=mock`)*
- **Database (from external Free PostgreSQL):**
  - `POSTGRES_HOST`, `POSTGRES_PORT=5432`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `PGSSLMODE=require`
- **Security, Rate Limiting & OIDC:**
  - `AUTH_MODE=oidc`
  - `OIDC_ISSUER=https://<your-idp-domain>/...`
  - `OIDC_AUDIENCE=<your-api-audience>`
  - `OIDC_JWKS_URL=https://<your-idp-domain>/.../certs`
  - `OIDC_ROLE_CLAIM=roles`
  - `OIDC_ROLE_MAP_JSON={"customer":"customer","human_reviewer":"human_reviewer","finance_reviewer":"finance_reviewer","ops_admin":"admin"}`
  - `VIRA_AUTHORIZED_REVIEWERS=<comma-separated authorized human reviewer IDs>`
  - `VIRA_AUTHORIZED_FINANCE_REVIEWERS=<comma-separated authorized finance reviewer IDs>`
  - `VIRA_AUTHORIZED_OPS_USERS=<comma-separated authorized ops admin IDs>`
  - `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_BACKEND=postgres`, `RATE_LIMIT_REQUESTS_PER_MINUTE=60`
  - `WEBHOOK_REQUIRE_TIMESTAMP=true`, `VIRA_WEBHOOK_SECRET=<random-secret>`
  - `TRUSTED_HOSTS=<your-api-service>.onrender.com`
  - `CORS_ALLOWED_ORIGINS=https://<your-ui-service>.onrender.com`
  - *(Note: Render terminates TLS externally at its load balancer. Keep `REQUIRE_HTTPS_PROXY=false` in `APP_ENV=staging` unless you explicitly list Render's internal edge proxy CIDRs in `TRUSTED_PROXY_IPS`.)*

### Optional Staging Demo Onboarding (`DEMO_MODE`)

By default, `DEMO_MODE` is `false` (in `Settings`, `.env.example`, and `render.yaml`) so no synthetic orders or payments are ever provisioned unless explicitly enabled.

To let first-time staging testers immediately try the Customer Portal order selector without manual database seeding, you may set `DEMO_MODE=true` **only on the `refundflow-api` Render service** (`refundflow-ui` does not read or require `DEMO_MODE`):

- **Required conditions:**
  - `APP_ENV=staging` (non-production)
  - `PAYMENT_GATEWAY_PROVIDER=mock`
  - `OIDC_JIT_CUSTOMER_ONBOARDING=true`
- **Production prohibition:** `DEMO_MODE=true` is **strictly forbidden in production**. Both `Settings` validation and FastAPI startup reject `DEMO_MODE=true` whenever `APP_ENV=production` or when a non-mock payment gateway (`http`, `razorpay`) is configured.
- **Provisioning behavior:** Only **genuinely new JIT customer accounts** created on first verified OIDC login receive **one synthetic ₹100 INR order** (`₹100.00`, labeled `[Demo Data]`) and **one linked `completed` mock payment** (`demo_card`, `mock` provider) atomically in the same database transaction.
- **No backfill & no duplicates:** **Existing customers are never backfilled**, and **repeated or concurrent logins never create duplicate demo orders or payments**.
- **No real money movement:** Demo records remain mock-only; every refund request still requires mandatory backend human approval and never executes real payments or refunds.
- **Staging database hygiene:** Synthetic demo orders and payments **persist in the external staging PostgreSQL database** (e.g., Neon) across container restarts. **Never mix synthetic demo rows or a staging database into a production database.**

---

## 3. Service 2: Streamlit Frontend (`refundflow-ui`)

| Setting | Value |
| :--- | :--- |
| **Service Type** | Web Service (Docker) |
| **Plan** | `Free` (512 MB RAM, 0.1 CPU) |
| **Repository** | `https://github.com/varnitkumar4/RefundFlow-AI` |
| **Branch** | `main` |
| **Dockerfile Path** | `./Dockerfile.ui` |
| **Docker Build Context** | `.` |
| **Health-Check Path** | `/_stcore/health` |
| **Startup Command** | Defined in `Dockerfile.ui` (`streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false`) |

### Frontend Environment Variables

- `VIRA_API_BASE_URL=https://<your-api-service>.onrender.com`
- `VIRA_API_TIMEOUT_SECONDS=60` *(accommodates Render Free cold-start wake delay)*
- `VIRA_UI_AUTH_MODE=oidc`
- `VIRA_OIDC_CLIENT_ID=<your-pkce-client-id>`
- `VIRA_OIDC_ISSUER=https://<your-idp-domain>/...`
- `VIRA_OIDC_REDIRECT_URI=https://<your-ui-service>.onrender.com`
- `VIRA_OIDC_END_SESSION_ENDPOINT=https://<your-idp-domain>/.../logout` *(optional)*
- `VIRA_OIDC_SCOPES="openid profile email"`

---

## 4. Step-by-Step Deployment

1. **Provision external free PostgreSQL 16** (e.g., Neon Free) and record `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`.
2. **Configure external HTTPS OIDC provider** with PKCE (`S256`), roles mapped to `OIDC_ROLE_MAP_JSON`, and `customer_id`/`reviewer_id` claims as needed.
3. **Create the API service on Render** (`New +` -> `Web Service` -> connect GitHub repo -> select Docker -> Dockerfile Path `./Dockerfile.api` -> Plan `Free` -> Health Check Path `/health/ready`). Add all Backend Environment Variables (initially leave `CORS_ALLOWED_ORIGINS` blank until UI URL is assigned, or fill after Step 4).
4. **Verify API health:** Wait for `alembic upgrade head` + `/health/ready` (`HTTP 200`, `{"status":"ready","db_ok":true,"chroma_ok":true,...}`).
5. **Create the UI service on Render** (`New +` -> `Web Service` -> connect same repo -> select Docker -> Dockerfile Path `./Dockerfile.ui` -> Plan `Free` -> Health Check Path `/_stcore/health`). Set `VIRA_API_BASE_URL` to your `https://<api>.onrender.com` URL and set OIDC variables.
6. **Finalize callback & host wiring:** Update your OIDC provider's allowed redirect URI to `https://<ui>.onrender.com`, and set `CORS_ALLOWED_ORIGINS=https://<ui>.onrender.com` + `TRUSTED_HOSTS=<api>.onrender.com` on the API service.
7. **Smoke-check from any browser (even with your laptop off):** Open `https://<ui>.onrender.com`, sign in via OIDC PKCE, confirm backend health banner is green, and verify refund execution remains strictly simulated via `MockPaymentGateway`.

---

## 5. Known Free-Tier Limitations & Tradeoffs

- **Cold Starts:** Free instances sleep after 15 minutes idle (~30–60s first-request latency).
- **Single Worker & Mock Embeddings:** `--workers 1` and `RAG_EMBEDDING_PROVIDER=mock` keep RAM safely under 512 MB; semantic embeddings (`sentence-transformers`) exceed Free-tier RAM.
- **Ephemeral Disk & Persistent Evidence Storage:** `/app/chroma_db` re-indexes bundled `data/policies/*.md` on each boot, while customer evidence attachments (`.png`, `.jpg`/`.jpeg`, `.webp`, `.pdf`, max `5 MB` per file and max `5` files per refund via `MAX_EVIDENCE_FILE_BYTES=5242880` and `MAX_EVIDENCE_FILES_PER_REFUND=5`) are persisted in external PostgreSQL `BYTEA` (`evidence_attachments`, Alembic revision `a7b8c9d0e1f2`) with **no** Cloudflare R2, S3, or external object storage required.
- **Migration & Storage Growth Notes:** Deployments must run `alembic upgrade head` (handled by `Dockerfile.api` at startup) so `evidence_attachments` exists before `schema_guard.py` startup checks run. `file_content` (`BYTEA`) is deferred and never selected in listing queries, and uploads enforce per-refund `(refund_id, sha256_hash)` deduplication and a hard 5-file cap (at most 25 MB/refund) to control Neon Free (~0.5 GB) database growth. Evidence uploads never mark `image_contents_verified=True` automatically, and pre-migration evidence files (which were never persisted) are not recoverable.
- **No Built-in Worker Cron/Redis:** Background observability alerts remain logged and persisted in external PostgreSQL.
