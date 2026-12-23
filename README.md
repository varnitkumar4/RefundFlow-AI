# VIRA AI – RefundFlow AI

VIRA AI (Varnit Intelligent Refund Agent) is an AI-powered refund management and resolution system built with LangGraph, FastAPI, Streamlit, PostgreSQL 16, SQLAlchemy, and ChromaDB.

## Tech Stack

- Python 3.11.9
- FastAPI & Uvicorn
- Streamlit
- LangGraph & LangChain
- Groq LLM (optional adapter; offline deterministic mock supported)
- PostgreSQL 16 & SQLAlchemy + Alembic
- ChromaDB & Hugging Face / Mock Embeddings

## Key Capabilities

- Authenticated refund submission and HMAC-SHA256 webhook ingestion with idempotency protection
- Order existence, customer ownership, payment status, and amount verification
- Five parallel LangGraph analysis agents (Policy RAG, Fraud Detection, Sentiment Analysis, Duplicate Detection, Evidence Verification)
- Mandatory Human-in-the-Loop (HITL) approval queue, claim, and decision resume (`approved` / `rejected` / `need_evidence`)
- Evidence collection pause/resume (`image_contents_verified=False` unless verified by a human)
- Mock payment execution with strict 3-attempt cap (`attempt_number BETWEEN 1 AND 3`)
- Manual reconciliation & finance escalation with post-workflow service-level re-entry
- Customer notifications and append-only audit trail
- Role-separated Streamlit console for Customer, Human Reviewer, and Finance Reviewer workflows

---

## Local Development Setup

### 1. Start PostgreSQL (Docker Desktop)

```powershell
docker compose up -d
```

Ensure `.env` is configured from `.env.example` (never commit `.env`). Run Alembic migrations if initializing a fresh database:

```powershell
.\vira_env\Scripts\python.exe -m alembic upgrade head
```

### 2. Environment Variables

| Variable | Purpose | Default / Example |
| :--- | :--- | :--- |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT` | PostgreSQL 16 connection | `localhost:5432` |
| `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT` | SQLAlchemy engine connection pool limits | `5`, `10`, `30` |
| `WORKFLOW_CHECKPOINTER_BACKEND` | LangGraph checkpointer backend (`postgres` or `memory`) | `postgres` |
| `WORKFLOW_CHECKPOINTER_AUTO_SETUP` | Run `PostgresSaver.setup()` on FastAPI startup | `true` |
| `WORKFLOW_CHECKPOINTER_POOL_MIN_SIZE`, `WORKFLOW_CHECKPOINTER_POOL_MAX_SIZE`, `WORKFLOW_CHECKPOINTER_POOL_TIMEOUT` | `psycopg_pool.ConnectionPool` settings for `PostgresSaver` | `1`, `10`, `30.0` |
| `CHROMA_PERSIST_DIRECTORY`, `CHROMA_POLICY_COLLECTION` | ChromaDB vector store path & collection | `./chroma_db`, `refund_policies` |
| `RAG_EMBEDDING_PROVIDER` | Embedding backend (`mock` or `huggingface`) | `mock` |
| `GROQ_API_KEY` | Optional Groq API credential (not required for tests/mock mode) | `""` |
| `VIRA_DEV_TOKENS_JSON` | **DEV-ONLY** JSON map of Bearer token -> caller metadata | empty (fail-closed `401`) |
| `AUTH_MODE` | Authentication provider mode (`dev` or `oidc`) | `dev` (`oidc` required in `production`) |
| `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL`, `OIDC_ALGORITHMS` | OIDC JWT issuer, audience, JWKS URI, permitted asymmetric algorithms | unset / `RS256,ES256` |
| `OIDC_ROLE_CLAIM`, `OIDC_CUSTOMER_ID_CLAIM`, `OIDC_REVIEWER_ID_CLAIM`, `OIDC_ROLE_MAP_JSON` | Explicit server-side claim-to-role & ID mapping | `roles`, `customer_id`, `reviewer_id` |
| `VIRA_AUTHORIZED_REVIEWERS` | Comma-separated allowlist of human reviewer IDs | empty (fail-closed `403`) |
| `VIRA_AUTHORIZED_FINANCE_REVIEWERS` | Comma-separated allowlist of finance reviewer IDs | empty (fail-closed `403`) |
| `VIRA_WEBHOOK_SECRET`, `VIRA_WEBHOOK_SECRETS` | Active HMAC-SHA256 webhook secrets (supports rotation) | empty (fail-closed `503`) |
| `WEBHOOK_REPLAY_WINDOW_SECONDS`, `WEBHOOK_REQUIRE_TIMESTAMP` | Replay timestamp tolerance & strict `X-Webhook-Timestamp` toggle | `300`, `false` |
| `CORS_ALLOWED_ORIGINS`, `TRUSTED_HOSTS`, `EXPOSE_API_DOCS` | API hardening controls (wildcard `*` rejected in prod) | unset (docs off in prod/oidc) |
| `RATE_LIMIT_ENABLED`, `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_BACKEND` | Shared PostgreSQL or memory fixed-window rate limiting | `false`, `60`, `memory` |
| `VIRA_MOCK_GATEWAY_MODE` | Optional dev mock gateway mode (`success`, `failure`, `unknown`, `pending`, `exception`) | unset |
| `VIRA_MOCK_EMAIL_MODE` | Optional dev mock email mode (`success`, `failure`, `unknown`, `exception`) | unset |
| `PAYMENT_GATEWAY_PROVIDER`, `PAYMENT_GATEWAY_BASE_URL`, `PAYMENT_GATEWAY_API_KEY`, `PAYMENT_GATEWAY_TIMEOUT_SECONDS` | Payment gateway adapter (`mock` in dev; mandatory HTTPS `http` in prod) | `mock`, `15.0` |
| `EMAIL_PROVIDER`, `EMAIL_PROVIDER_BASE_URL`, `EMAIL_PROVIDER_API_KEY`, `EMAIL_FROM_ADDRESS` | Email delivery adapter (`mock` in dev; mandatory HTTPS `http` in prod) | `mock` |
| `LLM_PROVIDER`, `LLM_MODEL_NAME`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | LLM provider selection & bounded retry/timeout policy (`mock` or `groq`) | `mock`, `30.0`, `2` |
| `TRUSTED_PROXY_IPS`, `REQUIRE_HTTPS_PROXY`, `MAX_REQUEST_BODY_BYTES`, `VIRA_SECRETS_DIR` | Reverse-proxy trust CIDRs, HTTPS proto enforcement, max payload limit, mounted secret dir | `""`, `false`, `8388608` |
| `VIRA_API_BASE_URL` | FastAPI base URL used by Streamlit | `http://127.0.0.1:8000` |
| `VIRA_API_TIMEOUT_SECONDS` | Streamlit HTTP request timeout | `30` |

### 3. Development Authentication Setup (DEV/TEST ONLY)

Configure `VIRA_DEV_TOKENS_JSON`, `VIRA_AUTHORIZED_REVIEWERS`, and `VIRA_AUTHORIZED_FINANCE_REVIEWERS` in your local PowerShell session before starting FastAPI. Replace `<token>` placeholders with locally generated values (never commit real tokens):

```powershell
$env:VIRA_DEV_TOKENS_JSON = '{"<customer-token>":{"caller_id":"cust-demo","role":"customer","customer_id":1},"<reviewer-token>":{"caller_id":"rev-alice","role":"human_reviewer","reviewer_id":"alice_reviewer"},"<finance-token>":{"caller_id":"fin-alice","role":"finance_reviewer","reviewer_id":"fin_alice"},"<ops-token>":{"caller_id":"ops-admin","role":"admin"}}'
$env:VIRA_AUTHORIZED_REVIEWERS = "alice_reviewer"
$env:VIRA_AUTHORIZED_FINANCE_REVIEWERS = "fin_alice"
$env:VIRA_AUTHORIZED_OPS_USERS = "ops-admin"
$env:VIRA_METRICS_TOKEN = "<metrics-scrape-token>"
$env:LOG_FORMAT = "json"
$env:VIRA_MOCK_GATEWAY_MODE = "success"
$env:VIRA_MOCK_EMAIL_MODE = "success"
```

### 4. Start FastAPI Backend (Single or Multi-Worker)

Single worker (local development):

```powershell
.\vira_env\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Multi-worker (`--workers 2`): each worker reconstructs its own SQLAlchemy session pool, `PostgresSaver` `psycopg_pool`, `PostgresWorkflowThreadStore`, `DevTokenAuthenticator`, reviewer/finance authorizers, and mock providers during FastAPI lifespan startup, coordinating workflow thread resumes, idempotency, and initial ChromaDB indexing through PostgreSQL.

### 5. Start Streamlit Frontend

In a separate terminal:

```powershell
.\vira_env\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

---

## Role-Based Dashboard Usage

1. **Customer Portal (`role="customer"`)**
   - Submit refund requests with `order_id`, `transaction_id`, `refund_amount`, `refund_reason`, and idempotency key.
   - Track refund status, human-review/reconciliation state, attempts count, and notifications.
   - Upload supporting evidence files (`.png`, `.jpg`, `.jpeg`, `.webp`, `.pdf`, <= 5 MB) for `awaiting_evidence` refunds (`image_contents_verified` remains `False` until human verification).
2. **Human Reviewer Dashboard (`role="human_reviewer"`)**
   - Filter and view accessible pending/claimed queue items with structured policy citations, risk signals, and evidence status.
   - Claim a queued item (`human_review_queue` -> reviewer ID) before submitting `approved`, `rejected`, or `need_evidence`.
   - Final decisions require confirmation and trigger workflow resume on the backend; payment execution cannot be triggered from the UI.
3. **Finance & Reconciliation Dashboard (`role="finance_reviewer"`)**
   - Filter reconciliation cases, inspect gateway references, payment attempt history, and audit trails.
   - Assign cases, append investigation notes, verify gateway outcomes (`payment_succeeded` / `payment_failed` / `unknown`), escalate idempotently, and resolve cases.
   - Supports both paused checkpoint resume (`workflow_resume`) and post-`END` escalated follow-up (`service_reentry`).
4. **Operations Dashboard (`role="admin"`)**
   - Strictly aggregate-only operational view (`GET /api/v1/ops/summary`) protected by `admin` role + `VIRA_AUTHORIZED_OPS_USERS` fail-closed allowlist (zero customer PII, emails, tokens, or refund payloads).
   - Inspect subsystem readiness (`db_ok`, `checkpointer_ok`, `thread_store_ok`, `chroma_ok`, `rate_limiter_ok`), SQLAlchemy & `psycopg_pool` connection counts, AI agent failure rates, recent operational alerts, and bounded rate-limit cleanup (`POST /api/v1/ops/maintenance/rate-limits/cleanup`).

---

## Production Observability & Operational Reliability

- **Structured Logging & Correlation:** `src/utils/logger.py` supports `LOG_FORMAT=json|text` and `LOG_LEVEL`, binds per-request `request_id` (`X-Request-ID` header validated or generated) and `thread_id`/`refund_id` via `contextvars` (isolated across concurrent requests/threads), and redacts DB/DSN credentials, bearer JWTs, API keys, webhook secrets, and email addresses across formatted logs and sanitized exception messages.
- **Health, Liveness & Readiness Probes:**
  - `GET /health`: backward-compatible summary probe.
  - `GET /health/live`: lightweight process liveness probe (exempt from rate limiting, zero external DB dependencies).
  - `GET /health/ready`: verifies PostgreSQL connectivity, `PostgresSaver` checkpointer health, `workflow_threads` accessibility, ChromaDB readiness, authenticator configuration, shared rate-limiter health (reusing the request DB session), and SQLAlchemy/`psycopg_pool` pool statistics (returns sanitized HTTP `503` if degraded).
- **Cross-Worker Metrics & Protected Ops Endpoints:**
  - `GET /metrics`: Prometheus `0.0.4` text exposition backed by `MetricsRegistry` + PostgreSQL `ops_metric_aggregates` in multi-worker PostgreSQL mode (serialized `_flush_lock` deterministic atomic delta upserts with zero double-counting, re-queue on DB failure without discarding pending deltas, bounded threshold/request-end/workflow-end/shutdown flush, TTL-filtered per-worker pool gauges, and local-memory fallback). Strictly enforces `FORBIDDEN_METRIC_LABELS` and requires `VIRA_METRICS_TOKEN` (`Authorization: Bearer` or `X-Metrics-Token`) or an authorized `admin` caller. Unavoidable crash window: metrics incremented mid-request before request completion/threshold flush remain in worker memory until flushed and can be lost on sudden `SIGKILL`/power loss.
  - `GET /api/v1/ops/summary`, `GET /api/v1/ops/alerts`, `POST /api/v1/ops/alerts/recover`, and `POST /api/v1/ops/maintenance/rate-limits/cleanup`: restricted exclusively to callers with `role="admin"` (via explicitly configured `OIDC_ROLE_MAP_JSON` in OIDC mode or dev tokens in dev/test mode) **and** listed in `VIRA_AUTHORIZED_OPS_USERS` (fails closed when unset; `admin` never inherits human-review or finance-review permissions). Rate-limit cleanup prunes expired fixed windows in bounded batches (`RATE_LIMIT_RETENTION_SECONDS`, `RATE_LIMIT_CLEANUP_BATCH_SIZE`) via PostgreSQL connection-pinned `pg_try_advisory_lock` and requires an authorized operator or external scheduler.
- **Outbox Alert Delivery & Failure Isolation:** `OperationalAlertManager` separates deduplication (`UNIQUE(dedup_key)` updating `occurrence_count`/`last_seen_at`) from outbox delivery (`pending` -> `delivering` row lease via `FOR UPDATE SKIP LOCKED` -> `delivered` or bounded retry up to `max_delivery_attempts` -> `failed_permanent`) across all eight categories (`PAYMENT_OUTCOME_UNKNOWN`, `PAYMENT_ATTEMPTS_EXHAUSTED`, `MANUAL_RECONCILIATION_ESCALATED`, `RECONCILIATION_CASE_OVERDUE`, `REPEATED_GATEWAY_FAILURES`, `WORKFLOW_CHECKPOINT_UNAVAILABLE`, `DATABASE_UNAVAILABLE`, `NOTIFICATION_DELIVERY_FAILED`). Guarantees **at-least-once** delivery for deliverable alerts while PostgreSQL is available, with safe local-logging fallback during DB outages so observability failures never interrupt refund workflows or HITL/payment safety gates.

---

## Running Tests

```powershell
.\vira_env\Scripts\python.exe -m pytest tests/unit -v
.\vira_env\Scripts\python.exe -m pytest tests/integration -v
.\vira_env\Scripts\python.exe -m pytest -v
```

---

## Documentation & Operational Handover

- [docs/architecture.md](docs/architecture.md) — End-to-end Stages 1–9 LangGraph, FastAPI, RAG, and financial safety architecture
- [docs/security.md](docs/security.md) — OIDC/JWKS, RBAC, webhooks, proxy trust, mounted secrets, and PII controls
- [docs/privacy_and_retention.md](docs/privacy_and_retention.md) — Field-level PII inventory, anonymization hardening, and retention enforcement matrix
- [docs/deployment_and_recovery.md](docs/deployment_and_recovery.md) — Docker Compose, Nginx TLS reverse proxy, PostgreSQL backups, isolated restore, and DR
- [docs/operations_runbook.md](docs/operations_runbook.md) — Day-to-day startup/shutdown, migrations, alert recovery, rate-limit cleanup, reconciliation, and rollback
- [docs/troubleshooting.md](docs/troubleshooting.md) — Failure triage for PostgreSQL, ChromaDB, Alembic, OIDC, proxy, and external adapters
- [docs/release_checklist.md](docs/release_checklist.md) — External credentials, legal gates, preflight checks, and release sign-off checklist

### Browser E2E Suite

```powershell
.\vira_env\Scripts\python.exe -m pytest tests/e2e_browser -v
```

---

## Known Limitations & Security Notes

- **Durable Persistence & Multi-Worker Runtime Safety:** LangGraph workflow checkpoints (`PostgresSaver` via `psycopg_pool`) and thread metadata (`workflow_threads` via `PostgresWorkflowThreadStore`) persist in PostgreSQL 16 across application restarts and multiple Uvicorn workers (`WORKFLOW_CHECKPOINTER_BACKEND=postgres`). Every worker independently reconstructs trusted runtime dependencies (session factory, authenticator, separate human-reviewer vs. finance-reviewer authorizers, webhook secret, mock gateway, and mock email provider) from server-side configuration during FastAPI lifespan startup, and binds per-invocation runtime context via `contextvars` so concurrent async/sync requests never leak context across callers.
- **Database & Multi-Worker Coordination:** Concurrent refund submissions coordinate via `workflow_threads.idempotency_key` reservations plus `PaymentTransaction` `FOR UPDATE` row locking; concurrent resumes on the same workflow thread serialize across workers via PostgreSQL connection-pinned `pg_advisory_lock` + post-lock DB state re-validation; initial `./chroma_db` policy indexing is similarly serialized at worker startup. Startup or payment approval fails closed if required PostgreSQL connectivity, authorizers, tokens, or gateway configuration are missing.
- **Isolated Unit Tests:** Offline unit tests inject `MemorySaver` (`WORKFLOW_CHECKPOINTER_BACKEND=memory` or `checkpointer_backend="memory"`) and in-memory `WorkflowThreadStore` without requiring PostgreSQL.
- **Authentication & API Hardening:** `AUTH_MODE=oidc` verifies asymmetric OIDC/OAuth2 JWTs (`RS256`/`ES256` via `PyJWT[crypto]`) against cached/rotating JWKS keys (`iss`, `aud`, `exp`, `nbf`, `sub`) with strict server-side role mapping (`OIDC_ROLE_MAP_JSON`) and fail-closed missing-config behavior. `DevTokenAuthenticator` (`VIRA_DEV_TOKENS_JSON`) is restricted exclusively to `development`/`test` modes and is rejected in `APP_ENV=production`. Swagger/OpenAPI docs default off in `production`/`oidc`, wildcard CORS (`*`) is disallowed, `TrustedHostMiddleware` is enforced when `TRUSTED_HOSTS` is configured, webhook HMAC supports secret rotation + `X-Webhook-Timestamp` replay windows, and `PostgresRateLimiter` provides multi-worker shared fixed-window rate limiting (Redis may be swapped in behind `RateLimiterProtocol` for ultra-high QPS).
- **Mock Payment & Notification Providers & Shared ChromaDB:** Only deterministic mock providers (`VIRA_MOCK_GATEWAY_MODE`, `VIRA_MOCK_EMAIL_MODE`) are integrated in the current milestone (no real payment processor or email provider), and `--workers 2` shares a local `./chroma_db` directory for policy RAG reads (external vector service recommended for multi-host horizontal scaling).
