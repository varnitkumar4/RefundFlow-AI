# RefundFlow AI (VIRA AI) – Production Deployment, Backup & Disaster Recovery Runbook

> **Policy Notice:** The four Markdown documents in `data/policies/` are fictional demonstration policies created solely for testing and local/educational RAG verification. They are not legal advice or real company policies.

---

## 1. Local Development vs. Production Separation

| Concern | Local Development | Production Deployment |
| :--- | :--- | :--- |
| Environment Flags | `APP_ENV=development`, `DEBUG=true` | `APP_ENV=production`, `DEBUG=false` |
| Authentication | `AUTH_MODE=dev` (`VIRA_DEV_TOKENS_JSON`) | `AUTH_MODE=oidc` (HTTPS `OIDC_JWKS_URL` + `OIDC_ISSUER` + `OIDC_ROLE_MAP_JSON`) |
| Checkpointer Backend | `postgres` (or `memory` in offline unit tests) | `WORKFLOW_CHECKPOINTER_BACKEND=postgres` |
| Rate Limiter | `memory` or `postgres` | `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_BACKEND=postgres` |
| API Docs (`/docs`, `/redoc`) | Enabled | Disabled (`EXPOSE_API_DOCS` must not be `true`) |
| Network Guards | Localhost defaults | Explicit `TRUSTED_HOSTS`, strict `CORS_ALLOWED_ORIGINS` (never `*`) |
| Logging | `LOG_FORMAT=text` | `LOG_FORMAT=json`, `LOG_LEVEL=INFO` |

---

## 2. Production Environment Variables & Secrets Management

Inject all credentials via a runtime secret manager or container environment variables — never commit `.env` or bake secrets into container images:

- **Database:** `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` (non-empty, non-placeholder), `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT`
- **Authentication & Authorization:** `APP_ENV=production`, `AUTH_MODE=oidc`, `OIDC_ISSUER` (`https://...`), `OIDC_AUDIENCE`, `OIDC_JWKS_URL` (`https://...`), `OIDC_ALGORITHMS=RS256,ES256`, `OIDC_ROLE_MAP_JSON`, `VIRA_AUTHORIZED_REVIEWERS`, `VIRA_AUTHORIZED_FINANCE_REVIEWERS`, `VIRA_AUTHORIZED_OPS_USERS`
- **Rate Limiting (Mandatory in Production):** `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_BACKEND=postgres`, `RATE_LIMIT_REQUESTS_PER_MINUTE > 0`
- **External Providers (Mandatory Non-Mock in Production):** `PAYMENT_GATEWAY_PROVIDER=http` or `PAYMENT_GATEWAY_PROVIDER=razorpay` (with `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, `RAZORPAY_WEBHOOK_SECRET`, HTTPS `RAZORPAY_BASE_URL`, `RAZORPAY_TEST_MODE` matching key prefix), `EMAIL_PROVIDER=http` (`https://...` `EMAIL_PROVIDER_BASE_URL`, `EMAIL_PROVIDER_API_KEY`, `EMAIL_FROM_ADDRESS`), plus `LLM_PROVIDER=groq` + `GROQ_API_KEY` when enabling live LLM calls
- **Keycloak OIDC / Streamlit PKCE:** `AUTH_MODE=oidc`, `VIRA_UI_AUTH_MODE=oidc`, `VIRA_OIDC_CLIENT_ID`, `VIRA_OIDC_ISSUER`, `VIRA_OIDC_REDIRECT_URI`, plus FastAPI `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL`, `OIDC_ROLE_CLAIM`, and `OIDC_ROLE_MAP_JSON` (with server-side `VIRA_AUTHORIZED_*` allowlists)
- **Reverse Proxy & Request Guards:** `TRUSTED_HOSTS`, `CORS_ALLOWED_ORIGINS`, `TRUSTED_PROXY_IPS`, `REQUIRE_HTTPS_PROXY=true`, `MAX_REQUEST_BODY_BYTES=8388608`
- **Webhook & Scraping:** `VIRA_WEBHOOK_SECRET` / `VIRA_WEBHOOK_SECRETS` (non-placeholder), `WEBHOOK_REQUIRE_TIMESTAMP=true`, `VIRA_METRICS_TOKEN`
- **Mounted Secrets Integration:** Set `<SETTING>_FILE=/run/secrets/<name>` (e.g., `POSTGRES_PASSWORD_FILE`, `PAYMENT_GATEWAY_API_KEY_FILE`) or mount secret files inside `VIRA_SECRETS_DIR` / `/run/secrets/`. Mounted secret files override `.env` placeholders without embedding secrets into images or Compose files.
- **Workflow & RAG:** `WORKFLOW_CHECKPOINTER_BACKEND=postgres`, `WORKFLOW_CHECKPOINTER_AUTO_SETUP=true`, `CHROMA_PERSIST_DIRECTORY=/app/chroma_db`, `RAG_EMBEDDING_PROVIDER` (`huggingface` or `mock`)

`create_app()` enforces the full `validate_production_deployment_settings()` checklist automatically during production FastAPI startup (`APP_ENV=production`), in addition to the standalone preflight CLI:

```powershell
.\vira_env\Scripts\python.exe scripts\preflight_production.py --check-chroma
```

---

## 2B. HTTPS Reverse Proxy & Production Container Architecture

Production containers run behind the hardened edge TLS proxy ([deploy/nginx/nginx.conf](deploy/nginx/nginx.conf)) using [docker-compose.prod.yml](docker-compose.prod.yml) (which always mounts `./deploy/nginx/nginx.conf`, never `nginx.local.conf`):

- **Ingress (`nginx`):** Terminates TLSv1.2/TLSv1.3 on `:443`, redirects `:80` to HTTPS `301`, enforces `client_max_body_size 8m`, bounded timeouts (`10s` connect / `60s` read), HSTS, and routes `/api`, `/health*`, and `/metrics` to `api:8000` and `/` + WebSockets to `ui:8501`.
- **Network Isolation:** PostgreSQL runs strictly on internal bridge network `vira_internal` with zero host-exposed `5432` port (`ports: !reset []`); `api` and `ui` expose ports only inside `vira_edge`/`vira_internal` rather than directly on host interfaces.
- **Trusted Proxy Headers:** FastAPI ignores `X-Forwarded-For` and `X-Forwarded-Proto` from untrusted peer IPs. Only direct peers inside `TRUSTED_PROXY_IPS` can forward client IPs for rate limiting or satisfy `REQUIRE_HTTPS_PROXY=true`.
- **Container Hardening (`docker-compose.prod.yml`):** Non-root `vira` user, `read_only: true` root filesystems, `noexec,nosuid` `tmpfs` mounts (`/tmp`, `/app/logs`), `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`, `init: true`, CPU/memory resource caps, and `stop_grace_period: 30s` cleanly flushing metrics and closing pools on `SIGTERM`.

---

## 3. Controlled Database Migration Procedure (Alembic)

Migrations are NEVER auto-run silently inside `POST`/`GET` handlers and FastAPI refuses to serve refund traffic if migrations are missing or behind head (`verify_database_schema_compatibility()` checks `alembic_version` and all 14 application tables at startup).

1. Check schema state and drift:
   ```powershell
   .\vira_env\Scripts\python.exe -m alembic current
   .\vira_env\Scripts\python.exe -m alembic check
   ```
2. Apply upgrades as a separate controlled pre-deploy step:
   ```powershell
   .\vira_env\Scripts\python.exe -m alembic upgrade head
   ```
3. In Docker Compose (`docker-compose.yml`), the `migrate` one-shot service runs `alembic upgrade head` after `postgres` reports healthy and before `api` starts (`service_completed_successfully`).
4. Note: LangGraph `PostgresSaver` owns `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations`; `alembic/env.py` explicitly excludes them so Alembic migrations never drop workflow checkpoints.

---

## 4. PostgreSQL Backup Procedure

Backups use PostgreSQL `pg_dump --format=custom --no-owner --no-privileges --clean --if-exists` via host `pg_dump` or `docker exec vira_postgres`, passing `PGPASSWORD` strictly through process environment (never CLI arguments or stdout/logs) and writing timestamped dumps + `.sha256` checksums into `backups/postgres/` (excluded from Git in `.gitignore`):

```powershell
.\vira_env\Scripts\python.exe scripts\backup_postgres.py --retention-days 14
```

What is backed up:
- All application tables (`customers`, `orders`, `payment_transactions`, `refund_requests`, `human_approvals`, `payment_attempts`, `reconciliation_cases`, `audit_logs`, `notifications`)
- Durable orchestration & observability tables (`workflow_threads`, `api_rate_limits`, `ops_metric_aggregates`, `operational_alerts`, `alembic_version`)
- Durable LangGraph checkpointer tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`)

Recommended production storage & retention safeguards:
- Encrypt backups at rest before off-host replication (e.g., KMS-encrypted object storage / S3 SSE-KMS or age/GPG envelope encryption) with configurable retention (default placeholder `14–30` days).
- `prune_expired_backups()` defaults to **`dry_run=True`** and requires both `--confirm-prune` and an authorized non-AI `--actor-id` before deleting expired `.dump`/`.sha256` files. Never delete `postgres_data` Docker volumes during backups.
- **Post-Restore Privacy Replay:** Historical dumps pre-date subsequent DSAR anonymizations. After any disaster recovery restore and before re-opening public traffic, replay post-backup anonymization events recorded in `audit_logs` (`CUSTOMER_PII_ANONYMIZED`) using `anonymize_customer_pii(..., dry_run=False)`.

---

## 5. PostgreSQL Restore Procedure (Isolated Verification First)

Always test restores into a **separate temporary database** first. `scripts/restore_postgres.py` verifies the `.sha256` checksum and **blocks overwriting the active primary `POSTGRES_DB`** unless both `--allow-overwrite-primary` and `--confirm-target` are supplied explicitly:

```powershell
.\vira_env\Scripts\python.exe scripts\restore_postgres.py backups\postgres\<file>.dump --target-db refundflow_dr_verify
```

Post-restore verification automatically checks:
- Exact Alembic revision head match (`alembic_version`)
- Presence of all 14 application tables and LangGraph `checkpoints` table
- Foreign key integrity and `payment_attempts` constraints (`attempt_number BETWEEN 1 AND 3`)

To cut over after outage, provision a fresh PostgreSQL target, restore and verify checksums + schema, point `POSTGRES_HOST`/`POSTGRES_DB` to the restored database (or perform an explicit confirmed restore during maintenance window), run `scripts/preflight_production.py`, then start API workers.

---

## 6. Multi-Worker Startup, Docker & Health Checks

### Docker Compose (Database Only vs. Full Stack)
- Local development PostgreSQL only (preserves `postgres_data` volume):
  ```powershell
  docker compose up -d
  ```
- Full containerized stack (`postgres` -> `migrate` -> non-root `api` `--workers 2` -> `ui`):
  ```powershell
  docker compose --profile app config
  docker compose --profile app up -d --build
  ```

### Multi-Worker Uvicorn Process
```powershell
.\vira_env\Scripts\python.exe -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --workers 2
```
Workers share PostgreSQL 16 state (`PostgresSaver`, `PostgresWorkflowThreadStore`, `PostgresRateLimiter`, `OpsMetricAggregate`, `OperationalAlertRecord`), validate schema head before becoming ready, flush buffered metrics with bounded timeout on `SIGTERM`, and close connection pools cleanly.

### Health & Monitoring Endpoints
- `GET /health/live`: process liveness (zero external DB dependencies, rate-limit exempt).
- `GET /health/ready`: checks PostgreSQL (`SELECT 1`), `PostgresSaver` pool, `workflow_threads`, `api_rate_limits`, ChromaDB policy collection, and authenticator config (`503` if degraded).
- `GET /metrics`: Prometheus `0.0.4` text format protected by `VIRA_METRICS_TOKEN` or authorized `admin` caller.

---

## 7. ChromaDB Persistence & Policy Vector Store Recovery

- Persisted at `CHROMA_PERSIST_DIRECTORY` (local `./chroma_db` or Docker volume `chroma_data:/app/chroma_db`).
- Repeated worker startups acquire a PostgreSQL advisory lock and upsert deterministically by chunk ID (`0` duplicate chunks).
- If ChromaDB is missing or corrupted:
  1. Runtime retrieval and `/health/ready` fail safely without fabricating policy compliance (`503` readiness, `manual_review_required` in RAG agent).
  2. Quarantine the corrupt directory and rebuild cleanly from `data/policies/`:
     ```powershell
     .\vira_env\Scripts\python.exe scripts\rebuild_chroma_policies.py --rebuild-clean
     ```

---

## 8. External Scheduler Requirements (Alerts & Rate-Limit Cleanup)

FastAPI intentionally contains **no internal cron daemon** so multi-worker pods do not race blindly. Schedule these protected idempotent endpoints externally (cron / systemd timer / Kubernetes CronJob) with an authorized `admin` token:

1. **Outbox Alert Delivery Recovery** (every 1–5 minutes):
   - `POST /api/v1/ops/alerts/recover?limit=25`
   - Safely leases `pending` or expired-lease `delivering` alerts across workers via `FOR UPDATE SKIP LOCKED`, bounded at `max_delivery_attempts=5`.
2. **Rate-Limit Table Maintenance** (hourly or daily):
   - `POST /api/v1/ops/maintenance/rate-limits/cleanup?retention_seconds=3600&batch_size=500`
   - Prunes expired fixed windows in bounded batches under PostgreSQL `pg_try_advisory_lock`.

---

## 8B. Deployment Rollback Procedure

To roll back cleanly to a previous application image without corrupting data:
1. Drain ingress at `nginx` or stop `ui`/`api` (`docker compose -f docker-compose.yml -f docker-compose.prod.yml stop ui api`) so in-flight metric flushes complete (`SIGTERM` -> `stop_grace_period: 30s`).
2. Verify Alembic compatibility before reverting: if the failed deploy added an incompatible schema migration, roll back the database first via `alembic downgrade <target_rev>` or restore from the pre-deploy `pg_dump` backup (`scripts/restore_postgres.py`). Because `postgres_data` and `chroma_data` are external persistent volumes, image rollbacks preserve active refund records and checkpoints.
3. Redeploy the previous image tag, run `scripts/preflight_production.py --check-chroma`, start `api` + `ui`, and verify `GET /health/ready` returns `200` (`status="ready"`).

---

## 9. Disaster Recovery Targets & Limitations

- **Configurable Operational Targets (Non-Guarantees):** Configure scheduled `backup_postgres.py` + off-host replication frequency and tested restore playbooks against organization-approved RPO and RTO targets (e.g., `RPO <= backup interval` / `RPO_TARGET_MINUTES`, `RTO <= provision + restore + preflight time` / `RTO_TARGET_MINUTES`). Actual achieved RPO/RTO depend on selected hosting, dump size, and network throughput.
- **RPO (PostgreSQL):** Data committed after the most recent off-host replicated snapshot is lost upon unrecoverable storage loss unless continuous WAL archiving is also enabled by infrastructure operations.
- **Sub-Request Metrics Crash Window:** Metrics accumulated mid-request before HTTP completion / threshold flush (`25` events) can be lost on abrupt `SIGKILL` or power loss.
- **Alert Delivery Semantics:** PostgreSQL outbox guarantees **at-least-once** delivery for deliverable alerts while DB is reachable (bounded retries); during DB outages, alerts fall back safely to local logging and are not automatically backfilled.

Related runbooks:
- [docs/operations_runbook.md](operations_runbook.md)
- [docs/security.md](security.md)
- [docs/privacy_and_retention.md](privacy_and_retention.md)
- [docs/troubleshooting.md](troubleshooting.md)
- [docs/release_checklist.md](release_checklist.md)

---

## 10. Streamlit Community Cloud Deployment Assessment

**Can the full VIRA AI architecture run solely on Streamlit Community Cloud? No.**

| Component | Runnable on Streamlit Community Cloud? | Architectural Reason & Hosting Requirement |
| :--- | :--- | :--- |
| **Streamlit UI (`app.py`, `src/ui/*`)** | **Yes** | Stateless HTTP client calling FastAPI via `VIRA_API_BASE_URL` (`HTTPS`). |
| **FastAPI Backend (`--workers 2`, `/api/v1/*`, webhooks)** | **No** | Streamlit Cloud executes only a single Streamlit Python app process and cannot host separate multi-worker Uvicorn API/webhook processes or custom API auth/metrics ports. Host on Railway, Render, ECS, Cloud Run, or a VM. |
| **PostgreSQL 16 + LangGraph `PostgresSaver`** | **No** | Requires managed external PostgreSQL 16 (e.g., RDS, Neon, Supabase, Cloud SQL) with TLS and persistent storage; SQLite/local storage on Streamlit Cloud is ephemeral. |
| **ChromaDB (`./chroma_db`)** | **Partial / Not Recommended Locally** | Streamlit Cloud's container filesystem resets on redeploys/sleep. Co-locate `./chroma_db` with persistent block storage on the **FastAPI host** (or use external Chroma/managed vector service). |
| **Auth & Connectivity** | Config Required | Configure `VIRA_API_BASE_URL` pointing to HTTPS FastAPI, enable strict `CORS_ALLOWED_ORIGINS` + `TRUSTED_HOSTS`, keep `AUTH_MODE=oidc`, and supply secrets via Streamlit Secrets / API secret manager. |
