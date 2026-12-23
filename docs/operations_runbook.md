# RefundFlow AI (VIRA AI) – Day-to-Day Operations Runbook

> Reference this runbook alongside [deployment_and_recovery.md](deployment_and_recovery.md) and [troubleshooting.md](troubleshooting.md). Never pass credentials directly in CLI flags or log outputs.

---

## 1. Starting and Stopping Services

### Local Development PostgreSQL + Services
```powershell
# Start local PostgreSQL container (preserves postgres_data volume)
docker compose up -d

# Start multi-worker FastAPI & Streamlit locally
.\vira_env\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --workers 2
.\vira_env\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

### Containerized Production/Staging Stack (`docker-compose.prod.yml`)
```powershell
# Validate effective Compose configuration
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile app config -q

# Run preflight checks before launching workers
.\vira_env\Scripts\python.exe scripts\preflight_production.py --check-chroma

# Build & start controlled stack (postgres -> migrate -> api -> ui -> nginx)
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile app up -d --build

# Graceful stop (STOPSIGNAL SIGTERM flushes buffered metrics and closes DB pools cleanly; preserves volumes)
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile app stop
```
**Never run `docker compose down -v`** in staging/production—that destroys `postgres_data` and `chroma_data`.

---

## 2. Health, Readiness & Metrics Verification

| Endpoint | Auth | Expected Healthy Output |
| :--- | :--- | :--- |
| `GET /health/live` | None (rate-limit exempt) | `200 {"status": "alive", ...}` |
| `GET /health/ready` | None | `200 {"status": "ready", "db_ok": true, "checkpointer_ok": true, "thread_store_ok": true, "chroma_ok": true, "auth_ok": true, "rate_limiter_ok": true}` |
| `GET /metrics` | `X-Metrics-Token` or `admin` Bearer | Prometheus `0.0.4` text metrics (`vira_http_*`, `vira_external_provider_*`, `vira_db_pool_connections`, etc.) |
| `GET /api/v1/ops/summary` | `admin` Bearer + `VIRA_AUTHORIZED_OPS_USERS` | Aggregate counts, failed agent rates, open alerts (`0` PII) |

---

## 3. Controlled Database Migrations (Alembic)

```powershell
# Inspect current version and detect model drift
.\vira_env\Scripts\python.exe -m alembic current
.\vira_env\Scripts\python.exe -m alembic check

# Apply pending migrations before starting new API containers
.\vira_env\Scripts\python.exe -m alembic upgrade head
```

---

## 4. Backup, Checksum Verification & Isolated Restore

```powershell
# 1. Create custom-format PostgreSQL dump + .sha256 manifest (pruning stays dry-run by default)
.\vira_env\Scripts\python.exe scripts\backup_postgres.py --retention-days 14

# 2. Optional authorized expiration pruning (requires non-AI operator in VIRA_AUTHORIZED_OPS_USERS)
.\vira_env\Scripts\python.exe scripts\backup_postgres.py --retention-days 14 --confirm-prune --actor-id ops_admin

# 3. Restore and verify schema/constraints into an isolated temporary DB first
.\vira_env\Scripts\python.exe scripts\restore_postgres.py backups\postgres\<dump-file>.dump --target-db refundflow_dr_verify
```
After any primary disaster recovery restore, **replay post-backup `CUSTOMER_PII_ANONYMIZED` entries from `audit_logs`** before re-opening public traffic (see [privacy_and_retention.md](privacy_and_retention.md)).

---

## 5. External Scheduler Maintenance Jobs

Run these idempotent maintenance endpoints from cron, systemd timers, or Kubernetes CronJobs with an authorized `admin` identity (`VIRA_AUTHORIZED_OPS_USERS`):

1. **Outbox Alert Delivery Recovery (every 1–5 minutes):**
   - `POST /api/v1/ops/alerts/recover?limit=25`
   - Claims `pending` or expired-lease alerts via `FOR UPDATE SKIP LOCKED` up to `max_delivery_attempts=5`.
2. **Rate-Limit Table Cleanup (hourly or daily):**
   - `POST /api/v1/ops/maintenance/rate-limits/cleanup?retention_seconds=3600&batch_size=500`
   - Deletes expired fixed windows in bounded batches under PostgreSQL advisory lock.
3. **PostgreSQL Scheduled Backup (per approved RPO cadence):**
   - Execute `scripts/backup_postgres.py` + replicate encrypted `.dump` + `.sha256` files off-host.
4. **Approved Privacy Retention Pruning (only after `legal_policy_approved=True`):**
   - Authorized DSAR calls to `anonymize_customer_pii()` and scheduled calls to `cleanup_terminal_workflow_checkpoints()` / `cleanup_expired_operational_alerts()`.

---

## 6. Operational Incident & Workflow Reconciliation Procedures

- **Unknown / Failed Payment Attempts:** Inspect `GET /api/v1/ops/alerts` for `PAYMENT_OUTCOME_UNKNOWN`, `PAYMENT_ATTEMPTS_EXHAUSTED`, or `MANUAL_RECONCILIATION_ESCALATED`. Finance reviewers must claim/assign the case in the Reconciliation Dashboard, call the gateway lookup API/console independently, record the verified outcome (`payment_succeeded` / `payment_failed` / `unknown`), escalate if unresolved, and resolve cleanly (`service_reentry` supported even after workflow `END`). Never bypass manual reconciliation to force a 4th automated retry.
- **Repeated External Provider Failures:** Inspect `vira_external_provider_calls_total{provider=...,outcome=...}` in `/metrics` and `GET /api/v1/ops/alerts`. Refunds experiencing gateway outages automatically route to `manual_reconciliation` without double-charging.

---

## 7. Application Rollback Procedure

1. Stop edge/app traffic gracefully (`docker compose -f docker-compose.yml -f docker-compose.prod.yml stop nginx ui api`) so workers flush pending metrics cleanly on `SIGTERM`.
2. If an upgrade introduced an incompatible Alembic migration, run `alembic downgrade <prior_rev>` or perform an audited restore from the pre-deploy backup (`scripts/restore_postgres.py`) before launching older code.
3. Redeploy the previous tagged image (`api` / `ui`), run `scripts/preflight_production.py --check-chroma`, start services, and confirm `/health/ready` returns `200` (`status="ready"`). Persistent volumes (`postgres_data`, `chroma_data`) preserve workflow checkpoints and policy vectors across rollbacks.
