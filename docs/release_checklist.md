# RefundFlow AI (VIRA AI) – Staging & Production Release Checklist

Use this checklist before promoting a build to staging or controlled production. **Never document or commit live credentials in this checklist.**

---

## 1. Required External Credentials & Secret Inputs (Operator Provisioned)

Supply every production credential via mounted secret files (`*_FILE` / `VIRA_SECRETS_DIR` -> `/run/secrets`) or an external runtime secret manager:

| Component | Required Environment Keys | Notes / Gate |
| :--- | :--- | :--- |
| **PostgreSQL 16** | `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT` | Non-empty, non-placeholder password; internal network only in prod |
| **OIDC Identity Provider** | `AUTH_MODE=oidc`, `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL`, `OIDC_ALGORITHMS`, `OIDC_ROLE_MAP_JSON` | HTTPS JWKS & issuer only; asymmetric algorithms (`RS256,ES256`) |
| **Rate Limiting & Checkpointer** | `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_BACKEND=postgres`, `RATE_LIMIT_REQUESTS_PER_MINUTE > 0`, `WORKFLOW_CHECKPOINTER_BACKEND=postgres` | Enforced at `create_app()` startup and preflight |
| **Role Allowlists & Webhooks** | `VIRA_AUTHORIZED_REVIEWERS`, `VIRA_AUTHORIZED_FINANCE_REVIEWERS`, `VIRA_AUTHORIZED_OPS_USERS`, `VIRA_WEBHOOK_SECRET` (or `VIRA_WEBHOOK_SECRETS`), `WEBHOOK_REQUIRE_TIMESTAMP=true` | Non-placeholder webhook secrets required at startup |
| **Payment Gateway (HTTP / Razorpay)** | `PAYMENT_GATEWAY_PROVIDER=http` or `razorpay`, `PAYMENT_GATEWAY_*` or `RAZORPAY_KEY_ID` / `RAZORPAY_KEY_SECRET` / `RAZORPAY_WEBHOOK_SECRET` | HTTPS URL; live mode forbidden in dev/test; `VIRA_MOCK_GATEWAY_MODE` unset |
| **Email Provider (HTTP)** | `EMAIL_PROVIDER=http`, `EMAIL_PROVIDER_BASE_URL`, `EMAIL_PROVIDER_API_KEY`, `EMAIL_FROM_ADDRESS` | HTTPS URL + valid sender; `VIRA_MOCK_EMAIL_MODE` unset |
| **LLM & Embeddings** | `LLM_PROVIDER` (`groq` or `mock`), `GROQ_API_KEY`, `RAG_EMBEDDING_PROVIDER` (`huggingface` or `mock`), local HF weights if enabled | Valid key required when `LLM_PROVIDER=groq` |
| **Metrics & Optional Tracing** | `VIRA_METRICS_TOKEN`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | `LANGSMITH_API_KEY` required if `LANGSMITH_TRACING=true` |
| **TLS & Reverse Proxy** | Valid TLS certificate + private key mounted for Nginx, `TRUSTED_HOSTS`, `CORS_ALLOWED_ORIGINS`, `TRUSTED_PROXY_IPS`, `REQUIRE_HTTPS_PROXY=true` | No `*` wildcards; `docker-compose.prod.yml` mounts `deploy/nginx/nginx.conf` |

---

## 2. Legal, Privacy & DR Dependencies (Required Before Production Go-Live)

- [ ] **Company Legal Approval on Data Retention:** Approve retention windows and `free_text_anonymization_mode` before enabling `RetentionPolicyConfig(legal_policy_approved=True)`. (`legal_policy_approved=False` remains the fail-safe code default.)
- [ ] **Approved RPO / RTO Targets:** Configure backup cadence (`scripts/backup_postgres.py`) and off-host encrypted object storage matching signed organizational RPO/RTO targets.
- [ ] **Post-Restore Privacy Replay Drill:** Verify operations team can replay post-backup `CUSTOMER_PII_ANONYMIZED` audit logs after any emergency DB restore before restoring public ingress.

---

## 3. Staging / Pre-Release Verification Gates

- [ ] **Automated Test Suite:**
  - `.\vira_env\Scripts\python.exe -m pytest tests/unit -v` -> all passing
  - `.\vira_env\Scripts\python.exe -m pytest tests/integration -v` -> all passing
  - `.\vira_env\Scripts\python.exe -m pytest tests/e2e_browser -v` -> all passing
  - `.\vira_env\Scripts\python.exe -m pytest -v` -> 0 failed, 0 skipped
- [ ] **Container & Compose Validation:**
  - `docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile app config -q` succeeds
  - `docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile app build api ui migrate` succeeds
  - Persistent volumes (`postgres_data`, `chroma_data`) preserved across upgrades
- [ ] **Database & Preflight Validation:**
  - Pre-deploy backup captured via `scripts/backup_postgres.py` + SHA-256 verified
  - `alembic upgrade head` applied cleanly
  - `python scripts/preflight_production.py --check-chroma` exits `0`
- [ ] **Post-Start Smoke Checks:**
  - `GET /health/live` -> `200`
  - `GET /health/ready` -> `200` (`status="ready"`)
  - `/docs` and `/openapi.json` return `404` in production mode
  - Unauthenticated requests return `401`; cross-role requests return `403`
  - External scheduler jobs active for `/api/v1/ops/alerts/recover`, `/api/v1/ops/maintenance/rate-limits/cleanup`, and scheduled backups
- [ ] **Rollback Readiness:** Prior working container image tag available and rollback procedure in [operations_runbook.md](operations_runbook.md) verified.
