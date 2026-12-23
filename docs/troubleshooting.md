# RefundFlow AI (VIRA AI) – Troubleshooting Guide

> Use sanitized logs (`X-Request-ID` / `thread_id`) when diagnosing issues. Never paste raw `.env` values, JWTs, API keys, or DB passwords into tickets.

---

## 1. PostgreSQL Unavailable (`503 DATABASE_UNAVAILABLE` / `/health/ready` `db_ok: false`)
- **Symptoms:** `GET /health/ready` returns `503` (`"db_ok": false`); API mutations fail closed with `DATABASE_UNAVAILABLE`.
- **Checks:**
  1. Confirm container health (`docker compose ps`, `pg_isready`) and `POSTGRES_HOST`/`POSTGRES_PORT`/`POSTGRES_DB`.
  2. Check `vira_db_pool_connections` in `/metrics` for pool exhaustion (`checked_out == pool_size + overflow`).
- **Resolution:** Restore PostgreSQL reachability or increase `DB_POOL_SIZE`/`WORKFLOW_CHECKPOINTER_POOL_MAX_SIZE`; verify `/health/ready` returns `200`.

## 2. ChromaDB Unavailable or Corrupted (`503 degraded` / `chroma_ok: false`)
- **Symptoms:** `/health` or `/health/ready` returns `503` with `"chroma_ok": false` or `chroma_chunks: 0`; Policy RAG Agent returns `manual_review_required` (never fabricates compliance).
- **Checks:** Verify `CHROMA_PERSIST_DIRECTORY`, collection compatibility (`RAG_EMBEDDING_PROVIDER`, `RAG_EMBEDDING_DIMENSION`), and SQLite lock/permissions.
- **Resolution:**
  ```powershell
  .\vira_env\Scripts\python.exe scripts\rebuild_chroma_policies.py --rebuild-clean
  ```
  If switching between `mock` (`128`-dim) and `huggingface` (`384`-dim) embeddings, you **must** rebuild cleanly into a fresh/rebuilt collection.

## 3. Stale Database Schema / Migration Failure
- **Symptoms:** Startup or `scripts/preflight_production.py` raises `Incompatible database schema revision` or `missing tables`.
- **Checks:** Run `alembic current` and inspect `migrate` container logs (`docker compose logs migrate`).
- **Resolution:** Run `.\vira_env\Scripts\python.exe -m alembic upgrade head`, then re-run `scripts/preflight_production.py --check-chroma`.

## 4. OIDC Authentication or JWKS Failure (`401` / `503`)
- **Symptoms:** API returns `503 Identity provider keys are unavailable` or `401 Invalid authentication credentials`; startup fails with `OIDC_JWKS_URL must use https://`.
- **Checks:** Verify `AUTH_MODE=oidc`, HTTPS `OIDC_JWKS_URL`, exact `OIDC_ISSUER` / `OIDC_AUDIENCE`, `OIDC_ALGORITHMS` (`RS256,ES256`), `OIDC_ROLE_MAP_JSON`, and IdP network connectivity/timeouts (`OIDC_JWKS_TIMEOUT_SECONDS`).
- **Resolution:** Never downgrade `OIDC_JWKS_URL` to plain `http://` in production or allow symmetric `HS256`. Fix IdP reachability/clock skew (`OIDC_CLOCK_SKEW_SECONDS`).

## 5. Reverse Proxy Errors (`403 HTTPS_REQUIRED` / `413 PAYLOAD_TOO_LARGE` / `429`)
- **HTTP `403 HTTPS_REQUIRED`:** API is behind TLS termination (`REQUIRE_HTTPS_PROXY=true`) and either plain HTTP was sent or the reverse proxy's peer IP is missing from `TRUSTED_PROXY_IPS`. Add the internal Nginx IP/CIDR to `TRUSTED_PROXY_IPS`; never bypass `REQUIRE_HTTPS_PROXY` in production.
- **HTTP `413 PAYLOAD_TOO_LARGE`:** Request exceeds `MAX_REQUEST_BODY_BYTES` or Nginx `client_max_body_size 8m`. Keep evidence uploads <= `5 MB`.
- **HTTP `429 RATE_LIMIT_EXCEEDED`:** Inspect `Retry-After` and verify `TRUSTED_PROXY_IPS` so `X-Forwarded-For` maps distinct end-user IPs instead of the Nginx container IP.

## 6. External Provider Failures (Payment Gateway / Email / Groq / Hugging Face)
- **Payment Gateway `503` / Timeout (`attempt_status="unknown"`):** Expected fail-safe behavior—timeouts are never assumed failed and never auto-retried. Investigate via Finance Reconciliation Dashboard + `lookup_refund()` and resolve manually (`payment_succeeded` or `payment_failed`).
- **Email Provider Failure / Timeout:** Notification persists as `failed` or `unknown` and emits `NOTIFICATION_DELIVERY_FAILED` without breaking refund settlement; check `EMAIL_PROVIDER_BASE_URL`, `EMAIL_PROVIDER_API_KEY`, and `EMAIL_FROM_ADDRESS`.
- **Groq `authentication` / `malformed_response` / `timeout`:** Check `GROQ_API_KEY` validity and `LLM_TIMEOUT_SECONDS`. `BaseRefundAgent` isolates failures into `requires_human_review=True`.
- **Hugging Face `RuntimeError`:** Confirm `sentence-transformers` is installed and `RAG_LOCAL_MODEL_PATH`/`RAG_HF_CACHE_DIR` exist locally (`local_files_only=True`).

## 7. Startup Failure Due to Missing / Mock Production Config
- **Symptoms:** `validate_production_deployment_settings` or `create_app` raises `ValueError` in `APP_ENV=production`.
- **Resolution:** Set `DEBUG=false`, `AUTH_MODE=oidc`, `PAYMENT_GATEWAY_PROVIDER=http`, `EMAIL_PROVIDER=http`, unset `VIRA_MOCK_GATEWAY_MODE`/`VIRA_MOCK_EMAIL_MODE`, supply valid `*_BASE_URL` (`https://`), non-placeholder keys/secrets, and explicit `TRUSTED_HOSTS`.
