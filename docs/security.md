# RefundFlow AI (VIRA AI) – Security Architecture & Controls

This document summarizes the security boundaries enforced across VIRA AI. Never commit credentials, tokens, or secrets into repository files, `.env.example`, or Docker images.

---

## 1. Authentication & OIDC/JWT Verification

- **Provider Contract (`src/api/auth.py`):** `CallerAuthenticator` decouples routes from identity providers via `OIDCJWTAuthenticator` and dev-only `DevTokenAuthenticator`.
- **Production OIDC Enforcement (`AUTH_MODE=oidc`):**
  - Verifies cryptographic JWT signatures against `OIDC_JWKS_URL` using `PyJWT[crypto]` (`JWKSProvider` thread-safe TTL cache + rotation refresh on unknown `kid`).
  - Strictly enforces HTTPS on `OIDC_JWKS_URL` and `OIDC_ISSUER` when `APP_ENV=production` (`allow_localhost_http=True` only in explicit dev/test modes).
  - Restricts `OIDC_ALGORITHMS` to asymmetric algorithms (`RS256`, `RS384`, `RS512`, `ES256`, `ES384`, `ES512`, `PS256`, `PS384`, `PS512`, `EdDSA`); `none` and `HS*` symmetric algorithms are rejected upfront (`401`).
  - Validates `iss`, `aud`, `exp`, `nbf`, and `sub` claims with bounded clock skew (`OIDC_CLOCK_SKEW_SECONDS <= 300`).
  - Rejects conflicting roles or mixed privilege claims (`customer_id` combined with `reviewer_id`, or `admin` carrying customer/reviewer claims) with HTTP `403`.
- **Dev Token Prohibition:** `DevTokenAuthenticator` (`VIRA_DEV_TOKENS_JSON`) is rejected at startup whenever `APP_ENV=production` or `AUTH_MODE=oidc`.

---

## 2. Authorization & Role-Based Access Control (`src/api/dependencies.py`)

| Role | Permitted Scope | Additional Server-Side Enforcement |
| :--- | :--- | :--- |
| `customer` | Submit refunds for own orders, check own status/detail, upload evidence | Ownership checks reject cross-customer `order_id`/`refund_id` (`403`) |
| `human_reviewer` | View review queue, claim approvals, submit `approved`/`rejected`/`need_evidence` | Must be in `VIRA_AUTHORIZED_REVIEWERS`; non-AI identity (`_validate_human_reviewer_identity`); must claim before deciding (`409`) |
| `finance_reviewer` | View reconciliation cases, assign, add notes, record verified outcomes, escalate, resolve | Must be in `VIRA_AUTHORIZED_FINANCE_REVIEWERS`; non-AI identity; cannot approve Stage 5 human review |
| `admin` | Aggregate ops metrics/alerts & maintenance (`GET /api/v1/ops/*`, `POST /api/v1/ops/*`, `GET /metrics`) | Must be in `VIRA_AUTHORIZED_OPS_USERS`; **zero** access to customer/review/finance endpoints (`403`) |

---

## 3. Financial & AI Safety Gates

- **HITL Enforcement:** AI agents, LLMs, and automated services return `BaseAgentResult` / `RefundWorkflowResult` with hardcoded `can_auto_approve=False` and `can_execute_refund=False`.
- **Attempt Cap & Idempotency:** Payment execution verifies `verify_authorized_approval()` on every attempt, locks the refund row (`FOR UPDATE`), preserves `attempt_number BETWEEN 1 AND 3`, forwards `Idempotency-Key`, and routes any ambiguous/timeout outcome to manual reconciliation without retrying.

---

## 4. Webhook, Reverse Proxy & API Transport Controls

- **Webhook HMAC-SHA256 (`verify_webhook_hmac_signature`):** Validates `X-Webhook-Signature` over exact raw request bytes (and `{timestamp}.{raw_body}` when `X-Webhook-Timestamp` is supplied) using constant-time `hmac.compare_digest`. Supports secret rotation (`VIRA_WEBHOOK_SECRETS`) and `WEBHOOK_REPLAY_WINDOW_SECONDS` replay rejection (`WEBHOOK_REQUIRE_TIMESTAMP=true` recommended in production).
- **Reverse Proxy & HTTPS (`src/api/app.py`, `src/api/rate_limiter.py`, `deploy/nginx/*`):**
  - When `REQUIRE_HTTPS_PROXY=true`, plain HTTP requests and spoofed `X-Forwarded-Proto: https` headers from peers outside `TRUSTED_PROXY_IPS` fail closed with HTTP `403` (`HTTPS_REQUIRED`).
  - `derive_rate_limit_key()` extracts `X-Forwarded-For` strictly from peers inside `TRUSTED_PROXY_IPS` (stripping right-most trusted proxy hops); untrusted peers cannot spoof rate-limit IPs.
- **Input, Payload & Header Hardening:** Request bodies exceeding `MAX_REQUEST_BODY_BYTES` (`8_388_608` default) return HTTP `413`; `TrustedHostMiddleware` and `CORSMiddleware` reject wildcards (`*`); `/docs`, `/redoc`, and `/openapi.json` default off in `production`/`oidc`.

---

## 5. Secrets, PII Sanitization & External Provider Guards

- **Secret Loading (`src/config/settings.py`):** Supports `<FIELD>_FILE` pointers and mounted secret directories (`VIRA_SECRETS_DIR` / `/run/secrets`) without baking secrets into Docker layers. Missing referenced secret files fail fast at startup.
- **Fail-Closed Provider Guards:** `APP_ENV=production` refuses startup if `PAYMENT_GATEWAY_PROVIDER != "http"`, `EMAIL_PROVIDER != "http"`, `VIRA_MOCK_GATEWAY_MODE` / `VIRA_MOCK_EMAIL_MODE` is set, or any required API key/secret is blank or placeholder (`is_placeholder_secret()`).
- **Sanitized Logging & Telemetry (`src/utils/logger.py`, `src/utils/metrics.py`):** `CorrelationSanitizingFilter` redacts passwords, DSN credentials, Bearer JWTs, API keys, webhook secrets, and email addresses across logs and sanitized error responses. Prometheus metrics forbid customer/order/refund/email labels (`FORBIDDEN_METRIC_LABELS`).
- **Privacy Controls (`src/services/privacy_retention.py`):** PII anonymization, checkpoint pruning, and alert cleanup default to `dry_run=True` and fail closed unless `legal_policy_approved=True` and an authorized non-AI operator executes them; financial ledgers and `audit_logs` remain intact.
