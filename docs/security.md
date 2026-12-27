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
  - Supports multiple explicitly mapped **privileged** roles on one account (`admin`, `human_reviewer`, `finance_reviewer`) with deterministic priority and per-endpoint guards, while strictly rejecting `customer` combined with any privileged role or mixed privilege claims (`customer_id` combined with `reviewer_id`, or `admin`-only tokens carrying `customer_id`/`reviewer_id`) with HTTP `403`. Reference fail-closed Auth0 Post-Login Action: [`docs/auth0/post_login_action.js`](auth0/post_login_action.js).
- **Dev Token Prohibition:** `DevTokenAuthenticator` (`VIRA_DEV_TOKENS_JSON`) is rejected at startup whenever `APP_ENV=production` or `AUTH_MODE=oidc`.

---

## 2. Authorization & Role-Based Access Control (`src/api/dependencies.py`)

| Role | Permitted Scope | Additional Server-Side Enforcement |
| :--- | :--- | :--- |
| `customer` | Submit refunds for own orders, check own status/detail, upload evidence | Ownership checks reject cross-customer `order_id`/`refund_id` (`403`) |
| `human_reviewer` | View review queue, claim approvals, submit `approved`/`rejected`/`need_evidence` | Must be in `VIRA_AUTHORIZED_REVIEWERS`; requires verified non-AI `reviewer_id` (even when paired with `admin`); must claim before deciding (`409`) |
| `finance_reviewer` | View reconciliation cases, assign, add notes, record verified outcomes, escalate, resolve | Must be in `VIRA_AUTHORIZED_FINANCE_REVIEWERS`; requires verified non-AI `reviewer_id`; cannot approve Stage 5 human review |
| `admin` | Aggregate ops metrics/alerts, login activity audit & maintenance (`GET /api/v1/ops/*`, `POST /api/v1/ops/*`, `GET /metrics`) | Must be in `VIRA_AUTHORIZED_OPS_USERS`; **zero** access to customer endpoints (`403`); review/finance access granted only when token also explicitly holds those roles with a valid `reviewer_id` |

---

## 3. Financial & AI Safety Gates

- **HITL Enforcement:** AI agents, LLMs, and automated services return `BaseAgentResult` / `RefundWorkflowResult` with hardcoded `can_auto_approve=False` and `can_execute_refund=False`.
- **Attempt Cap & Idempotency:** Payment execution verifies `verify_authorized_approval()` on every attempt, locks the refund row (`FOR UPDATE`), preserves `attempt_number BETWEEN 1 AND 3`, forwards `Idempotency-Key`, and routes any ambiguous/timeout outcome to manual reconciliation without retrying.
- **Currency Allowlist & Precision (`src/utils/currency.py`):** Settings, payment schemas, gateway configs, and webhook verification share one strict ISO 4217 allowlist (`INR` default; 0-decimal `JPY`, `KRW`, `VND`, `CLP`, `ISK`, `UGX`, `PYG`, `RWF`; 2-decimal `INR`, `USD`, `EUR`, `GBP`, `AUD`, `CAD`, `SGD`, `AED`, `SAR`, `CHF`, `CNY`, `HKD`, `NZD`, `SEK`, `NOK`, `DKK`, `MYR`, `THB`, `IDR`, `PHP`, `ZAR`, `BRL`, `MXN`, `QAR`; 3-decimal `KWD`, `BHD`, `OMR`, `JOD`, `TND`, `LYD`, `IQD`). Unsupported currency codes (e.g., `XYZ`) and precision exceeding the currency's minor units are rejected fail-closed without silent rounding. New currencies must be verified against ISO 4217, provider payout support, and DB `Numeric(12, 3)` scale before adding to `SUPPORTED_CURRENCIES`.
- **Live Currency Enforcement & Safe Historical Backfill:** Live non-mock `PaymentTransaction` rows (`payment_provider in {"razorpay", "http"}`, `provider_payment_id` present, or non-mock gateways) MUST have an explicit stored `currency` before payout execution or `refund.processed` webhook settlement; missing stored currency fails closed without inferring `INR` or `RAZORPAY_CURRENCY`, and `execute_refund_payment()` rejects caller currency overrides that disagree with `PaymentTransaction.currency`. To backfill historical `currency IS NULL` rows safely, export authoritative settlement/payment capture records from the provider (using `provider_payment_id`), verify each transaction's ISO currency and decimal scale independently, and apply targeted per-row updates in a reviewed script—never batch-assume `"INR"`. Alembic migration `d4e5f6a7b8c9` enforces fail-closed downgrade guards and cannot be downgraded once multi-currency (`currency IS NOT NULL`), 3-decimal, or `Numeric(10, 2)` overflow rows exist without an explicit data migration.
- **HTTP Payment Gateway Adapter Contract (`HTTPPaymentGateway.execute_refund`):** Dispatches `POST {base_url}/refunds` with `Idempotency-Key` header and JSON fields `refund_id` (`int`), `order_id` (`int`), `transaction_id` (`int`), `amount` (`str`, quantized strictly to the currency minor-unit exponent: 0 decimals for `JPY`/`KRW`, 2 for `INR`/`USD`, 3 for `KWD`/`BHD`/`OMR`), `currency` (`str`, validated ISO 4217 uppercase code), `amount_minor_units` (`int`, matching smallest-unit value), `attempt_number` (`int`, `1..3`), and `idempotency_key` (`str | None`). Standalone calls without a DB transaction default omitted `currency` (`None`) to `INR`, whereas live DB executions enforce `PaymentTransaction.currency`.

---

## 4. Webhook, Reverse Proxy & API Transport Controls

- **Webhook HMAC-SHA256 & Secret Rotation (`verify_webhook_hmac_signature` / `verify_razorpay_webhook_signature`):**
  - Generic webhooks (`/api/v1/webhooks/refunds`): validate `X-Webhook-Signature` over exact raw request bytes (`{timestamp}.{raw_body}` when `X-Webhook-Timestamp` is supplied) and enforce `WEBHOOK_REPLAY_WINDOW_SECONDS` (`WEBHOOK_REQUIRE_TIMESTAMP=true` recommended in production). During secret rotation, list both old and new secrets in `VIRA_WEBHOOK_SECRETS` so both verify simultaneously until old traffic drains, then remove the retired secret.
  - Razorpay webhooks (`/api/v1/webhooks/razorpay`): validate `X-Razorpay-Signature` hex HMAC-SHA256 against exact raw request bytes **before** parsing JSON, enforce composite `(provider, event_id)` deduplication in `webhook_events` (`X-Razorpay-Event-Id` or deterministic raw-body SHA-256 fallback), and accept legitimate delayed retries across Razorpay's documented 24-hour (`86_400s`) retry window (never constraining Razorpay `created_at` to `300s`). Razorpay binds one active secret per webhook endpoint; when `RAZORPAY_WEBHOOK_SECRET` is rotated, signatures using the old retired secret are rejected fail-closed (`401`), and any deliveries that fail during cutover remain safely retryable within Razorpay's 24-hour window once the updated secret is live.
- **Manual Reconciliation Provider Lookup (`src/services/manual_reconciliation.py`):** Verified outcome assertions (`payment_succeeded`, `payment_failed`) and closure decisions consult the active gateway (`lookup_refund`) rather than blindly accepting unverified manual reviewer strings. Conflicting, pending, or unverified `unknown` gateway statuses block settlement cleanly.
- **Reverse Proxy & HTTPS (`src/api/app.py`, `src/api/rate_limiter.py`, `deploy/nginx/*`):**
  - When `REQUIRE_HTTPS_PROXY=true`, plain HTTP requests and spoofed `X-Forwarded-Proto: https` headers from peers outside `TRUSTED_PROXY_IPS` fail closed with HTTP `403` (`HTTPS_REQUIRED`).
  - `derive_rate_limit_key()` extracts `X-Forwarded-For` strictly from peers inside `TRUSTED_PROXY_IPS` (stripping right-most trusted proxy hops); untrusted peers cannot spoof rate-limit IPs.
- **Input, Payload & Header Hardening:** Request bodies exceeding `MAX_REQUEST_BODY_BYTES` (`8_388_608` default) return HTTP `413`; `TrustedHostMiddleware` and `CORSMiddleware` reject wildcards (`*`); `/docs`, `/redoc`, and `/openapi.json` default off in `production`/`oidc`.

---

## 5. Secrets, PII Sanitization & External Provider Guards

- **Secret Loading (`src/config/settings.py`):** Supports `<FIELD>_FILE` pointers and mounted secret directories (`VIRA_SECRETS_DIR` / `/run/secrets`) without baking secrets into Docker layers. Missing referenced secret files fail fast at startup.
- **Fail-Closed Provider Guards:** `APP_ENV=production` refuses startup if `PAYMENT_GATEWAY_PROVIDER not in {"http", "razorpay"}`, `EMAIL_PROVIDER != "http"`, `VIRA_MOCK_GATEWAY_MODE` / `VIRA_MOCK_EMAIL_MODE` is set, or any required API key/secret is blank or placeholder (`is_placeholder_secret()`). Dev/test environments forbid `RAZORPAY_TEST_MODE=false` or `rzp_live_*` keys.
- **Sanitized Logging & Telemetry (`src/utils/logger.py`, `src/utils/metrics.py`):** `CorrelationSanitizingFilter` redacts passwords, DSN credentials, Bearer JWTs, API keys, webhook secrets, and email addresses across logs and sanitized error responses. Prometheus metrics forbid customer/order/refund/email labels (`FORBIDDEN_METRIC_LABELS`).
- **Privacy Controls (`src/services/privacy_retention.py`):** PII anonymization, checkpoint pruning, and alert cleanup default to `dry_run=True` and fail closed unless `legal_policy_approved=True` and an authorized non-AI operator executes them; financial ledgers and `audit_logs` remain intact.

---

## 6. Persistent Evidence Attachment Controls (`src/services/evidence_files.py`, `src/database/crud/evidence.py`)

- **PostgreSQL `BYTEA` Storage (`evidence_attachments`, Alembic `a7b8c9d0e1f2`):** Stores binary attachments directly in PostgreSQL (`LargeBinary(deferred=True)`) without Cloudflare R2/S3 or ephemeral container disk. Metadata queries use explicit column projections that never load `file_content`.
- **Upload Validation & Limits (`POST /api/v1/refunds/{refund_id}/evidence/files`):** Requires `require_customer_caller` and `_load_owned_refund_or_raise()` (deriving `customer_id` exclusively from authenticated backend identity), rejects finalized refunds (`409`), enforces `MAX_EVIDENCE_FILE_BYTES = 5_242_880` (`413` on overshoot), `MAX_EVIDENCE_FILES_PER_REFUND = 5` atomically via `SELECT ... FOR UPDATE`, duplicate `(refund_id, sha256_hash)` rejection, filename sanitization (stripping path traversal), and strict magic-byte signature + extension cross-checking for `.png`, `.jpg`/`.jpeg`, `.webp`, and `.pdf` (ignoring spoofed browser `Content-Type`). Persists attachment rows and `EVIDENCE_ATTACHMENT_UPLOADED` audit entries in a single atomic transaction without storing file bytes in logs or audit descriptions.
- **Evidence Integrity & Workflow Boundary:** Attaching a file never marks `image_contents_verified=True`, never auto-approves/rejects a refund, and never triggers payment execution; LangGraph evidence resumption remains separate (`POST /api/v1/refunds/{refund_id}/evidence`). Prior unpersisted uploads cannot be recovered retroactively.
- **Reviewer Evidence Access (`GET /api/v1/reviews/{approval_id}/evidence*`):** Requires `require_human_reviewer_caller`, `VIRA_AUTHORIZED_REVIEWERS` verification, and assignment checks (`409 APPROVAL_NOT_CLAIMED` if unclaimed; `403 REVIEWER_ASSIGNMENT_MISMATCH` if claimed by another reviewer; plain `admin` without `human_reviewer` rejected with `403`). Every binary query scopes strictly by `(refund_id, attachment_id)` to block cross-refund IDOR, streams only the requested attachment, never exposes public URLs, and sets `X-Content-Type-Options: nosniff`, `Cache-Control: private, no-store`, `Content-Security-Policy: default-src 'none'; sandbox`, and forced `Content-Disposition: attachment` for PDFs (inline permitted only for verified raster images).
