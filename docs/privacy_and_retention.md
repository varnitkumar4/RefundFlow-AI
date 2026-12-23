# RefundFlow AI (VIRA AI) – Privacy Lifecycle & Data Retention Design

> **Governance Notice:** All retention durations below are configurable placeholders (`RetentionPolicyConfig`) for technical lifecycle readiness. Production retention schedules and erasure triggers **require explicit company, legal, tax, and compliance policy approval** before enabling non-dry-run deletions or anonymization (`legal_policy_approved=False` by default).

---

## 1. Field-by-Field Data Classification Inventory

| Data Store / Table | Category | Contains Direct PII / Free Text / Snapshots | Mutability / Anonymization Decision |
| :--- | :--- | :--- | :--- |
| `customers` | Customer profile | **Direct PII & Contact:** `name`, `email` | Pseudonymized in-place (`Anonymized Customer {id}`, `anonymized-{id}-{hash}@redacted.invalid`) strictly after legal approval & zero active workflows. |
| `orders` | Financial ledger | `customer_id` FK, `total_amount` | Retained under financial/tax record-keeping legal basis; FK preserved. |
| `payment_transactions` | Financial ledger | `payment_amount`, `payment_status`, `payment_method` (no PAN/card numbers) | Immutable financial ledger — never deleted. |
| `refund_requests` | Refund operational & ledger | Free-text `refund_reason`; ledger `refund_amount`, `refund_status`, `idempotency_key` | Ledger columns preserved; `refund_reason` governed by `free_text_anonymization_mode` (`preserve_with_restricted_access` / `redact_pii_patterns` / `redact_full`). |
| `human_approvals` | Approval governance | `reviewer_id`, free-text `comments`, `decision` | `decision` & `reviewer_id` preserved for HITL auditability; `comments` governed by `free_text_anonymization_mode` (`redact_pii_patterns` strips customer name/email/phone when enabled). |
| `payment_attempts` | Financial execution | `attempt_number`, `attempt_status`, sanitized `failure_reason` | Immutable financial payout ledger — never deleted. |
| `reconciliation_cases` | Finance reconciliation | `customer_id` FK, `gateway_reference`, `investigation_notes`, `verified_outcome`, `resolved_by` | Financial reconciliation ledger preserved; `investigation_notes` scrubbed only for customer name/email/phone when configured. |
| `audit_logs` | Immutable audit trail | `event_type`, `description`, `created_at` | **Append-only immutable audit history** — never edited or deleted; service audit logs omit customer PII. |
| `notifications` | Communication history | **Contact PII:** `recipient`; free-text `subject`, `message` | `recipient`, `subject`, and `message` all redacted during approved anonymization while preserving `event_type`, `delivery_status`, `provider_reference`, and timestamps. |
| `workflow_threads` | Workflow correlation | `thread_id`, `refund_id`, `customer_id`, `idempotency_key`, `workflow_status`, `checkpoint_ref` | Deleted atomically together with terminal `checkpoints` when pruned. |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` | LangGraph snapshots | Serialized `RefundWorkflowState` (`request_input`, `customer_message`, `submitted_evidence`, `CustomerRefundSnapshot`) | Pruned strictly for terminal closed refunds (and during approved customer anonymization); active/paused threads remain untouched. |
| `api_rate_limits` | Transient security state | `rate_key` (`tok:<sha256>` or `ip:<client_host>`) | Pruned in bounded batches under PostgreSQL advisory lock. |
| `operational_alerts` | Monitoring outbox | Sanitized `summary`, `last_error` (emails redacted on emission) | Terminal (`delivered`/`failed_permanent`) rows prunable in bounded batches after retention. |
| `ops_metric_aggregates` | Aggregate telemetry | Low-cardinality counters & histograms only | Non-PII; retained for operational observability. |
| `data/policies/` & ChromaDB | Static reference policies | Fictional Markdown policies only | Zero customer PII; regenerated idempotently from source Markdown. |
| `logs/vira_ai.log` & `backups/` | Operational diagnostics / DR | Secrets, DSNs, Bearer tokens, and emails redacted in app logs; DB dumps contain full PostgreSQL snapshot | App logs rotated externally; `.dump` + `.sha256` pruned by `backup_retention_days`. Full historical backups drop off after `backup_retention_days`; emergency restores must re-apply post-backup anonymization logs before traffic resumes. |

---

## 2. Retention Enforcement Matrix

| Category (`RetentionPolicyConfig` field) | Enforcement Status | Responsible Function | Authorization & Locks | Dry-Run & Rollback |
| :--- | :--- | :--- | :--- | :--- |
| `customer_profile_anonymize_after_days` | Manual DSAR / single-customer enforced; **automated age-batch scheduler is config-only** | `anonymize_customer_pii()` | `ReviewerAuthorizer` + non-AI `actor_id` + `legal_policy_approved=True` + row `FOR UPDATE` | `dry_run=True` default; full atomic `db.rollback()` on any error |
| `resolved_checkpoint_prune_after_days` | **Enforced** (bounded manual / scheduled trigger) | `cleanup_terminal_workflow_checkpoints()` | `ReviewerAuthorizer` + `legal_policy_approved=True` + PG `pg_try_advisory_lock` | `dry_run=True` default; atomic DB + audit commit/rollback |
| `operational_alert_retention_days` | **Enforced** (bounded manual / scheduled trigger) | `cleanup_expired_operational_alerts()` | `ReviewerAuthorizer` + `legal_policy_approved=True` + PG `pg_try_advisory_lock` | `dry_run=True` default; atomic DB + audit commit/rollback |
| `rate_limit_retention_seconds` | **Enforced** via API/service | `cleanup_expired_rate_limits()` / `POST /api/v1/ops/maintenance/rate-limits/cleanup` | Admin role + `ops_authorizer` + PG `pg_try_advisory_lock` | Bounded batch; no dry-run mode on rate-limit cleanup |
| `backup_retention_days` | **Enforced** via CLI script | `prune_expired_backups()` in `scripts/backup_postgres.py` | Host/CI operator CLI access | Deletes expired `.dump`/`.sha256` only; no advisory lock or dry-run |
| `free_text_anonymization_mode` | **Enforced** inside `anonymize_customer_pii()` | `_scrub_customer_pii_in_text()` | Requires approved anonymization policy | Defaults safely to `preserve_with_restricted_access` |
| `runtime_logs` / `chromadb_policies` | Infrastructure-managed / static | External container log driver / `rebuild_chroma_policies.py` | Host/infrastructure config | N/A |
| `preserve_financial_ledger` / `preserve_audit_logs` | **Structurally enforced lock** (`Literal[True]`) | Pydantic validator + no delete/update paths | Cannot be overridden cleanly | Financial ledgers & `audit_logs` never deleted |
