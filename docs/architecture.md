# VIRA AI – RefundFlow AI Architecture

## 1. System Overview

VIRA AI (Varnit Intelligent Refund Agent) is an auditable, human-supervised refund orchestration system built with **LangGraph 1.3.3**, **FastAPI**, **Streamlit**, **PostgreSQL 16**, **SQLAlchemy**, and **ChromaDB**. Every automated step—order/payment verification, Policy RAG retrieval, five parallel analysis agents, and deterministic eligibility evaluation—produces strictly advisory signals; **no refund can ever be approved or executed without verified authorization from a human reviewer**.

---

## 2. Core Components

| Layer | Technology & Modules | Responsibility |
| :--- | :--- | :--- |
| **Ingress & TLS Proxy** | Nginx (`deploy/nginx/nginx.conf`, `nginx.local.conf`) | TLSv1.2/TLSv1.3 termination, HTTP->HTTPS redirect, body/timeout bounds, trusted `X-Forwarded-*` headers |
| **API & Auth Boundary** | FastAPI (`src/api/app.py`, `auth.py`, `dependencies.py`, `rate_limiter.py`, `routes/*`) | OIDC/JWT + JWKS verification (or dev tokens in dev/test), RBAC, webhook HMAC + replay protection, rate limiting, payload/HTTPS guards |
| **Orchestration** | LangGraph `StateGraph` (`src/graph/refund_workflow.py`, `agent_graph.py`, `checkpointer.py`) | Stages 1–9 workflow with durable PostgreSQL checkpointing (`PostgresSaver`), `interrupt()`/`Command(resume=...)`, per-thread advisory locks |
| **Five Parallel AI Agents** | `src/agents/*` (`PolicyRAGAgent`, `FraudDetectionAgent`, `SentimentAnalysisAgent`, `DuplicateRefundAgent`, `EvidenceVerificationAgent`) | Read-only parallel fan-out/fan-in using immutable `AgentContext` & `CustomerRefundSnapshot`; `can_auto_approve=False`, `can_execute_refund=False` |
| **Policy RAG** | `src/rag/*` (`document_loader.py`, `text_chunker.py`, `embeddings.py`, `vector_store.py`, `policy_retriever.py`, `policy_analyzer.py`) | Grounded Markdown policy retrieval over ChromaDB with mock or local Hugging Face embeddings (`local_files_only=True`) |
| **Business Services** | `src/services/*` (`refund_processing.py`, `approval_service.py`, `payment_gateway.py`, `retry_management.py`, `manual_reconciliation.py`, `notification_service.py`, `privacy_retention.py`, `alerting.py`) | Idempotent ingestion, fail-closed human/finance authorization, mock or HTTP external adapters, max-3 payment execution, reconciliation, privacy controls |
| **Persistence** | PostgreSQL 16 + Alembic (`src/database/*`, `alembic/versions/*`) | 14 application tables + LangGraph checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) |
| **Frontend UI** | Streamlit (`app.py`, `src/ui/*`) | Role-separated Customer, Human Reviewer, Finance Reconciliation, and Operations consoles communicating strictly over HTTP |
| **Observability** | `src/utils/logger.py`, `src/utils/metrics.py`, `src/services/alerting.py` | Secret/PII-sanitized JSON/text logs with `X-Request-ID`, PostgreSQL-aggregated Prometheus `/metrics`, at-least-once alert outbox |

---

## 3. End-to-End LangGraph Workflow (`src/graph/refund_workflow.py`)

```
START
  │
  ▼
Stage 1: receive_and_validate_node ──(invalid)──▶ END
  │ (valid)
  ▼
Stage 2: verify_order_payment_node ──(idempotent_replay / conflict)──▶ END
  │         │
  │         ├──(verification_failed)──▶ reject_refund_node ──▶ Stage 9 Closure
  │         ├──(human_review resume)──▶ prepare_approval_summary_node
  │         ▼
  │     load_customer_memory_node (advisory CustomerRefundSnapshot)
  ▼
Stage 3: parallel_agent_analysis (LangGraph fan-out / fan-in subgraph)
  ├── policy_rag ──────────┐
  ├── fraud_detection ─────┤
  ├── sentiment_analysis ──┼──▶ aggregate_agent_results
  ├── duplicate_refund ────┤
  └── evidence_verification┘
  ▼
Stage 4: calculate_eligibility_node ──▶ route_refund_node
  ├──(duplicate / idempotency)────────────▶ END
  ├──(reject_refund)──────────────────────▶ reject_refund_node ──▶ Stage 9 Closure
  ├──(request_customer_evidence)──────────▶ Stage 8: request_customer_evidence_node
  │                                                ──▶ evidence_collection_node (interrupt)
  │                                                ──(resume)──▶ parallel_agent_analysis
  ▼
Stage 5: prepare_approval_summary_node ──▶ human_review_node (HITL interrupt)
  ├──(rejected)───────▶ reject_refund_node ──▶ Stage 9 Closure
  ├──(need_evidence)──▶ request_customer_evidence_node (Stage 8 loop)
  ▼ (approved + verify_authorized_approval)
Stage 6: payment_execution_node (max 3 total attempts; Idempotency-Key)
  ├──(succeeded)──────────────────────────▶ Stage 9 Closure
  ├──(retry_payment, attempt < 3)─────────▶ payment_execution_node (or audit_closure_node)
  ▼ (3 failures OR unknown/timeout outcome)
Stage 7: manual_reconciliation_handoff_node ──▶ manual_reconciliation_node (interrupt)
  ├──(resolved / escalated follow-up via service_reentry) ──▶ Stage 9 Closure
  ▼
Stage 9: audit_closure_node ──▶ send_notification_node ──▶ update_memory_analytics_node ──▶ END
```

---

## 4. Non-Negotiable Financial & Security Invariants

1. **Mandatory HITL:** Every payment execution calls `verify_authorized_approval()` backed by a server-injected non-AI `ReviewerAuthorizer`. AI agents, LLMs, and automated actors are blocked (`can_auto_approve=False`, `can_execute_refund=False`).
2. **Maximum Three Payment Attempts:** Enforced simultaneously in CRUD, `retry_management.py`, `check_execution_idempotency()`, PostgreSQL CHECK (`attempt_number BETWEEN 1 AND 3`), and `UNIQUE(refund_id, attempt_number)`.
3. **Unknown Outcomes Never Auto-Retry:** Gateway timeouts, `408`/`409`/`429`/`5xx`, malformed responses, or ambiguous statuses persist `attempt_status="unknown"` and route directly to manual reconciliation.
4. **Provider Idempotency & Duplicate Protection:** Active refund requests are serialized under `PaymentTransaction` `FOR UPDATE` row locks + PostgreSQL unique constraints; external payment requests carry `Idempotency-Key: vira-refund-{refund_id}-att-{attempt_number}`.
5. **Production Fail-Closed Controls:** `APP_ENV=production` rejects `DEBUG=true`, `AUTH_MODE=dev`, HTTP `OIDC_JWKS_URL`, wildcard hosts/CORS, exposed docs, memory checkpointer/rate-limiter backends, placeholder secrets, and `MockPaymentGateway` / `MockEmailNotificationProvider`.

---

## 5. Companion Operational Documentation

- [docs/deployment_and_recovery.md](deployment_and_recovery.md) — Docker Compose, Nginx TLS, backups, restore verification, rollback, and DR targets.
- [docs/security.md](security.md) — Authentication, RBAC, webhooks, proxy trust, secrets, and hardening rules.
- [docs/privacy_and_retention.md](privacy_and_retention.md) — Field-level PII inventory, anonymization safeguards, and retention matrix.
- [docs/operations_runbook.md](operations_runbook.md) — Daily operational commands, health checks, alert recovery, reconciliation, and schedulers.
- [docs/troubleshooting.md](troubleshooting.md) — Triage and recovery steps for common database, ChromaDB, OIDC, proxy, and gateway failures.
- [docs/release_checklist.md](release_checklist.md) — Staging validation and pre-production release sign-off gates.
