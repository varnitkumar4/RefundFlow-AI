# VIRA AI — Intelligent Refund Management System

**Multi-agent AI · RAG · LangGraph · Human-in-the-Loop · FastAPI · Streamlit**

VIRA AI (Varnit Intelligent Refund Agent) is an AI-assisted refund management platform. It orchestrates specialized agents to analyze refund requests, retrieve relevant policy information, identify potential fraud and duplicate claims, and assess submitted evidence. Deterministic business rules and authorized human reviewers remain responsible for decisions and payment authorization.

> **Safety principle:** AI analyzes and recommends. It does not approve refunds or authorize payment execution. Every payment execution must pass backend authorization checks for an authorized human approval.

## Contents

- [What VIRA AI does](#what-vira-ai-does)
- [Key capabilities](#key-capabilities)
- [Architecture](#architecture)
- [The five agents](#the-five-agents)
- [Refund workflow](#refund-workflow)
- [Application screenshots](#application-screenshots)
- [Technology stack](#technology-stack)
- [Financial safety](#financial-safety-and-reliability)
- [Live demo and deployment](#live-demo-and-deployment)
- [Run locally](#run-locally)
- [Authentication](#authentication)
- [Tests](#tests)
- [Repository structure](#repository-structure)
- [Limitations and production readiness](#limitations-and-production-readiness)
- [Documentation](#documentation)

## What VIRA AI does

Refund processing often involves policy checks, payment verification, evidence review, fraud signals, duplicate detection, and human authorization. VIRA AI brings these steps into a traceable workflow:

- accepts authenticated refund requests;
- validates customer, order, payment, and refund details;
- runs five focused analysis agents through LangGraph;
- applies deterministic eligibility and routing rules;
- pauses for human review or additional customer evidence when required;
- records workflow activity and supports finance reconciliation.

The system is designed around human-supervised decisions rather than autonomous refund approval.

## Key capabilities

- **Multi-agent analysis:** five specialized agents for policy, fraud, sentiment, duplicate claims, and evidence.
- **Policy RAG:** retrieves relevant policy context to support analysis.
- **Human-in-the-Loop:** routes decisions to authorized human reviewers.
- **Evidence workflow:** supports requesting, collecting, and reviewing additional evidence.
- **Duplicate protection:** idempotency and duplicate-refund controls.
- **Payment safeguards:** maximum of three total payment attempts and manual reconciliation for unknown outcomes.
- **Role-separated interfaces:** customer, human reviewer, finance reviewer, and operations dashboards, including an Auth0 OIDC login view and a customer-owned order selector backed by `GET /api/v1/orders`.
- **Optional demo onboarding (`DEMO_MODE`):** disabled by default (`false`); when enabled in staging with mock payments, automatically provisions one labeled synthetic ₹100 order and completed mock payment for genuinely new JIT customers.
- **Operational visibility:** audit logging, metrics, health checks, and alert handling.

## Architecture

```mermaid
flowchart TD
    A[Customer / Verified Webhook] --> B[FastAPI Ingestion]
    B --> C[Validation and Payment Verification]
    C --> D[Customer Context]
    D --> E[LangGraph Orchestrator]

    E --> F1[Policy RAG Agent]
    E --> F2[Fraud Detection Agent]
    E --> F3[Sentiment Analysis Agent]
    E --> F4[Duplicate Refund Agent]
    E --> F5[Evidence Verification Agent]

    F1 --> G[Aggregate Analysis]
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G

    G --> H[Deterministic Rules and Routing]
    H --> I[Authorized Human Review]
    I -->|More evidence| L[Customer Evidence Collection]
    L --> E
    I -->|Approved| J[Payment Execution]
    I -->|Rejected| K[Audit and Closure]
    J -->|Unknown outcome / attempts exhausted| M[Manual Reconciliation]
    J -->|Success| K
    M --> K
    K --> N[Notification and Audit Trail]

    O[(PostgreSQL)] --- E
    P[(ChromaDB)] --- F1
```

## The five agents

| Agent | Responsibility |
|---|---|
| **Policy RAG Agent** | Retrieves relevant refund policy context and analyzes policy compliance. |
| **Fraud Detection Agent** | Identifies suspicious patterns and potential fraud signals. |
| **Sentiment Analysis Agent** | Analyzes customer communication and sentiment context. |
| **Duplicate Refund Agent** | Identifies duplicate or repeated refund requests. |
| **Evidence Verification Agent** | Analyzes submitted evidence and identifies verification requirements. |

Agent outputs are advisory. Agents cannot independently approve a refund, override deterministic safeguards, or execute a payment.

## Refund workflow

1. **Ingestion & order selection:** customer selects an owned order and linked payment via `GET /api/v1/orders` (populated from PostgreSQL rather than typing manual IDs), or a verified webhook event is ingested.
2. **Validation:** validate request data, order ownership, payment status, and refund amount.
3. **Customer context:** load relevant customer refund history.
4. **Parallel analysis:** run the five agents through LangGraph.
5. **Eligibility and routing:** apply deterministic business rules to the available results.
6. **Human review:** send the request to an authorized reviewer when required.
7. **Evidence collection:** request additional evidence when the workflow requires it.
8. **Payment and reconciliation:** execute only after verified human approval; route unknown outcomes and exhausted attempts to manual reconciliation.
9. **Audit and notification:** retain traceable workflow events and notify relevant users.

## Application screenshots

The image files below reflect an **earlier pre-redesign UI** (for example, [docs/images/customer-portal.png](docs/images/customer-portal.png) still shows manual Order ID and Payment Transaction ID number inputs rather than the redesigned SaaS dashboard, customer-owned order selector, and `[Demo Data]` badge). Replace all four files below with fresh captures from the current UI:

- `docs/images/customer-portal.png`
- `docs/images/human-reviewer-dashboard.png`
- `docs/images/finance-reconciliation-dashboard.png`
- `docs/images/operations-dashboard.png`

### Customer portal

![VIRA AI Customer Portal](docs/images/customer-portal.jpg)

### Human reviewer dashboard

![VIRA AI Human Reviewer Dashboard](docs/images/human-reviewer-dashboard.png)

### Finance and reconciliation dashboard

![VIRA AI Finance Dashboard](docs/images/finance-reconciliation-dashboard.png)

### Operations dashboard

![VIRA AI Operations Dashboard](docs/images/operations-dashboard.png)

## Technology stack

| Layer | Technologies |
|---|---|
| Language | Python 3.11 |
| Agent orchestration | LangGraph, LangChain |
| LLM provider | Groq; deterministic mock option |
| Backend API | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Relational database | PostgreSQL 16, SQLAlchemy |
| Migrations | Alembic |
| Vector store | ChromaDB |
| Embeddings | Hugging Face / mock embeddings |
| Authentication | Auth0 OIDC, JWT/JWKS validation |
| Deployment | Render |
| Managed database | Neon PostgreSQL |
| Containers | Docker, Docker Compose |
| Tests | Pytest, browser E2E |

## Financial safety and reliability

- Payment execution requires backend verification of an authorized human approval.
- AI agents and automated actors cannot approve or execute refunds.
- A maximum of **three total payment attempts** is enforced.
- Unknown payment outcomes are routed to manual reconciliation and are not automatically retried.
- Idempotency controls help prevent duplicate refund processing.
- Financial history and audit records are maintained for traceability.
- Missing evidence can trigger an evidence-collection workflow rather than automatic rejection.
- An uncertain or incomplete agent result must not be treated as proof of eligibility.

## Live demo and deployment

The current demo (deployed on Render from branch `main`, including commit `37fe0cd`) uses:

- **Streamlit UI (`refundflow-ui`):** [https://refundflow-ui.onrender.com](https://refundflow-ui.onrender.com) (`VIRA_UI_AUTH_MODE=oidc`)
- **FastAPI service (`refundflow-api`):** [https://refundflow-api.onrender.com](https://refundflow-api.onrender.com) (`APP_ENV=staging`, `AUTH_MODE=oidc`, `PAYMENT_GATEWAY_PROVIDER=mock`, `EMAIL_PROVIDER=mock`, `LLM_PROVIDER=mock`, `RAG_EMBEDDING_PROVIDER=mock`)
- **Database:** Neon PostgreSQL

The hosted environment is a demonstration deployment, not a production financial service. Render Free services may sleep after inactivity, which can make the first request slower. The current deployment also uses a cross-region Render/Neon setup, which can add database network latency.

**Deployed mock/demo mode vs. local Groq mode:**

- In the hosted Render staging deployment (`render.yaml`), `LLM_PROVIDER`, `PAYMENT_GATEWAY_PROVIDER`, `EMAIL_PROVIDER`, and `RAG_EMBEDDING_PROVIDER` are all configured in **mock** mode so no real LLM calls, emails, payments, or refunds are executed.
- In a **local** development environment (`.env`), you can keep `LLM_PROVIDER=mock` or optionally configure `LLM_PROVIDER=groq` with your own `GROQ_API_KEY`.

**Optional `DEMO_MODE` for new OIDC customers:**

- `DEMO_MODE` defaults to `false` (both in `Settings` and `.env.example`).
- It may only be enabled (`DEMO_MODE=true`) in non-production environments (such as `APP_ENV=staging` on `refundflow-api`) paired with `PAYMENT_GATEWAY_PROVIDER=mock`. Application startup rejects `DEMO_MODE=true` when `APP_ENV=production` or when any live payment gateway provider (`http`, `razorpay`) is configured.
- When `DEMO_MODE=true` and `OIDC_JIT_CUSTOMER_ONBOARDING=true`, a genuinely new OIDC-authenticated customer receives exactly **one clearly labeled synthetic ₹100.00 order** (`[Demo Data]`, `INR`, `demo_card`, `mock` provider) and **one linked `completed` mock payment** atomically during first login.
- Existing customers and concurrent duplicate logins do **not** receive extra or duplicate demo orders, and no real money movement or real refund execution ever occurs.

Do not submit real customer financial data or expect real-money refunds from this demo. Payment and email integrations are configured for mock/demo behavior in the current milestone.

### Customer-owned order selector

In the Customer Portal (**Request a Refund**), customers no longer need to guess internal `Order ID` or `Payment Transaction ID` values:

- The UI queries `GET /api/v1/orders`, which resolves `customer_id` exclusively from the authenticated session (explicit `?customer_id=` query parameters are rejected with HTTP `422`).
- Customers see a selector populated with their own orders, linked payments, payment status (`completed`, `pending`, etc.), existing refund notices, clear empty-state guidance when no orders exist, and explicit `[Demo Data]` badges for synthetic `DEMO_MODE` records.
- Selected order and payment IDs prefill the refund submission form, while backend ownership checks, policy/fraud/evidence agents, and mandatory authorized human approval remain strictly enforced.

### Persistent customer evidence storage

VIRA AI stores uploaded customer evidence files durably in PostgreSQL `BYTEA` (`evidence_attachments`, Alembic revision `a7b8c9d0e1f2`)—with no Cloudflare R2, S3, or external object-storage dependency:

- **Supported types & limits:** Accepts PNG, JPG/JPEG, WEBP, and PDF files up to `5 MB` per file (`MAX_EVIDENCE_FILE_BYTES = 5242880`) and at most `5` attachments per refund (`MAX_EVIDENCE_FILES_PER_REFUND = 5`), enforced atomically via `SELECT ... FOR UPDATE` and duplicate SHA-256 checks scoped per refund.
- **Validation & safety:** Files are uploaded one at a time via `POST /api/v1/refunds/{refund_id}/evidence/files` with filename sanitization, magic-byte file-signature verification, and extension cross-checking. Uploading evidence attaches files for human inspection (`image_contents_verified=False`) and never auto-verifies image contents or auto-approves/executes refunds.
- **Reviewer access & UI:** Authorized reviewers inspect uploaded attachment metadata (`ReviewDetailResponse` / `GET /api/v1/reviews/{approval_id}/evidence`) without loading `BYTEA` columns and fetch binary previews/downloads on demand via `GET /api/v1/reviews/{approval_id}/evidence/{attachment_id}/content` strictly after claiming the approval.
- **Legacy note:** Evidence submissions created prior to migration `a7b8c9d0e1f2` recorded text metadata only; old binary files were never stored and are not recoverable.

## Run locally

### Prerequisites

- Python 3.11
- Docker Desktop
- Git

### 1. Clone the repository

```powershell
git clone https://github.com/varnitkumar4/RefundFlow-AI.git
cd RefundFlow-AI
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv vira_env
.\vira_env\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Review `.env` and set your local database credentials (`POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`). The `.env.example` template uses `APP_ENV=development`, `DEMO_MODE=false`, and mock providers (`LLM_PROVIDER=mock`, `PAYMENT_GATEWAY_PROVIDER=mock`, `EMAIL_PROVIDER=mock`, `RAG_EMBEDDING_PROVIDER=mock`) by default.

**Optional local Groq LLM configuration:** unlike the hosted Render demo (which runs with `LLM_PROVIDER=mock`), you can use Groq locally by setting the following in `.env`:

```env
LLM_PROVIDER=groq
LLM_MODEL_NAME=openai/gpt-oss-120b
GROQ_API_KEY=your-groq-api-key
LLM_TIMEOUT_SECONDS=30.0
LLM_MAX_RETRIES=2
```

Create or manage a key in the [Groq Console](https://console.groq.com/). Keep credentials private: never commit `.env`, paste keys into issues, or expose secrets in screenshots or logs.

To use the deterministic mock LLM instead:

```env
LLM_PROVIDER=mock
```

### 5. Start PostgreSQL

```powershell
docker compose up -d
```

### 6. Apply database migrations

```powershell
python -m alembic upgrade head
```

### 7. Configure local development authentication

For local development only, configure development tokens and reviewer allowlists in the PowerShell session used to start the API. Replace placeholders with locally generated development values. Do not reuse these values in a hosted environment.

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

### 8. Start the FastAPI backend

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

### 9. Start the Streamlit frontend

Open a second terminal, activate the virtual environment, and run:

```powershell
.\vira_env\Scripts\Activate.ps1
python -m streamlit run app.py --server.port 8501
```

Local URLs:

- Streamlit UI: http://localhost:8501
- FastAPI: http://127.0.0.1:8000

See [`.env.example`](.env.example) for the environment-variable reference.

## Authentication

The deployed application uses **Auth0 OIDC** for sign-in. The API validates access tokens using the configured issuer, audience, and JWKS endpoint. Application roles include:

- `customer`
- `human_reviewer`
- `finance_reviewer`
- `admin`

Customer onboarding and privileged-role authorization are handled separately (`OIDC_JIT_CUSTOMER_ONBOARDING=true`). Public customer signup resolves the customer record from verified OIDC `sub` and verified email only, resolves `customer_id` server-side from PostgreSQL, and never grants `human_reviewer`, `finance_reviewer`, or `admin` privileges. Privileged users must be provisioned and authorized through the configured role claims and backend allowlists (`VIRA_AUTHORIZED_REVIEWERS`, `VIRA_AUTHORIZED_FINANCE_REVIEWERS`, `VIRA_AUTHORIZED_OPS_USERS`).

For local-only development, the token-based configuration above may be used where enabled. Never use development tokens in a public deployment.

## Tests

Run the test suites from the repository root:

```powershell
python -m pytest tests/unit -v
python -m pytest tests/integration -v
python -m pytest tests/e2e_browser -v
python -m pytest -v
```

For commit `37fe0cd`, the targeted 37-test customer order selector, `DEMO_MODE`, OIDC JIT onboarding, UI, and customer CRUD subset passed locally against PostgreSQL (**37 passed, 0 failed, 0 skipped** across `tests/unit/test_customer_crud.py`, `tests/unit/test_api_foundation.py`, `tests/unit/test_ui_api_client_and_auth.py`, `tests/unit/test_ui_dashboards.py`, `tests/integration/test_api_refunds_integration.py`, and `tests/integration/test_oidc_security_integration.py`). Re-run `python -m pytest -v` against a running PostgreSQL instance to verify the full suite in your checkout.

## Repository structure

```text
RefundFlow-AI/
├── src/
│   ├── agents/          # Specialized analysis agents
│   ├── api/             # FastAPI routes and authentication
│   ├── database/        # Models and persistence
│   ├── graph/           # LangGraph orchestration
│   ├── rag/             # Policy retrieval and vector search
│   ├── services/        # Refund, approval, payment, reconciliation
│   ├── ui/              # Streamlit dashboard components
│   └── utils/           # Logging, metrics, utilities
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e_browser/
├── docs/                # Architecture, security, operations docs
├── alembic/             # Database migrations
├── deploy/              # Deployment configuration
├── scripts/             # Operational scripts
├── app.py               # Streamlit entry point
├── render.yaml          # Render Free Web Services blueprint
├── Dockerfile
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Limitations and production readiness

**VIRA AI is a deployed demonstration project, not a production-ready refund processing service.**

- The current hosted demo uses mock payment and email behavior; it is not configured to issue real refunds.
- Render Free services can sleep after inactivity, so cold starts may affect response times.
- The hosted ChromaDB filesystem is not persistent across ephemeral service restarts unless separately configured with durable storage, so policy chunks are re-indexed on boot; customer evidence attachments are stored persistently in PostgreSQL `BYTEA` (`evidence_attachments`, bounded to 5 files × 5 MB per refund to respect Neon free-tier storage limits).
- Legacy evidence submissions prior to migration `a7b8c9d0e1f2` did not persist binary files and cannot be recovered retroactively.
- The current Render and Neon regions are different, which can increase database latency.
- Production use would require a reviewed payment-provider integration, reliable email delivery, durable vector/file storage, backups and recovery drills, monitoring and alerting, data-retention controls, and a completed security/release review.

The included demo policy documents are fictional examples for development and testing, not real company policies or legal advice. Review the [Release Checklist](docs/release_checklist.md) before considering any production rollout.

## Documentation

- [Architecture](docs/architecture.md)
- [Security](docs/security.md)
- [Privacy and Retention](docs/privacy_and_retention.md)
- [Deployment and Recovery](docs/deployment_and_recovery.md)
- [Render Deployment](docs/render_deployment.md)
- [Operations Runbook](docs/operations_runbook.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Release Checklist](docs/release_checklist.md)

## Author

**Varnit Kumar**

[GitHub Profile](https://github.com/varnitkumar4) · [Project Repository](https://github.com/varnitkumar4/RefundFlow-AI)

---

*Built as a practical project exploring multi-agent AI orchestration, RAG, workflow automation, financial safeguards, and human-supervised decision systems.*
