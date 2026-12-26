# VIRA AI – Intelligent Refund Management System

**AI-Powered · Multi-Agent Architecture · RAG · LangGraph · Human-in-the-Loop**

VIRA AI (Varnit Intelligent Refund Agent) is an AI-powered refund management and orchestration system. It analyzes refund requests, retrieves relevant policies, detects potential fraud and duplicate claims, evaluates submitted evidence, and helps authorized human reviewers make informed decisions.

Built with **Python, LangGraph, LangChain, FastAPI, Streamlit, PostgreSQL, and ChromaDB**, VIRA AI combines specialized AI agents with deterministic business rules and mandatory human authorization.

> **Core principle:** AI analyzes and recommends. Authorized humans approve. Payment execution happens only after verified human approval.

---

## Project Highlights

- Five parallel AI agents for policy analysis, fraud detection, sentiment analysis, duplicate detection, and evidence verification.
- Policy RAG for retrieving relevant refund policies and grounding analysis.
- Mandatory Human-in-the-Loop (HITL) approval before every payment execution.
- Evidence collection with workflow pause and resume.
- Idempotent request handling and duplicate-refund protection.
- Maximum of three total payment attempts.
- Manual reconciliation for unknown payment outcomes and exhausted attempts.
- PostgreSQL-backed durable LangGraph workflow checkpoints.
- Role-separated dashboards for customers, human reviewers, finance reviewers, and operations.
- Audit logging, operational metrics, health checks, and alert handling.

## Architecture

```mermaid
flowchart TD
    A[Customer / Webhook] --> B[FastAPI Ingestion]
    B --> C[Validation & Order / Payment Verification]
    C --> D[Customer Context]
    D --> E[LangGraph Orchestrator]

    E --> F1[Policy RAG Agent]
    E --> F2[Fraud Detection Agent]
    E --> F3[Sentiment Analysis Agent]
    E --> F4[Duplicate Refund Agent]
    E --> F5[Evidence Verification Agent]

    F1 --> G[Aggregate Agent Results]
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G

    G --> H[Deterministic Eligibility & Routing]
    H --> I[Authorized Human Review]
    I -->|Approved| J[Payment Execution]
    I -->|Rejected| K[Audit & Closure]
    I -->|More Evidence| L[Evidence Collection]
    L --> E

    J -->|Success| K
    J -->|Unknown / Attempts Exhausted| M[Manual Reconciliation]
    M --> K
    K --> N[Notification & Audit Trail]

    O[(PostgreSQL)] --- E
    P[(ChromaDB)] --- F1
```

## The Five AI Agents

| Agent | Responsibility |
|---|---|
| **Policy RAG Agent** | Retrieves relevant refund policies and analyzes policy compliance. |
| **Fraud Detection Agent** | Identifies suspicious patterns and potential fraud signals. |
| **Sentiment Analysis Agent** | Analyzes customer sentiment and communication context. |
| **Duplicate Refund Agent** | Detects duplicate or repeated refund requests. |
| **Evidence Verification Agent** | Analyzes submitted evidence and identifies verification requirements. |

All five agents provide advisory analysis. They cannot independently approve refunds or execute payments.

## End-to-End Workflow

1. **Request ingestion:** Accept authenticated refund requests or verified webhook events.
2. **Validation:** Validate request data, order ownership, payment status, and refund amount.
3. **Customer context:** Load relevant customer refund history.
4. **Parallel analysis:** Run the five specialized agents through LangGraph.
5. **Eligibility evaluation:** Apply deterministic business rules to the analysis results.
6. **Human review:** Route the request to an authorized human reviewer.
7. **Payment execution:** Execute only after verified human approval.
8. **Reconciliation:** Route unknown payment outcomes and exhausted attempts to finance review.
9. **Audit and notification:** Record workflow events and notify relevant users.

## Application Screenshots

### Customer Portal
![VIRA AI Customer Portal](docs/images/customer-portal.png)

### Human Reviewer Dashboard
![VIRA AI Human Reviewer Dashboard](docs/images/human-reviewer-dashboard.png)

### Finance & Reconciliation Dashboard
![VIRA AI Finance Dashboard](docs/images/finance-reconciliation-dashboard.png)

### Operations Dashboard
![VIRA AI Operations Dashboard](docs/images/operations-dashboard.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.11 |
| AI orchestration | LangGraph, LangChain |
| LLM integration | Groq adapter, deterministic mock |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Database | PostgreSQL 16, SQLAlchemy |
| Migrations | Alembic |
| Vector database | ChromaDB |
| Embeddings | Hugging Face / Mock Embeddings |
| Containerization | Docker, Docker Compose |
| Reverse proxy | Nginx |
| Testing | Pytest, browser E2E |

## Financial Safety & Reliability

- Every payment execution requires authorization verified by the backend.
- AI agents and automated actors cannot approve or execute refunds.
- A maximum of **three total payment attempts** is enforced.
- Unknown payment outcomes are routed to manual reconciliation and are never automatically retried.
- Idempotency controls help prevent duplicate refund processing.
- Financial history and audit records are maintained for traceability.
- Missing evidence can trigger an evidence-collection workflow rather than automatic rejection.

## Application Dashboards

The Streamlit application provides role-separated interfaces:

- **Customer Portal:** Submit refund requests, track status, and upload supporting evidence.
- **Human Reviewer:** Review policy findings, risk signals, and evidence; then submit an authorized decision.
- **Finance Reviewer:** Investigate reconciliation cases, inspect payment attempts, and resolve gateway outcomes.
- **Operations Dashboard:** View aggregate operational health, metrics, and alerts.

*Add verified application screenshots or a short demo recording here when available.*

## Local Development Setup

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

Review `.env` and set a local PostgreSQL password and any required development settings. The example file uses mock LLM, payment, email, and embedding providers by default. Never commit `.env`, real credentials, tokens, or secrets.

#### Optional: Configure Groq LLM

By default, the application uses a deterministic mock LLM. To enable real LLM responses through Groq, update the following variables in your local `.env` file:

```env
LLM_PROVIDER=groq
LLM_MODEL_NAME=openai/gpt-oss-120b
GROQ_API_KEY=your-groq-api-key
```

Get your API key from [Groq Console](https://console.groq.com/).

Keep your API key private. Never commit your `.env` file or expose API credentials in source code, logs, or screenshots.

To switch back to the mock LLM, set:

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

### 7. Configure development authentication

For local development only, configure development tokens and reviewer allowlists in the PowerShell session used to start the API. Replace all token placeholders with locally generated values.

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

These development tokens are not suitable for production. Production requires OIDC authentication and separately provisioned authorization allowlists and secrets.

#### Optional: Keycloak OIDC Login & Razorpay Test Mode

- **Keycloak OIDC (Authorization Code + PKCE in Streamlit, JWT validation in FastAPI):** Set `AUTH_MODE=oidc`, `VIRA_UI_AUTH_MODE=oidc`, `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL`, `OIDC_ROLE_MAP_JSON` (mapping realm/client role names explicitly to `customer`, `human_reviewer`, `finance_reviewer`, or `admin`), `VIRA_OIDC_CLIENT_ID`, and `VIRA_OIDC_REDIRECT_URI` (see [`.env.example`](.env.example) and [docs/security.md](docs/security.md)).
- **Razorpay Test Mode (`PAYMENT_GATEWAY_PROVIDER=razorpay`):** Set `RAZORPAY_TEST_MODE=true`, `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, and `RAZORPAY_WEBHOOK_SECRET` in local `.env` (never live `rzp_live_*` keys in development/test). Refund creation sends `X-Refund-Idempotency` and zero auto-retries; incoming Razorpay webhooks verify `X-Razorpay-Signature` against raw request bytes before JSON parsing and deduplicate via `X-Razorpay-Event-Id` (or SHA-256 fallback) at `POST /api/v1/webhooks/razorpay`.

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

Local endpoints:

- API: http://127.0.0.1:8000
- Streamlit: http://localhost:8501

For the complete environment-variable reference and advanced configuration, see [`.env.example`](.env.example) and the documentation below.

## Running Tests

Run the test suites with:

```powershell
python -m pytest tests/unit -v
python -m pytest tests/integration -v
python -m pytest tests/e2e_browser -v
python -m pytest -v
```

**Previously verified test result:** 306 passed, 0 failed, and 0 skipped across unit, integration, and browser E2E tests. Re-run the suite against the current checkout to reproduce these results.

## Repository Structure

```text
RefundFlow-AI/
├── src/
│   ├── agents/          # Five specialized AI agents
│   ├── api/             # FastAPI routes and authentication
│   ├── database/        # Database models and persistence
│   ├── graph/           # LangGraph workflow orchestration
│   ├── rag/             # Policy RAG and vector retrieval
│   ├── services/        # Refund, approval, payment, reconciliation
│   ├── ui/              # Streamlit dashboard components
│   └── utils/           # Logging, metrics, and utilities
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e_browser/
├── docs/                # Architecture, security, and operations docs
├── alembic/             # Database migrations
├── deploy/              # Deployment and Nginx configuration
├── scripts/             # Operational and maintenance scripts
├── app.py               # Streamlit entry point
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Security & Production Readiness

The project includes security-oriented controls such as OIDC/JWKS authentication support, role-based authorization, webhook HMAC verification, replay protection, rate limiting, secret handling, health checks, operational metrics, and audit logging.

**Production deployment is not yet complete.** The current milestone integrates deterministic mock payment and email providers; no real payment processor or email provider is integrated. A production rollout still requires real external provider integrations and credentials, OIDC configuration, valid TLS certificates, approved data-retention policies, off-host encrypted backups, and configured operational schedulers.

The demo policy documents are fictional examples for local development and testing, not real company or legal refund policies.

Review the [Release Checklist](docs/release_checklist.md) before any production deployment.

## Detailed Documentation

- [Architecture](docs/architecture.md)
- [Security](docs/security.md)
- [Privacy & Retention](docs/privacy_and_retention.md)
- [Deployment & Recovery](docs/deployment_and_recovery.md)
- [Operations Runbook](docs/operations_runbook.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Release Checklist](docs/release_checklist.md)

## Author

**Varnit Kumar**

[GitHub Profile](https://github.com/varnitkumar4) · [Project Repository](https://github.com/varnitkumar4/RefundFlow-AI)

---

*Built as a practical exploration of multi-agent AI orchestration, RAG, workflow automation, financial safety, and human-supervised decision systems.*
