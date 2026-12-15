
# VIRA AI – RefundFlow AI Architecture

## 1. Project Overview

VIRA AI (Varnit Intelligent Refund Agent) is an AI-powered refund management and resolution system.

It uses LangGraph to orchestrate multiple AI agents, analyze refund requests, calculate eligibility, and manage refund workflows with mandatory Human-in-the-Loop approval.

## 2. Technology Stack

- Python 3.11
- LangGraph – Agent workflow orchestration
- LangChain – LLM integration and tools
- Groq – LLM provider
- Streamlit – Frontend
- PostgreSQL – Structured data storage
- Docker – Local database environment
- ChromaDB – Vector database for Policy RAG
- LangSmith – Tracing and monitoring
- GitHub – Version control

## 3. Workflow Architecture

### Stage 1: Refund Request Ingestion

1. receive_refund_request
2. validate_request
3. is_valid

Routing:
- No → handle_invalid_request → END
- Yes → fetch_order_payment

### Stage 2: Verification and Customer Memory

1. fetch_order_payment
2. load_customer_memory

Retrieve relevant order, payment, and customer history information.

### Stage 3: Parallel AI Analysis

Five independent analysis nodes execute in parallel:

1. policy_retrieval – Retrieves relevant refund policies.
2. fraud_detection – Identifies suspicious refund activity.
3. sentiment_analysis – Analyzes customer sentiment.
4. duplicate_refund_check – Checks for duplicate refund requests.
5. evidence_verification – Verifies submitted evidence.

All results are passed to aggregate_analysis.

### Stage 4: Eligibility and Routing

1. aggregate_analysis
2. calculate_eligibility
3. route_refund

Possible routes:

- Ineligible → reject_refund
- High Risk / High Value → human_review
- Eligible Low Risk → prepare_approval_summary → human_review
- Missing Evidence → request_customer_evidence

### Stage 5: Human-in-the-Loop Approval

Nodes:

1. human_review
2. human_decision

Possible human decisions:

- Reject → reject_refund
- Approve → execute_refund
- Need Evidence → request_customer_evidence

IMPORTANT:
Every refund requires authorized human approval.
AI eligibility does not authorize payment execution.

### Stage 6: Refund Execution and Verification

Nodes:

1. execute_refund
2. verify_transaction
3. transaction_status

Transaction outcomes:

- Success → send_notification
- Failed → retry_or_reconcile

Retry routing:

- Retry Available – Count < 3 → retry payment execution.
- Exhausted – Count = 3 → manual_reconciliation.

Maximum three total payment attempts are permitted, including the initial attempt.

### Stage 7: Manual Reconciliation

Nodes:

1. manual_reconciliation
2. reconciliation_status

Possible outcomes:

- Resolved → send_notification
- Unresolved → escalate_to_finance

### Stage 8: Evidence Collection

request_customer_evidence sends an evidence request to the customer.

Workflow ends in an awaiting-customer state.
The request can be resumed when the required evidence is received.

### Stage 9: Final Operations

Nodes:

1. reject_refund
2. send_notification
3. escalate_to_finance
4. update_database_audit
5. update_memory_analytics

Final successful or terminal business outcomes update the database audit and customer memory analytics before END.

## 4. Critical Business Rules

1. Every refund requires authorized human approval.
2. No automatic refund execution is permitted.
3. Maximum three total payment attempts.
4. Duplicate refund execution must be prevented.
5. Missing evidence must be requested from the customer.
6. Unresolved payment reconciliation must be escalated to Finance.
7. Important refund decisions and transactions must be audited.

## 5. Development Principles

- Modular architecture.
- Parallel execution of independent AI agents.
- Human-controlled financial decisions.
- Secure environment variable management.
- Local-first development.
- Unit and integration testing.
- LangSmith workflow monitoring.

## 6. Project Development Status

Phase 1 – Architecture and Project Setup: In Progress.

Phase 2 onwards: Pending.
