from decimal import Decimal

import pytest

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentContext,
    SubmittedEvidenceMetadata,
)
from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import create_refund, update_refund_status
from src.database.models import (
    AuditLog,
    Customer,
    HumanApproval,
    Notification,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
)
from src.graph import (
    AGGREGATE_NODE_NAME,
    PARALLEL_AGENT_NODE_NAMES,
    build_eligibility_kwargs,
    run_parallel_agent_analysis,
)
from src.rag import (
    DEFAULT_POLICIES_DIR,
    MockEmbeddingProvider,
    chunk_policy_documents,
    index_policy_chunks,
    load_policy_documents,
)
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.order_verification import verify_order
from src.services.payment_verification import verify_payment


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup_customer_graph(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest)
            .filter(RefundRequest.order_id.in_(order_ids))
            .all()
        ]
        if refund_ids:
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(Notification).filter(
                Notification.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(ReconciliationCase).filter(
                ReconciliationCase.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(PaymentAttempt).filter(
                PaymentAttempt.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(HumanApproval).filter(
                HumanApproval.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(RefundRequest).filter(
                RefundRequest.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
        db.query(PaymentTransaction).filter(
            PaymentTransaction.order_id.in_(order_ids)
        ).delete(synchronize_session=False)
        db.query(Order).filter(Order.order_id.in_(order_ids)).delete(
            synchronize_session=False
        )
    if customer_ids:
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def test_integration_parallel_langgraph_real_agents_postgres_and_chromadb(db, tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = tmp_path / "chroma_langgraph_int"
    collection_name = "langgraph_int_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )

    email = "langgraph.parallel.int@example.com"
    existing_cust = db.query(Customer).filter(Customer.email == email).first()
    if existing_cust is not None:
        existing_orders = [
            o.order_id
            for o in db.query(Order).filter(Order.customer_id == existing_cust.customer_id).all()
        ]
        _cleanup_customer_graph(db, [existing_cust.customer_id], existing_orders)

    created_cust_ids: list[int] = []
    created_order_ids: list[int] = []
    try:
        cust = create_customer(
            db, CustomerCreate(name="LangGraph Parallel Int", email=email)
        )
        created_cust_ids.append(cust.customer_id)

        order1 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("80.00"))
        )
        created_order_ids.append(order1.order_id)
        order2 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("150.00"))
        )
        created_order_ids.append(order2.order_id)
        order3 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("200.00"))
        )
        created_order_ids.append(order3.order_id)
        order4 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("95.00"))
        )
        created_order_ids.append(order4.order_id)

        pay4 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order4.order_id,
                payment_amount=Decimal("95.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        # Historical rejected refund on order1 for PostgreSQL verification
        pay1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order1.order_id,
                payment_amount=Decimal("80.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        rej = create_refund(
            db,
            RefundRequestCreate(
                order_id=order1.order_id,
                transaction_id=pay1.transaction_id,
                refund_amount=Decimal("40.00"),
                refund_reason="Previous rejected item",
            ),
        )
        update_refund_status(db, rej.refund_id, "rejected")

        rej4 = create_refund(
            db,
            RefundRequestCreate(
                order_id=order4.order_id,
                transaction_id=pay4.transaction_id,
                refund_amount=Decimal("25.00"),
                refund_reason="Previous rejected claim on order 4",
            ),
        )
        update_refund_status(db, rej4.refund_id, "rejected")

        order_ver = verify_order(db, order_id=order4.order_id, customer_id=cust.customer_id)
        pay_ver = verify_payment(
            db,
            transaction_id=pay4.transaction_id,
            order_id=order4.order_id,
            refund_amount=Decimal("95.00"),
        )
        db.commit()

        before_refunds = (
            db.query(RefundRequest)
            .filter(RefundRequest.order_id.in_(created_order_ids))
            .count()
        )
        before_audits = db.query(AuditLog).count()
        before_approvals = db.query(HumanApproval).count()
        before_attempts = db.query(PaymentAttempt).count()

        ctx = AgentContext(
            customer_id=cust.customer_id,
            order_id=order4.order_id,
            transaction_id=pay4.transaction_id,
            refund_amount=Decimal("95.00"),
            payment_amount=Decimal("95.00"),
            refund_reason="Damaged ceramic lamp arrived cracked inside crushed shipping box",
            customer_message="I am very disappointed and frustrated with the shipping damage delay.",
            order_verification=order_ver,
            payment_verification=pay_ver,
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp base inside crushed shipping box",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        )

        result = run_parallel_agent_analysis(
            ctx,
            persist_directory=persist_dir,
            collection_name=collection_name,
            embedding_provider=provider,
            min_similarity=0.2,
            session_factory=SessionLocal,
        )

        # Verify topology execution and disjoint state population
        assert set(result.agent_results.keys()) == set(REQUIRED_AGENT_NAMES)
        assert result.executed_nodes[-1] == AGGREGATE_NODE_NAME
        assert set(result.executed_nodes[:5]) == set(PARALLEL_AGENT_NODE_NAMES)
        for name, state_key in AGENT_STATE_KEYS.items():
            assert result.state[state_key] is not None
            assert result.state[state_key].agent_name == name

        # Verify real ChromaDB RAG retrieval & real PostgreSQL lookups succeeded concurrently
        assert result.agent_results["policy_rag"].status == "completed"
        assert len(result.agent_results["policy_rag"].cited_policy_ids) >= 1
        assert result.agent_results["evidence_verification"].evidence_status == "sufficient"
        assert result.agent_results["duplicate_refund"].is_duplicate is False
        assert rej4.refund_id in result.agent_results["duplicate_refund"].rejected_historical_refund_ids
        assert "repeated_rejected_claims" in result.agent_results["fraud_detection"].risk_signals
        assert result.agent_results["sentiment_analysis"].sentiment == "frustrated"

        # Verify aggregation & eligibility boundary safety invariants
        assert result.aggregated_analysis.total_expected_agents == 5
        assert result.aggregated_analysis.successful_agent_count == 5
        assert result.aggregated_analysis.incomplete_analysis is False
        assert result.requires_human_review is True
        assert result.can_auto_approve is False
        assert result.can_execute_refund is False
        assert result.eligibility_recommendation.can_auto_approve is False
        assert result.eligibility_recommendation.can_execute_refund is False

        assert result.agent_results["fraud_detection"].risk_level == "high"
        assert result.eligibility_recommendation.fraud_risk_level == "high"

        elig_kwargs = build_eligibility_kwargs(ctx, result.eligibility_recommendation)
        assert elig_kwargs["order_id"] == order4.order_id
        # Guardrail: high fraud risk prevents policy_compliant=True and holds for manual review
        assert elig_kwargs["policy_compliant"] is None

        # Verify strictly read-only execution: zero rows created or mutated in DB
        assert (
            db.query(RefundRequest)
            .filter(RefundRequest.order_id.in_(created_order_ids))
            .count()
            == before_refunds
        )
        assert db.query(AuditLog).count() == before_audits
        assert db.query(HumanApproval).count() == before_approvals
        assert db.query(PaymentAttempt).count() == before_attempts
    finally:
        _cleanup_customer_graph(db, created_cust_ids, created_order_ids)


def test_integration_parallel_langgraph_clean_low_risk_sets_policy_compliant_true(db, tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = tmp_path / "chroma_langgraph_clean"
    collection_name = "langgraph_clean_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )

    email = "langgraph.clean.int@example.com"
    existing_cust = db.query(Customer).filter(Customer.email == email).first()
    if existing_cust is not None:
        existing_orders = [
            o.order_id
            for o in db.query(Order).filter(Order.customer_id == existing_cust.customer_id).all()
        ]
        _cleanup_customer_graph(db, [existing_cust.customer_id], existing_orders)

    created_cust_ids: list[int] = []
    created_order_ids: list[int] = []
    try:
        cust = create_customer(
            db, CustomerCreate(name="LangGraph Clean Int", email=email)
        )
        created_cust_ids.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("95.00"))
        )
        created_order_ids.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("95.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        order_ver = verify_order(db, order_id=order.order_id, customer_id=cust.customer_id)
        pay_ver = verify_payment(
            db,
            transaction_id=pay.transaction_id,
            order_id=order.order_id,
            refund_amount=Decimal("95.00"),
        )
        db.commit()

        ctx = AgentContext(
            customer_id=cust.customer_id,
            order_id=order.order_id,
            transaction_id=pay.transaction_id,
            refund_amount=Decimal("95.00"),
            payment_amount=Decimal("95.00"),
            refund_reason="Damaged ceramic lamp arrived cracked inside crushed shipping box",
            customer_message="I would like to request a refund for this damaged delivery.",
            order_verification=order_ver,
            payment_verification=pay_ver,
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp base inside crushed shipping box",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        )
        result = run_parallel_agent_analysis(
            ctx,
            persist_directory=persist_dir,
            collection_name=collection_name,
            embedding_provider=provider,
            min_similarity=0.2,
            session_factory=SessionLocal,
        )
        assert result.aggregated_analysis.incomplete_analysis is False
        assert result.agent_results["fraud_detection"].risk_level == "low"
        assert result.eligibility_recommendation.policy_compliant is True
        assert result.can_auto_approve is False
        assert result.can_execute_refund is False
    finally:
        _cleanup_customer_graph(db, created_cust_ids, created_order_ids)
