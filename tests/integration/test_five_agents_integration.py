from decimal import Decimal

import pytest

from src.agents import (
    AGENT_STATE_KEYS,
    REQUIRED_AGENT_NAMES,
    AgentContext,
    SubmittedEvidenceMetadata,
    aggregate_agent_results,
    collect_agent_results_from_state,
    run_duplicate_refund_agent,
    run_evidence_verification_agent,
    run_fraud_detection_agent,
    run_policy_rag_agent,
    run_sentiment_analysis_agent,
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


def test_integration_all_five_agents_end_to_end_read_only(db, tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = tmp_path / "chroma_five_agents"
    collection_name = "five_agents_test_col"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks=chunks,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_provider=provider,
    )

    existing_cust = (
        db.query(Customer)
        .filter(Customer.email == "five.agent.int@example.com")
        .first()
    )
    if existing_cust is not None:
        existing_orders = [
            o.order_id
            for o in db.query(Order)
            .filter(Order.customer_id == existing_cust.customer_id)
            .all()
        ]
        _cleanup_customer_graph(db, [existing_cust.customer_id], existing_orders)

    created_customer_ids: list[int] = []
    created_order_ids: list[int] = []
    try:
        cust = create_customer(
            db,
            CustomerCreate(
                name="Five Agent Integration",
                email="five.agent.int@example.com",
            ),
        )
        created_customer_ids.append(cust.customer_id)
        order1 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("100.00"))
        )
        created_order_ids.append(order1.order_id)
        order2 = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("120.00"))
        )
        created_order_ids.append(order2.order_id)
        pay1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order1.order_id,
                payment_amount=Decimal("100.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        pay2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order2.order_id,
                payment_amount=Decimal("120.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        # Create two previously rejected refunds on order1 to trigger FraudDetectionAgent signals from real DB
        rej1 = create_refund(
            db,
            RefundRequestCreate(
                order_id=order1.order_id,
                transaction_id=pay1.transaction_id,
                refund_amount=Decimal("50.00"),
                refund_reason="Previous rejected claim one on order",
            ),
        )
        update_refund_status(db, rej1.refund_id, "rejected")
        rej2 = create_refund(
            db,
            RefundRequestCreate(
                order_id=order1.order_id,
                transaction_id=pay1.transaction_id,
                refund_amount=Decimal("50.00"),
                refund_reason="Previous rejected claim two on order",
            ),
        )
        update_refund_status(db, rej2.refund_id, "rejected")

        order_ver = verify_order(db, order_id=order2.order_id, customer_id=cust.customer_id)
        pay_ver = verify_payment(
            db,
            transaction_id=pay2.transaction_id,
            order_id=order2.order_id,
            refund_amount=Decimal("120.00"),
        )
        # Commit verification baseline so read-only short-lived agent sessions see clean rows.
        db.commit()

        before_refund_count = db.query(RefundRequest).filter(
            RefundRequest.order_id.in_([order1.order_id, order2.order_id])
        ).count()

        ctx = AgentContext(
            customer_id=cust.customer_id,
            order_id=order2.order_id,
            transaction_id=pay2.transaction_id,
            refund_amount=Decimal("120.00"),
            payment_amount=Decimal("120.00"),
            refund_reason="Damaged laptop charger arrived with cracked plug and crushed box",
            customer_message="I am frustrated because I still waiting and may need legal action if unresolved.",
            order_verification=order_ver,
            payment_verification=pay_ver,
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked charger plug in crushed box",),
                has_packaging_evidence=True,
                days_since_delivery=3,
                days_since_issue_reported=2,
                evidence_matches_order=True,
            ),
        )

        state = {
            AGENT_STATE_KEYS["policy_rag"]: run_policy_rag_agent(
                ctx,
                persist_directory=persist_dir,
                collection_name=collection_name,
                embedding_provider=provider,
                min_similarity=0.2,
            ),
            AGENT_STATE_KEYS["fraud_detection"]: run_fraud_detection_agent(ctx),
            AGENT_STATE_KEYS["sentiment_analysis"]: run_sentiment_analysis_agent(ctx),
            AGENT_STATE_KEYS["duplicate_refund"]: run_duplicate_refund_agent(ctx),
            AGENT_STATE_KEYS["evidence_verification"]: run_evidence_verification_agent(
                ctx,
                persist_directory=persist_dir,
                collection_name=collection_name,
                embedding_provider=provider,
                min_similarity=0.2,
            ),
        }

        collected = collect_agent_results_from_state(state)
        assert set(collected.keys()) == set(REQUIRED_AGENT_NAMES)

        agg = aggregate_agent_results(collected)
        assert agg.total_expected_agents == 5
        assert agg.present_agent_count == 5
        assert agg.successful_agent_count == 5
        assert agg.incomplete_analysis is False
        assert agg.overall_status == "complete"
        assert agg.requires_human_review is True
        assert agg.can_auto_approve is False
        assert agg.can_execute_refund is False

        # Verify DB-backed FraudDetectionAgent saw the 2 rejected claims
        assert "repeated_rejected_claims" in collected["fraud_detection"].risk_signals
        # Verify Sentiment detected escalation without changing eligibility
        assert collected["sentiment_analysis"].escalation_recommended is True
        assert collected["sentiment_analysis"].urgency == "critical"
        # Verify Evidence detected valid metadata while refusing fabricated image verification
        assert collected["evidence_verification"].evidence_status == "sufficient"
        assert collected["evidence_verification"].image_contents_verified is False

        after_refund_count = db.query(RefundRequest).filter(
            RefundRequest.order_id.in_([order1.order_id, order2.order_id])
        ).count()
        assert after_refund_count == before_refund_count
    finally:
        _cleanup_customer_graph(db, created_customer_ids, created_order_ids)
