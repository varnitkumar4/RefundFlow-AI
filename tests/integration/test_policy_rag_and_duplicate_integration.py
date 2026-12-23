from decimal import Decimal

import pytest

from src.agents import (
    AgentContext,
    SubmittedEvidenceMetadata,
    aggregate_agent_results,
    run_duplicate_refund_agent,
    run_policy_rag_agent,
)
from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import create_payment_attempt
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
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.schemas.refund import RefundRequestCreate


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _create_order_and_payment(
    db,
    email: str,
    amount: Decimal = Decimal("500.00"),
) -> tuple[Customer, Order, PaymentTransaction]:
    customer = create_customer(
        db,
        CustomerCreate(name="Agent Dup Int User", email=email),
    )
    order = create_order(
        db,
        OrderCreate(customer_id=customer.customer_id, total_amount=amount),
    )
    payment = create_payment(
        db,
        PaymentTransactionCreate(
            order_id=order.order_id,
            payment_amount=amount,
            payment_status="completed",
            payment_method="UPI",
        ),
    )
    return customer, order, payment


def _cleanup_customer_tree(db, customer_id: int) -> None:
    db.rollback()
    order_ids = [
        row[0]
        for row in db.query(Order.order_id)
        .filter(Order.customer_id == customer_id)
        .all()
    ]
    if order_ids:
        refund_ids = [
            row[0]
            for row in db.query(RefundRequest.refund_id)
            .filter(RefundRequest.order_id.in_(order_ids))
            .all()
        ]
        if refund_ids:
            db.query(Notification).filter(
                Notification.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(ReconciliationCase).filter(
                ReconciliationCase.refund_id.in_(refund_ids)
            ).delete(synchronize_session=False)
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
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
    db.query(Customer).filter(Customer.customer_id == customer_id).delete(
        synchronize_session=False
    )
    db.commit()


def test_integration_duplicate_agent_no_refund_and_rejected_history_only(db):
    customer, order, payment = _create_order_and_payment(
        db, "agent_dup_clean_001@example.com", amount=Decimal("500.00")
    )
    try:
        ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("200.00"),
            refund_reason="Damaged packaging",
        )

        # 1. No existing refunds -> clean
        res_clean = run_duplicate_refund_agent(ctx, session_factory=SessionLocal)
        assert res_clean.status == "completed"
        assert res_clean.is_duplicate is False
        assert res_clean.duplicate_type == "none"
        assert res_clean.remaining_refundable_amount == Decimal("500.00")
        assert res_clean.can_auto_approve is False
        assert res_clean.can_execute_refund is False

        # 2. Historical rejected refund -> NOT an active duplicate
        rejected = create_refund(
            db,
            RefundRequestCreate(
                order_id=order.order_id,
                transaction_id=payment.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="Initial rejected request",
            ),
        )
        update_refund_status(db, rejected.refund_id, "rejected")

        res_after_rej = run_duplicate_refund_agent(ctx, session_factory=SessionLocal)
        assert res_after_rej.is_duplicate is False
        assert res_after_rej.duplicate_type == "none"
        assert res_after_rej.rejected_historical_refund_ids == [rejected.refund_id]
        assert res_after_rej.remaining_refundable_amount == Decimal("500.00")
        # Read-only: no new refund rows created
        assert db.query(RefundRequest).filter(RefundRequest.order_id == order.order_id).count() == 1
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_duplicate_agent_active_completed_idempotency_and_cross_order(db):
    customer, order_1, payment_1 = _create_order_and_payment(
        db, "agent_dup_cases_001@example.com", amount=Decimal("500.00")
    )
    try:
        # Active refund on order_1 / payment_1
        active_refund = create_refund(
            db,
            RefundRequestCreate(
                order_id=order_1.order_id,
                transaction_id=payment_1.transaction_id,
                refund_amount=Decimal("200.00"),
                refund_reason="Missing item",
                idempotency_key="agent-dup-idem-001",
            ),
        )
        create_payment_attempt(
            db,
            PaymentAttemptCreate(
                refund_id=active_refund.refund_id,
                attempt_number=1,
                attempt_status="failed",
                failure_reason="Temporary failure",
            ),
        )

        # Idempotency replay
        replay_ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order_1.order_id,
            transaction_id=payment_1.transaction_id,
            refund_amount=Decimal("200.00"),
            refund_reason="Missing item",
            idempotency_key="agent-dup-idem-001",
        )
        replay_res = run_duplicate_refund_agent(replay_ctx, session_factory=SessionLocal)
        assert replay_res.is_duplicate is True
        assert replay_res.duplicate_type == "idempotency_replay"
        assert replay_res.conflicting_refund_ids == [active_refund.refund_id]
        assert replay_res.remaining_refundable_amount == Decimal("300.00")
        assert replay_res.prior_attempt_count == 1

        # Idempotency payload conflict
        conflict_ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order_1.order_id,
            transaction_id=payment_1.transaction_id,
            refund_amount=Decimal("350.00"),
            refund_reason="Missing item",
            idempotency_key="agent-dup-idem-001",
        )
        conflict_res = run_duplicate_refund_agent(conflict_ctx, session_factory=SessionLocal)
        assert conflict_res.is_duplicate is True
        assert conflict_res.duplicate_type == "idempotency_conflict"

        # Exact active duplicate without idempotency key
        active_ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order_1.order_id,
            transaction_id=payment_1.transaction_id,
            refund_amount=Decimal("200.00"),
            refund_reason="Missing item",
        )
        active_res = run_duplicate_refund_agent(active_ctx, session_factory=SessionLocal)
        assert active_res.is_duplicate is True
        assert active_res.duplicate_type == "exact_transaction_duplicate"

        # Completed refund detection
        approval = HumanApproval(
            refund_id=active_refund.refund_id,
            reviewer_id="admin_01",
            decision="approved",
        )
        db.add(approval)
        db.commit()
        update_refund_status(db, active_refund.refund_id, "completed")

        completed_res = run_duplicate_refund_agent(active_ctx, session_factory=SessionLocal)
        assert completed_res.is_duplicate is True
        assert completed_res.duplicate_type == "completed_refund_exists"
        assert completed_res.remaining_refundable_amount == Decimal("300.00")

        # Cross-order identical claim detection for the same customer
        order_2 = create_order(
            db,
            OrderCreate(customer_id=customer.customer_id, total_amount=Decimal("500.00")),
        )
        payment_2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order_2.order_id,
                payment_amount=Decimal("500.00"),
                payment_status="completed",
                payment_method="card",
            ),
        )
        cross_ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order_2.order_id,
            transaction_id=payment_2.transaction_id,
            refund_amount=Decimal("200.00"),
            refund_reason="Missing item",
        )
        cross_res = run_duplicate_refund_agent(cross_ctx, session_factory=SessionLocal)
        assert cross_res.is_duplicate is True
        assert cross_res.duplicate_type == "potential_cross_order_duplicate"
        assert cross_res.conflicting_refund_ids == [active_refund.refund_id]

        # Read-only guarantee: no new refund rows created during any check
        assert db.query(RefundRequest).filter(RefundRequest.order_id == order_1.order_id).count() == 1
        assert db.query(RefundRequest).filter(RefundRequest.order_id == order_2.order_id).count() == 0
    finally:
        _cleanup_customer_tree(db, customer.customer_id)


def test_integration_policy_and_duplicate_agents_with_aggregator(db, tmp_path):
    customer, order, payment = _create_order_and_payment(
        db, "agent_m2_agg_001@example.com", amount=Decimal("400.00")
    )
    try:
        provider = MockEmbeddingProvider(dimension=128)
        docs = load_policy_documents(DEFAULT_POLICIES_DIR)
        chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
        persist_dir = tmp_path / "m2_int_chroma"
        index_policy_chunks(
            chunks,
            persist_directory=persist_dir,
            collection_name="m2_int_col",
            embedding_provider=provider,
        )

        ctx = AgentContext(
            customer_id=customer.customer_id,
            order_id=order.order_id,
            transaction_id=payment.transaction_id,
            refund_amount=Decimal("150.00"),
            refund_reason="Unused item standard return within 30 calendar days from delivery",
            submitted_evidence=SubmittedEvidenceMetadata(days_since_delivery=4),
        )
        policy_res = run_policy_rag_agent(
            ctx,
            persist_directory=persist_dir,
            collection_name="m2_int_col",
            embedding_provider=provider,
        )
        dup_res = run_duplicate_refund_agent(ctx, session_factory=SessionLocal)

        agg = aggregate_agent_results([policy_res, dup_res])
        assert agg.present_agent_count == 2
        assert agg.successful_agent_count == 2
        assert agg.incomplete_analysis is True  # 3 remaining agents not implemented yet
        assert agg.can_auto_approve is False
        assert agg.can_execute_refund is False
    finally:
        _cleanup_customer_tree(db, customer.customer_id)
