"""PostgreSQL integration tests for privacy anonymization, checkpoint pruning, and advisory locks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import struct
import uuid

from sqlalchemy import text

from src.database.connection import SessionLocal, engine
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.refund import create_refund
from src.database.models import (
    AuditLog,
    Customer,
    Notification,
    Order,
    PaymentTransaction,
    RefundRequest,
    WorkflowThread,
)
from src.graph.checkpointer import PostgresCheckpointerManager
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.refund import RefundRequestCreate
from src.services.privacy_retention import (
    RetentionPolicyConfig,
    anonymize_customer_pii,
    cleanup_terminal_workflow_checkpoints,
)


def test_postgres_checkpoint_retention_advisory_lock_and_anonymization():
    created_customers: list[int] = []
    created_orders: list[int] = []
    thread_ids: list[str] = []

    with SessionLocal() as db:
        try:
            cust = create_customer(
                db,
                CustomerCreate(
                    name="PG Privacy Test",
                    email=f"pg.priv.{uuid.uuid4().hex[:6]}@example.com",
                ),
            )
            created_customers.append(cust.customer_id)
            order = create_order(
                db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("45.00"))
            )
            created_orders.append(order.order_id)
            pay = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=order.order_id,
                    payment_amount=Decimal("45.00"),
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            refund = create_refund(
                db,
                RefundRequestCreate(
                    order_id=order.order_id,
                    transaction_id=pay.transaction_id,
                    refund_amount=Decimal("45.00"),
                    refund_reason="Closed item return",
                    idempotency_key=f"pg-priv-{uuid.uuid4().hex[:8]}",
                ),
            )
            refund.refund_status = "completed"
            tid = f"pg-priv-tid-{uuid.uuid4().hex[:8]}"
            thread_ids.append(tid)
            old_ts = datetime.now(timezone.utc) - timedelta(days=60)
            db.add(
                WorkflowThread(
                    thread_id=tid,
                    refund_id=refund.refund_id,
                    customer_id=cust.customer_id,
                    workflow_status="completed",
                    created_at=old_ts,
                    updated_at=old_ts,
                )
            )
            db.commit()

            # Cross-worker advisory lock contention skips cleanly without failing
            lock_key = struct.unpack(
                ">q", hashlib.sha256(b"vira-checkpoint-retention-cleanup").digest()[:8]
            )[0]
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as holder:
                assert holder.execute(
                    text("SELECT pg_try_advisory_lock(:k)"), {"k": lock_key}
                ).scalar() is True
                try:
                    contended = cleanup_terminal_workflow_checkpoints(
                        session_factory=SessionLocal,
                        actor_id="privacy_officer",
                        authorizer=lambda aid: aid == "privacy_officer",
                        policy_config=RetentionPolicyConfig(
                            legal_policy_approved=True,
                            resolved_checkpoint_prune_after_days=30,
                        ),
                        dry_run=False,
                    )
                    assert contended.skipped_locked is True
                    assert contended.pruned_count == 0
                finally:
                    holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": lock_key})

            # Dry-run & real anonymization preserve PG order & refund records
            dry = anonymize_customer_pii(
                db,
                customer_id=cust.customer_id,
                actor_id="privacy_officer",
                authorizer=lambda aid: aid == "privacy_officer",
                dry_run=True,
            )
            assert dry.dry_run is True and dry.financial_records_preserved == 3

            real = anonymize_customer_pii(
                db,
                customer_id=cust.customer_id,
                actor_id="privacy_officer",
                authorizer=lambda aid: aid == "privacy_officer",
                policy_config=RetentionPolicyConfig(legal_policy_approved=True),
                dry_run=False,
            )
            assert real.executed is True
            assert real.terminal_threads_targeted == 1
            assert db.query(RefundRequest).filter(RefundRequest.refund_id == refund.refund_id).count() == 1

            # Concurrent cross-worker anonymization + real LangGraph PostgresSaver checkpoint pruning
            cust2 = create_customer(
                db,
                CustomerCreate(
                    name="Concurrent Privacy User",
                    email=f"conc.priv.{uuid.uuid4().hex[:6]}@example.com",
                ),
            )
            cust2_id = cust2.customer_id
            created_customers.append(cust2_id)
            order2 = create_order(
                db, OrderCreate(customer_id=cust2.customer_id, total_amount=Decimal("55.00"))
            )
            created_orders.append(order2.order_id)
            pay2 = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=order2.order_id,
                    payment_amount=Decimal("55.00"),
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            refund2 = create_refund(
                db,
                RefundRequestCreate(
                    order_id=order2.order_id,
                    transaction_id=pay2.transaction_id,
                    refund_amount=Decimal("55.00"),
                    refund_reason="Concurrent Privacy User returned item",
                    idempotency_key=f"conc-priv-{uuid.uuid4().hex[:8]}",
                ),
            )
            refund2.refund_status = "completed"
            tid2 = f"pg-conc-tid-{uuid.uuid4().hex[:8]}"
            thread_ids.append(tid2)
            db.add(
                WorkflowThread(
                    thread_id=tid2,
                    refund_id=refund2.refund_id,
                    customer_id=None,  # verify refund_id lookup works even when customer_id is NULL
                    workflow_status="completed",
                )
            )
            db.commit()

            cp_mgr = PostgresCheckpointerManager()
            try:
                cp_mgr.checkpointer.put(
                    {"configurable": {"thread_id": tid2, "checkpoint_ns": ""}},
                    {
                        "v": 1,
                        "id": f"cp-{uuid.uuid4().hex[:8]}",
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "channel_values": {"customer_message": "Residual checkpoint message"},
                        "channel_versions": {},
                        "versions_seen": {},
                    },
                    {"source": "input", "step": 1, "writes": {}},
                    {},
                )
            finally:
                cp_mgr.close()

            def _anon_worker() -> bool:
                with SessionLocal() as wdb:
                    res = anonymize_customer_pii(
                        wdb,
                        customer_id=cust2_id,
                        actor_id="privacy_officer",
                        authorizer=lambda aid: aid == "privacy_officer",
                        policy_config=RetentionPolicyConfig(
                            legal_policy_approved=True,
                            free_text_anonymization_mode="redact_full",
                        ),
                        dry_run=False,
                    )
                    return res.executed

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_anon_worker)
                f2 = pool.submit(_anon_worker)
                outcomes = [f1.result(), f2.result()]
            assert sorted(outcomes) == [False, True]
            cp_left = db.execute(
                text("SELECT count(*) FROM checkpoints WHERE thread_id = :tid"),
                {"tid": tid2},
            ).scalar()
            assert int(cp_left or 0) == 0
        finally:
            if created_orders:
                rids = [
                    r.refund_id
                    for r in db.query(RefundRequest)
                    .filter(RefundRequest.order_id.in_(created_orders))
                    .all()
                ]
                if rids:
                    db.query(WorkflowThread).filter(WorkflowThread.refund_id.in_(rids)).delete(
                        synchronize_session=False
                    )
                    db.query(Notification).filter(Notification.refund_id.in_(rids)).delete(
                        synchronize_session=False
                    )
                    db.query(AuditLog).filter(AuditLog.refund_id.in_(rids)).delete(
                        synchronize_session=False
                    )
                    db.query(RefundRequest).filter(RefundRequest.refund_id.in_(rids)).delete(
                        synchronize_session=False
                    )
                db.query(PaymentTransaction).filter(
                    PaymentTransaction.order_id.in_(created_orders)
                ).delete(synchronize_session=False)
                db.query(Order).filter(Order.order_id.in_(created_orders)).delete(
                    synchronize_session=False
                )
            if created_customers:
                db.query(Customer).filter(Customer.customer_id.in_(created_customers)).delete(
                    synchronize_session=False
                )
            db.commit()
