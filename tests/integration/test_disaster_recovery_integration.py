from decimal import Decimal
import uuid

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from scripts.backup_postgres import create_postgres_backup
from scripts.restore_postgres import _run_psql_admin, restore_postgres_backup
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.config.settings import settings
from src.database.crud.approval import get_approvals_by_refund_id
from src.database.crud.audit import get_audit_logs_by_refund_id
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.crud.payment_attempt import get_payment_attempts_by_refund_id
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
    WorkflowThread,
)
from src.database.schema_guard import (
    PROJECT_ROOT,
    get_expected_alembic_heads,
    verify_database_schema_compatibility,
)
from src.graph.refund_workflow import (
    build_refund_workflow,
    resume_evidence_collection,
    resume_human_review,
    run_refund_workflow,
)
from src.graph.workflow_state import (
    EvidenceResumePayload,
    HumanDecisionResumePayload,
    RefundWorkflowRequest,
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
from src.services.alerting import OperationalAlertManager
from src.services.idempotency_service import (
    check_execution_idempotency,
    create_refund_idempotently,
)
from src.services.manual_reconciliation import create_or_get_reconciliation_case
from src.services.notification_service import MockEmailNotificationProvider
from src.services.payment_gateway import MockPaymentGateway


@pytest.fixture
def db():
    from src.database.connection import SessionLocal

    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def _cleanup_domain_rows(db, customer_ids: list[int], order_ids: list[int]) -> None:
    if order_ids:
        refund_ids = [
            r.refund_id
            for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
        ]
        if refund_ids:
            db.query(WorkflowThread).filter(WorkflowThread.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(AuditLog).filter(AuditLog.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(Notification).filter(Notification.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(ReconciliationCase).filter(ReconciliationCase.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(PaymentAttempt).filter(PaymentAttempt.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(HumanApproval).filter(HumanApproval.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
            db.query(RefundRequest).filter(RefundRequest.refund_id.in_(refund_ids)).delete(
                synchronize_session=False
            )
        db.query(PaymentTransaction).filter(PaymentTransaction.order_id.in_(order_ids)).delete(
            synchronize_session=False
        )
        db.query(Order).filter(Order.order_id.in_(order_ids)).delete(synchronize_session=False)
    if customer_ids:
        db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def _setup_indexed_chroma(tmp_path):
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_dr_{uuid.uuid4().hex[:8]}")
    collection_name = f"dr_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return persist_dir, collection_name, provider


def test_postgres_backup_isolated_restore_and_constraint_integrity(db, tmp_path):
    from src.database.connection import SessionLocal

    dr_db_name = f"refundflow_dr_test_{uuid.uuid4().hex[:8]}"
    created_customers: list[int] = []
    created_orders: list[int] = []
    marker_idem = f"dr-bk-{uuid.uuid4().hex[:8]}"

    try:
        cust = create_customer(
            db, CustomerCreate(name="DR Test Customer", email=f"dr.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_customers.append(cust.customer_id)
        order = create_order(
            db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal("65.00"))
        )
        created_orders.append(order.order_id)
        pay = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=order.order_id,
                payment_amount=Decimal("65.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()

        # Run real workflow up to HITL pause so checkpoints + threads + refund + approval + audit exist
        persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
        auth = DevTokenAuthenticator(
            {
                "t-cust": AuthenticatedCaller(
                    caller_id="cust-dr", role="customer", customer_id=cust.customer_id, is_dev_auth=True
                )
            }
        )
        app = create_app(
            session_factory=SessionLocal,
            persist_directory=persist_dir,
            collection_name=col,
            embedding_provider=provider,
            min_similarity=0.2,
            auto_index_policies=False,
            authenticator=auth,
            default_email_provider=MockEmailNotificationProvider("success"),
        )
        with TestClient(app) as client:
            r_sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer t-cust"},
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "65.00",
                    "refund_reason": "Damaged lamp shade arrived broken",
                    "idempotency_key": marker_idem,
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["broken lamp"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert r_sub.status_code == 202
            refund_id = r_sub.json()["refund_id"]
            thread_id = r_sub.json()["thread_id"]

        # Create real pg_dump backup & restore into isolated database `dr_db_name`
        backup_res = create_postgres_backup(output_dir=tmp_path / "pg_backups")
        assert backup_res.backup_path.exists()
        assert backup_res.checksum_path.exists()

        restore_res = restore_postgres_backup(
            backup_path=backup_res.backup_path,
            target_database=dr_db_name,
            create_target_db=True,
            verify_checksum=True,
        )
        assert restore_res.checksum_verified is True
        assert restore_res.alembic_versions == get_expected_alembic_heads()
        assert restore_res.checkpoint_table_present is True
        assert restore_res.row_counts["refund_requests"] >= 1
        assert restore_res.row_counts["checkpoints"] >= 1

        # Verify restored records & constraints directly against restored DB
        dr_url = URL.create(
            drivername="postgresql+psycopg",
            username=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            database=dr_db_name,
        )
        dr_engine = create_engine(dr_url)
        try:
            with dr_engine.begin() as conn:
                restored_refund = conn.execute(
                    text("SELECT refund_id, refund_status FROM refund_requests WHERE refund_id = :rid"),
                    {"rid": refund_id},
                ).first()
                assert restored_refund is not None
                assert restored_refund[1] == "pending_approval"

                restored_thread = conn.execute(
                    text("SELECT refund_id FROM workflow_threads WHERE thread_id = :tid"),
                    {"tid": thread_id},
                ).first()
                assert restored_thread is not None and restored_thread[0] == refund_id

                # Verify CHECK constraint on payment_attempts (attempt_number BETWEEN 1 AND 3) preserved
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO payment_attempts (refund_id, attempt_number, attempt_status) VALUES (:rid, 4, 'failed')"
                        ),
                        {"rid": refund_id},
                    )
        finally:
            dr_engine.dispose()
    finally:
        try:
            _run_psql_admin(
                sql=f'DROP DATABASE IF EXISTS "{dr_db_name}";',
                user=settings.POSTGRES_USER,
                password=settings.POSTGRES_PASSWORD,
                host=settings.POSTGRES_HOST,
                port=settings.POSTGRES_PORT,
                docker_container="vira_postgres",
            )
        except Exception:
            pass
        _cleanup_domain_rows(db, created_customers, created_orders)


def test_alembic_clean_database_upgrade_downgrade_cycle():
    mig_db = f"refundflow_mig_test_{uuid.uuid4().hex[:8]}"
    _run_psql_admin(
        sql=f'CREATE DATABASE "{mig_db}" OWNER "{settings.POSTGRES_USER}";',
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        docker_container="vira_postgres",
    )
    mig_engine = None
    try:
        mig_url = URL.create(
            drivername="postgresql+psycopg",
            username=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            database=mig_db,
        )
        cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))

        # Override settings target DB cleanly via monkeypatching connection URL in-process?
        # alembic/env.py reads engine from src.database.connection; instead bind url directly via subprocess env!
        import os, subprocess, sys

        sub_env = os.environ.copy()
        sub_env["POSTGRES_DB"] = mig_db

        def _run_alembic(*args: str) -> None:
            proc = subprocess.run(
                [sys.executable, "-m", "alembic", *args],
                cwd=str(PROJECT_ROOT),
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=60,
            )
            assert proc.returncode == 0, f"alembic {' '.join(args)} failed:\n{proc.stdout}"

        _run_alembic("upgrade", "head")
        _run_alembic("downgrade", "-1")
        _run_alembic("upgrade", "head")

        mig_engine = create_engine(mig_url)
        mig_sf = sessionmaker(bind=mig_engine)
        res = verify_database_schema_compatibility(mig_sf, require_alembic_head=True)
        assert res.compatible is True
        assert res.current_versions == get_expected_alembic_heads()

        # Verify safe vs guarded downgrade of d4e5f6a7b8c9 (never silently rounds/drops data):
        with mig_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO customers (customer_id, name, email) VALUES (1, 'Safe Legacy', 'safe_mig@example.com')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO orders (order_id, customer_id, total_amount) VALUES (1, 1, 125.50)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO payment_transactions "
                    "(transaction_id, order_id, payment_amount, payment_status, payment_method, currency) "
                    "VALUES (1, 1, 125.50, 'captured', 'card', NULL)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO refund_requests "
                    "(refund_id, order_id, transaction_id, refund_amount, refund_reason, refund_status) "
                    "VALUES (1, 1, 1, 125.50, 'Legacy 2-decimal compatible row', 'pending')"
                )
            )

        # Compatible 2-decimal NULL-currency rows allow lossless downgrade through d4e5f6a7b8c9 -> c3d4e5f6a7b8
        _run_alembic("downgrade", "c3d4e5f6a7b8")
        _run_alembic("upgrade", "head")

        # 3-decimal amount MUST block downgrade of d4e5f6a7b8c9 fail-closed without silent rounding
        _run_alembic("downgrade", "d4e5f6a7b8c9")
        with mig_engine.begin() as conn:
            conn.execute(
                text("UPDATE refund_requests SET refund_amount = 12.345 WHERE refund_id = 1")
            )
        proc_bad_scale = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "-1"],
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc_bad_scale.returncode != 0
        assert "Refusing unsafe downgrade of d4e5f6a7b8c9" in proc_bad_scale.stdout
        with mig_engine.connect() as conn:
            amt = conn.execute(text("SELECT refund_amount FROM refund_requests WHERE refund_id = 1")).scalar()
            assert Decimal(str(amt)) == Decimal("12.345")
            ver = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver == "d4e5f6a7b8c9"

        # Non-NULL PaymentTransaction.currency MUST also block downgrade of d4e5f6a7b8c9 fail-closed
        with mig_engine.begin() as conn:
            conn.execute(text("UPDATE refund_requests SET refund_amount = 12.34 WHERE refund_id = 1"))
            conn.execute(text("UPDATE payment_transactions SET currency = 'USD' WHERE transaction_id = 1"))
        proc_bad_curr = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "-1"],
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc_bad_curr.returncode != 0
        assert "payment_transactions.currency" in proc_bad_curr.stdout
        with mig_engine.connect() as conn:
            curr_val = conn.execute(
                text("SELECT currency FROM payment_transactions WHERE transaction_id = 1")
            ).scalar()
            assert curr_val == "USD"
            ver2 = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver2 == "d4e5f6a7b8c9"

        # Non-NULL Customer.oidc_sub MUST block downgrade of e5f6a7b8c9d0 fail-closed
        _run_alembic("upgrade", "head")
        _run_alembic("downgrade", "e5f6a7b8c9d0")
        with mig_engine.begin() as conn:
            conn.execute(
                text("UPDATE customers SET oidc_sub = 'auth0|dr-guard-1' WHERE customer_id = 1")
            )
        proc_bad_sub = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "-1"],
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc_bad_sub.returncode != 0
        assert "Refusing unsafe downgrade of e5f6a7b8c9d0" in proc_bad_sub.stdout
        with mig_engine.connect() as conn:
            sub_val = conn.execute(
                text("SELECT oidc_sub FROM customers WHERE customer_id = 1")
            ).scalar()
            assert sub_val == "auth0|dr-guard-1"
            ver3 = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver3 == "e5f6a7b8c9d0"

        # Populated login_activity_events MUST block downgrade of f6a7b8c9d0e1 fail-closed
        _run_alembic("upgrade", "head")
        _run_alembic("downgrade", "f6a7b8c9d0e1")
        with mig_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO login_activity_events (event_type, outcome, caller_id, role, auth_provider) "
                    "VALUES ('login_success', 'success', 'auth0|dr-guard-1', 'customer', 'auth0')"
                )
            )
        proc_bad_login = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "-1"],
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc_bad_login.returncode != 0
        assert "Refusing unsafe downgrade of f6a7b8c9d0e1" in proc_bad_login.stdout
        with mig_engine.connect() as conn:
            row_cnt = conn.execute(
                text("SELECT COUNT(*) FROM login_activity_events")
            ).scalar()
            assert int(row_cnt or 0) == 1
            ver4 = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver4 == "f6a7b8c9d0e1"

        # Populated evidence_attachments MUST block downgrade of a7b8c9d0e1f2 fail-closed
        _run_alembic("upgrade", "head")
        with mig_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO evidence_attachments "
                    "(refund_id, customer_id, filename, content_type, size_bytes, sha256_hash, file_content) "
                    "VALUES (1, 1, 'receipt.png', 'image/png', 24, "
                    "'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', "
                    "decode('89504e470d0a1a0a', 'hex'))"
                )
            )
        proc_bad_ev = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "-1"],
            cwd=str(PROJECT_ROOT),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc_bad_ev.returncode != 0
        assert "Refusing unsafe downgrade of a7b8c9d0e1f2" in proc_bad_ev.stdout
        with mig_engine.connect() as conn:
            ev_cnt = conn.execute(
                text("SELECT COUNT(*) FROM evidence_attachments")
            ).scalar()
            assert int(ev_cnt or 0) == 1
            ver5 = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver5 == "a7b8c9d0e1f2"
    finally:
        if mig_engine is not None:
            mig_engine.dispose()
        _run_psql_admin(
            sql=f'DROP DATABASE IF EXISTS "{mig_db}";',
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            docker_container="vira_postgres",
        )


def test_financial_workflow_disaster_recovery_scenarios(db, tmp_path):
    from src.database.connection import SessionLocal
    from src.graph.checkpointer import PostgresCheckpointerManager

    persist_dir, col, provider = _setup_indexed_chroma(tmp_path)
    created_customers: list[int] = []
    created_orders: list[int] = []

    try:
        cust = create_customer(
            db, CustomerCreate(name="WF DR Cust", email=f"wfdr.{uuid.uuid4().hex[:6]}@example.com")
        )
        created_customers.append(cust.customer_id)

        def _new_paid_order(amount: str):
            o = create_order(db, OrderCreate(customer_id=cust.customer_id, total_amount=Decimal(amount)))
            created_orders.append(o.order_id)
            p = create_payment(
                db,
                PaymentTransactionCreate(
                    order_id=o.order_id,
                    payment_amount=Decimal(amount),
                    payment_method="card",
                    payment_status="completed",
                ),
            )
            db.commit()
            return o, p

        # Scenario 1 & 7: Restart during pending human approval + recovery after succeeded payment
        o1, p1 = _new_paid_order("80.00")
        tid1 = f"dr-wf-1-{uuid.uuid4().hex[:8]}"
        cp_mgr_1 = PostgresCheckpointerManager()
        try:
            wf1 = build_refund_workflow(
                session_factory=SessionLocal,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                default_gateway=MockPaymentGateway("success"),
                default_authorizer=lambda r: r == "alice_reviewer",
                default_email_provider=MockEmailNotificationProvider("success"),
                checkpointer=cp_mgr_1.checkpointer,
            )
            sub_res = run_refund_workflow(
                RefundWorkflowRequest(
                    customer_id=cust.customer_id,
                    order_id=o1.order_id,
                    transaction_id=p1.transaction_id,
                    refund_amount=Decimal("80.00"),
                    refund_reason="Damaged ceramic bowl",
                    idempotency_key=tid1,
                    submitted_evidence={
                        "has_photos": True,
                        "photo_descriptions": ["cracked bowl"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                ),
                compiled_workflow=wf1,
                thread_id=tid1,
            )
            assert sub_res.interrupted is True
            refund1_id = sub_res.refund_id
        finally:
            cp_mgr_1.close()

        # Simulate worker restart: new checkpointer & new workflow instance resumes approval once
        approvals1 = get_approvals_by_refund_id(db, refund1_id)
        cp_mgr_2 = PostgresCheckpointerManager()
        try:
            wf2 = build_refund_workflow(
                session_factory=SessionLocal,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                default_gateway=MockPaymentGateway("success"),
                default_authorizer=lambda r: r == "alice_reviewer",
                default_email_provider=MockEmailNotificationProvider("success"),
                checkpointer=cp_mgr_2.checkpointer,
            )
            app_res = resume_human_review(
                wf2,
                thread_id=tid1,
                decision="approved",
                trusted_reviewer_id="alice_reviewer",
                comments="Approved after restart",
                authorizer=lambda r: r == "alice_reviewer",
                gateway=MockPaymentGateway("success"),
                email_provider=MockEmailNotificationProvider("success"),
            )
            assert app_res.workflow_status == "payment_succeeded"
            assert len(get_payment_attempts_by_refund_id(db, refund1_id)) == 1

            # Scenario 7: Recovery attempt after succeeded payment NEVER executes a second payment
            idem_dup = create_refund_idempotently(
                db,
                RefundRequestCreate(
                    order_id=o1.order_id,
                    transaction_id=p1.transaction_id,
                    refund_amount=Decimal("80.00"),
                    refund_reason="Damaged ceramic bowl",
                    idempotency_key=tid1,
                ),
                customer_id=cust.customer_id,
            )
            assert idem_dup.created is False
            assert idem_dup.is_idempotent_replay is True
            assert idem_dup.refund.refund_id == refund1_id
            exec_guard = check_execution_idempotency(db, refund_id=refund1_id)
            assert exec_guard.can_execute is False
            assert len(get_payment_attempts_by_refund_id(db, refund1_id)) == 1
        finally:
            cp_mgr_2.close()

        # Scenario 2: Restart during evidence collection resumes cleanly without duplicate refund
        o2, p2 = _new_paid_order("55.00")
        tid2 = f"dr-wf-2-{uuid.uuid4().hex[:8]}"
        cp_mgr_e1 = PostgresCheckpointerManager()
        try:
            wf_e1 = build_refund_workflow(
                session_factory=SessionLocal,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                default_email_provider=MockEmailNotificationProvider("success"),
                checkpointer=cp_mgr_e1.checkpointer,
            )
            ev_pause = run_refund_workflow(
                RefundWorkflowRequest(
                    customer_id=cust.customer_id,
                    order_id=o2.order_id,
                    transaction_id=p2.transaction_id,
                    refund_amount=Decimal("55.00"),
                    refund_reason="Damaged glass frame arrived cracked",
                    idempotency_key=tid2,
                    submitted_evidence={
                        "has_photos": False,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                    },
                ),
                compiled_workflow=wf_e1,
                thread_id=tid2,
            )
            assert ev_pause.workflow_status == "awaiting_customer_evidence"
            refund2_id = ev_pause.refund_id
        finally:
            cp_mgr_e1.close()

        cp_mgr_e2 = PostgresCheckpointerManager()
        try:
            wf_e2 = build_refund_workflow(
                session_factory=SessionLocal,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                default_email_provider=MockEmailNotificationProvider("success"),
                checkpointer=cp_mgr_e2.checkpointer,
            )
            ev_resumed = resume_evidence_collection(
                wf_e2,
                thread_id=tid2,
                submitted_evidence={
                    "has_photos": True,
                    "photo_descriptions": ["cracked frame"],
                    "has_packaging_evidence": True,
                    "days_since_delivery": 2,
                    "days_since_issue_reported": 1,
                    "evidence_matches_order": True,
                },
                email_provider=MockEmailNotificationProvider("success"),
            )
            assert ev_resumed.refund_id == refund2_id
            assert ev_resumed.interrupted is True
            assert ev_resumed.refund_status == "pending_approval"
            assert ev_resumed.workflow_status in {
                "awaiting_human_approval",
                "manual_review_required",
            }
        finally:
            cp_mgr_e2.close()

        # Scenario 3 & 6: Unknown payment timeout -> halted in manual reconciliation across restart
        o3, p3 = _new_paid_order("70.00")
        tid3 = f"dr-wf-3-{uuid.uuid4().hex[:8]}"
        cp_mgr_u1 = PostgresCheckpointerManager()
        try:
            wf_u = build_refund_workflow(
                session_factory=SessionLocal,
                persist_directory=persist_dir,
                collection_name=col,
                embedding_provider=provider,
                default_gateway=MockPaymentGateway("exception"),
                default_authorizer=lambda r: r == "alice_reviewer",
                default_email_provider=MockEmailNotificationProvider("success"),
                checkpointer=cp_mgr_u1.checkpointer,
            )
            sub_u = run_refund_workflow(
                RefundWorkflowRequest(
                    customer_id=cust.customer_id,
                    order_id=o3.order_id,
                    transaction_id=p3.transaction_id,
                    refund_amount=Decimal("70.00"),
                    refund_reason="Damaged mug arrived broken",
                    idempotency_key=tid3,
                    submitted_evidence={
                        "has_photos": True,
                        "photo_descriptions": ["broken mug"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 1,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                ),
                compiled_workflow=wf_u,
                thread_id=tid3,
            )
            refund3_id = sub_u.refund_id
            res_u = resume_human_review(
                wf_u,
                thread_id=tid3,
                decision="approved",
                trusted_reviewer_id="alice_reviewer",
                authorizer=lambda r: r == "alice_reviewer",
                gateway=MockPaymentGateway("exception"),
                email_provider=MockEmailNotificationProvider("success"),
            )
            assert res_u.workflow_status == "manual_reconciliation_required"
            assert len(get_payment_attempts_by_refund_id(db, refund3_id)) == 1
        finally:
            cp_mgr_u1.close()

        # Verify no duplicate reconciliation case created on restart check & audit preserved
        case_again = create_or_get_reconciliation_case(
            db, refund_id=refund3_id, reason="GATEWAY_TIMEOUT"
        )
        assert case_again.is_new_case is False
        assert case_again.case_id == res_u.reconciliation_case_id
        assert any(
            a.event_type == "UNKNOWN_PAYMENT_OUTCOME_DETECTED"
            for a in get_audit_logs_by_refund_id(db, refund3_id, limit=50)
        )

        # Scenario 4 & 5: Temporary DB unavailability + crashed worker alert lease recovery
        mgr = OperationalAlertManager(retry_backoff_seconds=0.0)
        mgr.configure_shared_store(SessionLocal)
        dk = f"dr-stale-lease-{uuid.uuid4().hex[:6]}"
        try:
            with SessionLocal() as s:
                s.execute(
                    text(
                        """
                        INSERT INTO operational_alerts (
                            alert_type, severity, dedup_key, component, summary,
                            occurrence_count, delivery_status, delivery_attempts,
                            max_delivery_attempts, claimed_by, claimed_until, next_retry_at
                        ) VALUES (
                            'DATABASE_UNAVAILABLE', 'critical', :dk, 'dr.worker',
                            'Simulated dead worker alert', 1, 'delivering', 0,
                            5, 'dead-worker', now() - interval '60 seconds', now()
                        )
                        """
                    ),
                    {"dk": dk},
                )
                s.commit()
            rec = mgr.recover_pending_alerts(limit=10)
            assert rec.delivered_count >= 1
        finally:
            with SessionLocal() as s:
                s.execute(text("DELETE FROM operational_alerts WHERE dedup_key = :dk"), {"dk": dk})
                s.commit()
    finally:
        _cleanup_domain_rows(db, created_customers, created_orders)
