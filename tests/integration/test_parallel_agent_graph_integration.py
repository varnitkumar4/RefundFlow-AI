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


def test_integration_default_huggingface_workflow_parallel_rag_and_hitl(
    db, tmp_path, monkeypatch
):
    """Regression test for Bug 1 & Bug 2 end-to-end with isolated temp HF Chroma + PG."""
    import logging
    from pathlib import Path
    import chromadb
    from fastapi.testclient import TestClient

    from src.api.app import create_app
    from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
    from src.config.settings import settings
    from src.database.crud.approval import get_approvals_by_refund_id
    from src.database.models import WorkflowThread
    from src.graph import resume_human_review
    from src.rag import HuggingFaceEmbeddingProvider, PolicyVectorStore
    from src.services.payment_gateway import MockPaymentGateway
    from src.services.notification_service import MockEmailNotificationProvider

    hf_provider = HuggingFaceEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )
    try:
        assert hf_provider.dimension == 384
    except RuntimeError as exc:
        pytest.skip(f"Local Hugging Face model unavailable offline: {exc}")

    # Capture read-only baseline if local mock collection already exists (without mutating ./chroma_db)
    existing_chroma_dir = Path(settings.CHROMA_PERSIST_DIRECTORY)
    had_local_mock = False
    if existing_chroma_dir.exists():
        try:
            existing_mock = chromadb.PersistentClient(
                path=str(existing_chroma_dir)
            ).get_collection("refund_policies")
            had_local_mock = (
                existing_mock.count() == 31
                and (existing_mock.metadata or {}).get("embedding_provider") == "mock"
            )
        except Exception:
            had_local_mock = False

    # Seed an isolated temporary HF ChromaDB collection (never depends on .env or ./chroma_db)
    hf_persist_dir = str(tmp_path / "hf_int_chroma")
    hf_collection_name = "hf_int_policies"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_res = index_policy_chunks(
        chunks,
        persist_directory=hf_persist_dir,
        collection_name=hf_collection_name,
        embedding_provider=hf_provider,
    )
    assert index_res.total_collection_count == 31
    assert (
        PolicyVectorStore(
            persist_directory=hf_persist_dir,
            collection_name=hf_collection_name,
            embedding_provider=hf_provider,
        )
        .get_stats()
        .total_chunks
        == 31
    )

    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", hf_persist_dir)
    monkeypatch.setenv("CHROMA_POLICY_COLLECTION", hf_collection_name)
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", "384")
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIRECTORY", hf_persist_dir)
    monkeypatch.setattr(settings, "CHROMA_POLICY_COLLECTION", hf_collection_name)
    monkeypatch.setattr(settings, "RAG_EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(
        settings, "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    monkeypatch.setattr(settings, "RAG_EMBEDDING_DIMENSION", 384)

    email = "hf.workflow.int@example.com"
    existing_cust = db.query(Customer).filter(Customer.email == email).first()
    if existing_cust is not None:
        existing_orders = [
            o.order_id
            for o in db.query(Order).filter(Order.customer_id == existing_cust.customer_id).all()
        ]
        _cleanup_customer_graph(db, [existing_cust.customer_id], existing_orders)

    created_cust_ids: list[int] = []
    created_order_ids: list[int] = []
    created_threads: list[str] = []
    try:
        cust = create_customer(db, CustomerCreate(name="HF Workflow User", email=email))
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

        # 1. Default run_parallel_agent_analysis() (no explicit vector_store) runs both RAG agents
        # in parallel against isolated HF collection with zero RustBindingsAPI errors!
        ctx = AgentContext(
            customer_id=cust.customer_id,
            order_id=order.order_id,
            transaction_id=pay.transaction_id,
            refund_amount=Decimal("95.00"),
            payment_amount=Decimal("95.00"),
            refund_reason="Damaged ceramic lamp arrived cracked inside crushed shipping box",
            customer_message="Arrived broken yesterday; packaging crushed.",
            order_verification=order_ver,
            payment_verification=pay_ver,
            submitted_evidence=SubmittedEvidenceMetadata(
                has_photos=True,
                photo_descriptions=("cracked ceramic lamp base inside crushed shipping box",),
                has_packaging_evidence=True,
                days_since_delivery=2,
                days_since_issue_reported=1,
                evidence_matches_order=True,
            ),
        )
        parallel_res = run_parallel_agent_analysis(ctx, session_factory=SessionLocal)
        assert parallel_res.graph_errors == []
        assert parallel_res.aggregated_analysis.successful_agent_count == 5
        assert parallel_res.agent_results["policy_rag"].status == "completed"
        assert parallel_res.agent_results["evidence_verification"].status == "completed"
        assert parallel_res.agent_results["policy_rag"].policy_outcome == "eligible_per_policy"
        assert "POL-DMG-003" in parallel_res.agent_results["policy_rag"].cited_policy_ids
        assert parallel_res.can_auto_approve is False
        assert parallel_res.can_execute_refund is False

        # 2. Meaningless reason through default parallel graph never becomes eligible
        bad_ctx = ctx.model_copy(
            update={"refund_reason": "zxqplm blargle flibbertigibbet quantum", "customer_message": None}
        )
        bad_res = run_parallel_agent_analysis(bad_ctx, session_factory=SessionLocal)
        assert bad_res.agent_results["policy_rag"].policy_outcome != "eligible_per_policy"
        assert bad_res.agent_results["policy_rag"].status == "insufficient_evidence"
        assert bad_res.agent_results["policy_rag"].requires_human_review is True
        assert bad_res.eligibility_recommendation.policy_compliant is None

        # 3. Full FastAPI create_app() + LangGraph PostgresSaver workflow uses isolated HF + PG
        # and enforces mandatory HITL approval before payment execution
        app = create_app(
            session_factory=SessionLocal,
            checkpointer_backend="postgres",
            authenticator=DevTokenAuthenticator(
                {"tok-hf-cust": AuthenticatedCaller(caller_id=f"c-{cust.customer_id}", role="customer", customer_id=cust.customer_id)}
            ),
            reviewer_authorizer=lambda rid: rid == "hf_reviewer",
            default_gateway=MockPaymentGateway(outcome="success"),
            default_email_provider=MockEmailNotificationProvider(outcome="success"),
        )
        with TestClient(app) as client:
            assert app.state.embedding_provider.provider_name == "huggingface"
            assert app.state.embedding_provider.dimension == 384
            assert app.state.chroma_collection_name == hf_collection_name

            r_ready = client.get("/health/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["chroma_chunks"] == 31

            sub = client.post(
                "/api/v1/refunds",
                headers={"Authorization": "Bearer tok-hf-cust"},
                json={
                    "order_id": order.order_id,
                    "transaction_id": pay.transaction_id,
                    "refund_amount": "95.00",
                    "refund_reason": "Damaged ceramic lamp arrived cracked inside crushed shipping box",
                    "customer_message": "Broken on delivery.",
                    "submitted_evidence": {
                        "has_photos": True,
                        "photo_descriptions": ["cracked ceramic lamp base inside crushed shipping box"],
                        "has_packaging_evidence": True,
                        "days_since_delivery": 2,
                        "days_since_issue_reported": 1,
                        "evidence_matches_order": True,
                    },
                },
            )
            assert sub.status_code == 202
            body = sub.json()
            rid = body["refund_id"]
            tid = body["thread_id"]
            created_threads.append(tid)
            assert body["interrupted"] is True
            assert body["requires_human_review"] is True
            assert body["can_auto_approve"] is False
            assert body["can_execute_refund"] is False
            assert db.query(PaymentAttempt).filter(PaymentAttempt.refund_id == rid).count() == 0

            # Mandatory human approval unlocks execution
            approval = get_approvals_by_refund_id(db, rid)[0]
            assert approval.decision == "pending"
            resumed = resume_human_review(
                app.state.workflow,
                thread_id=tid,
                decision="approved",
                trusted_reviewer_id="hf_reviewer",
                authorizer=lambda aid: aid == "hf_reviewer",
                comments="Verified HF policy match and evidence photos",
            )
            assert resumed.workflow_status == "payment_succeeded"
            assert resumed.payment_attempts_count == 1

        # If pre-existing local mock collection existed, verify it remains untouched
        if had_local_mock:
            mock_after = chromadb.PersistentClient(path=str(existing_chroma_dir)).get_collection(
                "refund_policies"
            )
            assert mock_after.count() == 31
            assert (mock_after.metadata or {}).get("embedding_provider") == "mock"
    finally:
        from sqlalchemy import text as sa_text

        cleanup_logger = logging.getLogger(__name__)
        for tid in created_threads:
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                try:
                    with db.begin_nested():
                        db.execute(
                            sa_text(f"DELETE FROM {tbl} WHERE thread_id = :tid"),
                            {"tid": tid},
                        )
                except Exception as exc:
                    cleanup_logger.warning(
                        "Failed cleaning up %s for thread %s: %s",
                        tbl,
                        tid,
                        type(exc).__name__,
                    )
            try:
                with db.begin_nested():
                    db.query(WorkflowThread).filter(WorkflowThread.thread_id == tid).delete(
                        synchronize_session=False
                    )
            except Exception as exc:
                cleanup_logger.warning(
                    "Failed cleaning up WorkflowThread %s: %s",
                    tid,
                    type(exc).__name__,
                )
        try:
            _cleanup_customer_graph(db, created_cust_ids, created_order_ids)
        except Exception:
            db.rollback()
            raise
