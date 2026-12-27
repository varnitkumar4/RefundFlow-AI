"""Real Playwright headless Chromium E2E browser tests for RefundFlow AI Streamlit UI."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import threading
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from playwright.sync_api import Page, expect
import pytest
import uvicorn

from src.database.connection import SessionLocal
from src.database.crud.customer import create_customer
from src.database.crud.order import create_order
from src.database.crud.payment import create_payment
from src.database.models import (
    AuditLog,
    Customer,
    EvidenceAttachment,
    HumanApproval,
    Notification,
    Order,
    PaymentAttempt,
    PaymentTransaction,
    ReconciliationCase,
    RefundRequest,
    WorkflowThread,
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
from tests.e2e_browser.helpers import (
    capture_screenshot,
    fill_number_input,
    find_free_port,
    select_streamlit_option,
    start_streamlit_server,
    start_uvicorn_server,
    stop_process,
    ui_login,
    ui_logout,
    wait_for_http,
    wait_streamlit_idle,
)

# Valid 1x1 transparent PNG bytes for realistic st.file_uploader E2E tests
_TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc````"
    b"\x00\x00\x00\x05\x00\x01\xa5\xf6E@\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _cleanup_synthetic(customer_ids: list[int], order_ids: list[int]) -> None:
    with SessionLocal() as db:
        if order_ids:
            rids = [
                r.refund_id
                for r in db.query(RefundRequest).filter(RefundRequest.order_id.in_(order_ids)).all()
            ]
            if rids:
                db.query(EvidenceAttachment).filter(
                    EvidenceAttachment.refund_id.in_(rids)
                ).delete(synchronize_session=False)
                db.query(WorkflowThread).filter(WorkflowThread.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(AuditLog).filter(AuditLog.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(Notification).filter(Notification.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(ReconciliationCase).filter(ReconciliationCase.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(PaymentAttempt).filter(PaymentAttempt.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(HumanApproval).filter(HumanApproval.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
                db.query(RefundRequest).filter(RefundRequest.refund_id.in_(rids)).delete(
                    synchronize_session=False
                )
            db.query(PaymentTransaction).filter(
                PaymentTransaction.order_id.in_(order_ids)
            ).delete(synchronize_session=False)
            db.query(Order).filter(Order.order_id.in_(order_ids)).delete(
                synchronize_session=False
            )
        if customer_ids:
            db.query(WorkflowThread).filter(WorkflowThread.customer_id.in_(customer_ids)).delete(
                synchronize_session=False
            )
            db.query(Customer).filter(Customer.customer_id.in_(customer_ids)).delete(
                synchronize_session=False
            )
        db.commit()


def _seed_chroma(tmp_path: Path) -> tuple[str, str]:
    provider = MockEmbeddingProvider(dimension=128)
    persist_dir = str(tmp_path / f"chroma_e2e_{uuid.uuid4().hex[:8]}")
    collection = f"e2e_policies_{uuid.uuid4().hex[:8]}"
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    index_policy_chunks(
        chunks,
        embedding_provider=provider,
        persist_directory=persist_dir,
        collection_name=collection,
    )
    return persist_dir, collection


def _seed_synthetic_data() -> dict[str, int]:
    with SessionLocal() as db:
        cust_a = create_customer(
            db,
            CustomerCreate(
                name="Browser Cust A",
                email=f"browser.a.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        cust_b = create_customer(
            db,
            CustomerCreate(
                name="Browser Cust B",
                email=f"browser.b.{uuid.uuid4().hex[:6]}@example.com",
            ),
        )
        o1 = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("65.00")))
        p1 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=o1.order_id,
                payment_amount=Decimal("65.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        o2 = create_order(db, OrderCreate(customer_id=cust_a.customer_id, total_amount=Decimal("88.00")))
        p2 = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=o2.order_id,
                payment_amount=Decimal("88.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        ob = create_order(db, OrderCreate(customer_id=cust_b.customer_id, total_amount=Decimal("42.00")))
        pb = create_payment(
            db,
            PaymentTransactionCreate(
                order_id=ob.order_id,
                payment_amount=Decimal("42.00"),
                payment_method="card",
                payment_status="completed",
            ),
        )
        db.commit()
        return {
            "cust_a_id": cust_a.customer_id,
            "cust_b_id": cust_b.customer_id,
            "o1_id": o1.order_id,
            "p1_id": p1.transaction_id,
            "o2_id": o2.order_id,
            "p2_id": p2.transaction_id,
            "ob_id": ob.order_id,
            "pb_id": pb.transaction_id,
        }


def _tokens_json(cust_a_id: int, cust_b_id: int) -> str:
    return json.dumps(
        {
            "tok-browser-cust-a": {
                "caller_id": f"cust-{cust_a_id}",
                "role": "customer",
                "customer_id": cust_a_id,
            },
            "tok-browser-cust-b": {
                "caller_id": f"cust-{cust_b_id}",
                "role": "customer",
                "customer_id": cust_b_id,
            },
            "tok-browser-rev-ok": {
                "caller_id": "browser_rev_alice",
                "role": "human_reviewer",
                "reviewer_id": "browser_rev_alice",
            },
            "tok-browser-rev-bad": {
                "caller_id": "browser_rev_rogue",
                "role": "human_reviewer",
                "reviewer_id": "browser_rev_rogue",
            },
            "tok-browser-fin-ok": {
                "caller_id": "browser_fin_bob",
                "role": "finance_reviewer",
                "reviewer_id": "browser_fin_bob",
            },
            "tok-browser-ops-ok": {
                "caller_id": "browser_ops_admin",
                "role": "admin",
            },
            "tok-browser-ops-bad": {
                "caller_id": "browser_ops_rogue",
                "role": "admin",
            },
        }
    )


def test_browser_customer_evidence_reviewer_ops_and_rbac_flow(page: Page, tmp_path: Path):
    """Execute full Customer -> Evidence -> Human Reviewer -> Operations UI browser workflow."""
    persist_dir, collection = _seed_chroma(tmp_path)
    seeded = _seed_synthetic_data()
    customer_ids = [seeded["cust_a_id"], seeded["cust_b_id"]]
    order_ids = [seeded["o1_id"], seeded["o2_id"], seeded["ob_id"]]

    api_port = find_free_port()
    ui_port = find_free_port()
    api_proc = None
    ui_proc = None

    png_path = tmp_path / "damage_photo.png"
    png_path.write_bytes(_TINY_PNG_BYTES)

    try:
        api_proc = start_uvicorn_server(
            port=api_port,
            extra_env={
                "APP_ENV": "development",
                "AUTH_MODE": "dev",
                "LLM_PROVIDER": "mock",
                "RATE_LIMIT_ENABLED": "true",
                "RATE_LIMIT_BACKEND": "postgres",
                "RATE_LIMIT_REQUESTS_PER_MINUTE": "200",
                "CHROMA_PERSIST_DIRECTORY": persist_dir,
                "CHROMA_POLICY_COLLECTION": collection,
                "RAG_EMBEDDING_PROVIDER": "mock",
                "RAG_EMBEDDING_DIMENSION": "128",
                "VIRA_DEV_TOKENS_JSON": _tokens_json(seeded["cust_a_id"], seeded["cust_b_id"]),
                "VIRA_AUTHORIZED_REVIEWERS": "browser_rev_alice",
                "VIRA_AUTHORIZED_FINANCE_REVIEWERS": "browser_fin_bob",
                "VIRA_AUTHORIZED_OPS_USERS": "browser_ops_admin",
                "VIRA_METRICS_TOKEN": "browser-metrics-tok",
                "VIRA_MOCK_GATEWAY_MODE": "success",
                "VIRA_MOCK_EMAIL_MODE": "success",
            },
        )
        ui_proc = start_streamlit_server(
            port=ui_port,
            api_base_url=f"http://127.0.0.1:{api_port}",
        )
        base_ui_url = f"http://127.0.0.1:{ui_port}"
        page.goto(base_ui_url, wait_until="domcontentloaded")
        wait_streamlit_idle(page)

        # 1. API 401 failure state on invalid login token (never exposes tracebacks)
        ui_login(page, "invalid-token-401")
        expect(page.get_by_text("HTTP_401:")).to_be_visible(timeout=15000)
        assert "traceback" not in page.content().lower()

        # 2. Seed Customer B refund via Customer B login first to test cross-customer 403 later
        ui_login(page, "tok-browser-cust-b")
        expect(page.get_by_role("heading", name="Customer Portal")).to_be_visible(timeout=15000)
        fill_number_input(page, "Order ID", seeded["ob_id"])
        fill_number_input(page, "Payment Transaction ID", seeded["pb_id"])
        page.get_by_label("Requested Refund Amount").fill("42.00")
        page.get_by_label("Refund Reason").fill(
            "Unused unopened item return requested within 30 calendar days under general refund policy"
        )
        page.get_by_role("button", name="Submit Refund Request").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Additional evidence is required")).to_be_visible(timeout=25000)
        ui_logout(page)

        # 3. Customer A logs in -> persists across browser reload -> submits Order 1 -> hits 409 dup -> checks Status -> 403 on Cust B -> uploads evidence
        ui_login(page, "tok-browser-cust-a")
        expect(page.get_by_role("heading", name="Customer Portal")).to_be_visible(timeout=15000)
        expect(page.locator('[data-testid="stSidebar"]').get_by_text("customer", exact=True)).to_be_visible()

        # Refreshing the browser preserves authenticated session & role without returning to login
        page.reload(wait_until="domcontentloaded")
        wait_streamlit_idle(page)
        expect(page.get_by_role("heading", name="Customer Portal")).to_be_visible(timeout=15000)
        expect(page.locator('[data-testid="stSidebar"]').get_by_text("customer", exact=True)).to_be_visible()

        fill_number_input(page, "Order ID", seeded["o1_id"])
        fill_number_input(page, "Payment Transaction ID", seeded["p1_id"])
        page.get_by_label("Requested Refund Amount").fill("65.00")
        page.get_by_label("Refund Reason").fill(
            "Unused unopened item return requested within 30 calendar days under general refund policy"
        )
        page.get_by_label("Additional Message (Optional)").fill("Browser acceptance submission.")
        page.get_by_role("button", name="Submit Refund Request").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Additional evidence is required")).to_be_visible(timeout=25000)

        with SessionLocal() as db:
            cust_a_r1 = (
                db.query(RefundRequest).filter(RefundRequest.order_id == seeded["o1_id"]).one().refund_id
            )
            cust_b_r = (
                db.query(RefundRequest).filter(RefundRequest.order_id == seeded["ob_id"]).one().refund_id
            )

        # Trigger duplicate refund 409 via UI on same Order 1 / Payment 1
        fill_number_input(page, "Order ID", seeded["o1_id"])
        fill_number_input(page, "Payment Transaction ID", seeded["p1_id"])
        page.get_by_label("Requested Refund Amount").fill("65.00")
        page.get_by_label("Refund Reason").fill(
            "Unused unopened item return requested within 30 calendar days under general refund policy"
        )
        page.get_by_role("button", name="Submit Refund Request").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Duplicate / Conflict")).to_be_visible(timeout=25000)

        # Switch to Status tab & view own refund
        page.get_by_role("tab", name="Refund Status & History").click()
        wait_streamlit_idle(page)
        fill_number_input(page, "Refund ID to Inspect", cust_a_r1)
        page.get_by_role("button", name="Load Refund Status & Details").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Human Review Needed")).to_be_visible(timeout=15000)
        capture_screenshot(page, tmp_path, "browser_customer_status")

        # Unauthorized cross-customer refund lookup -> 403 CUSTOMER_OWNERSHIP_MISMATCH
        fill_number_input(page, "Refund ID to Inspect", cust_b_r)
        page.get_by_role("button", name="Load Refund Status & Details").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("CUSTOMER_OWNERSHIP_MISMATCH:")).to_be_visible(timeout=15000)

        # Upload .png evidence for Order 1 -> routes to pending_approval for Reviewer Dashboard
        page.get_by_role("tab", name="Submit Evidence").click()
        wait_streamlit_idle(page)
        fill_number_input(page, "Refund ID", cust_a_r1)
        page.locator('input[type="file"]').set_input_files(str(png_path))
        wait_streamlit_idle(page)
        page.get_by_role("button", name="Upload Files & Submit Evidence Review").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Evidence submitted successfully for human review.")).to_be_visible(
            timeout=25000
        )
        expect(page.get_by_text("image_contents_verified").first).to_be_visible()
        expect(page.get_by_text("False").first).to_be_visible()
        capture_screenshot(page, tmp_path, "browser_evidence_uploaded")
        ui_logout(page)

        # Refreshing after Sign Out must remain logged out
        page.reload(wait_until="domcontentloaded")
        wait_streamlit_idle(page)
        expect(page.get_by_label("Development Bearer Token")).to_be_visible(timeout=15000)

        # 4. Unauthorized human reviewer -> 403 REVIEWER_NOT_AUTHORIZED
        ui_login(page, "tok-browser-rev-bad")
        expect(page.get_by_role("heading", name="Human Reviewer Dashboard")).to_be_visible(
            timeout=15000
        )
        expect(page.get_by_text("REVIEWER_NOT_AUTHORIZED:")).to_be_visible(timeout=15000)
        ui_logout(page)

        # 5. Authorized human reviewer logs in, claims Order 1 approval, and approves via UI
        ui_login(page, "tok-browser-rev-ok")
        expect(page.get_by_role("heading", name="Human Reviewer Dashboard")).to_be_visible(
            timeout=15000
        )
        expect(page.locator('[data-testid="stSidebar"]').get_by_text("human_reviewer", exact=True)).to_be_visible()
        with SessionLocal() as db:
            ap1_id = (
                db.query(HumanApproval)
                .filter(HumanApproval.refund_id == cust_a_r1)
                .one()
                .approval_id
            )
        select_streamlit_option(page, "Select Approval ID to Inspect", str(ap1_id))
        expect(
            page.get_by_text("Claim this queued approval before submitting a decision.")
        ).to_be_visible(timeout=15000)

        page.get_by_role("button", name="Claim Queued Approval").click()
        wait_streamlit_idle(page)
        expect(page.get_by_role("button", name="Submit Human Decision")).to_be_visible(timeout=15000)

        # Verify persisted customer evidence metadata, preview, and download in Reviewer Dashboard
        expect(page.get_by_role("heading", name="Uploaded Customer Evidence")).to_be_visible()
        expect(page.get_by_text("damage_photo.png · image/png")).to_be_visible()
        page.get_by_role("button", name="Preview Image (damage_photo.png)").click()
        wait_streamlit_idle(page)
        expect(page.get_by_role("button", name="Download damage_photo.png")).to_be_visible(timeout=15000)
        expect(page.locator('[data-testid="stImage"] img')).to_be_visible(timeout=10000)

        select_streamlit_option(page, "Decision", "approved")
        page.get_by_label("Reviewer Comments (Optional / Audit Preserved)").fill(
            "Approved cleanly in Playwright UI test"
        )
        page.get_by_text(
            "Confirm final human decision (no automatic payment triggers exist in UI; workflow enforces backend authorization)"
        ).click()
        page.get_by_role("button", name="Submit Human Decision").click()
        wait_streamlit_idle(page)
        expect(page.locator('[data-testid="stJson"]').get_by_text("payment_succeeded").first).to_be_visible(timeout=25000)
        capture_screenshot(page, tmp_path, "browser_reviewer_approved")
        ui_logout(page)

        # 6. Operations Dashboard RBAC: unauthorized admin denied (403); authorized admin succeeds
        ui_login(page, "tok-browser-ops-bad")
        expect(page.get_by_role("heading", name="Operations & Observability Dashboard")).to_be_visible(
            timeout=15000
        )
        expect(page.get_by_text("HTTP_403:")).to_be_visible(timeout=15000)
        ui_logout(page)

        ui_login(page, "tok-browser-ops-ok")
        expect(page.get_by_role("heading", name="Operations & Observability Dashboard")).to_be_visible(
            timeout=15000
        )
        expect(page.get_by_text("Total Refunds")).to_be_visible(timeout=15000)
        page.get_by_role("button", name="Retry Pending / Failed Alert Deliveries").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Alert recovery finished:")).to_be_visible(timeout=15000)
        capture_screenshot(page, tmp_path, "browser_ops_dashboard")
        ui_logout(page)
    finally:
        stop_process(ui_proc)
        stop_process(api_proc)
        _cleanup_synthetic(customer_ids, order_ids)


def test_browser_finance_reconciliation_assign_note_escalate_resolve(page: Page, tmp_path: Path):
    """Execute real Finance & Reconciliation browser workflow after 3 exhausted payment attempts."""
    persist_dir, collection = _seed_chroma(tmp_path)
    seeded = _seed_synthetic_data()
    customer_ids = [seeded["cust_a_id"], seeded["cust_b_id"]]
    order_ids = [seeded["o1_id"], seeded["o2_id"], seeded["ob_id"]]

    api_port = find_free_port()
    ui_port = find_free_port()
    api_proc = None
    ui_proc = None

    try:
        api_proc = start_uvicorn_server(
            port=api_port,
            extra_env={
                "APP_ENV": "development",
                "AUTH_MODE": "dev",
                "LLM_PROVIDER": "mock",
                "RATE_LIMIT_ENABLED": "true",
                "RATE_LIMIT_BACKEND": "postgres",
                "RATE_LIMIT_REQUESTS_PER_MINUTE": "200",
                "CHROMA_PERSIST_DIRECTORY": persist_dir,
                "CHROMA_POLICY_COLLECTION": collection,
                "RAG_EMBEDDING_PROVIDER": "mock",
                "RAG_EMBEDDING_DIMENSION": "128",
                "VIRA_DEV_TOKENS_JSON": _tokens_json(seeded["cust_a_id"], seeded["cust_b_id"]),
                "VIRA_AUTHORIZED_REVIEWERS": "browser_rev_alice",
                "VIRA_AUTHORIZED_FINANCE_REVIEWERS": "browser_fin_bob",
                "VIRA_AUTHORIZED_OPS_USERS": "browser_ops_admin",
                "VIRA_MOCK_GATEWAY_MODE": "failure",
                "VIRA_MOCK_EMAIL_MODE": "success",
            },
        )
        ui_proc = start_streamlit_server(
            port=ui_port,
            api_base_url=f"http://127.0.0.1:{api_port}",
        )
        page.goto(f"http://127.0.0.1:{ui_port}", wait_until="domcontentloaded")
        wait_streamlit_idle(page)

        # Customer submits refund -> uploads evidence -> Reviewer approves -> Gateway fails 3 attempts -> ReconciliationCase
        png_path_2 = tmp_path / "evidence_fin.png"
        png_path_2.write_bytes(_TINY_PNG_BYTES)

        ui_login(page, "tok-browser-cust-a")
        fill_number_input(page, "Order ID", seeded["o1_id"])
        fill_number_input(page, "Payment Transaction ID", seeded["p1_id"])
        page.get_by_label("Requested Refund Amount").fill("65.00")
        page.get_by_label("Refund Reason").fill(
            "Unused unopened item return requested within 30 calendar days under general refund policy"
        )
        page.get_by_role("button", name="Submit Refund Request").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Additional evidence is required")).to_be_visible(timeout=25000)

        with SessionLocal() as db:
            refund_id = (
                db.query(RefundRequest).filter(RefundRequest.order_id == seeded["o1_id"]).one().refund_id
            )

        page.get_by_role("tab", name="Submit Evidence").click()
        wait_streamlit_idle(page)
        fill_number_input(page, "Refund ID", refund_id)
        page.locator('input[type="file"]').set_input_files(str(png_path_2))
        wait_streamlit_idle(page)
        page.get_by_role("button", name="Upload Files & Submit Evidence Review").click()
        wait_streamlit_idle(page)
        expect(page.get_by_text("Evidence submitted successfully for human review.")).to_be_visible(
            timeout=25000
        )
        ui_logout(page)

        with SessionLocal() as db:
            ap_id = (
                db.query(HumanApproval)
                .filter(HumanApproval.refund_id == refund_id)
                .one()
                .approval_id
            )

        ui_login(page, "tok-browser-rev-ok")
        select_streamlit_option(page, "Select Approval ID to Inspect", str(ap_id))
        page.get_by_role("button", name="Claim Queued Approval").click()
        wait_streamlit_idle(page)
        select_streamlit_option(page, "Decision", "approved")
        page.get_by_text(
            "Confirm final human decision (no automatic payment triggers exist in UI; workflow enforces backend authorization)"
        ).click()
        page.get_by_role("button", name="Submit Human Decision").click()
        wait_streamlit_idle(page)
        expect(page.locator('[data-testid="stJson"]').get_by_text("manual_reconciliation_required").first).to_be_visible(timeout=25000)
        ui_logout(page)

        with SessionLocal() as db:
            case_id = (
                db.query(ReconciliationCase)
                .filter(ReconciliationCase.refund_id == refund_id)
                .one()
                .case_id
            )

        # Finance reviewer logs into browser -> no human review controls -> assign, note, escalate, verify, resolve
        ui_login(page, "tok-browser-fin-ok")
        expect(page.get_by_role("heading", name="Finance & Reconciliation Dashboard")).to_be_visible(
            timeout=15000
        )
        assert page.get_by_role("button", name="Claim Queued Approval").count() == 0

        select_streamlit_option(page, "Select Case ID to Manage", str(case_id))
        page.get_by_role("button", name="Assign Case to Me").click()
        expect(page.get_by_text("🔵 Assigned").first).to_be_visible(timeout=20000)
        wait_streamlit_idle(page)

        page.get_by_label("Add Investigation Note").fill("Confirmed 3 failed processor declines.")
        page.get_by_role("button", name="Append Note").click()
        expect(page.get_by_label("Recorded Investigation Notes")).to_be_visible(timeout=20000)
        wait_streamlit_idle(page)

        page.get_by_role("tab", name="Escalate to Finance").click()
        wait_streamlit_idle(page)
        page.get_by_label("Escalation Reason").fill("Tier-2 finance audit of exhausted processor attempts")
        page.get_by_role("button", name="Escalate to Finance").click()
        expect(page.get_by_text("🔴 Escalated to Finance").first).to_be_visible(timeout=20000)
        wait_streamlit_idle(page)

        page.get_by_role("tab", name="Verify Gateway Outcome").click()
        wait_streamlit_idle(page)
        select_streamlit_option(page, "Verified Gateway Outcome", "payment_failed")
        page.get_by_role("button", name="Record Verified Outcome").click()
        expect(page.locator('[data-testid="stMetricValue"]').filter(has_text="payment_failed")).to_be_visible(
            timeout=20000
        )
        wait_streamlit_idle(page)

        page.get_by_role("tab", name="Resolve Case").click()
        wait_streamlit_idle(page)
        select_streamlit_option(page, "Resolution Decision", "reject_reconciliation")
        page.get_by_label("Resolution Notes (Optional)").fill("Closed after browser finance review")
        page.get_by_text(
            "I confirm this reconciliation resolution is backed by verified evidence"
        ).click()
        page.get_by_role("button", name="Submit Resolution").click()
        wait_streamlit_idle(page)
        resolve_panel = page.get_by_role("tabpanel", name="Resolve Case")
        expect(resolve_panel.locator('[data-testid="stJson"]').get_by_text("rejected").first).to_be_visible(
            timeout=20000
        )
        capture_screenshot(page, tmp_path, "browser_finance_resolved")
        ui_logout(page)
    finally:
        stop_process(ui_proc)
        stop_process(api_proc)
        _cleanup_synthetic(customer_ids, order_ids)


def test_browser_failure_states_503_and_network_unavailable(page: Page, tmp_path: Path):
    """Verify UI safely renders 503 and unreachable network failures without tracebacks."""
    dead_port = find_free_port()
    ui_port_1 = find_free_port()
    ui_proc_1 = None

    # 1. Network unavailable -> UI renders Unavailable banner and API_UNREACHABLE cleanly
    try:
        ui_proc_1 = start_streamlit_server(
            port=ui_port_1,
            api_base_url=f"http://127.0.0.1:{dead_port}",
            wait_api_health=False,
        )
        page.goto(f"http://127.0.0.1:{ui_port_1}", wait_until="domcontentloaded")
        wait_streamlit_idle(page)
        expect(page.get_by_text("Unavailable")).to_be_visible(timeout=15000)
        ui_login(page, "any-token")
        expect(page.get_by_text("API_UNREACHABLE:")).to_be_visible(timeout=15000)
        assert "traceback" not in page.content().lower()
        capture_screenshot(page, tmp_path, "browser_api_unreachable")
    finally:
        stop_process(ui_proc_1)

    # 2. Backend HTTP 503 -> UI displays structured DATABASE_UNAVAILABLE without exposing secrets
    stub_app = FastAPI()

    @stub_app.get("/health")
    def _stub_health():
        return JSONResponse(
            status_code=200,
            content={"status": "degraded", "db_ok": False, "chroma_ok": True, "chroma_chunks": 0, "checkpointer_type": "PostgresSaver"},
        )

    @stub_app.get("/api/v1/auth/me")
    def _stub_503():
        return JSONResponse(
            status_code=503,
            content={"error_code": "DATABASE_UNAVAILABLE", "message": "Backend DB temporarily unavailable.", "details": []},
        )

    stub_port = find_free_port()
    ui_port_2 = find_free_port()
    cfg = uvicorn.Config(stub_app, host="127.0.0.1", port=stub_port, log_level="warning")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    ui_proc_2 = None
    try:
        wait_for_http(f"http://127.0.0.1:{stub_port}/health", timeout_s=15.0)
        ui_proc_2 = start_streamlit_server(
            port=ui_port_2,
            api_base_url=f"http://127.0.0.1:{stub_port}",
            wait_api_health=True,
        )
        page.goto(f"http://127.0.0.1:{ui_port_2}", wait_until="domcontentloaded")
        wait_streamlit_idle(page)
        ui_login(page, "tok-any")
        expect(page.get_by_text("DATABASE_UNAVAILABLE:")).to_be_visible(timeout=15000)
        assert "traceback" not in page.content().lower()
        capture_screenshot(page, tmp_path, "browser_api_503")
    finally:
        server.should_exit = True
        stop_process(ui_proc_2)
