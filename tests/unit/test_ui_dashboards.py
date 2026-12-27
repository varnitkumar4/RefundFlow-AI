from types import SimpleNamespace

import httpx
import pytest

from src.ui.api_client import ViraAPIClient, ViraAPIError
from src.ui.pages.customer_portal import (
    build_customer_status_banner,
    build_evidence_payload,
    validate_evidence_files,
    validate_refund_submission_inputs,
)
from src.ui.pages.reconciliation_dashboard import (
    is_case_closed,
    validate_reconciliation_escalation,
    validate_reconciliation_note,
    validate_reconciliation_resolution,
    validate_reconciliation_verification,
)
from src.ui.pages.reviewer_dashboard import (
    can_claim_review,
    can_decide_review,
    validate_review_decision_inputs,
)


def test_customer_portal_validation_status_mapping_and_evidence():
    payload = validate_refund_submission_inputs(
        order_id=10,
        transaction_id=20,
        refund_amount_raw="99.95",
        refund_reason="Damaged speaker grille",
        customer_message="Please review attached details.",
        idempotency_key="ui-idem-1",
    )
    assert payload == {
        "order_id": 10,
        "transaction_id": 20,
        "refund_amount": "99.95",
        "refund_reason": "Damaged speaker grille",
        "customer_message": "Please review attached details.",
        "idempotency_key": "ui-idem-1",
    }

    with pytest.raises(ValueError):
        validate_refund_submission_inputs(
            order_id=0, transaction_id=1, refund_amount_raw="-5", refund_reason="x"
        )

    assert build_customer_status_banner(refund_status="awaiting_evidence")[0] == "warning"
    assert build_customer_status_banner(refund_status="executed")[0] == "success"
    assert build_customer_status_banner(refund_status="rejected")[0] == "error"
    assert build_customer_status_banner(refund_status="pending", workflow_status="idempotent_replay")[0] == "info"
    assert "Reconciliation" in build_customer_status_banner(refund_status="manual_reconciliation")[1]

    files = [
        SimpleNamespace(name="../../photos/crack.png", size=1024),
        SimpleNamespace(name="receipt.pdf", size=2048),
        SimpleNamespace(name="malware.exe", size=500),
        SimpleNamespace(name="huge.jpg", size=10 * 1024 * 1024),
        SimpleNamespace(name="empty.jpg", size=0),
    ]
    accepted, errs = validate_evidence_files(
        files,
        max_file_bytes=5 * 1024 * 1024,
        allowed_extensions=(".png", ".jpg", ".jpeg", ".webp", ".pdf"),
    )
    assert [f["name"] for f in accepted] == ["crack.png", "receipt.pdf"]
    assert len(errs) == 3

    ev_payload = build_evidence_payload(
        validated_files=accepted,
        has_packaging_evidence=True,
        days_since_delivery=2,
        days_since_issue_reported=1,
        delivery_notes="Outer box crushed",
        customer_message="Photo attached.",
    )
    assert ev_payload["submitted_evidence"]["has_photos"] is True
    assert ev_payload["submitted_evidence"]["photo_descriptions"] == ["Customer uploaded image: crack.png"]
    assert "receipt.pdf" in ev_payload["submitted_evidence"]["delivery_notes"]

    # Mock API client submission + 409 conflict/missing checkpoint on evidence
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/refunds":
            return httpx.Response(409, json={"error_code": "DUPLICATE_BLOCKED", "message": "Active refund exists"})
        if request.url.path == "/api/v1/refunds/5/evidence":
            return httpx.Response(409, json={"error_code": "INVALID_WORKFLOW_STATE", "message": "Not awaiting_evidence"})
        return httpx.Response(200, json={"refund_id": 5, "refund_status": "pending_approval"})

    client = ViraAPIClient(base_url="http://api.local", token="t", transport=httpx.MockTransport(handler))
    with pytest.raises(ViraAPIError) as dup_err:
        client.submit_refund(payload)
    assert dup_err.value.is_conflict
    assert client.get_refund_status(5)["refund_status"] == "pending_approval"
    with pytest.raises(ViraAPIError) as ev_err:
        client.submit_evidence(5, ev_payload)
    assert ev_err.value.error_code == "INVALID_WORKFLOW_STATE"


def test_reviewer_dashboard_claim_decision_and_error_flows():
    queued = {"approval_id": 1, "is_claimed": False, "is_assigned_to_caller": False, "decision": "pending"}
    claimed_self = {"approval_id": 1, "is_claimed": True, "is_assigned_to_caller": True, "decision": "pending"}
    claimed_other = {"approval_id": 1, "is_claimed": True, "is_assigned_to_caller": False, "decision": "pending"}
    finalized = {"approval_id": 1, "is_claimed": True, "is_assigned_to_caller": True, "decision": "approved"}

    assert can_claim_review(queued) is True
    assert can_decide_review(queued) is False
    assert can_claim_review(claimed_self) is False
    assert can_decide_review(claimed_self) is True
    assert can_decide_review(claimed_other) is False
    assert can_decide_review(finalized) is False

    with pytest.raises(ValueError, match="confirm"):
        validate_review_decision_inputs(decision="approved", comments="ok", confirmed=False)
    dec_payload = validate_review_decision_inputs(decision="approved", comments="Verified", confirmed=True)
    assert dec_payload == {"decision": "approved", "comments": "Verified"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/reviews":
            return httpx.Response(200, json={"items": [queued], "total": 1})
        if request.url.path == "/api/v1/reviews/1/claim":
            return httpx.Response(200, json={"approval_id": 1, "claimed": True, "reviewer_id": "alice"})
        if request.url.path == "/api/v1/reviews/1/decision":
            return httpx.Response(409, json={"error_code": "CHECKPOINT_UNAVAILABLE", "message": "Missing checkpoint"})
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Missing"})

    client = ViraAPIClient(base_url="http://api.local", token="t-rev", transport=httpx.MockTransport(handler))
    assert client.list_reviews()["total"] == 1
    assert client.claim_review(1)["claimed"] is True
    with pytest.raises(ViraAPIError) as cp_err:
        client.submit_review_decision(1, **dec_payload)
    assert cp_err.value.error_code == "CHECKPOINT_UNAVAILABLE"


def test_reconciliation_dashboard_validation_and_service_reentry_flows():
    assert is_case_closed({"reconciliation_status": "escalated"}) is False
    assert is_case_closed({"reconciliation_status": "resolved"}) is True
    assert is_case_closed({"reconciliation_status": "rejected"}) is True

    assert validate_reconciliation_note(" Checked acquirer ") == "Checked acquirer"
    with pytest.raises(ValueError):
        validate_reconciliation_note("   ")
    with pytest.raises(ValueError, match="gateway_reference"):
        validate_reconciliation_verification(verified_outcome="payment_succeeded", gateway_reference=None, note=None)
    assert validate_reconciliation_verification(
        verified_outcome="payment_succeeded", gateway_reference="REF-1", note="OK"
    ) == {"verified_outcome": "payment_succeeded", "gateway_reference": "REF-1", "note": "OK"}
    assert validate_reconciliation_escalation("Awaiting wire trace") == "Awaiting wire trace"
    with pytest.raises(ValueError, match="confirm"):
        validate_reconciliation_resolution(
            decision="unknown_escalate", gateway_reference=None, notes=None, confirmed=False
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/reconciliation/cases":
            return httpx.Response(200, json={"items": [{"case_id": 7, "reconciliation_status": "escalated"}], "total": 1})
        if request.url.path == "/api/v1/reconciliation/cases/7/notes":
            return httpx.Response(200, json={"case_id": 7, "execution_mode": "service_reentry", "reconciliation_status": "escalated"})
        if request.url.path == "/api/v1/reconciliation/cases/7/resolve":
            return httpx.Response(200, json={"case_id": 7, "execution_mode": "service_reentry", "reconciliation_status": "resolved", "refund_status": "completed"})
        return httpx.Response(200, json={"case_id": 7, "execution_mode": "workflow_resume"})

    client = ViraAPIClient(base_url="http://api.local", token="t-fin", transport=httpx.MockTransport(handler))
    assert client.list_reconciliation_cases()["total"] == 1
    assert client.add_reconciliation_note(7, note="Trace ok")["execution_mode"] == "service_reentry"
    resolved = client.resolve_reconciliation_case(
        7, **validate_reconciliation_resolution(decision="payment_succeeded", gateway_reference="REF-1", notes="Done", confirmed=True)
    )
    assert resolved["execution_mode"] == "service_reentry"
    assert resolved["reconciliation_status"] == "resolved"


def test_render_status_pill_escapes_html_and_maps_tones():
    from src.ui.components.common import render_status_pill

    approved_html = render_status_pill("approved", prefix="Status")
    assert 'class="vira-pill vira-pill-success"' in approved_html
    assert "Status:" in approved_html

    escalated_html = render_status_pill("escalated_to_finance")
    assert 'class="vira-pill vira-pill-danger"' in escalated_html

    awaiting_html = render_status_pill("awaiting_evidence")
    assert 'class="vira-pill vira-pill-warning"' in awaiting_html

    unknown_html = render_status_pill(None)
    assert 'class="vira-pill vira-pill-neutral"' in unknown_html
    assert "Unknown" in unknown_html

    xss_html = render_status_pill("<script>alert(1)</script>", prefix='<img src="x">')
    assert "<script>" not in xss_html.lower()
    assert "<img" not in xss_html.lower()
    assert "&lt;Script&gt;" in xss_html
    assert "&lt;img" in xss_html


def test_customer_progress_steps_across_all_refund_states():
    from src.ui.pages.customer_portal import _build_customer_progress_steps

    executed = _build_customer_progress_steps(
        refund_status="executed",
        workflow_status="payment_succeeded",
        requires_manual_reconciliation=False,
    )
    assert executed == [
        ("Request Intake", "Verified", "done"),
        ("AI & Policy Review", "Completed", "done"),
        ("Human Decision", "Approved", "done"),
        ("Settlement", "Completed", "done"),
    ]

    rejected = _build_customer_progress_steps(
        refund_status="rejected",
        workflow_status="rejected",
        requires_manual_reconciliation=False,
    )
    assert rejected[2] == ("Decision", "Rejected", "error")
    assert rejected[3][2] == "pending"

    recon = _build_customer_progress_steps(
        refund_status="approved",
        workflow_status="manual_reconciliation_required",
        requires_manual_reconciliation=True,
    )
    assert recon[3] == ("Finance Reconciliation", "In Progress", "warn")

    evidence = _build_customer_progress_steps(
        refund_status="awaiting_evidence",
        workflow_status="awaiting_customer_evidence",
        requires_manual_reconciliation=False,
    )
    assert evidence[2] == ("Customer Evidence", "Action Needed", "warn")

    approved = _build_customer_progress_steps(
        refund_status="approved",
        workflow_status="approved_pending_execution",
        requires_manual_reconciliation=False,
    )
    assert approved[3] == ("Settlement", "Processing", "active")

    pending = _build_customer_progress_steps(
        refund_status="pending_approval",
        workflow_status="pending_approval",
        requires_manual_reconciliation=False,
    )
    assert pending[2] == ("Human Review", "In Queue", "active")
    assert pending[3] == ("Settlement", "Pending Approval", "pending")


def test_operations_counts_to_rows_formats_and_handles_empty():
    from src.ui.pages.operations_dashboard import _counts_to_rows

    assert _counts_to_rows(None, "Refund Status") == []
    assert _counts_to_rows({}, "Refund Status") == []
    rows = _counts_to_rows({"pending_approval": 4, "executed": 9}, "Refund Status")
    assert rows == [
        {"Refund Status": "pending_approval", "Count": 4},
        {"Refund Status": "executed", "Count": 9},
    ]


def test_oidc_login_renders_clean_primary_cta_without_technical_jargon(monkeypatch):
    from src.ui import app as ui_app
    from src.ui.config import UIConfig
    from src.ui.oidc import OIDCDiscoveryMetadata

    rendered_markdown: list[str] = []
    rendered_links: list[tuple[str, str]] = []

    class _CleanQueryParams(dict):
        def clear(self):
            super().clear()

    monkeypatch.setattr(ui_app.st, "query_params", _CleanQueryParams())
    monkeypatch.setattr(ui_app.st, "markdown", lambda body, **_kw: rendered_markdown.append(str(body)))
    monkeypatch.setattr(
        ui_app.st,
        "link_button",
        lambda label, url, **_kw: rendered_links.append((str(label), str(url))),
    )
    monkeypatch.setattr(
        ui_app,
        "resolve_oidc_endpoints",
        lambda _cfg: OIDCDiscoveryMetadata(
            issuer="https://tenant.auth0.com",
            authorization_endpoint="https://tenant.auth0.com/authorize",
            token_endpoint="https://tenant.auth0.com/oauth/token",
        ),
    )

    cfg = UIConfig(
        api_base_url="https://api.example.onrender.com",
        auth_mode="oidc",
        oidc_client_id="client-abc",
        oidc_issuer="https://tenant.auth0.com",
        oidc_redirect_uri="https://ui.example.onrender.com",
    )
    base_client = ViraAPIClient(base_url="http://api.local", transport=httpx.MockTransport(lambda _r: httpx.Response(200)))

    ui_app._render_login_hero()
    ui_app._render_oidc_login(base_client, cfg)

    assert len(rendered_links) == 1
    cta_label, auth_url = rendered_links[0]
    assert cta_label == "Continue with VIRA AI"
    assert "code_challenge_method=S256" in auth_url
    assert "response_type=code" in auth_url

    combined_copy = "\n".join(rendered_markdown)
    for forbidden in ("PKCE", "RBAC", "API Status", "Chroma", "PostgresSaver", "GET /api/v1"):
        assert forbidden not in combined_copy


def test_customer_portal_order_selection_eligibility_and_empty_state(monkeypatch):
    from src.ui.config import UIConfig
    from src.ui.pages import customer_portal as cp

    # 1. Helper formatting & eligibility messages
    eligible_order = {
        "order_id": 101,
        "total_amount": "100.00",
        "has_eligible_payment": True,
        "eligibility_status": "eligible",
        "eligibility_reason": "Eligible for refund",
        "payments": [
            {
                "transaction_id": 501,
                "order_id": 101,
                "payment_amount": "100.00",
                "currency": "INR",
                "payment_status": "completed",
                "payment_method": "card",
                "eligible": True,
                "eligibility_status": "eligible",
                "eligibility_reason": "Eligible for refund",
                "existing_refund_id": None,
                "existing_refund_status": None,
            }
        ],
    }
    pending_order = {
        "order_id": 102,
        "total_amount": "50.00",
        "has_eligible_payment": False,
        "eligibility_status": "pending_payment",
        "eligibility_reason": "Payment is still pending confirmation and cannot be refunded yet.",
        "payments": [
            {
                "transaction_id": 502,
                "order_id": 102,
                "payment_amount": "50.00",
                "currency": "INR",
                "payment_status": "pending",
                "payment_method": "upi",
                "eligible": False,
                "eligibility_status": "pending_payment",
                "eligibility_reason": "Payment is still pending confirmation and cannot be refunded yet.",
                "existing_refund_id": None,
                "existing_refund_status": None,
            }
        ],
    }
    refunded_order = {
        "order_id": 103,
        "total_amount": "75.00",
        "has_eligible_payment": False,
        "eligibility_status": "already_refunded",
        "eligibility_reason": "Refund request #19 is already pending_approval.",
        "payments": [
            {
                "transaction_id": 503,
                "order_id": 103,
                "payment_amount": "75.00",
                "currency": "USD",
                "payment_status": "completed",
                "payment_method": "card",
                "eligible": False,
                "eligibility_status": "already_refunded",
                "eligibility_reason": "Refund request #19 is already pending_approval.",
                "existing_refund_id": 19,
                "existing_refund_status": "pending_approval",
            }
        ],
    }

    assert "Order #101" in cp.format_customer_order_option(eligible_order)
    assert "Eligible" in cp.format_customer_order_option(eligible_order)
    assert "Payment Pending" in cp.format_customer_order_option(pending_order)
    assert "Existing Refund #19" in cp.format_customer_order_option(refunded_order)
    assert "Transaction #501" in cp.format_customer_payment_option(eligible_order["payments"][0])

    assert cp.summarize_customer_order_eligibility(eligible_order, eligible_order["payments"][0])[0] is True
    assert cp.summarize_customer_order_eligibility(pending_order, pending_order["payments"][0])[:2] == (False, "info")
    assert cp.summarize_customer_order_eligibility(refunded_order, refunded_order["payments"][0])[:2] == (False, "warning")
    assert cp.summarize_customer_order_eligibility({"eligibility_reason": "No payment"}, None)[0] is False

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _run_portal(orders_payload: dict[str, object], *, selected_idx: int | None = None):
        state: dict[str, object] = {}
        events: dict[str, object] = {
            "markdown": [],
            "number_inputs": [],
            "text_inputs": [],
            "warnings": [],
            "infos": [],
            "kv_grids": [],
            "selectboxes": [],
        }

        monkeypatch.setattr(cp.st, "session_state", state)
        monkeypatch.setattr(cp.st, "header", lambda *_a, **_kw: None)
        monkeypatch.setattr(cp.st, "subheader", lambda *_a, **_kw: None)
        monkeypatch.setattr(cp.st, "caption", lambda *_a, **_kw: None)
        monkeypatch.setattr(cp.st, "tabs", lambda labels: [_NoopCtx() for _ in labels])
        monkeypatch.setattr(cp.st, "columns", lambda spec: [_NoopCtx() for _ in (spec if isinstance(spec, list) else range(spec))])
        monkeypatch.setattr(cp.st, "form", lambda *_a, **_kw: _NoopCtx())
        monkeypatch.setattr(cp.st, "markdown", lambda body, **_kw: events["markdown"].append(str(body)))
        monkeypatch.setattr(cp.st, "warning", lambda msg: events["warnings"].append(str(msg)))
        monkeypatch.setattr(cp.st, "info", lambda msg: events["infos"].append(str(msg)))
        monkeypatch.setattr(cp.st, "button", lambda *_a, **_kw: False)
        monkeypatch.setattr(cp.st, "checkbox", lambda *_a, **kw: bool(kw.get("value", False)))
        monkeypatch.setattr(cp.st, "file_uploader", lambda *_a, **_kw: [])
        monkeypatch.setattr(cp.st, "text_area", lambda *_a, **_kw: "")
        monkeypatch.setattr(cp.st, "form_submit_button", lambda *_a, **_kw: False)
        monkeypatch.setattr(cp, "render_page_banner", lambda *_a, **_kw: None)
        monkeypatch.setattr(cp, "render_key_value_grid", lambda items: events["kv_grids"].append(items))

        def _fake_selectbox(label, options, index=0, **_kw):
            events["selectboxes"].append((label, list(options), index))
            return options[index] if selected_idx is None else selected_idx

        def _fake_number_input(label, **kw):
            events["number_inputs"].append((label, kw.get("value")))
            return kw.get("value", 1)

        def _fake_text_input(label, **kw):
            events["text_inputs"].append((label, kw.get("value")))
            return kw.get("value", "")

        monkeypatch.setattr(cp.st, "selectbox", _fake_selectbox)
        monkeypatch.setattr(cp.st, "number_input", _fake_number_input)
        monkeypatch.setattr(cp.st, "text_input", _fake_text_input)

        client = ViraAPIClient(
            base_url="http://api.local",
            token="tok",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=orders_payload)),
        )
        cp.render_customer_portal(
            client=client,
            caller={"caller_id": "google|cust2", "customer_id": 2},
            config=UIConfig(),
        )
        return events

    # 2. Empty state when customer has 0 orders -> no manual Order ID / Transaction ID guessing
    empty_events = _run_portal({"customer_id": 2, "orders": [], "total": 0})
    assert any("No Orders Found for Your Account" in m for m in empty_events["markdown"])
    submit_num_labels = [lbl for lbl, _val in empty_events["number_inputs"]]
    assert "Order ID" not in submit_num_labels
    assert "Payment Transaction ID" not in submit_num_labels

    # 3. Populated state defaults to first eligible order and auto-populates Order ID & Transaction ID
    elig_events = _run_portal({"customer_id": 2, "orders": [pending_order, eligible_order, refunded_order], "total": 3})
    assert elig_events["selectboxes"][0] == ("Select Order", [0, 1, 2], 1)
    assert ("Order ID", 101) in elig_events["number_inputs"]
    assert ("Payment Transaction ID", 501) in elig_events["number_inputs"]
    assert ("Requested Refund Amount", "100.00") in elig_events["text_inputs"]

    # 4. Pending and already-refunded orders display clear status messages
    pend_events = _run_portal({"customer_id": 2, "orders": [pending_order], "total": 1}, selected_idx=0)
    assert any("pending" in msg.lower() for msg in pend_events["infos"])

    ref_events = _run_portal({"customer_id": 2, "orders": [refunded_order], "total": 1}, selected_idx=0)
    assert any("#19" in msg for msg in ref_events["warnings"])

    # 5. Synthetic demo orders & payments display explicit [Demo Data] labels and metadata
    demo_order = {
        **eligible_order,
        "order_id": 202,
        "is_demo": True,
        "demo_label": "Demo Data (Synthetic)",
        "payments": [
            {
                **eligible_order["payments"][0],
                "transaction_id": 602,
                "order_id": 202,
                "is_demo": True,
                "demo_label": "Demo Data (Synthetic)",
            }
        ],
    }
    assert "[Demo Data]" in cp.format_customer_order_option(demo_order)
    assert "[Demo Data]" in cp.format_customer_payment_option(demo_order["payments"][0])
    assert "[Demo Data]" not in cp.format_customer_order_option(eligible_order)

    demo_events = _run_portal({"customer_id": 2, "orders": [demo_order], "total": 1}, selected_idx=0)
    assert ("Record Type", "Demo Data (Synthetic)") in demo_events["kv_grids"][0]
