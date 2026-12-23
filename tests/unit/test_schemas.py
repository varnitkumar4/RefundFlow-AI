
import pytest
from pydantic import ValidationError
from decimal import Decimal
from src.schemas.refund import RefundRequestCreate,RefundRequestResponse
from src.schemas.customer import CustomerCreate
from src.schemas.order import OrderCreate
from src.schemas.payment import PaymentTransactionCreate
from src.schemas.approval import HumanApprovalCreate
from src.schemas.payment_attempt import PaymentAttemptCreate
from src.schemas.audit import AuditLogCreate


def test_refund_request_valid_data():
    refund = RefundRequestCreate(
        order_id=101,
        transaction_id=201,
        refund_amount="499.99",
        refund_reason="Product damaged",
    )

    assert refund.order_id == 101
    assert refund.refund_amount == Decimal("499.99")


def test_refund_request_negative_amount():
    with pytest.raises(ValidationError):
        RefundRequestCreate(
            order_id=101,
            transaction_id=201,
            refund_amount="-100",
            refund_reason="Product damaged",
        )


def test_refund_request_short_reason():
    with pytest.raises(ValidationError):
        RefundRequestCreate(
            order_id=101,
            transaction_id=201,
            refund_amount="100",
            refund_reason="No",
        )



def test_customer_valid_data():
    customer = CustomerCreate(
        name="Rahul Kumar",
        email="rahul@example.com",
    )

    assert customer.name == "Rahul Kumar"
    assert customer.email == "rahul@example.com"


def test_customer_invalid_email():
    with pytest.raises(ValidationError):
        CustomerCreate(
            name="Rahul Kumar",
            email="invalid-email",
        )


def test_customer_short_name():
    with pytest.raises(ValidationError):
        CustomerCreate(
            name="R",
            email="rahul@example.com",
        )



def test_order_valid_data():
    order = OrderCreate(
        customer_id=101,
        total_amount="999.99"
    )
    assert order.customer_id == 101
    assert order.total_amount == Decimal("999.99")


def test_order_negative_amount():
    with pytest.raises(ValidationError):
        OrderCreate(
            customer_id=101,
            total_amount="-100"
        )


def test_order_invalid_customer_id():
    with pytest.raises(ValidationError):
        OrderCreate(
            customer_id=0,
            total_amount="999.99"
        )



def test_payment_valid_data():
    payment = PaymentTransactionCreate(
        order_id=101,
        payment_amount="999.99",
        payment_status="completed",
        payment_method="UPI"
    )
    assert payment.order_id == 101
    assert payment.payment_amount == Decimal("999.99")


def test_payment_negative_amount():
    with pytest.raises(ValidationError):
        PaymentTransactionCreate(
            order_id=101,
            payment_amount="-100",
            payment_status="completed",
            payment_method="UPI"
        )


def test_payment_invalid_order_id():
    with pytest.raises(ValidationError):
        PaymentTransactionCreate(
            order_id=0,
            payment_amount="999.99",
            payment_status="completed",
            payment_method="UPI"
        )



def test_approval_valid_data():
    approval = HumanApprovalCreate(
        refund_id=101,
        reviewer_id="admin_01",
        decision="approved",
        comments="Refund verified"
    )
    assert approval.refund_id == 101
    assert approval.reviewer_id == "admin_01"
    assert approval.decision == "approved"


def test_approval_invalid_refund_id():
    with pytest.raises(ValidationError):
        HumanApprovalCreate(
            refund_id=0,
            reviewer_id="admin_01",
            decision="approved"
        )


def test_approval_optional_comments():
    approval = HumanApprovalCreate(
        refund_id=101,
        reviewer_id="admin_01",
        decision="pending"
    )
    assert approval.comments is None


def test_payment_attempt_valid_data():
    attempt = PaymentAttemptCreate(
        refund_id=101,
        attempt_number=1,
        attempt_status="failed",
        failure_reason="Payment gateway timeout"
    )
    assert attempt.refund_id == 101
    assert attempt.attempt_number == 1


def test_payment_attempt_exceeds_limit():
    with pytest.raises(ValidationError):
        PaymentAttemptCreate(
            refund_id=101,
            attempt_number=4,
            attempt_status="failed"
        )


def test_payment_attempt_invalid_number():
    with pytest.raises(ValidationError):
        PaymentAttemptCreate(
            refund_id=101,
            attempt_number=0,
            attempt_status="failed"
        )



def test_audit_log_valid_data():
    audit = AuditLogCreate(
        refund_id=101,
        event_type="REFUND_APPROVED",
        description="Refund approved by authorized reviewer"
    )
    assert audit.refund_id == 101
    assert audit.event_type == "REFUND_APPROVED"


def test_audit_log_optional_refund_id():
    audit = AuditLogCreate(
        event_type="SYSTEM_EVENT",
        description="System started successfully"
    )
    assert audit.refund_id is None


def test_audit_log_empty_description():
    with pytest.raises(ValidationError):
        AuditLogCreate(
            event_type="SYSTEM_EVENT",
            description=""
        )