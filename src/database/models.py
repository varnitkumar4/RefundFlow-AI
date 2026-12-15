
from decimal import Decimal

from sqlalchemy import ForeignKey, Numeric, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# Base class for all database models
class Base(DeclarativeBase):
    pass



class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False
    )


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.customer_id"),
        nullable=False,
        index=True
    )

    total_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2),
        nullable=False
    )




class PaymentTransaction(Base):
    __tablename__ = "payment_transactions"

    transaction_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id"),
        nullable=False,
        index=True
    )

    payment_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2),
        nullable=False
    )

    payment_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    payment_method: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )




class RefundRequest(Base):
    __tablename__ = "refund_requests"

    refund_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.order_id"),
        nullable=False,
        index=True
    )

    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("payment_transactions.transaction_id"),
        nullable=False
    )

    refund_amount: Mapped[Decimal] = mapped_column(
        Numeric(10, 2),
        nullable=False
    )

    refund_reason: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    refund_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending"
    )




class HumanApproval(Base):
    __tablename__ = "human_approvals"

    approval_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    reviewer_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    decision: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending"
    )

    comments: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )



class PaymentAttempt(Base):
    __tablename__ = "payment_attempts"

    attempt_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=False,
        index=True
    )

    attempt_number: Mapped[int] = mapped_column(
        nullable=False
    )

    attempt_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    failure_reason: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )



from datetime import datetime

from sqlalchemy import DateTime, func


class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    refund_id: Mapped[int | None] = mapped_column(
        ForeignKey("refund_requests.refund_id"),
        nullable=True,
        index=True
    )

    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    description: Mapped[str] = mapped_column(
        String(1000),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
