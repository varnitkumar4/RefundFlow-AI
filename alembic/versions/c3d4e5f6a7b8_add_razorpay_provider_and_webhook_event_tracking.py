"""add razorpay provider tracking and webhook_events table

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-12-26 13:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c3d4e5f6a7b8"
down_revision: Union[str, Sequence[str], None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add provider payment/refund reference columns and webhook_events deduplication table."""
    op.add_column(
        "payment_transactions",
        sa.Column("provider_payment_id", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "payment_transactions",
        sa.Column("payment_provider", sa.String(length=40), nullable=True),
    )
    op.create_index(
        op.f("ix_payment_transactions_provider_payment_id"),
        "payment_transactions",
        ["provider_payment_id"],
        unique=True,
    )

    op.add_column(
        "payment_attempts",
        sa.Column("gateway_reference", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "payment_attempts",
        sa.Column("provider_name", sa.String(length=40), nullable=True),
    )
    op.create_index(
        op.f("ix_payment_attempts_gateway_reference"),
        "payment_attempts",
        ["gateway_reference"],
        unique=False,
    )

    op.create_table(
        "webhook_events",
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("event_id", sa.String(length=160), nullable=False),
        sa.Column("event_type", sa.String(length=100), nullable=False),
        sa.Column("payload_sha256", sa.String(length=64), nullable=False),
        sa.Column("refund_id", sa.Integer(), nullable=True),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["refund_id"], ["refund_requests.refund_id"]),
        sa.PrimaryKeyConstraint("provider", "event_id"),
    )
    op.create_index(
        op.f("ix_webhook_events_event_type"),
        "webhook_events",
        ["event_type"],
        unique=False,
    )
    op.create_index(
        op.f("ix_webhook_events_refund_id"),
        "webhook_events",
        ["refund_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop webhook_events deduplication table and provider reference columns."""
    op.drop_index(op.f("ix_webhook_events_refund_id"), table_name="webhook_events")
    op.drop_index(op.f("ix_webhook_events_event_type"), table_name="webhook_events")
    op.drop_table("webhook_events")

    op.drop_index(op.f("ix_payment_attempts_gateway_reference"), table_name="payment_attempts")
    op.drop_column("payment_attempts", "provider_name")
    op.drop_column("payment_attempts", "gateway_reference")

    op.drop_index(
        op.f("ix_payment_transactions_provider_payment_id"),
        table_name="payment_transactions",
    )
    op.drop_column("payment_transactions", "payment_provider")
    op.drop_column("payment_transactions", "provider_payment_id")
