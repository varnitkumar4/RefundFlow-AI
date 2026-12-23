"""add alert delivery outbox lifecycle columns

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-12-23 17:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, Sequence[str], None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add PostgreSQL outbox delivery tracking columns to operational_alerts."""
    op.add_column(
        "operational_alerts",
        sa.Column(
            "delivery_status",
            sa.String(length=24),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("delivery_attempts", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("max_delivery_attempts", sa.Integer(), nullable=False, server_default="5"),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("claimed_by", sa.String(length=80), nullable=True),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("claimed_until", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "operational_alerts",
        sa.Column("last_error", sa.String(length=300), nullable=True),
    )
    op.create_index(
        op.f("ix_operational_alerts_delivery_status"),
        "operational_alerts",
        ["delivery_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_operational_alerts_next_retry_at"),
        "operational_alerts",
        ["next_retry_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_operational_alerts_claimed_until"),
        "operational_alerts",
        ["claimed_until"],
        unique=False,
    )


def downgrade() -> None:
    """Drop outbox delivery tracking columns from operational_alerts."""
    op.drop_index(op.f("ix_operational_alerts_claimed_until"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_next_retry_at"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_delivery_status"), table_name="operational_alerts")
    op.drop_column("operational_alerts", "last_error")
    op.drop_column("operational_alerts", "delivered_at")
    op.drop_column("operational_alerts", "claimed_until")
    op.drop_column("operational_alerts", "claimed_by")
    op.drop_column("operational_alerts", "next_retry_at")
    op.drop_column("operational_alerts", "max_delivery_attempts")
    op.drop_column("operational_alerts", "delivery_attempts")
    op.drop_column("operational_alerts", "delivery_status")
