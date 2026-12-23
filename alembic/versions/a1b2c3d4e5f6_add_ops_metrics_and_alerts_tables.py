"""add ops_metric_aggregates and operational_alerts tables

Revision ID: a1b2c3d4e5f6
Revises: 22ee371bf951
Create Date: 2026-12-23 16:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "22ee371bf951"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create cross-worker operational metric and alert tables."""
    op.create_table(
        "ops_metric_aggregates",
        sa.Column("metric_kind", sa.String(length=20), nullable=False),
        sa.Column("metric_name", sa.String(length=120), nullable=False),
        sa.Column("labels_key", sa.String(length=512), nullable=False),
        sa.Column("labels_json", sa.String(length=512), nullable=False, server_default="[]"),
        sa.Column("counter_value", sa.Float(), nullable=False, server_default="0"),
        sa.Column("hist_count", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("hist_sum", sa.Float(), nullable=False, server_default="0"),
        sa.Column("buckets_json", sa.String(length=1024), nullable=False, server_default="[]"),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("metric_kind", "metric_name", "labels_key"),
    )
    op.create_index(
        op.f("ix_ops_metric_aggregates_updated_at"),
        "ops_metric_aggregates",
        ["updated_at"],
        unique=False,
    )

    op.create_table(
        "operational_alerts",
        sa.Column("alert_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("alert_type", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=False),
        sa.Column("dedup_key", sa.String(length=180), nullable=False),
        sa.Column("component", sa.String(length=64), nullable=False),
        sa.Column("summary", sa.String(length=500), nullable=False),
        sa.Column("refund_id", sa.Integer(), nullable=True),
        sa.Column("case_id", sa.Integer(), nullable=True),
        sa.Column("occurrence_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("alert_id"),
    )
    op.create_index(
        op.f("ix_operational_alerts_alert_id"), "operational_alerts", ["alert_id"], unique=False
    )
    op.create_index(
        op.f("ix_operational_alerts_alert_type"), "operational_alerts", ["alert_type"], unique=False
    )
    op.create_index(
        op.f("ix_operational_alerts_created_at"), "operational_alerts", ["created_at"], unique=False
    )
    op.create_index(
        op.f("ix_operational_alerts_dedup_key"), "operational_alerts", ["dedup_key"], unique=True
    )
    op.create_index(
        op.f("ix_operational_alerts_refund_id"), "operational_alerts", ["refund_id"], unique=False
    )


def downgrade() -> None:
    """Drop cross-worker operational metric and alert tables."""
    op.drop_index(op.f("ix_operational_alerts_refund_id"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_dedup_key"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_created_at"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_alert_type"), table_name="operational_alerts")
    op.drop_index(op.f("ix_operational_alerts_alert_id"), table_name="operational_alerts")
    op.drop_table("operational_alerts")

    op.drop_index(op.f("ix_ops_metric_aggregates_updated_at"), table_name="ops_metric_aggregates")
    op.drop_table("ops_metric_aggregates")
