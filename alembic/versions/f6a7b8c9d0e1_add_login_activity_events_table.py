"""add login_activity_events table for admin security auditing

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-27 21:35:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f6a7b8c9d0e1"
down_revision: Union[str, Sequence[str], None] = "e5f6a7b8c9d0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create append-only login_activity_events table with timestamp, user, and event indexes."""
    op.create_table(
        "login_activity_events",
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(length=40), nullable=False),
        sa.Column("outcome", sa.String(length=20), nullable=False),
        sa.Column("caller_id", sa.String(length=255), nullable=True),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column("reviewer_id", sa.String(length=100), nullable=True),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("display_name", sa.String(length=120), nullable=True),
        sa.Column("role", sa.String(length=40), nullable=True),
        sa.Column("auth_provider", sa.String(length=40), nullable=False),
        sa.Column("failure_reason", sa.String(length=120), nullable=True),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "event_type IN ('login_success', 'login_failure', 'logout', 'session_expired', 'token_refresh')",
            name="ck_login_activity_event_type",
        ),
        sa.CheckConstraint(
            "outcome IN ('success', 'failure')",
            name="ck_login_activity_outcome",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index("ix_login_activity_events_event_id", "login_activity_events", ["event_id"], unique=False)
    op.create_index("ix_login_activity_events_event_type", "login_activity_events", ["event_type"], unique=False)
    op.create_index("ix_login_activity_events_outcome", "login_activity_events", ["outcome"], unique=False)
    op.create_index("ix_login_activity_events_caller_id", "login_activity_events", ["caller_id"], unique=False)
    op.create_index("ix_login_activity_events_customer_id", "login_activity_events", ["customer_id"], unique=False)
    op.create_index("ix_login_activity_events_email", "login_activity_events", ["email"], unique=False)
    op.create_index("ix_login_activity_events_role", "login_activity_events", ["role"], unique=False)
    op.create_index("ix_login_activity_events_request_id", "login_activity_events", ["request_id"], unique=False)
    op.create_index("ix_login_activity_events_occurred_at", "login_activity_events", ["occurred_at"], unique=False)
    op.create_index(
        "ix_login_activity_occurred_event",
        "login_activity_events",
        ["occurred_at", "event_type"],
        unique=False,
    )
    op.create_index(
        "ix_login_activity_lower_email",
        "login_activity_events",
        [sa.text("lower(email)")],
        unique=False,
    )


def downgrade() -> None:
    """Drop login_activity_events table safely only when no audit rows would be lost."""
    bind = op.get_bind()
    existing_count = int(
        bind.execute(sa.text("SELECT COUNT(*) FROM login_activity_events")).scalar() or 0
    )
    if existing_count > 0:
        raise RuntimeError(
            "Refusing unsafe downgrade of f6a7b8c9d0e1: "
            f"{existing_count} login_activity_events audit row(s) exist."
        )

    op.drop_index("ix_login_activity_lower_email", table_name="login_activity_events")
    op.drop_index("ix_login_activity_occurred_event", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_occurred_at", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_request_id", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_role", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_email", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_customer_id", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_caller_id", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_outcome", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_event_type", table_name="login_activity_events")
    op.drop_index("ix_login_activity_events_event_id", table_name="login_activity_events")
    op.drop_table("login_activity_events")
