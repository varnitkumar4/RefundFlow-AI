"""expand monetary Numeric scale to 3 decimals and add payment currency column

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-26 15:10:00.000000

Downgrade Policy:
    Once multi-currency (``payment_transactions.currency IS NOT NULL``) or three-decimal /
    high-magnitude monetary records exist, downgrade MUST NOT silently round or truncate financial
    amounts or drop currency metadata. Downgrading requires an explicit, verified data migration
    before this revision can be reversed.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, Sequence[str], None] = "c3d4e5f6a7b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Widen monetary Numeric columns to (12, 3) for 3-decimal ISO 4217 currencies and store payment currency."""
    op.alter_column(
        "orders",
        "total_amount",
        existing_type=sa.Numeric(precision=10, scale=2),
        type_=sa.Numeric(precision=12, scale=3),
        existing_nullable=False,
    )
    op.alter_column(
        "payment_transactions",
        "payment_amount",
        existing_type=sa.Numeric(precision=10, scale=2),
        type_=sa.Numeric(precision=12, scale=3),
        existing_nullable=False,
    )
    op.add_column(
        "payment_transactions",
        sa.Column("currency", sa.String(length=3), nullable=True),
    )
    op.alter_column(
        "refund_requests",
        "refund_amount",
        existing_type=sa.Numeric(precision=10, scale=2),
        type_=sa.Numeric(precision=12, scale=3),
        existing_nullable=False,
    )


def _assert_safe_downgrade() -> None:
    """Fail closed before altering schema if any row would lose precision, overflow, or lose currency."""
    bind = op.get_bind()
    checks = (
        (
            "orders.total_amount (3-decimal precision)",
            sa.text("SELECT COUNT(*) FROM orders WHERE total_amount <> TRUNC(total_amount, 2)"),
        ),
        (
            "orders.total_amount (exceeds Numeric(10,2) range)",
            sa.text("SELECT COUNT(*) FROM orders WHERE ABS(total_amount) >= 100000000"),
        ),
        (
            "payment_transactions.payment_amount (3-decimal precision)",
            sa.text(
                "SELECT COUNT(*) FROM payment_transactions WHERE payment_amount <> TRUNC(payment_amount, 2)"
            ),
        ),
        (
            "payment_transactions.payment_amount (exceeds Numeric(10,2) range)",
            sa.text("SELECT COUNT(*) FROM payment_transactions WHERE ABS(payment_amount) >= 100000000"),
        ),
        (
            "refund_requests.refund_amount (3-decimal precision)",
            sa.text("SELECT COUNT(*) FROM refund_requests WHERE refund_amount <> TRUNC(refund_amount, 2)"),
        ),
        (
            "refund_requests.refund_amount (exceeds Numeric(10,2) range)",
            sa.text("SELECT COUNT(*) FROM refund_requests WHERE ABS(refund_amount) >= 100000000"),
        ),
        (
            "payment_transactions.currency (non-NULL currency values)",
            sa.text("SELECT COUNT(*) FROM payment_transactions WHERE currency IS NOT NULL"),
        ),
    )
    violations: list[str] = []
    for label, stmt in checks:
        count = int(bind.execute(stmt).scalar() or 0)
        if count > 0:
            violations.append(f"{label}: {count} row(s)")

    if violations:
        details = "; ".join(violations)
        raise RuntimeError(
            "Refusing unsafe downgrade of d4e5f6a7b8c9 (would silently round/truncate financial amounts "
            f"or drop stored currencies): {details}. Once multi-currency or three-decimal records exist, "
            "an explicit verified data migration is required instead of schema downgrade."
        )


def downgrade() -> None:
    """Safely revert monetary Numeric scale and drop payment_transactions.currency only when lossless."""
    _assert_safe_downgrade()
    op.alter_column(
        "refund_requests",
        "refund_amount",
        existing_type=sa.Numeric(precision=12, scale=3),
        type_=sa.Numeric(precision=10, scale=2),
        existing_nullable=False,
    )
    op.drop_column("payment_transactions", "currency")
    op.alter_column(
        "payment_transactions",
        "payment_amount",
        existing_type=sa.Numeric(precision=12, scale=3),
        type_=sa.Numeric(precision=10, scale=2),
        existing_nullable=False,
    )
    op.alter_column(
        "orders",
        "total_amount",
        existing_type=sa.Numeric(precision=12, scale=3),
        type_=sa.Numeric(precision=10, scale=2),
        existing_nullable=False,
    )
