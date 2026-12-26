"""add nullable unique customer oidc_sub and case-insensitive unique email index

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-27 01:15:00.000000

Downgrade Policy:
    If any customer record has ``customers.oidc_sub IS NOT NULL``, downgrade MUST NOT
    silently discard external OIDC identity bindings. Clear or migrate linked subjects
    explicitly before reversing this revision.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e5f6a7b8c9d0"
down_revision: Union[str, Sequence[str], None] = "d4e5f6a7b8c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable unique Customer.oidc_sub and case-insensitive unique email index."""
    bind = op.get_bind()
    duplicate_count = int(
        bind.execute(
            sa.text(
                """
                SELECT COUNT(*) FROM (
                    SELECT LOWER(email)
                    FROM customers
                    GROUP BY LOWER(email)
                    HAVING COUNT(*) > 1
                ) AS dupes
                """
            )
        ).scalar()
        or 0
    )
    if duplicate_count > 0:
        raise RuntimeError(
            "Cannot create case-insensitive unique email index on customers: "
            f"found {duplicate_count} duplicate lowercase email group(s)."
        )

    op.add_column(
        "customers",
        sa.Column("oidc_sub", sa.String(length=255), nullable=True),
    )
    op.create_index(
        "ix_customers_oidc_sub",
        "customers",
        ["oidc_sub"],
        unique=True,
    )
    op.create_index(
        "uq_customers_lower_email",
        "customers",
        [sa.text("lower(email)")],
        unique=True,
    )


def downgrade() -> None:
    """Safely remove case-insensitive email index and oidc_sub when no bindings exist."""
    bind = op.get_bind()
    bound_count = int(
        bind.execute(
            sa.text("SELECT COUNT(*) FROM customers WHERE oidc_sub IS NOT NULL")
        ).scalar()
        or 0
    )
    if bound_count > 0:
        raise RuntimeError(
            "Refusing unsafe downgrade of e5f6a7b8c9d0: "
            f"{bound_count} customer row(s) still contain oidc_sub bindings."
        )

    op.drop_index("uq_customers_lower_email", table_name="customers")
    op.drop_index("ix_customers_oidc_sub", table_name="customers")
    op.drop_column("customers", "oidc_sub")
