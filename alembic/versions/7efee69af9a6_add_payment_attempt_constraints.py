"""Add payment attempt constraints

Revision ID: 7efee69af9a6
Revises: cce85930c802
Create Date: 2026-12-16 21:36:47.565561

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7efee69af9a6'
down_revision: Union[str, Sequence[str], None] = 'cce85930c802'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    """Upgrade schema."""

    # Prevent more than 3 payment attempts per refund
    op.create_check_constraint(
        "check_payment_attempt_number",
        "payment_attempts",
        "attempt_number BETWEEN 1 AND 3",
    )

    # Prevent duplicate attempt numbers for the same refund
    op.create_unique_constraint(
        "uq_refund_attempt_number",
        "payment_attempts",
        ["refund_id", "attempt_number"],
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.drop_constraint(
        "uq_refund_attempt_number",
        "payment_attempts",
        type_="unique",
    )

    op.drop_constraint(
        "check_payment_attempt_number",
        "payment_attempts",
        type_="check",
    )
