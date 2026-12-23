"""add api_rate_limits table

Revision ID: 22ee371bf951
Revises: 4a3cd852228d
Create Date: 2026-12-23 00:27:21.933788

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '22ee371bf951'
down_revision: Union[str, Sequence[str], None] = '4a3cd852228d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'api_rate_limits',
        sa.Column('rate_key', sa.String(length=160), nullable=False),
        sa.Column('window_start', sa.BigInteger(), nullable=False),
        sa.Column('request_count', sa.Integer(), nullable=False),
        sa.Column(
            'updated_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint('rate_key', 'window_start'),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table('api_rate_limits')
