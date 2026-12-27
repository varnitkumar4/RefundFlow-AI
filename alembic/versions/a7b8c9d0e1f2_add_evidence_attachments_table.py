"""add evidence_attachments table with BYTEA binary storage

Revision ID: a7b8c9d0e1f2
Revises: f6a7b8c9d0e1
Create Date: 2026-12-28 00:10:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a7b8c9d0e1f2"
down_revision: Union[str, Sequence[str], None] = "f6a7b8c9d0e1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create evidence_attachments table using PostgreSQL BYTEA and strict bounds checks."""
    op.create_table(
        "evidence_attachments",
        sa.Column("attachment_id", sa.Integer(), nullable=False),
        sa.Column("refund_id", sa.Integer(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("content_type", sa.String(length=100), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("file_content", sa.LargeBinary(), nullable=False),
        sa.Column(
            "uploaded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "size_bytes > 0 AND size_bytes <= 5242880",
            name="ck_evidence_attachments_size_bytes",
        ),
        sa.CheckConstraint(
            "content_type IN ('image/png', 'image/jpeg', 'image/webp', 'application/pdf')",
            name="ck_evidence_attachments_content_type",
        ),
        sa.CheckConstraint(
            "length(sha256_hash) = 64",
            name="ck_evidence_attachments_sha256_len",
        ),
        sa.ForeignKeyConstraint(
            ["refund_id"],
            ["refund_requests.refund_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("attachment_id"),
        sa.UniqueConstraint(
            "refund_id",
            "sha256_hash",
            name="uq_evidence_attachments_refund_sha256",
        ),
    )
    op.create_index(
        "ix_evidence_attachments_attachment_id",
        "evidence_attachments",
        ["attachment_id"],
        unique=False,
    )
    op.create_index(
        "ix_evidence_attachments_refund_id",
        "evidence_attachments",
        ["refund_id"],
        unique=False,
    )
    op.create_index(
        "ix_evidence_attachments_customer_id",
        "evidence_attachments",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_evidence_attachments_sha256_hash",
        "evidence_attachments",
        ["sha256_hash"],
        unique=False,
    )
    op.create_index(
        "ix_evidence_attachments_uploaded_at",
        "evidence_attachments",
        ["uploaded_at"],
        unique=False,
    )
    op.create_index(
        "ix_evidence_attachments_refund_uploaded",
        "evidence_attachments",
        ["refund_id", "uploaded_at"],
        unique=False,
    )


def downgrade() -> None:
    """Drop evidence_attachments table safely only when no evidence rows would be lost."""
    bind = op.get_bind()
    existing_count = int(
        bind.execute(sa.text("SELECT COUNT(*) FROM evidence_attachments")).scalar() or 0
    )
    if existing_count > 0:
        raise RuntimeError(
            "Refusing unsafe downgrade of a7b8c9d0e1f2: "
            f"{existing_count} evidence_attachments row(s) exist."
        )

    op.drop_index(
        "ix_evidence_attachments_refund_uploaded",
        table_name="evidence_attachments",
    )
    op.drop_index(
        "ix_evidence_attachments_uploaded_at",
        table_name="evidence_attachments",
    )
    op.drop_index(
        "ix_evidence_attachments_sha256_hash",
        table_name="evidence_attachments",
    )
    op.drop_index(
        "ix_evidence_attachments_customer_id",
        table_name="evidence_attachments",
    )
    op.drop_index(
        "ix_evidence_attachments_refund_id",
        table_name="evidence_attachments",
    )
    op.drop_index(
        "ix_evidence_attachments_attachment_id",
        table_name="evidence_attachments",
    )
    op.drop_table("evidence_attachments")
