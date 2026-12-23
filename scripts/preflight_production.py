"""Pre-startup validation script verifying production settings and Alembic schema head."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings, validate_production_deployment_settings
from src.database.connection import SessionLocal
from src.database.schema_guard import verify_database_schema_compatibility
from src.rag.vector_store import get_policy_collection_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run VIRA AI production preflight validation.")
    parser.add_argument(
        "--check-chroma",
        action="store_true",
        help="Also verify ChromaDB policy collection has indexed chunks.",
    )
    args = parser.parse_args(argv)

    if (settings.APP_ENV or "").strip().lower() == "production":
        validate_production_deployment_settings(settings)
    schema = verify_database_schema_compatibility(SessionLocal, require_alembic_head=True)

    chroma_summary = "skipped"
    if args.check_chroma:
        stats = get_policy_collection_stats(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            collection_name=settings.CHROMA_POLICY_COLLECTION,
        )
        if stats.total_chunks <= 0:
            raise RuntimeError(
                f"ChromaDB collection '{stats.collection_name}' is empty; run rebuild_chroma_policies.py first."
            )
        chroma_summary = f"chunks={stats.total_chunks}"

    print(
        f"Preflight OK (env={settings.APP_ENV}, auth={settings.AUTH_MODE}, "
        f"dialect={schema.dialect}, alembic={schema.current_versions}, chroma={chroma_summary})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
