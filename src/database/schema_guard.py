"""Non-destructive database schema and Alembic revision compatibility verifier."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from src.utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ALEMBIC_INI = PROJECT_ROOT / "alembic.ini"

REQUIRED_APPLICATION_TABLES: frozenset[str] = frozenset(
    {
        "alembic_version",
        "api_rate_limits",
        "audit_logs",
        "customers",
        "evidence_attachments",
        "human_approvals",
        "login_activity_events",
        "notifications",
        "operational_alerts",
        "ops_metric_aggregates",
        "orders",
        "payment_attempts",
        "payment_transactions",
        "reconciliation_cases",
        "refund_requests",
        "webhook_events",
        "workflow_threads",
    }
)


@dataclass(frozen=True)
class SchemaCompatibilityResult:
    """Verified Alembic revision and required application table status."""

    compatible: bool
    dialect: str
    current_versions: tuple[str, ...]
    expected_heads: tuple[str, ...]
    missing_tables: tuple[str, ...]


def get_expected_alembic_heads(alembic_ini_path: Path | None = None) -> tuple[str, ...]:
    """Read expected Alembic head revision IDs directly from alembic scripts."""
    ini_path = alembic_ini_path or DEFAULT_ALEMBIC_INI
    cfg = AlembicConfig(str(ini_path))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    return tuple(sorted(script.get_heads()))


def verify_database_schema_compatibility(
    session_factory: Callable[[], Session],
    *,
    require_alembic_head: bool = True,
    expected_heads: tuple[str, ...] | None = None,
) -> SchemaCompatibilityResult:
    """Verify PostgreSQL schema tables & Alembic revision match code before serving traffic.

    Never drops, alters, or resets tables. Fails closed with RuntimeError on missing
    tables or incompatible Alembic versions so the API never accepts requests with a stale schema.
    """
    resolved_heads = expected_heads if expected_heads is not None else get_expected_alembic_heads()
    db: Session | None = None
    try:
        db = session_factory()
        bind = db.get_bind()
        dialect = getattr(getattr(bind, "dialect", None), "name", "unknown")
        inspector = inspect(bind)
        existing_tables = set(inspector.get_table_names())
        missing = tuple(sorted(REQUIRED_APPLICATION_TABLES - existing_tables))

        current_versions: tuple[str, ...] = ()
        if "alembic_version" in existing_tables:
            rows = db.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
            current_versions = tuple(sorted(str(v).strip() for v in rows if v))

        if missing:
            raise RuntimeError(
                f"Database schema incomplete (missing tables: {', '.join(missing)}). "
                "Run 'alembic upgrade head' before starting the application."
            )

        if require_alembic_head:
            if not current_versions:
                raise RuntimeError(
                    "Database alembic_version table is empty. "
                    f"Expected Alembic head {', '.join(resolved_heads)}; run 'alembic upgrade head'."
                )
            if current_versions != tuple(sorted(resolved_heads)):
                raise RuntimeError(
                    f"Incompatible database schema revision {', '.join(current_versions)}; "
                    f"expected Alembic head {', '.join(resolved_heads)}. Run 'alembic upgrade head'."
                )

        return SchemaCompatibilityResult(
            compatible=True,
            dialect=dialect,
            current_versions=current_versions,
            expected_heads=tuple(sorted(resolved_heads)),
            missing_tables=(),
        )
    except RuntimeError:
        raise
    except Exception as exc:
        logger.error("Database schema compatibility check failed (%s)", type(exc).__name__)
        raise RuntimeError(
            f"Unable to verify database schema compatibility ({type(exc).__name__}). "
            "Ensure PostgreSQL is running and migrations are applied."
        ) from exc
    finally:
        if db is not None:
            db.close()
