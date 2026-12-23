"""Safe isolated PostgreSQL restore & integrity verification script for RefundFlow AI (VIRA AI).

Refuses to overwrite the active primary database unless explicitly confirmed with both
`--allow-overwrite-primary` and `--confirm-target`, protecting live data from accidental loss.
Always verifies SHA-256 checksums, schema tables, constraints, and Alembic version post-restore.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from sqlalchemy import URL, create_engine, text
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings
from src.database.schema_guard import verify_database_schema_compatibility

_SAFE_DB_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,62}$")


@dataclass(frozen=True)
class RestoreVerificationResult:
    """Result summary after restoring and verifying a PostgreSQL dump."""

    target_database: str
    backup_path: Path
    checksum_verified: bool
    alembic_versions: tuple[str, ...]
    checkpoint_table_present: bool
    row_counts: dict[str, int]


def validate_safe_database_name(name: str) -> str:
    clean = (name or "").strip()
    if not _SAFE_DB_NAME_RE.match(clean):
        raise ValueError(
            "Target database name must match ^[A-Za-z][A-Za-z0-9_]{0,62}$"
        )
    return clean


def verify_backup_checksum(backup_path: Path, checksum_path: Path | None = None) -> bool:
    """Verify `.sha256` manifest when present; return False on tampering/mismatch."""
    manifest = checksum_path or backup_path.with_name(f"{backup_path.name}.sha256")
    if not manifest.exists():
        raise FileNotFoundError(f"Checksum manifest not found: {manifest}")

    raw = manifest.read_text(encoding="utf-8").strip()
    expected_hex = raw.split()[0].strip().lower() if raw else ""
    if len(expected_hex) != 64:
        raise ValueError(f"Malformed SHA-256 manifest in {manifest}")

    digest = hashlib.sha256()
    with backup_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    actual_hex = digest.hexdigest().lower()
    if actual_hex != expected_hex:
        raise ValueError(
            f"Backup checksum mismatch for {backup_path.name}: expected {expected_hex}, got {actual_hex}"
        )
    return True


def _run_psql_admin(
    *,
    sql: str,
    admin_db: str = "postgres",
    user: str,
    password: str,
    host: str,
    port: int,
    docker_container: str | None,
) -> None:
    local_psql = shutil.which("psql")
    if local_psql:
        cmd = [local_psql, "-h", host, "-p", str(port), "-U", user, "-d", admin_db, "-v", "ON_ERROR_STOP=1", "-c", sql]
        sub_env = os.environ.copy()
        sub_env["PGPASSWORD"] = password
    else:
        if not docker_container:
            raise RuntimeError("psql not found on PATH and no docker_container specified")
        cmd = [
            "docker",
            "exec",
            "-i",
            "-e",
            f"PGPASSWORD={password}",
            docker_container,
            "psql",
            "-U",
            user,
            "-d",
            admin_db,
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            sql,
        ]
        sub_env = os.environ.copy()

    proc = subprocess.run(cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=120)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"psql admin command failed ({proc.returncode}): {err[:300]}")


def restore_postgres_backup(
    *,
    backup_path: Path,
    target_database: str,
    user: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
    docker_container: str | None = "vira_postgres",
    create_target_db: bool = True,
    allow_overwrite_primary: bool = False,
    confirm_target: str | None = None,
    verify_checksum: bool = True,
) -> RestoreVerificationResult:
    """Restore custom-format dump safely into `target_database` and verify integrity."""
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file does not exist: {backup_path}")

    safe_target = validate_safe_database_name(target_database)
    primary_db = (settings.POSTGRES_DB or "").strip()
    if safe_target == primary_db:
        if not allow_overwrite_primary or (confirm_target or "").strip() != primary_db:
            raise PermissionError(
                f"Refusing to restore over active primary database '{primary_db}' without both "
                "--allow-overwrite-primary and --confirm-target matching the target database name."
            )

    checksum_ok = verify_backup_checksum(backup_path) if verify_checksum else False

    target_user = (user or settings.POSTGRES_USER).strip()
    target_password = settings.POSTGRES_PASSWORD if password is None else password
    target_host = (host or settings.POSTGRES_HOST).strip()
    target_port = int(port if port is not None else settings.POSTGRES_PORT)

    if create_target_db and safe_target != primary_db:
        _run_psql_admin(
            sql=f'DROP DATABASE IF EXISTS "{safe_target}";',
            user=target_user,
            password=target_password,
            host=target_host,
            port=target_port,
            docker_container=docker_container,
        )
        _run_psql_admin(
            sql=f'CREATE DATABASE "{safe_target}" OWNER "{target_user}";',
            user=target_user,
            password=target_password,
            host=target_host,
            port=target_port,
            docker_container=docker_container,
        )

    local_pg_restore = shutil.which("pg_restore")
    restore_flags = [
        "--no-owner",
        "--no-privileges",
        "--exit-on-error",
        "-U",
        target_user,
        "-d",
        safe_target,
    ]
    if local_pg_restore:
        cmd = [local_pg_restore, "-h", target_host, "-p", str(target_port), *restore_flags, str(backup_path)]
        sub_env = os.environ.copy()
        sub_env["PGPASSWORD"] = target_password
        proc = subprocess.run(cmd, env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=300)
    else:
        if not docker_container:
            raise RuntimeError("pg_restore not found on PATH and no docker_container specified")
        cmd = [
            "docker",
            "exec",
            "-i",
            "-e",
            f"PGPASSWORD={target_password}",
            docker_container,
            "pg_restore",
            *restore_flags,
        ]
        sub_env = os.environ.copy()
        with backup_path.open("rb") as in_f:
            proc = subprocess.run(
                cmd,
                env=sub_env,
                stdin=in_f,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=300,
            )

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pg_restore failed ({proc.returncode}): {err[:350]}")

    verify_url = URL.create(
        drivername="postgresql+psycopg",
        username=target_user,
        password=target_password,
        host=target_host,
        port=target_port,
        database=safe_target,
    )
    verify_engine = create_engine(verify_url, pool_pre_ping=True)
    try:
        verify_sf = sessionmaker(bind=verify_engine, autoflush=False, autocommit=False)
        schema_res = verify_database_schema_compatibility(verify_sf, require_alembic_head=True)

        row_counts: dict[str, int] = {}
        with verify_engine.connect() as conn:
            for tbl in (
                "customers",
                "orders",
                "payment_transactions",
                "refund_requests",
                "human_approvals",
                "payment_attempts",
                "reconciliation_cases",
                "audit_logs",
                "workflow_threads",
                "operational_alerts",
            ):
                row_counts[tbl] = int(conn.execute(text(f"SELECT count(*) FROM {tbl}")).scalar() or 0)

            cp_exists = bool(
                conn.execute(
                    text(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='checkpoints')"
                    )
                ).scalar()
            )
            if cp_exists:
                row_counts["checkpoints"] = int(
                    conn.execute(text("SELECT count(*) FROM checkpoints")).scalar() or 0
                )

        return RestoreVerificationResult(
            target_database=safe_target,
            backup_path=backup_path,
            checksum_verified=checksum_ok,
            alembic_versions=schema_res.current_versions,
            checkpoint_table_present=cp_exists,
            row_counts=row_counts,
        )
    finally:
        verify_engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely restore PostgreSQL backup into an isolated DB.")
    parser.add_argument("backup_path", type=Path)
    parser.add_argument("--target-db", type=str, default=f"{settings.POSTGRES_DB}_dr_verify")
    parser.add_argument("--docker-container", type=str, default="vira_postgres")
    parser.add_argument("--no-create-db", action="store_true")
    parser.add_argument("--allow-overwrite-primary", action="store_true")
    parser.add_argument("--confirm-target", type=str, default=None)
    args = parser.parse_args()

    res = restore_postgres_backup(
        backup_path=args.backup_path,
        target_database=args.target_db,
        docker_container=args.docker_container,
        create_target_db=not args.no_create_db,
        allow_overwrite_primary=args.allow_overwrite_primary,
        confirm_target=args.confirm_target,
    )
    print(
        f"Restore verified on '{res.target_database}': alembic={res.alembic_versions}, "
        f"checkpoints_present={res.checkpoint_table_present}, counts={res.row_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
