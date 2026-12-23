"""Safe non-destructive PostgreSQL 16 backup script for RefundFlow AI (VIRA AI).

Creates custom-format (`pg_dump --format=custom`) backups containing all application tables,
Alembic version state, and LangGraph PostgresSaver checkpoint tables, plus SHA-256 checksums.
Never deletes the Docker database volume and never logs database passwords.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import settings
from src.database.crud.approval import _validate_human_reviewer_identity

DEFAULT_BACKUP_DIR = PROJECT_ROOT / "backups" / "postgres"


@dataclass(frozen=True)
class BackupResult:
    """Metadata for a completed PostgreSQL custom-format backup."""

    backup_path: Path
    checksum_path: Path
    sha256: str
    size_bytes: int
    pruned_files: tuple[Path, ...] = ()


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prune_expired_backups(
    backup_dir: Path,
    *,
    retention_days: int,
    now_utc: datetime | None = None,
    dry_run: bool = True,
    authorizer: Callable[[str], bool] | None = None,
    actor_id: str | None = None,
) -> tuple[Path, ...]:
    """Identify or delete expired `.dump` and `.sha256` files safely.

    Defaults to `dry_run=True`. Non-dry-run deletions fail closed without an explicit
    human `actor_id` and backend `authorizer` approval.
    """
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1")

    if not dry_run:
        if not actor_id or not actor_id.strip():
            raise PermissionError(
                "Authorized operator actor_id is required before pruning backups"
            )
        normalized_actor = _validate_human_reviewer_identity(actor_id)
        if authorizer is None or not authorizer(normalized_actor):
            raise PermissionError(
                f"Operator '{normalized_actor}' is not authorized to prune backups"
            )

    if not backup_dir.exists():
        return ()

    cutoff = (now_utc or datetime.now(timezone.utc)) - timedelta(days=retention_days)
    targeted: list[Path] = []
    for item in sorted(backup_dir.iterdir()):
        if not item.is_file():
            continue
        if item.suffix not in {".dump", ".sha256"}:
            continue
        mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc)
        if mtime < cutoff:
            if not dry_run:
                item.unlink()
            targeted.append(item)
    return tuple(targeted)


def create_postgres_backup(
    *,
    output_dir: Path = DEFAULT_BACKUP_DIR,
    database: str | None = None,
    user: str | None = None,
    password: str | None = None,
    host: str | None = None,
    port: int | None = None,
    docker_container: str | None = "vira_postgres",
    retention_days: int | None = None,
    prune_dry_run: bool = True,
    prune_authorizer: Callable[[str], bool] | None = None,
    prune_actor_id: str | None = None,
    filename_prefix: str = "refundflow",
) -> BackupResult:
    """Run pg_dump (custom format) safely via host binary or Docker exec without leaking PGPASSWORD."""
    target_db = (database or settings.POSTGRES_DB).strip()
    target_user = (user or settings.POSTGRES_USER).strip()
    target_password = settings.POSTGRES_PASSWORD if password is None else password
    target_host = (host or settings.POSTGRES_HOST).strip()
    target_port = int(port if port is not None else settings.POSTGRES_PORT)
    if not target_db or not target_user:
        raise ValueError("POSTGRES_DB and POSTGRES_USER must not be empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in {"-", "_"}) or "refundflow"
    backup_path = output_dir / f"{safe_prefix}_{target_db}_{ts}.dump"
    checksum_path = output_dir / f"{backup_path.name}.sha256"

    local_pg_dump = shutil.which("pg_dump")
    pg_dump_flags = [
        "--format=custom",
        "--no-owner",
        "--no-privileges",
        "--clean",
        "--if-exists",
        "-U",
        target_user,
        "-d",
        target_db,
    ]

    if local_pg_dump:
        cmd = [local_pg_dump, "-h", target_host, "-p", str(target_port), *pg_dump_flags]
        sub_env = os.environ.copy()
        sub_env["PGPASSWORD"] = target_password
    else:
        if not docker_container:
            raise RuntimeError("pg_dump not found on PATH and no docker_container specified")
        cmd = [
            "docker",
            "exec",
            "-i",
            "-e",
            f"PGPASSWORD={target_password}",
            docker_container,
            "pg_dump",
            *pg_dump_flags,
        ]
        sub_env = os.environ.copy()

    try:
        with backup_path.open("wb") as out_f:
            proc = subprocess.run(
                cmd,
                env=sub_env,
                stdout=out_f,
                stderr=subprocess.PIPE,
                check=False,
                timeout=300,
            )
    except Exception:
        if backup_path.exists():
            backup_path.unlink(missing_ok=True)
        raise

    if proc.returncode != 0:
        if backup_path.exists():
            backup_path.unlink(missing_ok=True)
        stderr_clean = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"pg_dump failed with exit code {proc.returncode}: {stderr_clean[:300]}"
        )

    size_bytes = backup_path.stat().st_size
    if size_bytes <= 0:
        backup_path.unlink(missing_ok=True)
        raise RuntimeError("Created pg_dump file was empty")

    sha256 = _compute_sha256(backup_path)
    checksum_path.write_text(f"{sha256}  {backup_path.name}\n", encoding="utf-8")

    pruned: tuple[Path, ...] = ()
    if retention_days is not None:
        pruned = prune_expired_backups(
            output_dir,
            retention_days=retention_days,
            dry_run=prune_dry_run,
            authorizer=prune_authorizer,
            actor_id=prune_actor_id,
        )

    return BackupResult(
        backup_path=backup_path,
        checksum_path=checksum_path,
        sha256=sha256,
        size_bytes=size_bytes,
        pruned_files=pruned,
    )


def _cli_ops_authorizer(actor_id: str) -> bool:
    raw = os.getenv("VIRA_AUTHORIZED_OPS_USERS") or settings.VIRA_AUTHORIZED_OPS_USERS or ""
    allowed = frozenset(item.strip() for item in raw.split(",") if item.strip())
    return actor_id in allowed


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a verified PostgreSQL custom-format backup.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--database", type=str, default=None)
    parser.add_argument("--docker-container", type=str, default="vira_postgres")
    parser.add_argument("--retention-days", type=int, default=14)
    parser.add_argument(
        "--confirm-prune",
        action="store_true",
        help="Delete backups older than retention-days (default is dry-run).",
    )
    parser.add_argument(
        "--actor-id",
        type=str,
        default=None,
        help="Authorized human operator ID required when --confirm-prune is enabled.",
    )
    args = parser.parse_args()

    res = create_postgres_backup(
        output_dir=args.output_dir,
        database=args.database,
        docker_container=args.docker_container,
        retention_days=args.retention_days,
        prune_dry_run=not args.confirm_prune,
        prune_authorizer=_cli_ops_authorizer if args.confirm_prune else None,
        prune_actor_id=args.actor_id,
    )
    print(f"Backup created: {res.backup_path} ({res.size_bytes} bytes, sha256={res.sha256[:16]}...)")
    if res.pruned_files:
        verb = "Pruned" if args.confirm_prune else "Dry-run would prune"
        print(f"{verb} expired backups: {len(res.pruned_files)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
