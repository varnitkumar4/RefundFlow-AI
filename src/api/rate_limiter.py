"""Rate-limiting abstractions for single-process tests and multi-worker PostgreSQL APIs."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import ipaddress
import struct
import threading
import time
from typing import Protocol, runtime_checkable

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config.settings import parse_trusted_proxy_networks
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating a caller/IP fixed-window request quota."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


@dataclass(frozen=True)
class RateLimitCleanupResult:
    """Structured result of bounded, multi-worker-safe rate-limit window cleanup."""

    deleted_count: int
    cutoff_window: int
    batch_size: int
    skipped_locked: bool = False


@runtime_checkable
class RateLimiterProtocol(Protocol):
    """Contract shared by in-memory and shared PostgreSQL fixed-window rate limiters."""

    def check_and_consume(self, rate_key: str) -> RateLimitDecision:
        """Record one request for `rate_key` and return allow/deny decision."""
        ...


class InMemoryRateLimiter:
    """Process-local fixed-window rate limiter strictly for isolated offline unit tests."""

    def __init__(
        self,
        *,
        limit_per_minute: int = 60,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        if limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be positive")
        self._limit = int(limit_per_minute)
        self._time_fn = time_fn or time.time
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, int], int] = {}

    def check_and_consume(self, rate_key: str) -> RateLimitDecision:
        clean_key = (rate_key or "anonymous").strip()[:160] or "anonymous"
        now = int(self._time_fn())
        window_start = (now // 60) * 60
        retry_after = max(1, (window_start + 60) - now)

        with self._lock:
            # Prune old windows opportunistically to bound memory.
            stale = [k for k in self._counters if k[1] < window_start]
            for k in stale:
                del self._counters[k]

            bucket = (clean_key, window_start)
            new_count = self._counters.get(bucket, 0) + 1
            self._counters[bucket] = new_count

        allowed = new_count <= self._limit
        remaining = max(0, self._limit - new_count)
        return RateLimitDecision(
            allowed=allowed,
            limit=self._limit,
            remaining=remaining,
            retry_after_seconds=retry_after,
        )

    def cleanup_expired_windows(
        self,
        *,
        retention_seconds: int = 3600,
        batch_size: int = 500,
    ) -> RateLimitCleanupResult:
        """Delete at most `batch_size` expired in-memory windows strictly older than retention."""
        safe_retention = max(60, int(retention_seconds))
        safe_batch = max(1, min(10000, int(batch_size)))
        now = int(self._time_fn())
        current_window = (now // 60) * 60
        cutoff_window = current_window - safe_retention
        deleted = 0
        with self._lock:
            expired = sorted(
                (k for k in self._counters if k[1] < cutoff_window),
                key=lambda item: item[1],
            )[:safe_batch]
            for key in expired:
                del self._counters[key]
                deleted += 1
        return RateLimitCleanupResult(
            deleted_count=deleted,
            cutoff_window=cutoff_window,
            batch_size=safe_batch,
            skipped_locked=False,
        )


class PostgresRateLimiter:
    """PostgreSQL-backed atomic fixed-window rate limiter safe across multiple workers."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        limit_per_minute: int = 60,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        if limit_per_minute <= 0:
            raise ValueError("limit_per_minute must be positive")
        self._session_factory = session_factory
        self._limit = int(limit_per_minute)
        self._time_fn = time_fn or time.time

    def check_and_consume(self, rate_key: str) -> RateLimitDecision:
        clean_key = (rate_key or "anonymous").strip()[:160] or "anonymous"
        now = int(self._time_fn())
        window_start = (now // 60) * 60
        retry_after = max(1, (window_start + 60) - now)

        db = self._session_factory()
        try:
            new_count = db.execute(
                text(
                    """
                    INSERT INTO api_rate_limits (rate_key, window_start, request_count, updated_at)
                    VALUES (:rate_key, :window_start, 1, now())
                    ON CONFLICT (rate_key, window_start)
                    DO UPDATE SET
                        request_count = api_rate_limits.request_count + 1,
                        updated_at = now()
                    RETURNING request_count
                    """
                ),
                {"rate_key": clean_key, "window_start": window_start},
            ).scalar_one()
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.warning("Shared rate limiter database check failed; failing closed.")
            raise
        finally:
            db.close()

        count_int = int(new_count)
        allowed = count_int <= self._limit
        remaining = max(0, self._limit - count_int)
        return RateLimitDecision(
            allowed=allowed,
            limit=self._limit,
            remaining=remaining,
            retry_after_seconds=retry_after,
        )

    def is_healthy(self, db: Session | None = None) -> bool:
        """Verify shared rate-limiter table connectivity using provided session when available."""
        own_session = db is None
        session = self._session_factory() if own_session else db
        assert session is not None
        try:
            session.execute(text("SELECT 1 FROM api_rate_limits LIMIT 1"))
            return True
        except Exception as exc:
            logger.warning("Shared rate-limiter readiness probe failed: %s", type(exc).__name__)
            return False
        finally:
            if own_session:
                session.close()

    def cleanup_expired_windows(
        self,
        *,
        retention_seconds: int = 3600,
        batch_size: int = 500,
    ) -> RateLimitCleanupResult:
        """Run multi-worker-safe bounded cleanup of expired `api_rate_limits` rows."""
        return cleanup_expired_rate_limits(
            session_factory=self._session_factory,
            retention_seconds=retention_seconds,
            batch_size=batch_size,
            time_fn=self._time_fn,
        )


def cleanup_expired_rate_limits(
    *,
    session_factory: Callable[[], Session],
    retention_seconds: int = 3600,
    batch_size: int = 500,
    time_fn: Callable[[], float] | None = None,
) -> RateLimitCleanupResult:
    """Delete at most `batch_size` expired `api_rate_limits` rows under PG try-advisory lock.

    Guarantees active current/recent windows within `retention_seconds` are never removed,
    and concurrent cleanup calls across workers skip cleanly without contention.
    """
    safe_retention = max(60, int(retention_seconds))
    safe_batch = max(1, min(10000, int(batch_size)))
    now = int((time_fn or time.time)())
    current_window = (now // 60) * 60
    cutoff_window = current_window - safe_retention

    lock_key = struct.unpack(
        ">q", hashlib.sha256(b"vira-rate-limit-cleanup").digest()[:8]
    )[0]

    db = session_factory()
    bind = None
    try:
        bind = db.get_bind()
    finally:
        db.close()

    dialect_name = getattr(getattr(bind, "dialect", None), "name", "")
    if dialect_name == "postgresql" and bind is not None and hasattr(bind, "connect"):
        lock_conn = bind.connect().execution_options(isolation_level="AUTOCOMMIT")
        acquired = False
        try:
            acquired = bool(
                lock_conn.execute(
                    text("SELECT pg_try_advisory_lock(:lock_key)"),
                    {"lock_key": lock_key},
                ).scalar()
            )
            if not acquired:
                return RateLimitCleanupResult(
                    deleted_count=0,
                    cutoff_window=cutoff_window,
                    batch_size=safe_batch,
                    skipped_locked=True,
                )

            deleted = 0
            clean_db = session_factory()
            try:
                res = clean_db.execute(
                    text(
                        """
                        DELETE FROM api_rate_limits
                        WHERE ctid IN (
                            SELECT ctid
                            FROM api_rate_limits
                            WHERE window_start < :cutoff
                            ORDER BY window_start ASC
                            LIMIT :batch_size
                        )
                        """
                    ),
                    {"cutoff": cutoff_window, "batch_size": safe_batch},
                )
                clean_db.commit()
                deleted = int(res.rowcount or 0)
            except SQLAlchemyError:
                clean_db.rollback()
                logger.warning("Rate-limit batch cleanup failed cleanly.")
                raise
            finally:
                clean_db.close()

            return RateLimitCleanupResult(
                deleted_count=deleted,
                cutoff_window=cutoff_window,
                batch_size=safe_batch,
                skipped_locked=False,
            )
        finally:
            if acquired:
                try:
                    lock_conn.execute(
                        text("SELECT pg_advisory_unlock(:lock_key)"),
                        {"lock_key": lock_key},
                    )
                except Exception:
                    pass
            lock_conn.close()

    clean_db = session_factory()
    try:
        res = clean_db.execute(
            text("DELETE FROM api_rate_limits WHERE window_start < :cutoff"),
            {"cutoff": cutoff_window},
        )
        clean_db.commit()
        return RateLimitCleanupResult(
            deleted_count=int(res.rowcount or 0),
            cutoff_window=cutoff_window,
            batch_size=safe_batch,
            skipped_locked=False,
        )
    except SQLAlchemyError:
        clean_db.rollback()
        raise
    finally:
        clean_db.close()


def is_trusted_proxy_peer(
    peer_host: str | None,
    trusted_proxy_networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network] | None,
) -> bool:
    """Return True strictly when direct TCP peer IP belongs to configured trusted proxies."""
    if not peer_host or not trusted_proxy_networks:
        return False
    try:
        peer_ip = ipaddress.ip_address(peer_host.strip())
    except ValueError:
        return False
    return any(peer_ip in net for net in trusted_proxy_networks)


def extract_trusted_client_ip(
    request: Request,
    *,
    trusted_proxy_networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network] | str | None = None,
) -> str:
    """Extract client IP safely, honoring X-Forwarded-For strictly from configured trusted proxies."""
    peer_host = request.client.host if request.client else "unknown"
    networks = (
        parse_trusted_proxy_networks(trusted_proxy_networks)
        if isinstance(trusted_proxy_networks, str)
        else tuple(trusted_proxy_networks or ())
    )
    if not is_trusted_proxy_peer(peer_host, networks):
        return peer_host

    raw_xff = request.headers.get("x-forwarded-for", "")
    if not raw_xff.strip():
        return peer_host

    hops = [part.strip() for part in raw_xff.split(",") if part.strip()]
    for hop in reversed(hops):
        try:
            hop_ip = ipaddress.ip_address(hop)
        except ValueError:
            continue
        if any(hop_ip in net for net in networks):
            continue
        return str(hop_ip)
    return peer_host


def derive_rate_limit_key(
    request: Request,
    *,
    trusted_proxy_networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network] | str | None = None,
) -> str:
    """Derive a non-secret rate-limit bucket key from hashed Bearer token or trusted client IP."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer ") and len(auth_header) > 7:
        raw_tok = auth_header[7:].strip()
        if raw_tok:
            digest = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()[:32]
            return f"tok:{digest}"

    client_host = extract_trusted_client_ip(
        request,
        trusted_proxy_networks=trusted_proxy_networks,
    )
    return f"ip:{client_host}"
