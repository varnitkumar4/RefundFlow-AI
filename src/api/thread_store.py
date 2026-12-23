from collections.abc import Callable, Iterator
import contextlib
import hashlib
import struct
import threading
from typing import Any, Protocol, runtime_checkable
import uuid

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.connection import SessionLocal
from src.database.models import WorkflowThread
from src.utils.logger import get_logger

logger = get_logger(__name__)


@runtime_checkable
class WorkflowThreadStoreProtocol(Protocol):
    """Contract shared by durable PostgreSQL and in-memory unit-test thread stores."""

    def generate_thread_id(self) -> str: ...

    def register_refund_thread(
        self,
        refund_id: int,
        thread_id: str,
        *,
        customer_id: int | None = None,
        idempotency_key: str | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> str: ...

    def register_idempotency_thread(
        self,
        idempotency_key: str,
        thread_id: str,
        *,
        customer_id: int | None = None,
        workflow_status: str | None = None,
    ) -> str: ...

    def update_thread_metadata(
        self,
        thread_id: str,
        *,
        refund_id: int | None = None,
        customer_id: int | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None: ...

    def get_thread_id_for_refund(self, refund_id: int) -> str | None: ...

    def get_thread_id_for_idempotency_key(
        self, idempotency_key: str | None
    ) -> str | None: ...

    def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None: ...

    def release_idempotency_reservation(self, thread_id: str) -> bool: ...

    def thread_execution_lock(
        self, thread_id: str
    ) -> contextlib.AbstractContextManager[None]: ...

    def remove_thread_mapping(self, refund_id: int) -> bool: ...


class WorkflowThreadStore:
    """In-memory mapping for isolated offline unit tests without PostgreSQL.

    Production/API apps should use `PostgresWorkflowThreadStore` so mappings
    persist across restarts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._refund_to_thread: dict[int, str] = {}
        self._idem_key_to_thread: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._exec_locks: dict[str, threading.Lock] = {}

    def generate_thread_id(self) -> str:
        """Generate a unique, stable LangGraph workflow thread identifier."""
        return f"refund-wf-{uuid.uuid4().hex}"

    def register_refund_thread(
        self,
        refund_id: int,
        thread_id: str,
        *,
        customer_id: int | None = None,
        idempotency_key: str | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> str:
        if refund_id <= 0:
            raise ValueError("refund_id must be a positive integer")
        clean_tid = thread_id.strip()
        if not clean_tid:
            raise ValueError("thread_id must not be empty")

        with self._lock:
            existing = self._refund_to_thread.get(refund_id)
            if existing is not None:
                if existing != clean_tid:
                    raise ValueError(
                        f"Refund {refund_id} is already mapped to a different workflow thread"
                    )
                self._update_meta_unlocked(
                    existing,
                    refund_id=refund_id,
                    customer_id=customer_id,
                    idempotency_key=idempotency_key,
                    workflow_status=workflow_status,
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
                return existing
            self._refund_to_thread[refund_id] = clean_tid
            if idempotency_key and idempotency_key.strip():
                self._idem_key_to_thread.setdefault(idempotency_key.strip(), clean_tid)
            self._update_meta_unlocked(
                clean_tid,
                refund_id=refund_id,
                customer_id=customer_id,
                idempotency_key=idempotency_key,
                workflow_status=workflow_status,
                routing_decision=routing_decision,
                checkpoint_ref=checkpoint_ref,
            )
            return clean_tid

    def register_idempotency_thread(
        self,
        idempotency_key: str,
        thread_id: str,
        *,
        customer_id: int | None = None,
        workflow_status: str | None = None,
    ) -> str:
        clean_key = idempotency_key.strip()
        clean_tid = thread_id.strip()
        if not clean_key or not clean_tid:
            raise ValueError("idempotency_key and thread_id must not be empty")

        with self._lock:
            existing = self._idem_key_to_thread.get(clean_key)
            if existing is not None:
                return existing
            self._idem_key_to_thread[clean_key] = clean_tid
            self._update_meta_unlocked(
                clean_tid,
                customer_id=customer_id,
                idempotency_key=clean_key,
                workflow_status=workflow_status,
            )
            return clean_tid

    def _update_meta_unlocked(
        self,
        thread_id: str,
        *,
        refund_id: int | None = None,
        customer_id: int | None = None,
        idempotency_key: str | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None:
        entry = self._metadata.setdefault(thread_id, {"thread_id": thread_id})
        if refund_id is not None:
            entry["refund_id"] = refund_id
        if customer_id is not None:
            entry["customer_id"] = customer_id
        if idempotency_key and idempotency_key.strip():
            entry["idempotency_key"] = idempotency_key.strip()
        if workflow_status is not None:
            entry["workflow_status"] = workflow_status
        if routing_decision is not None:
            entry["routing_decision"] = routing_decision
        if checkpoint_ref is not None:
            entry["checkpoint_ref"] = checkpoint_ref

    def update_thread_metadata(
        self,
        thread_id: str,
        *,
        refund_id: int | None = None,
        customer_id: int | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None:
        clean_tid = thread_id.strip()
        if not clean_tid:
            return
        with self._lock:
            self._update_meta_unlocked(
                clean_tid,
                refund_id=refund_id,
                customer_id=customer_id,
                workflow_status=workflow_status,
                routing_decision=routing_decision,
                checkpoint_ref=checkpoint_ref,
            )

    def get_thread_id_for_refund(self, refund_id: int) -> str | None:
        if refund_id <= 0:
            return None
        with self._lock:
            return self._refund_to_thread.get(refund_id)

    def get_thread_id_for_idempotency_key(
        self, idempotency_key: str | None
    ) -> str | None:
        if not idempotency_key or not idempotency_key.strip():
            return None
        with self._lock:
            return self._idem_key_to_thread.get(idempotency_key.strip())

    def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        if not thread_id or not thread_id.strip():
            return None
        with self._lock:
            meta = self._metadata.get(thread_id.strip())
            return dict(meta) if meta is not None else None

    def release_idempotency_reservation(self, thread_id: str) -> bool:
        clean_tid = thread_id.strip() if thread_id else ""
        if not clean_tid:
            return False
        with self._lock:
            if clean_tid in self._refund_to_thread.values():
                return False
            removed = self._metadata.pop(clean_tid, None) is not None
            keys_to_drop = [
                k for k, v in self._idem_key_to_thread.items() if v == clean_tid
            ]
            for key in keys_to_drop:
                del self._idem_key_to_thread[key]
                removed = True
            return removed

    @contextlib.contextmanager
    def thread_execution_lock(self, thread_id: str) -> Iterator[None]:
        """Serialize concurrent resume calls targeting the same `thread_id` within a process."""
        clean_tid = thread_id.strip() if thread_id else ""
        if not clean_tid:
            yield
            return
        with self._lock:
            exec_lock = self._exec_locks.setdefault(clean_tid, threading.Lock())
        with exec_lock:
            yield

    def remove_thread_mapping(self, refund_id: int) -> bool:
        with self._lock:
            return self._refund_to_thread.pop(refund_id, None) is not None


InMemoryWorkflowThreadStore = WorkflowThreadStore


class PostgresWorkflowThreadStore:
    """PostgreSQL-backed durable mapping between `refund_id` and `thread_id`.

    Stores only minimal non-sensitive correlation metadata in `workflow_threads`.
    Never stores tokens, DB sessions, provider instances, or workflow state payloads.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
    ) -> None:
        self._session_factory = session_factory

    def generate_thread_id(self) -> str:
        """Generate a unique, stable LangGraph workflow thread identifier."""
        return f"refund-wf-{uuid.uuid4().hex}"

    def register_refund_thread(
        self,
        refund_id: int,
        thread_id: str,
        *,
        customer_id: int | None = None,
        idempotency_key: str | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> str:
        if refund_id <= 0:
            raise ValueError("refund_id must be a positive integer")
        clean_tid = thread_id.strip()
        if not clean_tid:
            raise ValueError("thread_id must not be empty")
        clean_idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None

        db = self._session_factory()
        try:
            existing_by_refund = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.refund_id == refund_id)
                .first()
            )
            if existing_by_refund is not None:
                if existing_by_refund.thread_id != clean_tid:
                    raise ValueError(
                        f"Refund {refund_id} is already mapped to a different workflow thread"
                    )
                self._apply_updates(
                    existing_by_refund,
                    customer_id=customer_id,
                    idempotency_key=clean_idem,
                    workflow_status=workflow_status,
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
                db.commit()
                return existing_by_refund.thread_id

            row = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.thread_id == clean_tid)
                .first()
            )
            if row is not None:
                row.refund_id = refund_id
                self._apply_updates(
                    row,
                    customer_id=customer_id,
                    idempotency_key=clean_idem,
                    workflow_status=workflow_status,
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
            else:
                if clean_idem is not None:
                    existing_idem = (
                        db.query(WorkflowThread)
                        .filter(WorkflowThread.idempotency_key == clean_idem)
                        .first()
                    )
                    if existing_idem is not None:
                        clean_idem = None
                row = WorkflowThread(
                    thread_id=clean_tid,
                    refund_id=refund_id,
                    customer_id=customer_id,
                    idempotency_key=clean_idem,
                    workflow_status=workflow_status or "pending",
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
                db.add(row)

            db.commit()
            return row.thread_id
        except IntegrityError:
            db.rollback()
            existing = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.refund_id == refund_id)
                .first()
            )
            if existing is not None:
                if existing.thread_id != clean_tid:
                    raise ValueError(
                        f"Refund {refund_id} is already mapped to a different workflow thread"
                    )
                return existing.thread_id
            raise
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error registering workflow thread for refund %s", refund_id)
            raise
        finally:
            db.close()

    def register_idempotency_thread(
        self,
        idempotency_key: str,
        thread_id: str,
        *,
        customer_id: int | None = None,
        workflow_status: str | None = None,
    ) -> str:
        clean_key = idempotency_key.strip()
        clean_tid = thread_id.strip()
        if not clean_key or not clean_tid:
            raise ValueError("idempotency_key and thread_id must not be empty")

        db = self._session_factory()
        try:
            existing = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.idempotency_key == clean_key)
                .first()
            )
            if existing is not None:
                return existing.thread_id

            row = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.thread_id == clean_tid)
                .first()
            )
            if row is not None:
                if not row.idempotency_key:
                    row.idempotency_key = clean_key
                self._apply_updates(
                    row,
                    customer_id=customer_id,
                    workflow_status=workflow_status,
                )
            else:
                row = WorkflowThread(
                    thread_id=clean_tid,
                    customer_id=customer_id,
                    idempotency_key=clean_key,
                    workflow_status=workflow_status or "pending",
                )
                db.add(row)

            db.commit()
            return row.thread_id
        except IntegrityError:
            db.rollback()
            existing = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.idempotency_key == clean_key)
                .first()
            )
            if existing is not None:
                return existing.thread_id
            raise
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error registering idempotency key in workflow_threads")
            raise
        finally:
            db.close()

    def update_thread_metadata(
        self,
        thread_id: str,
        *,
        refund_id: int | None = None,
        customer_id: int | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None:
        clean_tid = thread_id.strip()
        if not clean_tid:
            return

        db = self._session_factory()
        try:
            row = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.thread_id == clean_tid)
                .first()
            )
            if row is None:
                row = WorkflowThread(
                    thread_id=clean_tid,
                    refund_id=refund_id,
                    customer_id=customer_id,
                    workflow_status=workflow_status or "pending",
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
                db.add(row)
            else:
                if refund_id is not None and row.refund_id is None:
                    row.refund_id = refund_id
                self._apply_updates(
                    row,
                    customer_id=customer_id,
                    workflow_status=workflow_status,
                    routing_decision=routing_decision,
                    checkpoint_ref=checkpoint_ref,
                )
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error updating workflow_threads metadata")
            raise
        finally:
            db.close()

    @staticmethod
    def _apply_updates(
        row: WorkflowThread,
        *,
        customer_id: int | None = None,
        idempotency_key: str | None = None,
        workflow_status: str | None = None,
        routing_decision: str | None = None,
        checkpoint_ref: str | None = None,
    ) -> None:
        if customer_id is not None and row.customer_id is None:
            row.customer_id = customer_id
        if idempotency_key is not None and row.idempotency_key is None:
            row.idempotency_key = idempotency_key
        if workflow_status is not None:
            row.workflow_status = workflow_status
        if routing_decision is not None:
            row.routing_decision = routing_decision
        if checkpoint_ref is not None:
            row.checkpoint_ref = checkpoint_ref

    def get_thread_id_for_refund(self, refund_id: int) -> str | None:
        if refund_id <= 0:
            return None
        db = self._session_factory()
        try:
            row = (
                db.query(WorkflowThread.thread_id)
                .filter(WorkflowThread.refund_id == refund_id)
                .first()
            )
            return str(row[0]) if row is not None else None
        except SQLAlchemyError:
            logger.exception("Database error reading workflow thread for refund %s", refund_id)
            raise
        finally:
            db.close()

    def get_thread_id_for_idempotency_key(
        self, idempotency_key: str | None
    ) -> str | None:
        if not idempotency_key or not idempotency_key.strip():
            return None
        clean_key = idempotency_key.strip()
        db = self._session_factory()
        try:
            row = (
                db.query(WorkflowThread.thread_id)
                .filter(WorkflowThread.idempotency_key == clean_key)
                .first()
            )
            return str(row[0]) if row is not None else None
        except SQLAlchemyError:
            logger.exception("Database error reading workflow thread for idempotency_key")
            raise
        finally:
            db.close()

    def get_thread_metadata(self, thread_id: str) -> dict[str, Any] | None:
        if not thread_id or not thread_id.strip():
            return None
        db = self._session_factory()
        try:
            row = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.thread_id == thread_id.strip())
                .first()
            )
            if row is None:
                return None
            return {
                "thread_id": row.thread_id,
                "refund_id": row.refund_id,
                "customer_id": row.customer_id,
                "idempotency_key": row.idempotency_key,
                "workflow_status": row.workflow_status,
                "routing_decision": row.routing_decision,
                "checkpoint_ref": row.checkpoint_ref,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            }
        except SQLAlchemyError:
            logger.exception("Database error loading metadata for workflow thread %s", thread_id)
            raise
        finally:
            db.close()

    def release_idempotency_reservation(self, thread_id: str) -> bool:
        """Delete an unlinked `in_progress` idempotency reservation row for `thread_id`."""
        clean_tid = thread_id.strip() if thread_id else ""
        if not clean_tid:
            return False
        db = self._session_factory()
        try:
            deleted = (
                db.query(WorkflowThread)
                .filter(
                    WorkflowThread.thread_id == clean_tid,
                    WorkflowThread.refund_id.is_(None),
                )
                .delete(synchronize_session=False)
            )
            db.commit()
            return deleted > 0
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error releasing idempotency reservation for thread %s", clean_tid)
            raise
        finally:
            db.close()

    @contextlib.contextmanager
    def thread_execution_lock(self, thread_id: str) -> Iterator[None]:
        """Acquire a cross-worker PostgreSQL advisory lock pinned to one dedicated connection."""
        clean_tid = thread_id.strip() if thread_id else ""
        if not clean_tid:
            yield
            return

        digest = hashlib.sha256(f"vira-wf:{clean_tid}".encode("utf-8")).digest()
        lock_key = struct.unpack(">q", digest[:8])[0]
        db = self._session_factory()
        bind = None
        try:
            bind = db.get_bind()
        finally:
            db.close()

        dialect_name = getattr(getattr(bind, "dialect", None), "name", "")
        if bind is None or dialect_name != "postgresql" or not hasattr(bind, "connect"):
            yield
            return

        lock_conn = bind.connect().execution_options(isolation_level="AUTOCOMMIT")
        acquired = False
        try:
            lock_conn.execute(text("SELECT pg_advisory_lock(:lock_key)"), {"lock_key": lock_key})
            acquired = True
            yield
        finally:
            if acquired:
                try:
                    unlocked = lock_conn.execute(
                        text("SELECT pg_advisory_unlock(:lock_key)"),
                        {"lock_key": lock_key},
                    ).scalar()
                    if not unlocked:
                        logger.warning(
                            "pg_advisory_unlock returned False for workflow thread %s; closing connection.",
                            clean_tid,
                        )
                except Exception:
                    logger.warning(
                        "Failed explicit pg_advisory_unlock for workflow thread %s; connection close will release lock.",
                        clean_tid,
                    )
            lock_conn.close()

    def remove_thread_mapping(self, refund_id: int) -> bool:
        """Delete thread mapping row for `refund_id` (for controlled tests/cleanup only)."""
        if refund_id <= 0:
            return False
        db = self._session_factory()
        try:
            deleted = (
                db.query(WorkflowThread)
                .filter(WorkflowThread.refund_id == refund_id)
                .delete(synchronize_session=False)
            )
            db.commit()
            return deleted > 0
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error deleting workflow thread mapping for refund %s", refund_id)
            raise
        finally:
            db.close()
