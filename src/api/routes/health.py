from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.dependencies import get_db
from src.api.schemas import HealthResponse, LivenessResponse, ReadinessResponse
from src.database.connection import get_sqlalchemy_pool_stats
from src.database.models import WorkflowThread
from src.rag.vector_store import get_policy_collection_stats
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["health"])


def _run_db_health_check(request: Request, db: Session) -> bool:
    """Verify database connectivity via injected probe or a lightweight SELECT 1 query."""
    custom_probe: Callable[..., bool] | None = getattr(
        request.app.state, "db_health_check_fn", None
    )
    try:
        if custom_probe is not None:
            try:
                return bool(custom_probe(db))
            except TypeError:
                return bool(custom_probe())
        db.execute(text("SELECT 1"))
        cp_manager = getattr(request.app.state, "checkpointer_manager", None)
        if cp_manager is not None and not cp_manager.is_healthy():
            return False
        return True
    except Exception as exc:
        logger.warning("Health check DB probe failed: %s", type(exc).__name__)
        return False


def _run_chroma_health_check(request: Request) -> tuple[bool, int]:
    """Verify ChromaDB policy collection readiness without leaking filesystem paths."""
    custom_probe: Callable[[], Any] | None = getattr(
        request.app.state, "chroma_health_check_fn", None
    )
    try:
        if custom_probe is not None:
            result = custom_probe()
            if isinstance(result, tuple) and len(result) == 2:
                return bool(result[0]), int(result[1])
            if hasattr(result, "total_chunks"):
                chunks = int(result.total_chunks)
                return chunks > 0, chunks
            return bool(result), 0

        stats = get_policy_collection_stats(
            persist_directory=getattr(request.app.state, "chroma_persist_directory", None),
            collection_name=getattr(request.app.state, "chroma_collection_name", None),
            embedding_provider=getattr(request.app.state, "embedding_provider", None),
        )
        chunks = int(stats.total_chunks)
        return chunks > 0, chunks
    except Exception as exc:
        logger.warning("Health check ChromaDB probe failed: %s", type(exc).__name__)
        return False, 0


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(
    request: Request,
    db: Session = Depends(get_db),
) -> HealthResponse | JSONResponse:
    """Return service and dependency readiness without exposing URLs or local paths."""
    db_ok = _run_db_health_check(request, db)
    chroma_ok, chroma_chunks = _run_chroma_health_check(request)

    workflow = getattr(request.app.state, "workflow", None)
    checkpointer = getattr(workflow, "checkpointer", None) if workflow is not None else None
    checkpointer_type = (
        type(checkpointer).__name__ if checkpointer is not None else "unavailable"
    )

    if db_ok and chroma_ok:
        status_value = "healthy"
        return HealthResponse(
            status=status_value,
            db_ok=db_ok,
            chroma_ok=chroma_ok,
            chroma_chunks=chroma_chunks,
            checkpointer_type=checkpointer_type,
        )

    status_value = "unhealthy" if (not db_ok and not chroma_ok) else "degraded"
    payload = HealthResponse(
        status=status_value,
        db_ok=db_ok,
        chroma_ok=chroma_ok,
        chroma_chunks=chroma_chunks,
        checkpointer_type=checkpointer_type,
    )
    return JSONResponse(status_code=503, content=payload.model_dump())


@router.get("/health/live", response_model=LivenessResponse)
def liveness_check(request: Request) -> LivenessResponse:
    """Return process liveness cleanly without probing external dependencies."""
    return LivenessResponse(
        status="alive",
        service="VIRA_AI",
        environment=str(getattr(request.app.state, "app_env", "development")),
    )


def _check_thread_store_ok(request: Request, db: Session, custom_db_probe: Any) -> bool:
    store = getattr(request.app.state, "thread_store", None)
    if store is None:
        return False
    if custom_db_probe is not None:
        return True
    try:
        if hasattr(store, "get_thread_id_for_refund"):
            # PostgresWorkflowThreadStore exercises its own session & workflow_threads table.
            if type(store).__name__ == "PostgresWorkflowThreadStore":
                db.query(WorkflowThread.thread_id).limit(1).first()
        return True
    except Exception as exc:
        logger.warning("Readiness thread_store check failed: %s", type(exc).__name__)
        return False


def _collect_pool_stats(request: Request) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    sqla = get_sqlalchemy_pool_stats()
    if sqla:
        stats["sqlalchemy"] = sqla
    cp_manager = getattr(request.app.state, "checkpointer_manager", None)
    if cp_manager is not None and hasattr(cp_manager, "get_pool_stats"):
        cp_stats = cp_manager.get_pool_stats()
        if cp_stats:
            stats["postgres_checkpointer"] = cp_stats
    return stats


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
def readiness_check(
    request: Request,
    db: Session = Depends(get_db),
) -> ReadinessResponse | JSONResponse:
    """Verify PostgreSQL, checkpointer, thread store, ChromaDB, auth, and rate-limiter readiness."""
    db_ok = _run_db_health_check(request, db)
    chroma_ok, chroma_chunks = _run_chroma_health_check(request)
    workflow = getattr(request.app.state, "workflow", None)
    checkpointer = getattr(workflow, "checkpointer", None) if workflow is not None else None
    checkpointer_type = (
        type(checkpointer).__name__ if checkpointer is not None else "unavailable"
    )
    cp_manager = getattr(request.app.state, "checkpointer_manager", None)
    if cp_manager is not None:
        checkpointer_ok = bool(cp_manager.is_healthy())
    else:
        checkpointer_ok = checkpointer is not None

    custom_db_probe = getattr(request.app.state, "db_health_check_fn", None)
    thread_store_ok = _check_thread_store_ok(request, db, custom_db_probe)
    auth_ok = getattr(request.app.state, "authenticator", None) is not None

    rate_limiter = getattr(request.app.state, "rate_limiter", None)
    if rate_limiter is None:
        rate_limiter_ok = True
    elif hasattr(rate_limiter, "is_healthy"):
        try:
            rate_limiter_ok = bool(rate_limiter.is_healthy(db=db))
        except TypeError:
            rate_limiter_ok = bool(rate_limiter.is_healthy())
    else:
        rate_limiter_ok = True

    pool_stats = _collect_pool_stats(request)
    all_ready = bool(
        db_ok
        and checkpointer_ok
        and thread_store_ok
        and chroma_ok
        and auth_ok
        and rate_limiter_ok
    )
    payload = ReadinessResponse(
        status="ready" if all_ready else "not_ready",
        db_ok=db_ok,
        checkpointer_ok=checkpointer_ok,
        checkpointer_type=checkpointer_type,
        thread_store_ok=thread_store_ok,
        chroma_ok=chroma_ok,
        chroma_chunks=chroma_chunks,
        auth_ok=auth_ok,
        rate_limiter_ok=rate_limiter_ok,
        pool_stats=pool_stats,
    )
    if all_ready:
        return payload
    return JSONResponse(status_code=503, content=payload.model_dump())
