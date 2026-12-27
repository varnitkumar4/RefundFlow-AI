from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.database.models import LoginActivityEvent
from src.utils.logger import get_logger, sanitize_log_text

logger = get_logger(__name__)

LOGIN_EVENT_TYPES: frozenset[str] = frozenset(
    {"login_success", "login_failure", "logout", "session_expired", "token_refresh"}
)
LOGIN_OUTCOMES: frozenset[str] = frozenset({"success", "failure"})
ALLOWED_AUTH_PROVIDERS: frozenset[str] = frozenset(
    {"google", "auth0", "oidc", "dev", "unknown"}
)

DEFAULT_LOGIN_ACTIVITY_LIMIT = 25
MAX_LOGIN_ACTIVITY_LIMIT = 200


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _clean_optional_str(value: str | None, *, max_length: int, lower: bool = False) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if lower:
        cleaned = cleaned.lower()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned


def create_login_activity_event(
    db: Session,
    *,
    event_type: str,
    outcome: str,
    caller_id: str | None = None,
    customer_id: int | None = None,
    reviewer_id: str | None = None,
    email: str | None = None,
    display_name: str | None = None,
    role: str | None = None,
    auth_provider: str = "unknown",
    failure_reason: str | None = None,
    request_id: str | None = None,
    occurred_at: datetime | None = None,
) -> LoginActivityEvent:
    """Append an immutable authentication lifecycle event to ``login_activity_events``."""
    clean_event_type = (event_type or "").strip()
    if clean_event_type not in LOGIN_EVENT_TYPES:
        raise ValueError(f"Unsupported login event_type: {event_type!r}")

    clean_outcome = (outcome or "").strip()
    if clean_outcome not in LOGIN_OUTCOMES:
        raise ValueError(f"Unsupported login outcome: {outcome!r}")

    clean_provider = (auth_provider or "unknown").strip().lower()
    if clean_provider not in ALLOWED_AUTH_PROVIDERS:
        clean_provider = "unknown"

    safe_reason: str | None = None
    if failure_reason is not None and str(failure_reason).strip():
        safe_reason = sanitize_log_text(
            str(failure_reason).strip(),
            redact_emails=True,
            max_length=120,
        )

    event_kwargs: dict[str, Any] = {
        "event_type": clean_event_type,
        "outcome": clean_outcome,
        "caller_id": _clean_optional_str(caller_id, max_length=255),
        "customer_id": int(customer_id) if isinstance(customer_id, int) and customer_id > 0 else None,
        "reviewer_id": _clean_optional_str(reviewer_id, max_length=100),
        "email": _clean_optional_str(email, max_length=255, lower=True),
        "display_name": _clean_optional_str(display_name, max_length=120),
        "role": _clean_optional_str(role, max_length=40),
        "auth_provider": clean_provider,
        "failure_reason": safe_reason,
        "request_id": _clean_optional_str(request_id, max_length=64),
    }
    if occurred_at is not None:
        event_kwargs["occurred_at"] = _ensure_utc(occurred_at)

    record = LoginActivityEvent(**event_kwargs)
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError:
        db.rollback()
        logger.warning("Failed to persist login activity event (event_type=%s)", clean_event_type)
        raise


def _apply_common_filters(
    query: Any,
    *,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    email: str | None = None,
    role: str | None = None,
    event_type: str | None = None,
    outcome: str | None = None,
) -> Any:
    if start_date is not None and end_date is not None:
        start_utc = _ensure_utc(start_date)
        end_utc = _ensure_utc(end_date)
        if start_utc > end_utc:
            raise ValueError("start_date must be earlier than or equal to end_date")
        query = query.filter(
            LoginActivityEvent.occurred_at >= start_utc,
            LoginActivityEvent.occurred_at <= end_utc,
        )
    elif start_date is not None:
        query = query.filter(LoginActivityEvent.occurred_at >= _ensure_utc(start_date))
    elif end_date is not None:
        query = query.filter(LoginActivityEvent.occurred_at <= _ensure_utc(end_date))

    clean_email = _clean_optional_str(email, max_length=255, lower=True)
    if clean_email is not None:
        query = query.filter(
            LoginActivityEvent.email.is_not(None),
            func.lower(LoginActivityEvent.email).contains(clean_email, autoescape=True),
        )

    clean_role = _clean_optional_str(role, max_length=40)
    if clean_role is not None:
        query = query.filter(
            or_(
                LoginActivityEvent.role == clean_role,
                LoginActivityEvent.role.startswith(f"{clean_role},"),
                LoginActivityEvent.role.endswith(f",{clean_role}"),
                LoginActivityEvent.role.contains(f",{clean_role},", autoescape=True),
            )
        )

    clean_event = _clean_optional_str(event_type, max_length=40)
    if clean_event is not None:
        if clean_event not in LOGIN_EVENT_TYPES:
            raise ValueError(f"Unsupported event_type filter: {event_type!r}")
        query = query.filter(LoginActivityEvent.event_type == clean_event)

    clean_outcome = _clean_optional_str(outcome, max_length=20)
    if clean_outcome is not None:
        if clean_outcome not in LOGIN_OUTCOMES:
            raise ValueError(f"Unsupported outcome filter: {outcome!r}")
        query = query.filter(LoginActivityEvent.outcome == clean_outcome)

    return query


def list_login_activity_events(
    db: Session,
    *,
    limit: int = DEFAULT_LOGIN_ACTIVITY_LIMIT,
    offset: int = 0,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    email: str | None = None,
    role: str | None = None,
    event_type: str | None = None,
    outcome: str | None = None,
) -> tuple[list[LoginActivityEvent], int]:
    """Return newest-first paginated login activity events and filtered total count."""
    if limit < 1 or limit > MAX_LOGIN_ACTIVITY_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LOGIN_ACTIVITY_LIMIT}")
    if offset < 0:
        raise ValueError("offset must be non-negative")

    base_query = _apply_common_filters(
        db.query(LoginActivityEvent),
        start_date=start_date,
        end_date=end_date,
        email=email,
        role=role,
        event_type=event_type,
        outcome=outcome,
    )
    total = int(base_query.count())
    items = (
        base_query.order_by(
            LoginActivityEvent.occurred_at.desc(),
            LoginActivityEvent.event_id.desc(),
        )
        .offset(offset)
        .limit(limit)
        .all()
    )
    return items, total


def get_login_activity_summary(
    db: Session,
    *,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    email: str | None = None,
    role: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, int]:
    """Compute aggregate counts over the date/identity window plus distinct 24h active users."""
    scoped_query = _apply_common_filters(
        db.query(LoginActivityEvent),
        start_date=start_date,
        end_date=end_date,
        email=email,
        role=role,
    )
    grouped = (
        scoped_query.with_entities(
            LoginActivityEvent.event_type,
            LoginActivityEvent.outcome,
            func.count(LoginActivityEvent.event_id),
        )
        .group_by(LoginActivityEvent.event_type, LoginActivityEvent.outcome)
        .all()
    )

    counts = {
        "total_successful_logins": 0,
        "total_failed_logins": 0,
        "total_logouts": 0,
        "total_session_expiries": 0,
        "total_token_refreshes": 0,
    }
    for ev_type, out_val, raw_cnt in grouped:
        cnt = int(raw_cnt or 0)
        if ev_type == "login_success" and out_val == "success":
            counts["total_successful_logins"] += cnt
        elif ev_type == "login_failure":
            counts["total_failed_logins"] += cnt
        elif ev_type == "logout" and out_val == "success":
            counts["total_logouts"] += cnt
        elif ev_type == "session_expired":
            counts["total_session_expiries"] += cnt
        elif ev_type == "token_refresh" and out_val == "success":
            counts["total_token_refreshes"] += cnt

    anchor = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    recent_cutoff = anchor - timedelta(hours=24)
    recent_active = int(
        _apply_common_filters(
            db.query(func.count(func.distinct(LoginActivityEvent.caller_id))),
            start_date=max(_ensure_utc(start_date), recent_cutoff) if start_date else recent_cutoff,
            end_date=end_date,
            email=email,
            role=role,
        )
        .filter(
            LoginActivityEvent.caller_id.is_not(None),
            LoginActivityEvent.outcome == "success",
            LoginActivityEvent.event_type.in_(("login_success", "token_refresh")),
        )
        .scalar()
        or 0
    )
    counts["recent_active_users_24h"] = recent_active
    return counts
