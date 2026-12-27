
import hashlib
from typing import Any

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database.models import Customer
from src.schemas.customer import CustomerCreate


class CustomerOnboardingError(ValueError):
    """Base fail-closed error for OIDC customer JIT provisioning."""


class UnverifiedCustomerEmailError(CustomerOnboardingError):
    """Raised when an OIDC customer token lacks a verified email address."""


class CustomerIdentityConflictError(CustomerOnboardingError):
    """Raised when an email matches an unlinked/different customer or anonymized record."""


def anonymized_oidc_sub_tombstone(orig_sub: str | None) -> str | None:
    """Return an irreversible tombstone erasing raw OIDC subject PII while blocking re-signup."""
    if not isinstance(orig_sub, str):
        return None
    cleaned = orig_sub.strip()
    if not cleaned:
        return None
    if cleaned.startswith("redacted:"):
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    return f"redacted:{digest}"


def _is_redacted_customer(customer: Customer) -> bool:
    email_val = (customer.email or "").strip().lower()
    sub_val = (customer.oidc_sub or "").strip().lower()
    return email_val.endswith("@redacted.invalid") or sub_val.startswith("redacted:")


def create_customer(db: Session, customer_data: CustomerCreate):
    """Create a new customer."""

    customer = Customer(
        name=customer_data.name,
        email=str(customer_data.email).strip().lower(),
    )

    db.add(customer)
    db.commit()
    db.refresh(customer)

    return customer


def get_customer_by_id(db: Session, customer_id: int):
    """Fetch customer using customer ID."""

    return (
        db.query(Customer)
        .filter(Customer.customer_id == customer_id)
        .first()
    )


def get_customer_by_email(db: Session, email: str):
    """Fetch customer using case-insensitive email match."""
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return None
    return (
        db.query(Customer)
        .filter(func.lower(Customer.email) == clean_email)
        .first()
    )


def get_customer_by_oidc_sub(db: Session, oidc_sub: str):
    """Fetch customer strictly using verified external OIDC subject (`sub`)."""
    clean_sub = (oidc_sub or "").strip()
    if not clean_sub:
        return None
    return (
        db.query(Customer)
        .filter(Customer.oidc_sub == clean_sub)
        .first()
    )


def _derive_customer_display_name(raw_name: str | None, clean_email: str) -> str:
    candidate = (raw_name or "").strip()
    if len(candidate) >= 2:
        return candidate[:100]
    local_part = clean_email.split("@", 1)[0].strip()
    if len(local_part) >= 2:
        return local_part[:100]
    return "Customer"


def get_or_create_customer_by_oidc_sub(
    db: Session,
    *,
    sub: str,
    email: str | None,
    email_verified: Any,
    name: str | None = None,
) -> Customer:
    """Resolve or atomically provision a Customer row strictly from verified OIDC identity.

    Security invariants:
    - Looks up existing customers ONLY by `oidc_sub` (never links accounts solely by email).
    - Blocks anonymized / tombstoned customers from logging in or re-registering.
    - Requires strict `email_verified is True` (boolean) before provisioning new customers.
    - Uses a database SAVEPOINT (`db.begin_nested()`) so concurrent first-login races
      roll back safely and resolve to the single winning customer record.
    """
    clean_sub = (sub or "").strip()
    if not clean_sub or len(clean_sub) > 255 or clean_sub.startswith("redacted:"):
        raise CustomerOnboardingError("Verified OIDC subject identifier is invalid")

    if email_verified is False:
        raise UnverifiedCustomerEmailError(
            "Verified email is required for customer authentication"
        )

    tombstone = anonymized_oidc_sub_tombstone(clean_sub)
    if tombstone is not None:
        anonymized_match = get_customer_by_oidc_sub(db, tombstone)
        if anonymized_match is not None:
            raise CustomerIdentityConflictError(
                "Customer account has been anonymized; manual verification is required"
            )

    existing_by_sub = get_customer_by_oidc_sub(db, clean_sub)
    if existing_by_sub is not None:
        if _is_redacted_customer(existing_by_sub):
            raise CustomerIdentityConflictError(
                "Customer account has been anonymized; manual verification is required"
            )
        return existing_by_sub

    if email_verified is not True:
        raise UnverifiedCustomerEmailError(
            "Verified email (email_verified=true) is required for customer onboarding"
        )

    clean_email = (email or "").strip().lower()
    if not clean_email:
        raise UnverifiedCustomerEmailError(
            "Verified email address is required for customer onboarding"
        )

    resolved_name = _derive_customer_display_name(name, clean_email)
    try:
        validated = CustomerCreate(name=resolved_name, email=clean_email)
    except Exception as exc:
        raise UnverifiedCustomerEmailError(
            "Customer email or profile metadata is invalid for onboarding"
        ) from exc

    normalized_email = str(validated.email).strip().lower()
    existing_by_email = get_customer_by_email(db, normalized_email)
    if existing_by_email is not None:
        if _is_redacted_customer(existing_by_email):
            raise CustomerIdentityConflictError(
                "Customer account has been anonymized; manual verification is required"
            )
        if existing_by_email.oidc_sub == clean_sub:
            return existing_by_email
        raise CustomerIdentityConflictError(
            "Customer email already exists without a matching OIDC subject; manual account linking is required"
        )

    try:
        with db.begin_nested():
            customer = Customer(
                name=validated.name,
                email=normalized_email,
                oidc_sub=clean_sub,
            )
            db.add(customer)
            db.flush()
        db.commit()
        db.refresh(customer)
        return customer
    except IntegrityError as exc:
        if tombstone is not None and get_customer_by_oidc_sub(db, tombstone) is not None:
            raise CustomerIdentityConflictError(
                "Customer account has been anonymized; manual verification is required"
            ) from exc

        raced_by_sub = get_customer_by_oidc_sub(db, clean_sub)
        if raced_by_sub is not None:
            if _is_redacted_customer(raced_by_sub):
                raise CustomerIdentityConflictError(
                    "Customer account has been anonymized; manual verification is required"
                ) from exc
            return raced_by_sub

        raise CustomerIdentityConflictError(
            "Customer email already exists without a matching OIDC subject; manual account linking is required"
        ) from exc


def update_customer(
    db: Session,
    customer_id: int,
    customer_data: CustomerCreate
):
    """Update existing customer details."""

    customer = get_customer_by_id(db, customer_id)

    if customer is None:
        return None

    customer.name = customer_data.name
    customer.email = str(customer_data.email)

    db.commit()
    db.refresh(customer)

    return customer


def delete_customer(db: Session, customer_id: int):
    """Delete customer if no linked orders exist."""

    customer = get_customer_by_id(db, customer_id)

    if customer is None:
        return False

    db.delete(customer)
    db.commit()

    return True
