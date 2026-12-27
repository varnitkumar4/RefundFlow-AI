"""Provider-independent API authentication and OIDC/JWT verification for RefundFlow AI."""

from collections.abc import Callable, Mapping, Sequence
import hmac
import threading
import time
from typing import Any, Literal, Protocol, runtime_checkable

from fastapi import HTTPException, status
import httpx
import jwt
from jwt import ExpiredSignatureError, InvalidTokenError, PyJWK
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config.settings import (
    ALLOWED_OIDC_ALGORITHMS,
    parse_and_validate_oidc_algorithms,
    validate_oidc_issuer_and_audience,
    validate_oidc_jwks_url,
    validate_oidc_timeouts_and_skew,
)
from src.database.crud.approval import _validate_human_reviewer_identity
from src.utils.logger import get_logger

logger = get_logger(__name__)

CallerRole = Literal["customer", "human_reviewer", "finance_reviewer", "admin"]
PermittedOIDCRole = Literal["customer", "human_reviewer", "finance_reviewer", "admin"]

MAX_BEARER_TOKEN_BYTES = 16384


class AuthenticatedCaller(BaseModel):
    """Trusted caller identity resolved strictly by backend authentication (never request bodies)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    caller_id: str
    role: CallerRole
    roles: tuple[CallerRole, ...] = ()
    customer_id: int | None = None
    reviewer_id: str | None = None
    is_dev_auth: bool = False
    oidc_email: str | None = Field(default=None, repr=False, exclude=True)
    oidc_email_verified: bool | None = Field(default=None, repr=False, exclude=True)
    oidc_name: str | None = Field(default=None, repr=False, exclude=True)

    @model_validator(mode="after")
    def _sync_roles(self) -> "AuthenticatedCaller":
        ordered: list[CallerRole] = []
        for item in self.roles or ():
            if item not in ordered:
                ordered.append(item)
        if self.role not in ordered:
            ordered.insert(0, self.role)
        synced = tuple(ordered)
        if synced != self.roles:
            object.__setattr__(self, "roles", synced)
        return self

    def has_role(self, target_role: CallerRole) -> bool:
        return target_role == self.role or target_role in self.roles


@runtime_checkable
class CallerAuthenticator(Protocol):
    """Provider-independent authentication contract implemented by Dev and OIDC authenticators."""

    def authenticate(self, bearer_token: str | None) -> AuthenticatedCaller:
        """Validate a presented Bearer credential and return a trusted caller."""
        ...


class DevTokenAuthenticator:
    """DEV/TEST-ONLY token authenticator requiring explicitly configured token mappings.

    WARNING: Strictly prohibited in `APP_ENV=production` or `AUTH_MODE=oidc`.
    Uses constant-time comparison and fails closed whenever unconfigured or empty.
    Never logs token strings.
    """

    def __init__(
        self,
        token_map: Mapping[str, AuthenticatedCaller] | None = None,
    ) -> None:
        cleaned: dict[str, AuthenticatedCaller] = {}
        if token_map:
            for token, caller in token_map.items():
                tok = str(token).strip()
                if not tok:
                    raise ValueError("Configured auth token must not be empty")
                cleaned[tok] = caller
        self._tokens = cleaned

    def authenticate(self, bearer_token: str | None) -> AuthenticatedCaller:
        if not bearer_token or not bearer_token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication credentials are required",
            )
        candidate = bearer_token.strip()
        if not self._tokens:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication is not configured (fail-closed)",
            )

        matched: AuthenticatedCaller | None = None
        for known_token, caller in self._tokens.items():
            if hmac.compare_digest(candidate, known_token):
                matched = caller
        if matched is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            )
        return matched


CANONICAL_OIDC_ROLES: frozenset[PermittedOIDCRole] = frozenset(
    {"customer", "human_reviewer", "finance_reviewer", "admin"}
)
_PRIVILEGED_ROLE_PRIORITY: tuple[PermittedOIDCRole, ...] = (
    "admin",
    "finance_reviewer",
    "human_reviewer",
    "customer",
)


class OIDCClaimsMapping(BaseModel):
    """Explicit server-side mapping from verified OIDC JWT claims to internal roles & IDs.

    External role names must map explicitly to one of the canonical internal roles
    (`customer`, `human_reviewer`, `finance_reviewer`, `admin`). Ambiguous aliases such as
    `operations` or `ops` never auto-escalate to `admin`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role_claim: str = Field(default="roles", min_length=1, max_length=128)
    customer_id_claim: str = Field(default="customer_id", min_length=1, max_length=128)
    reviewer_id_claim: str = Field(default="reviewer_id", min_length=1, max_length=128)
    email_claim: str = Field(default="https://refundflow-ai/email,email", min_length=1, max_length=128)
    email_verified_claim: str = Field(
        default="https://refundflow-ai/email_verified,email_verified",
        min_length=1,
        max_length=128,
    )
    name_claim: str = Field(default="https://refundflow-ai/name,name", min_length=1, max_length=128)
    role_map: dict[str, PermittedOIDCRole] = Field(default_factory=dict)

    @field_validator("role_map", mode="before")
    @classmethod
    def _validate_role_map(
        cls, value: Any
    ) -> dict[str, PermittedOIDCRole]:
        if not isinstance(value, Mapping):
            raise ValueError("OIDC role_map must be a JSON object/mapping")
        cleaned: dict[str, PermittedOIDCRole] = {}
        for ext_role, internal_role in value.items():
            ext_clean = str(ext_role).strip()
            if not ext_clean:
                raise ValueError("OIDC role_map keys must not be empty")
            raw_target = str(internal_role).strip()
            if raw_target not in CANONICAL_OIDC_ROLES:
                raise ValueError(
                    f"Unsupported mapped internal role '{internal_role}'; expected one of customer, human_reviewer, finance_reviewer, admin"
                )
            cleaned[ext_clean] = raw_target  # type: ignore[assignment]
        return cleaned


class JWKSProvider:
    """Thread-safe JWKS cache supporting key rotation and fail-closed fetch handling."""

    def __init__(
        self,
        jwks_url: str | None = None,
        *,
        cache_ttl_seconds: int = 300,
        timeout_seconds: float = 5.0,
        refresh_cooldown_seconds: float = 5.0,
        allow_localhost_http: bool = False,
        jwks_fetcher: Callable[[], dict[str, Any]] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        if not jwks_url and jwks_fetcher is None:
            raise ValueError("Either jwks_url or jwks_fetcher must be configured")
        validated_timeout, validated_ttl, _ = validate_oidc_timeouts_and_skew(
            timeout_seconds=timeout_seconds,
            cache_ttl_seconds=cache_ttl_seconds,
            clock_skew_seconds=0,
        )
        self._jwks_url = (
            validate_oidc_jwks_url(jwks_url, allow_localhost_http=allow_localhost_http)
            if jwks_url
            else None
        )
        self._cache_ttl_seconds = validated_ttl
        self._timeout_seconds = validated_timeout
        self._refresh_cooldown_seconds = max(0.0, float(refresh_cooldown_seconds))
        self._jwks_fetcher = jwks_fetcher
        self._time_fn = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._keys_by_kid: dict[str | None, PyJWK] = {}
        self._all_keys: list[PyJWK] = []
        self._last_loaded_at: float | None = None
        self._last_rotation_refresh_at: float | None = None

    def _fetch_jwks_payload(self) -> dict[str, Any]:
        if self._jwks_fetcher is not None:
            payload = self._jwks_fetcher()
        else:
            assert self._jwks_url is not None
            with httpx.Client(timeout=self._timeout_seconds, follow_redirects=False) as client:
                resp = client.get(self._jwks_url)
                resp.raise_for_status()
                payload = resp.json()

        if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
            raise ValueError("Invalid JWKS payload structure")
        return payload

    def _refresh_unlocked(self, now: float) -> None:
        payload = self._fetch_jwks_payload()
        parsed_by_kid: dict[str | None, PyJWK] = {}
        parsed_all: list[PyJWK] = []
        for raw_key in payload["keys"]:
            if not isinstance(raw_key, dict):
                continue
            jwk_obj = PyJWK.from_dict(raw_key)
            kid = raw_key.get("kid")
            norm_kid = str(kid).strip() if isinstance(kid, str) and kid.strip() else None
            if norm_kid is not None:
                parsed_by_kid[norm_kid] = jwk_obj
            parsed_all.append(jwk_obj)

        if not parsed_all:
            raise ValueError("JWKS contains no valid verification keys")

        self._keys_by_kid = parsed_by_kid
        self._all_keys = parsed_all
        self._last_loaded_at = now

    def get_signing_key(self, kid: str | None) -> PyJWK:
        """Resolve verification key for `kid`, refreshing on TTL expiry or unknown key rotation."""
        clean_kid = kid.strip() if isinstance(kid, str) and kid.strip() else None
        now = self._time_fn()

        with self._lock:
            cache_stale = (
                self._last_loaded_at is None
                or (now - self._last_loaded_at) >= self._cache_ttl_seconds
            )
            if cache_stale:
                try:
                    self._refresh_unlocked(now)
                except Exception as exc:
                    logger.warning(
                        "JWKS refresh failed (%s); failing closed.",
                        type(exc).__name__,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Identity provider keys are unavailable",
                    ) from exc

            if clean_kid is not None and clean_kid in self._keys_by_kid:
                return self._keys_by_kid[clean_kid]

            if clean_kid is None and len(self._all_keys) == 1:
                return self._all_keys[0]

            # Key rotation path: refresh once if unknown `kid` arrives after a cache hit outside cooldown.
            cooldown_elapsed = (
                self._last_rotation_refresh_at is None
                or (now - self._last_rotation_refresh_at) >= self._refresh_cooldown_seconds
            )
            if not cache_stale and clean_kid is not None and cooldown_elapsed:
                self._last_rotation_refresh_at = now
                try:
                    self._refresh_unlocked(now)
                except Exception as exc:
                    logger.warning(
                        "JWKS rotation refresh failed (%s); failing closed.",
                        type(exc).__name__,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Identity provider keys are unavailable",
                    ) from exc

                if clean_kid in self._keys_by_kid:
                    return self._keys_by_kid[clean_kid]

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
        )


def _extract_claim_path(claims: Mapping[str, Any], claim_path: str) -> Any:
    """Resolve a dotted claim path (or comma-separated candidate paths) safely."""
    candidates = [p.strip() for p in claim_path.split(",") if p.strip()]
    for candidate in candidates:
        current: Any = claims
        found = True
        for part in candidate.split("."):
            if not isinstance(current, Mapping) or part not in current:
                found = False
                break
            current = current[part]
        if found and current is not None:
            return current
    return None


class OIDCJWTAuthenticator:
    """Cryptographic OIDC/OAuth2 JWT authenticator with JWKS rotation and strict role mapping."""

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_provider: JWKSProvider,
        allowed_algorithms: Sequence[str] = ("RS256", "ES256"),
        claims_mapping: OIDCClaimsMapping | None = None,
        clock_skew_seconds: int = 30,
        allow_localhost_http: bool = False,
        allow_jit_customer_onboarding: bool = False,
    ) -> None:
        clean_issuer, clean_audience = validate_oidc_issuer_and_audience(
            issuer,
            audience,
            allow_localhost_http=allow_localhost_http,
        )
        validated_algs = parse_and_validate_oidc_algorithms(allowed_algorithms)
        _, _, validated_skew = validate_oidc_timeouts_and_skew(
            timeout_seconds=5.0,
            cache_ttl_seconds=300,
            clock_skew_seconds=clock_skew_seconds,
        )

        mapping = claims_mapping or OIDCClaimsMapping()
        if not mapping.role_map:
            raise ValueError("OIDC role_map must explicitly map external roles")

        self._issuer = clean_issuer
        self._audience = clean_audience
        self._jwks_provider = jwks_provider
        self._allowed_algorithms = validated_algs
        self._mapping = mapping
        self._clock_skew_seconds = validated_skew
        self._allow_jit_customer_onboarding = bool(allow_jit_customer_onboarding)

    def _resolve_roles(self, claims: Mapping[str, Any]) -> tuple[PermittedOIDCRole, ...]:
        raw_roles = _extract_claim_path(claims, self._mapping.role_claim)
        if isinstance(raw_roles, str):
            external_roles = [raw_roles.strip()] if raw_roles.strip() else []
        elif isinstance(raw_roles, (list, tuple, set)):
            external_roles = [
                str(item).strip()
                for item in raw_roles
                if isinstance(item, str) and item.strip()
            ]
        else:
            external_roles = []

        mapped_roles = {
            self._mapping.role_map[ext]
            for ext in external_roles
            if ext in self._mapping.role_map
        }
        if not mapped_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Token does not grant an authorized role",
            )
        # Never allow customer role to coexist with privileged staff/admin roles.
        if "customer" in mapped_roles and len(mapped_roles) > 1:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Conflicting role claims are not permitted",
            )
        ordered = tuple(r for r in _PRIVILEGED_ROLE_PRIORITY if r in mapped_roles)
        return ordered

    def _extract_verified_profile(
        self, claims: Mapping[str, Any]
    ) -> tuple[str | None, bool | None, str | None]:
        raw_email = _extract_claim_path(claims, self._mapping.email_claim)
        raw_email_verified = _extract_claim_path(claims, self._mapping.email_verified_claim)
        raw_name = _extract_claim_path(claims, self._mapping.name_claim)

        verified_flag = (
            raw_email_verified if isinstance(raw_email_verified, bool) else None
        )
        clean_email: str | None = None
        if raw_email_verified is not False and isinstance(raw_email, str) and raw_email.strip():
            clean_email = raw_email.strip().lower()
        clean_name = (
            raw_name.strip()[:120]
            if isinstance(raw_name, str) and raw_name.strip()
            else None
        )
        return clean_email, verified_flag, clean_name

    def _decode_jwt(self, bearer_token: str | None, *, verify_exp: bool = True) -> dict[str, Any]:
        if not bearer_token or not bearer_token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication credentials are required",
            )
        token = bearer_token.strip()
        if len(token.encode("utf-8")) > MAX_BEARER_TOKEN_BYTES:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            )

        try:
            header = jwt.get_unverified_header(token)
        except InvalidTokenError as exc:
            logger.warning("Rejected malformed JWT header (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            ) from exc

        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in self._allowed_algorithms:
            logger.warning("Rejected JWT with unpermitted signing algorithm")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            )

        kid = header.get("kid")
        signing_key = self._jwks_provider.get_signing_key(
            str(kid) if isinstance(kid, str) else None
        )

        try:
            return jwt.decode(
                token,
                key=signing_key.key,
                algorithms=list(self._allowed_algorithms),
                issuer=self._issuer,
                audience=self._audience,
                leeway=self._clock_skew_seconds,
                options={
                    "require": ["exp", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": verify_exp,
                    "verify_nbf": verify_exp,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )
        except InvalidTokenError as exc:
            logger.warning("Rejected invalid OIDC JWT (%s)", type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication credentials",
            ) from exc

    def inspect_verified_claims_ignoring_expiry(
        self, bearer_token: str | None
    ) -> tuple[dict[str, Any] | None, str]:
        """Verify JWT signature/issuer/audience (ignoring expiry) solely for failure auditing."""
        if not bearer_token or not bearer_token.strip():
            return None, "missing_credentials"
        try:
            self._decode_jwt(bearer_token, verify_exp=True)
            is_expired = False
        except HTTPException as exp_exc:
            if isinstance(exp_exc.__cause__, ExpiredSignatureError):
                is_expired = True
            else:
                if exp_exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
                    return None, "jwks_unavailable"
                return None, "invalid_jwt"

        try:
            claims = self._decode_jwt(bearer_token, verify_exp=False)
        except HTTPException:
            return None, "invalid_jwt"

        sub = claims.get("sub")
        caller_id = sub.strip() if isinstance(sub, str) and sub.strip() else None
        clean_email, _, clean_name = self._extract_verified_profile(claims)
        best_role = "unknown"
        try:
            best_role = ",".join(self._resolve_roles(claims))[:40]
        except HTTPException:
            best_role = "unknown"
        return (
            {
                "caller_id": caller_id,
                "email": clean_email,
                "display_name": clean_name,
                "role": best_role,
            },
            "token_expired" if is_expired else "",
        )

    def authenticate(self, bearer_token: str | None) -> AuthenticatedCaller:
        claims = self._decode_jwt(bearer_token, verify_exp=True)

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            )
        caller_id = sub.strip()
        roles = self._resolve_roles(claims)
        primary_role = roles[0]
        clean_email, verified_email_flag, clean_name = self._extract_verified_profile(claims)

        if roles == ("customer",):
            # Fail closed on mixed privilege claims (customer + reviewer_id).
            if _extract_claim_path(claims, self._mapping.reviewer_id_claim) is not None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Conflicting identity claims are not permitted",
                )

            raw_cid = _extract_claim_path(claims, self._mapping.customer_id_claim)
            if raw_cid is not None:
                parsed_cid: int | None = None
                if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) and raw_cid > 0:
                    parsed_cid = raw_cid
                elif isinstance(raw_cid, str) and raw_cid.strip().isdigit():
                    candidate_cid = int(raw_cid.strip())
                    if candidate_cid > 0:
                        parsed_cid = candidate_cid
                if parsed_cid is None:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Verified customer identifier claim is missing or invalid",
                    )
                return AuthenticatedCaller(
                    caller_id=caller_id,
                    role="customer",
                    roles=("customer",),
                    customer_id=parsed_cid,
                    reviewer_id=None,
                    is_dev_auth=False,
                    oidc_email=clean_email,
                    oidc_email_verified=verified_email_flag,
                    oidc_name=clean_name,
                )

            if not self._allow_jit_customer_onboarding:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Verified customer identifier claim is missing or invalid",
                )

            raw_email_verified = _extract_claim_path(claims, self._mapping.email_verified_claim)
            if raw_email_verified is False:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Verified email is required for customer onboarding",
                )
            if raw_email_verified is not None and raw_email_verified is not True:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Verified email claim must be a boolean true",
                )

            return AuthenticatedCaller(
                caller_id=caller_id,
                role="customer",
                roles=("customer",),
                customer_id=None,
                reviewer_id=None,
                is_dev_auth=False,
                oidc_email=clean_email,
                oidc_email_verified=verified_email_flag,
                oidc_name=clean_name,
            )

        has_admin = "admin" in roles
        needs_reviewer_id = ("human_reviewer" in roles) or ("finance_reviewer" in roles)
        has_customer_id = _extract_claim_path(claims, self._mapping.customer_id_claim) is not None
        raw_rid = _extract_claim_path(claims, self._mapping.reviewer_id_claim)

        if has_admin and has_customer_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Conflicting identity claims are not permitted",
            )

        if not needs_reviewer_id:
            if raw_rid is not None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Conflicting identity claims are not permitted",
                )
            return AuthenticatedCaller(
                caller_id=caller_id,
                role=primary_role,
                roles=roles,
                customer_id=None,
                reviewer_id=None,
                is_dev_auth=False,
                oidc_email=clean_email,
                oidc_email_verified=verified_email_flag,
                oidc_name=clean_name,
            )

        if not isinstance(raw_rid, str) or not raw_rid.strip():
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Verified reviewer identifier claim is missing or invalid",
            )
        try:
            normalized_reviewer = _validate_human_reviewer_identity(raw_rid)
        except (PermissionError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Reviewer identity rejected",
            ) from exc

        return AuthenticatedCaller(
            caller_id=caller_id,
            role=primary_role,
            roles=roles,
            customer_id=None,
            reviewer_id=normalized_reviewer,
            is_dev_auth=False,
            oidc_email=clean_email,
            oidc_email_verified=verified_email_flag,
            oidc_name=clean_name,
        )
