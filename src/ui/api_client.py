from decimal import Decimal
import json
from typing import Any

import httpx

from src.ui.config import UIConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ViraAPIError(Exception):
    """Structured error raised by ViraAPIClient without leaking secrets or tracebacks."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        details: list[str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = list(details or [])
        super().__init__(f"[{error_code}] {message}")

    @property
    def is_auth_error(self) -> bool:
        return self.status_code in {401, 403}

    @property
    def is_unauthorized(self) -> bool:
        return self.status_code == 401

    @property
    def is_conflict(self) -> bool:
        return self.status_code == 409


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class ViraAPIClient:
    """Centralized HTTP client communicating strictly with the FastAPI backend."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
        config: UIConfig | None = None,
    ) -> None:
        resolved_cfg = config or UIConfig.from_env()
        self.base_url = (base_url or resolved_cfg.api_base_url).rstrip("/")
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else resolved_cfg.api_timeout_seconds
        )
        self._token = token.strip() if token and token.strip() else None
        self._transport = transport

    def with_token(self, token: str | None) -> "ViraAPIClient":
        return ViraAPIClient(
            base_url=self.base_url,
            token=token,
            timeout_seconds=self.timeout_seconds,
            transport=self._transport,
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        parsed = self._request_json(
            method, path, params=params, json_body=json_body
        )
        if not isinstance(parsed, dict):
            raise ViraAPIError(
                status_code=200,
                error_code="INVALID_JSON_RESPONSE",
                message="Unexpected JSON payload shape returned by backend.",
            )
        return parsed

    def _execute_http_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        files: dict[str, Any] | None = None,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        req_headers = self._build_headers()
        if headers:
            req_headers.update(headers)

        cleaned_params = (
            {k: v for k, v in params.items() if v is not None}
            if params is not None
            else None
        )

        client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            with httpx.Client(**client_kwargs) as client:
                response = client.request(
                    method=method,
                    url=url,
                    headers=req_headers,
                    params=cleaned_params,
                    content=content,
                    files=files,
                )
        except httpx.TimeoutException as exc:
            logger.warning("API request timed out (%s %s)", method, path)
            raise ViraAPIError(
                status_code=504,
                error_code="REQUEST_TIMEOUT",
                message="Backend API request timed out. Please retry shortly.",
            ) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "API connection failed (%s %s: %s)",
                method,
                path,
                type(exc).__name__,
            )
            raise ViraAPIError(
                status_code=503,
                error_code="API_UNREACHABLE",
                message="Could not reach the FastAPI backend. Ensure Uvicorn is running.",
            ) from exc

        if response.status_code >= 400:
            self._raise_parsed_api_error(method, path, response)
        return response

    def _raise_parsed_api_error(
        self,
        method: str,
        path: str,
        response: httpx.Response,
    ) -> None:
        try:
            parsed = response.json()
        except ValueError as exc:
            logger.warning(
                "Non-JSON API error response (%s %s -> status %s)",
                method,
                path,
                response.status_code,
            )
            raise ViraAPIError(
                status_code=response.status_code,
                error_code="INVALID_JSON_RESPONSE",
                message="Backend returned an invalid or non-JSON response.",
            ) from exc

        if not isinstance(parsed, dict):
            raise ViraAPIError(
                status_code=response.status_code,
                error_code="INVALID_JSON_RESPONSE",
                message="Unexpected JSON payload shape returned by backend.",
            )
        err_code = str(parsed.get("error_code") or f"HTTP_{response.status_code}")
        err_msg = str(
            parsed.get("message")
            or parsed.get("detail")
            or f"API request failed with status {response.status_code}."
        )
        raw_details = parsed.get("details")
        details = (
            [str(d) for d in raw_details]
            if isinstance(raw_details, list)
            else []
        )
        raise ViraAPIError(
            status_code=response.status_code,
            error_code=err_code,
            message=err_msg,
            details=details,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        headers: dict[str, str] = {}
        content: bytes | None = None
        if json_body is not None:
            headers["Content-Type"] = "application/json"
            content = json.dumps(json_body, default=_json_default).encode("utf-8")

        response = self._execute_http_request(
            method, path, params=params, headers=headers, content=content
        )
        try:
            return response.json()
        except ValueError as exc:
            logger.warning(
                "Non-JSON API response (%s %s -> status %s)",
                method,
                path,
                response.status_code,
            )
            raise ViraAPIError(
                status_code=response.status_code,
                error_code="INVALID_JSON_RESPONSE",
                message="Backend returned an invalid or non-JSON response.",
            ) from exc

    def _request_multipart_dict(
        self,
        method: str,
        path: str,
        *,
        files: dict[str, Any],
    ) -> dict[str, Any]:
        response = self._execute_http_request(method, path, files=files)
        try:
            parsed = response.json()
        except ValueError as exc:
            raise ViraAPIError(
                status_code=response.status_code,
                error_code="INVALID_JSON_RESPONSE",
                message="Backend returned an invalid or non-JSON response.",
            ) from exc
        if not isinstance(parsed, dict):
            raise ViraAPIError(
                status_code=response.status_code,
                error_code="INVALID_JSON_RESPONSE",
                message="Unexpected JSON payload shape returned by backend.",
            )
        return parsed

    def _request_binary(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> tuple[bytes, str, str | None]:
        response = self._execute_http_request(method, path, params=params)
        content_type = (
            (response.headers.get("content-type") or "application/octet-stream")
            .split(";")[0]
            .strip()
        )
        cd = response.headers.get("content-disposition") or ""
        filename: str | None = None
        if 'filename="' in cd:
            after = cd.split('filename="', 1)[1]
            filename = after.split('"', 1)[0].strip() or None
        return response.content, content_type, filename

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_readiness(self) -> dict[str, Any]:
        return self._request("GET", "/health/ready")

    def get_current_identity(
        self, *, auth_action: str | None = None
    ) -> dict[str, Any]:
        params = {"auth_action": auth_action} if auth_action is not None else None
        return self._request("GET", "/api/v1/auth/me", params=params)

    def record_logout(self, *, reason: str = "logout") -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/auth/logout",
            params={"reason": reason},
        )

    # Customer Portal APIs
    def list_customer_orders(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/orders")

    def submit_refund(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/refunds", json_body=payload)

    def get_refund_status(self, refund_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/refunds/{refund_id}/status")

    def get_refund_detail(self, refund_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/refunds/{refund_id}")

    def submit_evidence(
        self, refund_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return self._request(
            "POST", f"/api/v1/refunds/{refund_id}/evidence", json_body=payload
        )

    def upload_refund_evidence_file(
        self,
        refund_id: int,
        *,
        filename: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        return self._request_multipart_dict(
            "POST",
            f"/api/v1/refunds/{refund_id}/evidence/files",
            files={"file": (filename, content, content_type)},
        )

    def list_refund_evidence_files(self, refund_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/refunds/{refund_id}/evidence/files")

    # Human Reviewer APIs
    def list_reviews(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        refund_status: str | None = None,
        queue_scope: str = "accessible",
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/reviews",
            params={
                "limit": limit,
                "offset": offset,
                "status": status,
                "refund_status": refund_status,
                "queue_scope": queue_scope,
            },
        )

    def get_review_detail(self, approval_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/reviews/{approval_id}")

    def list_review_evidence_files(self, approval_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/reviews/{approval_id}/evidence")

    def download_review_evidence_file(
        self,
        approval_id: int,
        attachment_id: int,
        *,
        disposition: str = "attachment",
    ) -> tuple[bytes, str, str | None]:
        return self._request_binary(
            "GET",
            f"/api/v1/reviews/{approval_id}/evidence/{attachment_id}/content",
            params={"disposition": disposition},
        )

    def claim_review(self, approval_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/reviews/{approval_id}/claim")

    def submit_review_decision(
        self,
        approval_id: int,
        *,
        decision: str,
        comments: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"decision": decision}
        if comments is not None and comments.strip():
            body["comments"] = comments.strip()
        return self._request(
            "POST", f"/api/v1/reviews/{approval_id}/decision", json_body=body
        )

    # Finance Reconciliation APIs
    def list_reconciliation_cases(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        reason: str | None = None,
        assigned_reviewer_id: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/reconciliation/cases",
            params={
                "limit": limit,
                "offset": offset,
                "status": status,
                "reason": reason,
                "assigned_reviewer_id": assigned_reviewer_id,
            },
        )

    def get_reconciliation_case(self, case_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/reconciliation/cases/{case_id}")

    def assign_reconciliation_case(self, case_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/reconciliation/cases/{case_id}/assign")

    def add_reconciliation_note(
        self, case_id: int, *, note: str
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/reconciliation/cases/{case_id}/notes",
            json_body={"note": note},
        )

    def verify_reconciliation_outcome(
        self,
        case_id: int,
        *,
        verified_outcome: str,
        gateway_reference: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"verified_outcome": verified_outcome}
        if gateway_reference is not None and gateway_reference.strip():
            body["gateway_reference"] = gateway_reference.strip()
        if note is not None and note.strip():
            body["note"] = note.strip()
        return self._request(
            "POST",
            f"/api/v1/reconciliation/cases/{case_id}/verify-outcome",
            json_body=body,
        )

    def escalate_reconciliation_case(
        self, case_id: int, *, escalation_reason: str
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/reconciliation/cases/{case_id}/escalate",
            json_body={"escalation_reason": escalation_reason},
        )

    def resolve_reconciliation_case(
        self,
        case_id: int,
        *,
        decision: str,
        gateway_reference: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"decision": decision}
        if gateway_reference is not None and gateway_reference.strip():
            body["gateway_reference"] = gateway_reference.strip()
        if notes is not None and notes.strip():
            body["notes"] = notes.strip()
        return self._request(
            "POST",
            f"/api/v1/reconciliation/cases/{case_id}/resolve",
            json_body=body,
        )

    # Operations & Observability APIs (restricted to authorized admin role)
    def get_ops_summary(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/ops/summary")

    def get_ops_alerts(self, *, limit: int = 25) -> list[dict[str, Any]]:
        parsed = self._request_json(
            "GET",
            "/api/v1/ops/alerts",
            params={"limit": limit},
        )
        if not isinstance(parsed, list):
            raise ViraAPIError(
                status_code=200,
                error_code="INVALID_JSON_RESPONSE",
                message="Unexpected JSON list payload shape returned by backend.",
            )
        return [item for item in parsed if isinstance(item, dict)]

    def trigger_rate_limit_cleanup(
        self,
        *,
        retention_seconds: int = 3600,
        batch_size: int = 500,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/ops/maintenance/rate-limits/cleanup",
            params={
                "retention_seconds": retention_seconds,
                "batch_size": batch_size,
            },
        )

    def recover_ops_alerts(self, *, limit: int = 25) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/ops/alerts/recover",
            params={"limit": limit},
        )

    def list_login_activity(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        start_date: str | None = None,
        end_date: str | None = None,
        email: str | None = None,
        role: str | None = None,
        event_type: str | None = None,
        outcome: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/ops/login-activity",
            params={
                "limit": limit,
                "offset": offset,
                "start_date": start_date,
                "end_date": end_date,
                "email": email,
                "role": role,
                "event_type": event_type,
                "outcome": outcome,
            },
        )
