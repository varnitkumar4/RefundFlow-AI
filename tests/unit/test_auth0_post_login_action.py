"""Automated fail-closed regression tests for the reference Auth0 Post-Login Action."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

ACTION_PATH = Path(__file__).resolve().parents[2] / "docs" / "auth0" / "post_login_action.js"


def _run_action(event: dict) -> dict:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not available")

    harness = """
const fs = require("fs");
const actionMod = require(process.argv[1]);
const event = JSON.parse(fs.readFileSync(0, "utf8"));
const claims = {};
const denied = [];
const api = {
  access: { deny: (reason) => denied.push(String(reason)) },
  accessToken: { setCustomClaim: (k, v) => { claims[k] = v; } },
};
Promise.resolve(actionMod.onExecutePostLogin(event, api)).then(() => {
  process.stdout.write(JSON.stringify({ claims, denied }));
});
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(ACTION_PATH)],
        input=json.dumps(event),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=15,
    )
    return json.loads(proc.stdout)


def test_auth0_action_default_customer_and_omits_null_email():
    res = _run_action(
        {
            "authorization": {"roles": []},
            "user": {
                "email_verified": False,
                "app_metadata": {},
                "user_metadata": {"roles": ["admin", "human_reviewer"], "reviewer_id": "spoof"},
            },
        }
    )
    assert res["denied"] == []
    assert res["claims"]["https://refundflow-ai/roles"] == ["customer"]
    assert res["claims"]["https://refundflow-ai/email_verified"] is False
    assert "https://refundflow-ai/email" not in res["claims"]
    assert "https://refundflow-ai/reviewer_id" not in res["claims"]
    assert "https://refundflow-ai/customer_id" not in res["claims"]


def test_auth0_action_multi_role_admin_and_human_reviewer_with_verified_identity():
    res = _run_action(
        {
            "authorization": {"roles": ["human_reviewer", "admin"]},
            "user": {
                "email": "Varnit.Admin@Example.com",
                "email_verified": True,
                "name": "Varnit Admin",
                "app_metadata": {"reviewer_id": "varnit_rev"},
            },
        }
    )
    assert res["denied"] == []
    assert res["claims"]["https://refundflow-ai/roles"] == ["admin", "human_reviewer"]
    assert res["claims"]["https://refundflow-ai/reviewer_id"] == "varnit_rev"
    assert res["claims"]["https://refundflow-ai/email"] == "varnit.admin@example.com"
    assert res["claims"]["https://refundflow-ai/email_verified"] is True
    assert res["claims"]["https://refundflow-ai/name"] == "Varnit Admin"


@pytest.mark.parametrize(
    "bad_event",
    [
        # Unknown single role must fail closed (never fall back to customer)
        {"authorization": {"roles": ["superadmin"]}, "user": {"app_metadata": {}}},
        # Mixed valid + unknown role must fail closed (never silently ignore unknown entry)
        {
            "authorization": {"roles": ["admin", "unknown_ops"]},
            "user": {"app_metadata": {}},
        },
        # Empty / whitespace role strings must fail closed
        {"authorization": {"roles": [""]}, "user": {"app_metadata": {}}},
        {"authorization": {"roles": ["   "]}, "user": {"app_metadata": {}}},
        {"authorization": {"roles": []}, "user": {"app_metadata": {"role": ""}}},
        # Invalid non-string / non-array role data types must fail closed
        {"authorization": {"roles": [123]}, "user": {"app_metadata": {}}},
        {"authorization": {"roles": "admin"}, "user": {"app_metadata": {}}},
        {"authorization": {"roles": []}, "user": {"app_metadata": {"roles": "admin"}}},
        {"authorization": {"roles": []}, "user": {"app_metadata": {"role": 42}}},
        # Customer combined with privileged roles must fail closed
        {
            "authorization": {"roles": ["customer", "admin"]},
            "user": {"app_metadata": {}},
        },
        {
            "authorization": {"roles": ["customer", "human_reviewer"]},
            "user": {"app_metadata": {"reviewer_id": "rev_1"}},
        },
        # Reviewer/finance without valid non-AI reviewer_id must fail closed
        {
            "authorization": {"roles": ["admin", "human_reviewer"]},
            "user": {"app_metadata": {}},
        },
        {
            "authorization": {"roles": ["finance_reviewer"]},
            "user": {"app_metadata": {"reviewer_id": "ai_bot"}},
        },
        {
            "authorization": {"roles": ["human_reviewer"]},
            "user": {"app_metadata": {"reviewer_id": "human_review_queue"}},
        },
    ],
)
def test_auth0_action_fails_closed_on_invalid_unknown_or_conflicting_roles(bad_event):
    res = _run_action(bad_event)
    assert len(res["denied"]) == 1
    assert res["claims"] == {}
