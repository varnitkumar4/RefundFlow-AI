from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from scripts.backup_postgres import prune_expired_backups
from scripts.rebuild_chroma_policies import rebuild_chroma_policy_store
from scripts.restore_postgres import (
    restore_postgres_backup,
    validate_safe_database_name,
    verify_backup_checksum,
)
from src.api.app import create_app
from src.api.dependencies import AuthenticatedCaller, DevTokenAuthenticator
from src.config.settings import Settings, validate_production_deployment_settings
from src.database.schema_guard import (
    get_expected_alembic_heads,
    verify_database_schema_compatibility,
)
from src.config.settings import settings
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.vector_store import get_policy_collection_stats


def test_validate_production_deployment_settings_fail_closed():
    valid_prod = Settings(
        APP_ENV="production",
        DEBUG=False,
        LLM_PROVIDER="groq",
        GROQ_API_KEY="gsk_test_non_placeholder_key",
        POSTGRES_DB="refundflow",
        POSTGRES_USER="refundflow_user",
        POSTGRES_PASSWORD="strong_prod_password",
        WORKFLOW_CHECKPOINTER_BACKEND="postgres",
        AUTH_MODE="oidc",
        OIDC_ISSUER="https://idp.example.com/",
        OIDC_AUDIENCE="vira-api",
        OIDC_JWKS_URL="https://idp.example.com/.well-known/jwks.json",
        OIDC_ROLE_MAP_JSON='{"cust":"customer"}',
        TRUSTED_HOSTS="api.example.com",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_BACKEND="postgres",
        RATE_LIMIT_REQUESTS_PER_MINUTE=60,
        REQUIRE_HTTPS_PROXY=True,
        WEBHOOK_REQUIRE_TIMESTAMP=True,
        VIRA_WEBHOOK_SECRET="whsec_prod_valid_secret",
        PAYMENT_GATEWAY_PROVIDER="http",
        PAYMENT_GATEWAY_BASE_URL="https://gateway.example.com/v1",
        PAYMENT_GATEWAY_API_KEY="gw_live_test_secret_key",
        EMAIL_PROVIDER="http",
        EMAIL_PROVIDER_BASE_URL="https://mail.example.com/v1",
        EMAIL_PROVIDER_API_KEY="mail_live_test_secret_key",
        EMAIL_FROM_ADDRESS="refunds@example.com",
        EXPOSE_API_DOCS=None,
    )
    validate_production_deployment_settings(valid_prod)

    bad_cases = [
        {"DEBUG": True},
        {"WORKFLOW_CHECKPOINTER_BACKEND": "memory"},
        {"RATE_LIMIT_ENABLED": False},
        {"RATE_LIMIT_ENABLED": True, "RATE_LIMIT_BACKEND": "memory"},
        {"RATE_LIMIT_REQUESTS_PER_MINUTE": 0},
        {"RATE_LIMIT_REQUESTS_PER_MINUTE": -5},
        {"POSTGRES_PASSWORD": ""},
        {"POSTGRES_PASSWORD": "placeholder"},
        {"REQUIRE_HTTPS_PROXY": False},
        {"TRUSTED_HOSTS": ""},
        {"TRUSTED_HOSTS": "*"},
        {"EXPOSE_API_DOCS": True},
        {"WEBHOOK_REQUIRE_TIMESTAMP": False},
        {"VIRA_WEBHOOK_SECRET": "", "VIRA_WEBHOOK_SECRETS": ""},
        {"VIRA_WEBHOOK_SECRET": "placeholder", "VIRA_WEBHOOK_SECRETS": ""},
        {"VIRA_WEBHOOK_SECRET": "", "VIRA_WEBHOOK_SECRETS": "whsec_ok,changeme"},
        {"PAYMENT_GATEWAY_PROVIDER": "mock"},
        {"VIRA_MOCK_GATEWAY_MODE": "success"},
        {"PAYMENT_GATEWAY_API_KEY": "placeholder"},
        {"EMAIL_PROVIDER": "mock"},
        {"VIRA_MOCK_EMAIL_MODE": "success"},
        {"EMAIL_PROVIDER_API_KEY": ""},
        {"EMAIL_FROM_ADDRESS": "invalid-email"},
        {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "your_groq_api_key"},
        {"LANGSMITH_TRACING": True, "LANGSMITH_API_KEY": ""},
    ]
    for overrides in bad_cases:
        bad_cfg = valid_prod.model_copy(update=overrides)
        with pytest.raises(ValueError):
            validate_production_deployment_settings(bad_cfg)


def test_schema_guard_blocks_missing_tables_stale_alembic_and_startup_accepts_head(tmp_path):
    heads = get_expected_alembic_heads()
    assert len(heads) == 1

    # Missing tables -> fails closed
    db_file = tmp_path / "empty_schema.sqlite"
    sqlite_engine = create_engine(f"sqlite:///{db_file}")
    try:
        sf = sessionmaker(bind=sqlite_engine)
        with pytest.raises(RuntimeError, match="missing tables"):
            verify_database_schema_compatibility(sf, require_alembic_head=True)

        # Create required tables with stale alembic revision -> fails closed
        with sqlite_engine.begin() as conn:
            for tbl in (
                "alembic_version",
                "api_rate_limits",
                "audit_logs",
                "customers",
                "evidence_attachments",
                "human_approvals",
                "login_activity_events",
                "notifications",
                "operational_alerts",
                "ops_metric_aggregates",
                "orders",
                "payment_attempts",
                "payment_transactions",
                "reconciliation_cases",
                "refund_requests",
                "webhook_events",
                "workflow_threads",
            ):
                if tbl == "alembic_version":
                    conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
                else:
                    conn.execute(text(f"CREATE TABLE {tbl} (id INTEGER PRIMARY KEY)"))

            conn.execute(text("INSERT INTO alembic_version (version_num) VALUES ('stale_rev_000')"))

        with pytest.raises(RuntimeError, match="Incompatible database schema revision"):
            verify_database_schema_compatibility(sf, require_alembic_head=True)

        # FastAPI startup refuses to initialize with incompatible schema when verify_schema_on_startup=True
        app_bad = create_app(
            session_factory=sf,
            checkpointer_backend="memory",
            verify_schema_on_startup=True,
            auto_index_policies=False,
            authenticator=DevTokenAuthenticator(
                {"tok": AuthenticatedCaller(caller_id="c1", role="customer", customer_id=1)}
            ),
        )
        with pytest.raises(RuntimeError, match="Incompatible database schema revision"):
            with TestClient(app_bad):
                pass

        # Matching head passes cleanly
        with sqlite_engine.begin() as conn:
            conn.execute(text("DELETE FROM alembic_version"))
            conn.execute(
                text("INSERT INTO alembic_version (version_num) VALUES (:h)"),
                {"h": heads[0]},
            )
        res = verify_database_schema_compatibility(sf, require_alembic_head=True)
        assert res.compatible is True
        assert res.current_versions == heads
    finally:
        sqlite_engine.dispose()


def test_backup_restore_safety_guards_checksum_and_retention(tmp_path):
    with pytest.raises(ValueError):
        validate_safe_database_name("bad-name; DROP TABLE users")
    assert validate_safe_database_name("refundflow_dr_test") == "refundflow_dr_test"

    dump_file = tmp_path / "sample.dump"
    dump_file.write_bytes(b"PGDMP-TEST-CONTENT")
    sha_file = tmp_path / "sample.dump.sha256"
    sha_file.write_text("0" * 64 + "  sample.dump\n", encoding="utf-8")

    # Tampered/mismatch checksum fails closed
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_backup_checksum(dump_file, sha_file)

    # Refuses restoring over primary DB without explicit confirmation flags
    with pytest.raises(PermissionError, match="Refusing to restore over active primary database"):
        restore_postgres_backup(
            backup_path=dump_file,
            target_database="refundflow",
            verify_checksum=False,
        )

    # Retention pruner removes only expired .dump / .sha256 files and keeps recent files
    old_file = tmp_path / "old.dump"
    old_sha = tmp_path / "old.dump.sha256"
    recent_file = tmp_path / "recent.dump"
    for f in (old_file, old_sha, recent_file):
        f.write_text("x", encoding="utf-8")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=20)).timestamp()
    import os

    os.utime(old_file, (old_ts, old_ts))
    os.utime(old_sha, (old_ts, old_ts))

    pruned_dry = prune_expired_backups(tmp_path, retention_days=14)
    assert len(pruned_dry) == 2
    assert old_file.exists() and old_sha.exists() and recent_file.exists()

    with pytest.raises(PermissionError, match="actor_id"):
        prune_expired_backups(tmp_path, retention_days=14, dry_run=False)
    with pytest.raises(PermissionError, match="AI or automated actors"):
        prune_expired_backups(
            tmp_path,
            retention_days=14,
            dry_run=False,
            actor_id="vira_ai",
            authorizer=lambda _: True,
        )
    with pytest.raises(PermissionError, match="not authorized"):
        prune_expired_backups(
            tmp_path,
            retention_days=14,
            dry_run=False,
            actor_id="ops_admin",
            authorizer=lambda _: False,
        )

    pruned = prune_expired_backups(
        tmp_path,
        retention_days=14,
        dry_run=False,
        actor_id="ops_admin",
        authorizer=lambda aid: aid == "ops_admin",
    )
    assert len(pruned) == 2
    assert not old_file.exists()
    assert not old_sha.exists()
    assert recent_file.exists()


def test_chroma_idempotent_rebuild_and_corrupted_store_recovery(tmp_path):
    persist_dir = tmp_path / "chroma_dr"
    collection = "dr_policies"

    # Initial build from data/policies/
    res1 = rebuild_chroma_policy_store(
        persist_directory=persist_dir,
        collection_name=collection,
        rebuild_clean=False,
        use_configured_embeddings=False,
    )
    assert res1.total_collection_count == 31
    assert res1.indexed_count == 31

    # Repeated build is idempotent (no duplicate chunks!)
    res2 = rebuild_chroma_policy_store(
        persist_directory=persist_dir,
        collection_name=collection,
        rebuild_clean=False,
        use_configured_embeddings=False,
    )
    assert res2.total_collection_count == 31
    assert res2.indexed_count == 0
    assert res2.unchanged_count == 31

    # Corrupt chroma sqlite storage in an offline persist directory -> clean rebuild quarantines & recovers
    corrupt_dir = tmp_path / "chroma_corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    sqlite_file = corrupt_dir / "chroma.sqlite3"
    sqlite_file.write_bytes(b"corrupted-binary-garbage")

    res3 = rebuild_chroma_policy_store(
        persist_directory=corrupt_dir,
        collection_name=collection,
        rebuild_clean=True,
        use_configured_embeddings=False,
    )
    assert res3.total_collection_count == 31
    stats = get_policy_collection_stats(
        persist_directory=corrupt_dir,
        collection_name=collection,
        embedding_provider=MockEmbeddingProvider(dimension=settings.RAG_EMBEDDING_DIMENSION),
    )
    assert stats.total_chunks == 31
    assert len(list(tmp_path.glob("chroma_corrupt.backup.*"))) == 1
