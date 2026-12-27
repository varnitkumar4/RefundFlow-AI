
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.database.connection import SessionLocal
from src.database.crud.customer import (
    CustomerIdentityConflictError,
    UnverifiedCustomerEmailError,
    create_customer,
    delete_customer,
    get_customer_by_email,
    get_customer_by_id,
    get_customer_by_oidc_sub,
    get_or_create_customer_by_oidc_sub,
    update_customer,
)
from src.database.models import Base
from src.schemas.customer import CustomerCreate


@pytest.fixture
def db():
    session = SessionLocal()

    try:
        yield session
    finally:
        session.rollback()
        session.close()


def test_create_customer(db):
    customer_data = CustomerCreate(
        name="Test Customer",
        email="test_customer_001@example.com"
    )

    customer = create_customer(db, customer_data)

    assert customer.customer_id is not None
    assert customer.name == "Test Customer"

    db.delete(customer)
    db.commit()


def test_get_customer_by_email(db):
    customer_data = CustomerCreate(
        name="Email Test",
        email="email_test_001@example.com"
    )

    customer = create_customer(db, customer_data)

    result = get_customer_by_email(
        db,
        "email_test_001@example.com"
    )

    assert result is not None
    assert result.customer_id == customer.customer_id

    db.delete(customer)
    db.commit()


def test_get_customer_by_id(db):
    customer_data = CustomerCreate(
        name="ID Test",
        email="id_test_001@example.com"
    )

    customer = create_customer(db, customer_data)
    customer_id = customer.customer_id

    result = get_customer_by_id(db, customer_id)

    assert result is not None
    assert result.customer_id == customer_id

    db.delete(customer)
    db.commit()


def test_update_customer(db):
    customer_data = CustomerCreate(
        name="Old Name",
        email="old_name_001@example.com"
    )

    customer = create_customer(db, customer_data)

    updated_data = CustomerCreate(
        name="New Name",
        email="new_name_001@example.com"
    )

    updated_customer = update_customer(
        db,
        customer.customer_id,
        updated_data
    )

    assert updated_customer.name == "New Name"
    assert updated_customer.email == "new_name_001@example.com"

    db.delete(updated_customer)
    db.commit()


def test_delete_customer(db):
    customer_data = CustomerCreate(
        name="Delete Test",
        email="delete_test_001@example.com"
    )

    customer = create_customer(db, customer_data)
    customer_id = customer.customer_id

    result = delete_customer(db, customer_id)

    assert result is True
    assert get_customer_by_id(db, customer_id) is None


def test_case_insensitive_duplicate_email_blocked_and_jit_oidc_crud():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    s1 = Session()
    try:
        c1 = create_customer(
            s1,
            CustomerCreate(name="Alice Existing", email="Alice.Existing@Example.COM"),
        )
        assert c1.email == "alice.existing@example.com"
        assert get_customer_by_email(s1, "ALICE.EXISTING@example.com").customer_id == c1.customer_id

        with pytest.raises(IntegrityError):
            create_customer(
                s1,
                CustomerCreate(name="Alice Duplicate", email="alice.existing@example.com"),
            )
        s1.rollback()

        # Never link existing customer solely by email
        with pytest.raises(CustomerIdentityConflictError):
            get_or_create_customer_by_oidc_sub(
                s1,
                sub="auth0|victim-sub",
                email="Alice.Existing@Example.com",
                email_verified=True,
                name="Alice Attacker",
            )
        assert get_customer_by_oidc_sub(s1, "auth0|victim-sub") is None

        # Reject unverified email
        with pytest.raises(UnverifiedCustomerEmailError):
            get_or_create_customer_by_oidc_sub(
                s1,
                sub="auth0|unverified-1",
                email="unverified@example.com",
                email_verified=False,
                name="Unverified",
            )
        with pytest.raises(UnverifiedCustomerEmailError):
            get_or_create_customer_by_oidc_sub(
                s1,
                sub="auth0|unverified-2",
                email="unverified2@example.com",
                email_verified="true",
                name="String Bool",
            )

        # First login provisions; repeat login returns same customer_id
        created = get_or_create_customer_by_oidc_sub(
            s1,
            sub="auth0|jit-user-1",
            email="JIT.User@Example.com",
            email_verified=True,
            name="JIT User",
        )
        assert created.oidc_sub == "auth0|jit-user-1"
        assert created.email == "jit.user@example.com"

        repeat = get_or_create_customer_by_oidc_sub(
            s1,
            sub="auth0|jit-user-1",
            email="jit.user@example.com",
            email_verified=True,
            name="Ignored New Name",
        )
        assert repeat.customer_id == created.customer_id

        # Same email with a different oidc_sub fails closed
        with pytest.raises(CustomerIdentityConflictError):
            get_or_create_customer_by_oidc_sub(
                s1,
                sub="auth0|different-sub",
                email="jit.user@example.com",
                email_verified=True,
                name="Other User",
            )
    finally:
        s1.close()
        engine.dispose()


def test_get_or_create_customer_by_oidc_sub_recovers_from_concurrent_insert_race():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    s = Session()
    try:
        winner = get_or_create_customer_by_oidc_sub(
            s,
            sub="auth0|race-user",
            email="race@example.com",
            email_verified=True,
            name="Winner",
        )

        # Simulate a stale read seeing None before INSERT, triggering IntegrityError inside savepoint
        orig_lookup = __import__(
            "src.database.crud.customer", fromlist=["get_customer_by_oidc_sub"]
        )
        calls = {"n": 0}
        real_fn = orig_lookup.get_customer_by_oidc_sub

        def _racy_lookup(db_sess, sub_val):
            calls["n"] += 1
            if calls["n"] <= 2:
                return None
            return real_fn(db_sess, sub_val)

        orig_get_email = orig_lookup.get_customer_by_email
        orig_lookup.get_customer_by_oidc_sub = _racy_lookup
        orig_lookup.get_customer_by_email = lambda _db, _email: None
        try:
            recovered = get_or_create_customer_by_oidc_sub(
                s,
                sub="auth0|race-user",
                email="race@example.com",
                email_verified=True,
                name="Loser Thread",
            )
        finally:
            orig_lookup.get_customer_by_oidc_sub = real_fn
            orig_lookup.get_customer_by_email = orig_get_email

        assert recovered.customer_id == winner.customer_id
    finally:
        s.close()
        engine.dispose()


def test_get_or_create_customer_by_oidc_sub_recovers_from_toctou_between_sub_and_email_lookup():
    """Concurrent commit of the exact same (oidc_sub, email) between sub and email checks must succeed idempotently,
    while conflicting sub, unlinked email, or anonymized records must still fail closed.
    """
    from sqlalchemy.pool import StaticPool

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    import src.database.crud.customer as customer_crud

    real_get_email = customer_crud.get_customer_by_email
    try:
        # 1. Same (sub, email) committed between sub lookup and email lookup -> returns winner idempotently
        s_loser = Session()
        inserted_winner_id: dict[str, int] = {}

        def _commit_same_user_before_email_lookup(db_sess, email_val):
            if not inserted_winner_id.get("triggered"):
                inserted_winner_id["triggered"] = 1
                s_win = Session()
                try:
                    win = customer_crud.get_or_create_customer_by_oidc_sub(
                        s_win,
                        sub="auth0|toctou-same-sub",
                        email="toctou.same@example.com",
                        email_verified=True,
                        name="Winner Thread",
                    )
                    inserted_winner_id["winner"] = win.customer_id
                finally:
                    s_win.close()
            return real_get_email(db_sess, email_val)

        customer_crud.get_customer_by_email = _commit_same_user_before_email_lookup
        resolved = customer_crud.get_or_create_customer_by_oidc_sub(
            s_loser,
            sub="auth0|toctou-same-sub",
            email="TOCTOU.Same@Example.com",
            email_verified=True,
            name="Loser Thread",
        )
        assert resolved.customer_id == inserted_winner_id["winner"]
        assert resolved.oidc_sub == "auth0|toctou-same-sub"
        s_loser.close()

        # 2. Different sub or unlinked email committed between lookups MUST still fail closed (403 conflict)
        s_conflict = Session()
        seeded_conflict: dict[str, bool] = {}

        def _commit_different_sub_before_email_lookup(db_sess, email_val):
            if "done" not in seeded_conflict:
                seeded_conflict["done"] = True
                s_other = Session()
                try:
                    customer_crud.get_or_create_customer_by_oidc_sub(
                        s_other,
                        sub="auth0|legit-owner-sub",
                        email="shared.email@example.com",
                        email_verified=True,
                        name="Legit Owner",
                    )
                finally:
                    s_other.close()
            return real_get_email(db_sess, email_val)

        customer_crud.get_customer_by_email = _commit_different_sub_before_email_lookup
        with pytest.raises(CustomerIdentityConflictError):
            customer_crud.get_or_create_customer_by_oidc_sub(
                s_conflict,
                sub="auth0|attacker-sub",
                email="shared.email@example.com",
                email_verified=True,
                name="Attacker",
            )
        s_conflict.close()

        # 3. Unlinked email (oidc_sub=None) created between lookups MUST fail closed (never auto-links)
        s_unlinked = Session()
        seeded_unlinked: dict[str, bool] = {}

        def _commit_unlinked_before_email_lookup(db_sess, email_val):
            if "done" not in seeded_unlinked:
                seeded_unlinked["done"] = True
                s_legacy = Session()
                try:
                    create_customer(
                        s_legacy,
                        CustomerCreate(name="Legacy Customer", email="legacy.race@example.com"),
                    )
                finally:
                    s_legacy.close()
            return real_get_email(db_sess, email_val)

        customer_crud.get_customer_by_email = _commit_unlinked_before_email_lookup
        with pytest.raises(CustomerIdentityConflictError):
            customer_crud.get_or_create_customer_by_oidc_sub(
                s_unlinked,
                sub="auth0|late-oidc-sub",
                email="legacy.race@example.com",
                email_verified=True,
                name="Late OIDC",
            )
        s_unlinked.close()

        # 4. Anonymized/redacted row committed between lookups MUST still fail closed
        s_redacted = Session()
        seeded_redacted: dict[str, bool] = {}

        def _commit_redacted_before_email_lookup(db_sess, email_val):
            if not seeded_redacted.get("done"):
                seeded_redacted["done"] = True
                from src.database.models import Customer

                s_anon = Session()
                try:
                    s_anon.add(
                        Customer(
                            name="Anonymized Customer",
                            email="anon-1@redacted.invalid",
                            oidc_sub="auth0|anon-race-sub",
                        )
                    )
                    s_anon.commit()
                finally:
                    s_anon.close()
                # Also test case where email lookup returns a redacted customer row
                return Customer(
                    customer_id=999999,
                    name="Anonymized Customer",
                    email="anon-1@redacted.invalid",
                    oidc_sub="auth0|anon-race-sub",
                )
            return real_get_email(db_sess, email_val)

        customer_crud.get_customer_by_email = _commit_redacted_before_email_lookup
        with pytest.raises(CustomerIdentityConflictError):
            customer_crud.get_or_create_customer_by_oidc_sub(
                s_redacted,
                sub="auth0|anon-race-sub",
                email="anon.race@example.com",
                email_verified=True,
                name="Anon Retry",
            )
        s_redacted.close()
    finally:
        customer_crud.get_customer_by_email = real_get_email
        engine.dispose()


def test_jit_demo_mode_provisions_single_labeled_demo_order_atomically():
    from sqlalchemy.pool import StaticPool

    from src.database.crud.customer import (
        DEMO_ORDER_TOTAL,
        DEMO_PAYMENT_CURRENCY,
        DEMO_PAYMENT_METHOD,
        DEMO_PAYMENT_PROVIDER,
        is_demo_payment_transaction,
    )
    from src.database.models import Customer, Order, PaymentTransaction

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    try:
        with Session() as s:
            # 1. Default demo_mode=False never creates orders/payments
            cust_off = get_or_create_customer_by_oidc_sub(
                s,
                sub="auth0|demo-off-user",
                email="demo.off@example.com",
                email_verified=True,
                name="No Demo",
            )
            assert s.query(Order).filter(Order.customer_id == cust_off.customer_id).count() == 0

            # 2. Existing customer does NOT receive demo data even if demo_mode=True later
            cust_existing = get_or_create_customer_by_oidc_sub(
                s,
                sub="auth0|demo-off-user",
                email="demo.off@example.com",
                email_verified=True,
                name="No Demo",
                demo_mode=True,
            )
            assert cust_existing.customer_id == cust_off.customer_id
            assert s.query(Order).filter(Order.customer_id == cust_off.customer_id).count() == 0

            # 3. Genuinely new customer with demo_mode=True receives 1 labeled demo order & 1 mock completed payment
            cust_demo = get_or_create_customer_by_oidc_sub(
                s,
                sub="auth0|demo-on-user",
                email="demo.on@example.com",
                email_verified=True,
                name="Demo User",
                demo_mode=True,
            )
            orders = s.query(Order).filter(Order.customer_id == cust_demo.customer_id).all()
            assert len(orders) == 1
            assert orders[0].total_amount == DEMO_ORDER_TOTAL
            assert orders[0].order_id > 0

            payments = (
                s.query(PaymentTransaction)
                .filter(PaymentTransaction.order_id == orders[0].order_id)
                .all()
            )
            assert len(payments) == 1
            pay = payments[0]
            assert pay.payment_amount == DEMO_ORDER_TOTAL
            assert pay.currency == DEMO_PAYMENT_CURRENCY
            assert pay.payment_status == "completed"
            assert pay.payment_method == DEMO_PAYMENT_METHOD
            assert pay.payment_provider == DEMO_PAYMENT_PROVIDER
            assert pay.provider_payment_id == f"mock_demo_cust_{cust_demo.customer_id}"
            assert is_demo_payment_transaction(pay) is True

            # 4. Subsequent login with demo_mode=True never duplicates orders
            cust_repeat = get_or_create_customer_by_oidc_sub(
                s,
                sub="auth0|demo-on-user",
                email="demo.on@example.com",
                email_verified=True,
                name="Demo User",
                demo_mode=True,
            )
            assert cust_repeat.customer_id == cust_demo.customer_id
            assert s.query(Order).filter(Order.customer_id == cust_demo.customer_id).count() == 1

            # 5. Failure inside PaymentTransaction rolls back Customer + Order atomically
            original_flush = s.flush

            def _fail_on_payment_flush(*args, **kwargs):
                for obj in list(s.new):
                    if isinstance(obj, PaymentTransaction):
                        raise IntegrityError("INSERT INTO payment_transactions", {}, Exception("simulated"))
                return original_flush(*args, **kwargs)

            s.flush = _fail_on_payment_flush  # type: ignore[method-assign]
            try:
                with pytest.raises(Exception):
                    get_or_create_customer_by_oidc_sub(
                        s,
                        sub="auth0|demo-rollback",
                        email="demo.rollback@example.com",
                        email_verified=True,
                        name="Rollback User",
                        demo_mode=True,
                    )
            finally:
                s.flush = original_flush  # type: ignore[method-assign]

            s.rollback()
            assert get_customer_by_oidc_sub(s, "auth0|demo-rollback") is None
            assert (
                s.query(Order)
                .join(Customer, Customer.customer_id == Order.customer_id)
                .filter(Customer.oidc_sub == "auth0|demo-rollback")
                .count()
                == 0
            )
    finally:
        engine.dispose()
