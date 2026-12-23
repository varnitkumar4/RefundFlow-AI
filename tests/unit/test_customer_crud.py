
import pytest

from src.database.connection import SessionLocal
from src.database.crud.customer import (
    create_customer,
    get_customer_by_id,
    get_customer_by_email,
    update_customer,
    delete_customer,
)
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
