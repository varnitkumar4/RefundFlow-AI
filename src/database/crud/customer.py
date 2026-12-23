
from sqlalchemy.orm import Session

from src.database.models import Customer
from src.schemas.customer import CustomerCreate


def create_customer(db: Session, customer_data: CustomerCreate):
    """Create a new customer."""

    customer = Customer(
        name=customer_data.name,
        email=str(customer_data.email)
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
    """Fetch customer using email."""

    return (
        db.query(Customer)
        .filter(Customer.email == email)
        .first()
    )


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
