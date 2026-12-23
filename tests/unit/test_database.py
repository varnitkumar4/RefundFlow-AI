
from sqlalchemy import text

from src.database.connection import SessionLocal


def test_database_session():
    db = SessionLocal()

    try:
        result = db.execute(text("SELECT 1"))
        assert result.scalar() == 1

    finally:
        db.close()
