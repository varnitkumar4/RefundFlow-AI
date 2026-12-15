
from sqlalchemy import URL, create_engine, text

from src.config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Build database URL using centralized configuration
database_url = URL.create(
    drivername="postgresql+psycopg",
    username=settings.POSTGRES_USER,
    password=settings.POSTGRES_PASSWORD,
    host=settings.POSTGRES_HOST,
    port=settings.POSTGRES_PORT,
    database=settings.POSTGRES_DB,
)

# Create reusable SQLAlchemy engine
engine = create_engine(
    database_url,
    pool_pre_ping=True,
    echo=False
)


def test_connection():
    """Verify PostgreSQL connectivity."""

    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version()"))

            print("PostgreSQL connection successful!")
            print(result.scalar())

    except Exception as error:
        print("PostgreSQL connection failed!")
        print(error)


def test_connection():
    """Verify PostgreSQL connectivity."""

    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version()"))

            logger.info("PostgreSQL connection successful")
            logger.info(result.scalar())

    except Exception:
        logger.exception("PostgreSQL connection failed")
        raise

if __name__ == "__main__":
    test_connection()