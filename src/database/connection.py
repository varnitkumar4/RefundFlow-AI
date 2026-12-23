
from psycopg.conninfo import make_conninfo
from sqlalchemy import URL, create_engine, text
from sqlalchemy.orm import sessionmaker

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


def get_psycopg_conninfo() -> str:
    """Build a safely encoded libpq connection string for psycopg / PostgresSaver."""
    return make_conninfo(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        dbname=settings.POSTGRES_DB,
    )


# Create reusable SQLAlchemy engine
engine = create_engine(
    database_url,
    pool_pre_ping=True,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_timeout=settings.DB_POOL_TIMEOUT,
    echo=False
)


# Create reusable database session factory
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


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


def get_sqlalchemy_pool_stats(target_engine=engine) -> dict[str, int]:
    """Return safe SQLAlchemy pool utilization counters without exposing URLs or credentials."""
    pool = getattr(target_engine, "pool", None)
    if pool is None:
        return {}
    stats: dict[str, int] = {}
    for attr_name, key in (
        ("size", "pool_size"),
        ("checkedout", "checked_out"),
        ("checkedin", "checked_in"),
        ("overflow", "overflow"),
    ):
        fn = getattr(pool, attr_name, None)
        if callable(fn):
            try:
                stats[key] = int(fn())
            except Exception:
                pass
    return stats


if __name__ == "__main__":
    test_connection()
