
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL, text

# Load environment variables from the project root
load_dotenv()

# Read PostgreSQL configuration
database_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("POSTGRES_USER"),
    password=os.getenv("POSTGRES_PASSWORD"),
    host=os.getenv("POSTGRES_HOST"),
    port=int(os.getenv("POSTGRES_PORT")),
    database=os.getenv("POSTGRES_DB"),
)

# Create SQLAlchemy engine
engine = create_engine(
    database_url,
    pool_pre_ping=True,
    echo=False
)


def test_connection():
    """Check whether PostgreSQL is accessible."""

    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT version()"))
            print("PostgreSQL connection successful!")
            print(result.scalar())

    except Exception as error:
        print("PostgreSQL connection failed!")
        print(error)


if __name__ == "__main__":
    test_connection()
