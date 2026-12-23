
from logging.config import fileConfig

from alembic import context

from src.database.connection import engine, database_url
from src.database.models import Base
import src.database.models  # Register all database models


# Alembic configuration
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


# SQLAlchemy metadata for autogenerate
target_metadata = Base.metadata

# LangGraph PostgresSaver owns these tables independently of Alembic.
_LANGGRAPH_CHECKPOINT_TABLES = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
)


def _include_object(obj, name, type_, reflected, compare_to):
    if type_ == "table" and name in _LANGGRAPH_CHECKPOINT_TABLES:
        return False
    return True


def run_migrations_offline():
    """Run migrations without creating a database connection."""

    context.configure(
        url=database_url.render_as_string(hide_password=False),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        include_object=_include_object,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    """Run migrations using a live database connection."""

    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            include_object=_include_object,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
