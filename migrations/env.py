import os, json
from dotenv import load_dotenv
from logging.config import fileConfig
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL
from alembic import context

load_dotenv()

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Host, port and database from the JSON config; credentials from the environment
with open("/etc/ragagent_config.json", "r") as f:
    json_config = json.load(f)

db_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["DB_USERNAME"],
    password=os.environ["DB_PASSWORD"],  # URL.create escapes special characters itself
    host=json_config["DB_HOST"],
    port=int(json_config.get("DB_PORT", 5432)),
    database=json_config["DB_DATABASE"],
)
# add your model's MetaData object here for 'autogenerate' support
from src.models.UserModel import UserModel
from src.models.base import Base

target_metadata = Base.metadata

def include_name(name, type_, parent_names):
    if type_ == "schema":
        # note this will not include the default schema
        return name in ["users"]
    else:
        return True


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL without a DB connection)."""
    context.configure(
        url=db_url.render_as_string(hide_password=False),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (against a live connection)."""
    connectable = create_engine(db_url, poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_schemas=True,
            include_name=include_name,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()