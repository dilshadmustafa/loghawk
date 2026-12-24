"""Frozen revision 0001 schema and legacy upgrade from 4e6727b.

Keep independent of application models. Evolve the database in later revisions.
"""

from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    inspect,
    text,
)


CONSOLE_METADATA = MetaData()
SERVER_METADATA = MetaData()


def _task_tables(metadata: MetaData) -> dict[str, Table]:
    tasks = Table(
        "tasks", metadata,
        Column("id", String, primary_key=True),
        Column("name", String, nullable=False, unique=True),
        Column("userid", String, nullable=True),
        Column("category", String, nullable=False, server_default="Uncategorized"),
        Column("artifact_type", String, nullable=False),
        Column("shell", String, nullable=True),
        Column("created_at", String, nullable=False),
        Column("updated_at", String, nullable=False),
    )
    messages = Table(
        "task_messages", metadata,
        Column("id", String, primary_key=True),
        Column("task_id", String, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        Column("userid", String, nullable=True),
        Column("role", String, nullable=False),
        Column("content", Text, nullable=False),
        Column("created_at", String, nullable=False),
    )
    Index("task_messages_task_created", messages.c.task_id, messages.c.created_at, messages.c.id)
    artifacts = Table(
        "task_artifacts", metadata,
        Column("id", String, primary_key=True),
        Column("task_id", String, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        Column("userid", String, nullable=True),
        Column("version", Integer, nullable=False),
        Column("content", Text, nullable=False),
        Column("created_at", String, nullable=False),
        Column("deleted_at", String, nullable=True),
        UniqueConstraint("task_id", "version", name="uq_task_artifacts_task_version"),
    )
    return {"tasks": tasks, "task_messages": messages, "task_artifacts": artifacts}


CONSOLE_TABLES = _task_tables(CONSOLE_METADATA)
SERVER_TABLES = _task_tables(SERVER_METADATA)

Table(
    "cli_command_history", CONSOLE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("userid", String, nullable=True),
    Column("terminal_id", String, nullable=False),
    Column("command", Text, nullable=False),
    Column("created_at", String, nullable=False, server_default="CURRENT_TIMESTAMP"),
)
Table(
    "llm_conversation_history", CONSOLE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("userid", String, nullable=True),
    Column("role", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", String, nullable=False, server_default="CURRENT_TIMESTAMP"),
)

Table(
    "config_sets", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False, unique=True),
    Column("external_data_use", Boolean, nullable=False),
    Column("source_bucket", String),
    Column("source_batch", String),
    Column("train_sources_json", Text, nullable=False),
    Column("detect_sources_json", Text, nullable=False),
    Column("output_bucket", String, nullable=False),
    Column("output_batch", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
pipelines = Table(
    "pipelines", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False, unique=True),
    Column("config_set_id", String, ForeignKey("config_sets.id"), nullable=False),
    Column("run_mode", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
runs = Table(
    "pipeline_runs", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("pipeline_id", String, ForeignKey("pipelines.id"), nullable=False),
    Column("workflow_id", String, nullable=False, unique=True),
    Column("temporal_run_id", String),
    Column("status", String, nullable=False),
    Column("started_at", String, nullable=False),
    Column("completed_at", String),
    Column("error", Text),
)
Index("pipeline_runs_pipeline_started", runs.c.pipeline_id, runs.c.started_at)
# Partial indexes are supported by SQLite and PostgreSQL and prevent duplicate active runs.
Index(
    "one_active_run_per_pipeline",
    runs.c.pipeline_id,
    unique=True,
    sqlite_where=runs.c.status == "RUNNING",
    postgresql_where=runs.c.status == "RUNNING",
)


def metadata_for_role(role: str) -> MetaData:
    if role == "console":
        return CONSOLE_METADATA
    if role == "server":
        return SERVER_METADATA
    raise ValueError(f"Unknown database role: {role}")


def migrate_existing_schema(connection, role: str) -> None:
    """Create missing tables and add columns introduced after the first schema."""

    metadata = metadata_for_role(role)
    metadata.create_all(connection)
    inspector = inspect(connection)
    additions = {
        "tasks": {"userid": "VARCHAR", "category": "VARCHAR DEFAULT 'Uncategorized'"},
        "task_messages": {"userid": "VARCHAR"},
        "task_artifacts": {"userid": "VARCHAR", "deleted_at": "VARCHAR"},
    }
    if role == "console":
        additions.update({
            "cli_command_history": {"userid": "VARCHAR"},
            "llm_conversation_history": {"userid": "VARCHAR"},
        })
    for table, columns in additions.items():
        if table not in inspector.get_table_names():
            continue
        present = {column["name"] for column in inspect(connection).get_columns(table)}
        for name, sql_type in columns.items():
            if name not in present:
                connection.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {sql_type}'))
    from loghawk.utils.user_identity import get_userid

    userid = get_userid()
    for table in additions:
        if table in inspect(connection).get_table_names():
            connection.execute(
                text(f'UPDATE "{table}" SET userid = :userid WHERE userid IS NULL OR TRIM(userid) = :blank'),
                {"userid": userid, "blank": ""},
            )
    if role == "console":
        # Console deliberately excludes server-owned config and pipeline tables.
        for table in ("pipeline_runs", "pipelines", "config_sets"):
            if table in inspect(connection).get_table_names():
                connection.execute(text(f'DROP TABLE "{table}"'))
