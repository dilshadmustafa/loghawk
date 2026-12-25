"""Classify a database without modifying its application schema."""

from dataclasses import dataclass
from typing import Literal

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from loghawk.database.migrations import baseline_0001
from loghawk.database.models import metadata_for_role


@dataclass(frozen=True)
class DatabaseState:
    kind: Literal["fresh", "versioned", "legacy", "partial"]
    reason: str
    revision: str | None = None


# Pre-Alembic stores created tables lazily. The frozen baseline fills these
# particular missing columns; old tasks may also lack the obsolete shell field.
_LEGACY_OPTIONAL = {
    "tasks": {"userid", "category", "shell"},
    "task_messages": {"userid"},
    "task_artifacts": {"userid", "deleted_at"},
    "cli_command_history": {"userid"},
    "llm_conversation_history": {"userid"},
}
_LEGACY_HISTORY = {"cli_command_history", "llm_conversation_history"}
_RENAMED_TABLES = {"collector_registry", "collector_runs"}


def _metadata_columns(metadata):
    return {table.name: set(table.c.keys()) for table in metadata.tables.values()}


def _table_columns(inspector, tables):
    return {name: {col["name"] for col in inspector.get_columns(name)}
            for name in tables}


def _legacy_columns():
    return {**_metadata_columns(baseline_0001.CONSOLE_METADATA),
            **_metadata_columns(baseline_0001.SERVER_METADATA)}


def _revision_columns(config, role, revision, head):
    if revision == head:
        return _metadata_columns(metadata_for_role(role))
    # Generate the expected older schema from frozen migrations in a disposable
    # SQLite database. This uses no application database or application data.
    engine = create_engine("sqlite:///:memory:")
    try:
        with engine.connect() as connection:
            reference = Config()
            reference.set_main_option("script_location", config.get_main_option("script_location"))
            reference.attributes.update(connection=connection, database_role=role)
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            connection.commit()
            command.upgrade(reference, revision)
            inspector = inspect(connection)
            tables = set(inspector.get_table_names()) - {"alembic_version"}
            return _table_columns(inspector, tables)
    finally:
        engine.dispose()


def _schema_issues(actual, expected, known_tables, permitted_extra_tables):
    issues = []
    missing_tables = sorted(expected.keys() - actual.keys())
    if missing_tables:
        issues.append("missing tables: " + ", ".join(missing_tables))
    unexpected = sorted((actual.keys() & known_tables) - expected.keys() - permitted_extra_tables)
    if unexpected:
        issues.append("unexpected LogHawk tables: " + ", ".join(unexpected))
    for name in sorted(actual.keys() & expected.keys()):
        missing = sorted(expected[name] - actual[name])
        extra = sorted(actual[name] - expected[name])
        if missing:
            issues.append(f"{name} missing columns: " + ", ".join(missing))
        if extra:
            issues.append(f"{name} unexpected columns: " + ", ".join(extra))
    return issues


def _unversioned_state(inspector, tables):
    if not tables:
        objects = list(inspector.get_view_names())
        if inspector.bind.dialect.name == "postgresql":
            objects.extend(inspector.get_sequence_names())
            objects.extend(inspector.get_materialized_view_names())
            objects.extend(inspector.get_foreign_table_names())
        if not objects:
            return DatabaseState("fresh", "No tables, views or Alembic version exist.")
        return DatabaseState("partial", "Unversioned schema contains non-table objects.")

    legacy = _legacy_columns()
    unknown = sorted(tables - legacy.keys())
    if unknown:
        return DatabaseState("partial", "Unversioned schema contains unrecognized or newer "
                             "LogHawk tables: " + ", ".join(unknown))
    actual = _table_columns(inspector, tables)
    issues = []
    for table in sorted(tables):
        required = legacy[table] - _LEGACY_OPTIONAL.get(table, set())
        missing = sorted(required - actual[table])
        extra = sorted(actual[table] - legacy[table])
        if missing:
            issues.append(f"{table} missing legacy columns: " + ", ".join(missing))
        if extra:
            issues.append(f"{table} unexpected legacy columns: " + ", ".join(extra))
    if issues:
        return DatabaseState("partial", "Unversioned schema is inconsistent. " + ". ".join(issues))
    return DatabaseState("legacy", "Recognized pre-Alembic tables.")


def classify_database(connection, role: str, alembic_config: Config) -> DatabaseState:
    """Inspect the configured schema, allowing legacy SQL types and indexes."""
    metadata_for_role(role)  # Validate role before choosing any schema.
    inspector = inspect(connection)
    tables = set(inspector.get_table_names())
    if "alembic_version" not in tables:
        return _unversioned_state(inspector, tables)

    if {col["name"] for col in inspector.get_columns("alembic_version")} != {"version_num"}:
        return DatabaseState("partial", "Malformed Alembic version table.")
    try:
        revisions = connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
    except SQLAlchemyError:
        return DatabaseState("partial", "Alembic version table could not be read.")
    if len(revisions) != 1 or not isinstance(revisions[0], str) or not revisions[0]:
        return DatabaseState("partial", "Alembic version table must contain exactly one revision.")

    revision = revisions[0]
    graph = ScriptDirectory.from_config(alembic_config)
    head = graph.get_current_head()
    if revision not in {item.revision for item in graph.walk_revisions()}:
        return DatabaseState("partial", f"Unknown Alembic revision {revision!r}.", revision)

    expected = _revision_columns(alembic_config, role, revision, head)
    actual = _table_columns(inspector, tables - {"alembic_version"})
    known_tables = (set(metadata_for_role("server").tables) | set(metadata_for_role("console").tables)
                    | set(_legacy_columns()) | _RENAMED_TABLES)
    # Older shared server databases can retain Console-local history tables.
    permitted_extra = _LEGACY_HISTORY if role == "server" else set()
    issues = _schema_issues(actual, expected, known_tables, permitted_extra)
    temporary_tables = sorted(name for name in actual if name.startswith("_alembic_tmp_"))
    if temporary_tables:
        issues.append("interrupted Alembic batch tables: " + ", ".join(temporary_tables))
    if issues:
        return DatabaseState("partial", f"Schema disagrees with Alembic revision {revision}. "
                             + ". ".join(issues), revision)
    return DatabaseState("versioned", "Recognized Alembic revision and required schema.", revision)
