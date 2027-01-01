"""Restore database validation of pipeline modes and task message roles."""
import re

from alembic import context, op
import sqlalchemy as sa

revision = "0034_restore_check_constraints"
down_revision = "0033_schema_indexes"
branch_labels = None
depends_on = None

_TASK_CHECK = ("task_messages", "role", "ck_task_messages_role", ("user", "assistant"))
_PIPELINE_CHECK = ("pipelines", "run_mode", "ck_pipelines_run_mode",
                   ("train", "detect", "train-detect"))


def _checks():
    if context.config.attributes.get("database_role", "server") == "server":
        return (_TASK_CHECK, _PIPELINE_CHECK)
    return (_TASK_CHECK,)


def _condition(column, values):
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


def _normalized(expression):
    # Older SQLite tables have these exact expressions as unnamed inline
    # checks. Ignore SQL formatting and optional identifier quotes.
    parts = re.split(r"('(?:''|[^'])*')", expression)
    return "".join(part if index % 2 else "".join(part.split()).replace('"', "").lower()
                   for index, part in enumerate(parts)).strip("()")


def upgrade():
    bind = op.get_bind()
    pending = []
    for table, column, name, values in _checks():
        condition = _condition(column, values)
        existing = sa.inspect(bind).get_check_constraints(table)
        equivalent = any(_normalized(check["sqltext"]) == _normalized(condition)
                         for check in existing)
        if not equivalent and any(check["name"] == name for check in existing):
            raise RuntimeError(f"Existing check constraint {name} has an unexpected definition.")
        relation = sa.table(table, sa.column(column))
        invalid = bind.execute(sa.select(sa.func.count()).select_from(relation)
                               .where(relation.c[column].not_in(values))).scalar_one()
        if invalid:
            raise RuntimeError(f"Cannot add {name}: {invalid} existing {table} rows have "
                               f"invalid {column} values. Correct them before migration.")
        if not equivalent:
            pending.append((table, name, condition))

    # Preflight every table before changing any schema. Explicit reflection
    # preserves existing unnamed constraints when SQLite rebuilds a table.
    for table, name, condition in pending:
        if bind.dialect.name == "sqlite":
            reflected = sa.Table(table, sa.MetaData(), autoload_with=bind)
            with op.batch_alter_table(table, copy_from=reflected) as batch:
                batch.create_check_constraint(name, condition)
        else:
            op.create_check_constraint(name, table, condition)


def downgrade():
    bind = op.get_bind()
    for table, _column, name, _values in reversed(_checks()):
        if not any(check["name"] == name
                   for check in sa.inspect(bind).get_check_constraints(table)):
            # A pre-existing legacy check was deliberately preserved.
            continue
        if bind.dialect.name == "sqlite":
            reflected = sa.Table(table, sa.MetaData(), autoload_with=bind)
            with op.batch_alter_table(table, copy_from=reflected) as batch:
                batch.drop_constraint(name, type_="check")
        else:
            op.drop_constraint(name, table, type_="check")
