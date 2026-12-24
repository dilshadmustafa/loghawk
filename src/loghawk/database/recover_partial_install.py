"""Recover the empty SQLite server database left by the 0021 startup failure.

Stop all LogHawk processes first. Preview with
python -m loghawk.database.recover_partial_install --database PATH
and repeat with --apply only after checking the printed database path.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import sys

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

ROOT = Path(__file__).resolve().parents[3]
FAILED_REVISION = "0021_rca_investigations"
RELEASE_REVISION = "0031_remediation_executions"


class RecoveryRefused(RuntimeError):
    """The database is outside the narrow repair supported here."""


def _schema(db):
    return db.execute(
        "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"
    ).fetchall()


def _tables(db):
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(db, table):
    return {row[1] for row in db.execute("SELECT * FROM pragma_table_info(?)", (table,))}


def _check_integrity(db):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise RecoveryRefused("SQLite integrity check failed.")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise RecoveryRefused("Foreign-key violations found.")


def _check_source(db):
    if "alembic_version" not in _tables(db) or db.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall() != [(FAILED_REVISION,)]:
        raise RecoveryRefused("Only a failed server installation at revision 0021 is eligible.")
    if ("investigation_id" in _columns(db, "rca_evidence_sources")
            or not {"rca_incident_sources", "rca_investigation_sources",
                    "remediation_executions"}.issubset(_tables(db))):
        raise RecoveryRefused("The database does not match the known partial installation.")
    if any(kind not in {"table", "index"} for kind, _, _ in _schema(db)):
        raise RecoveryRefused("Unexpected views or triggers found.")
    _check_integrity(db)


def _prepare(db):
    """Build the replacement independently. Never run migrations on the damaged file."""
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
    head = ScriptDirectory.from_config(cfg).get_current_head()
    engine = create_engine("sqlite:///:memory:")
    try:
        with engine.connect() as connection:
            cfg.attributes.update(connection=connection, database_role="server")
            command.upgrade(cfg, RELEASE_REVISION)
            fresh = connection.connection.driver_connection
            # The broken 0001 pre-created the release tables before 0022 failed.
            tables = _tables(fresh)
            if _tables(db) != tables:
                raise RecoveryRefused("Unexpected or missing tables. Inspect the database manually.")
            for table in sorted(tables - {"alembic_version"}):
                if db.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone():
                    raise RecoveryRefused(f"Application data found in {table}. No recovery allowed.")
                if _columns(db, table) != _columns(fresh, table):
                    raise RecoveryRefused(f"Unexpected columns in {table}.")
            if head != RELEASE_REVISION:
                command.upgrade(cfg, "head")
            _check_integrity(fresh)
            if fresh.execute("SELECT version_num FROM alembic_version").fetchall() != [(head,)]:
                raise RecoveryRefused("The replacement did not reach the expected revision.")
            return tables, head, _schema(fresh), list(fresh.iterdump())
    finally:
        engine.dispose()


def _backup(db, path):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = path.with_name(f"{path.name}.partial-0021-{stamp}.bak")
    image = db.serialize()
    with backup.open("xb") as stream:
        stream.write(image)
        stream.flush()
        os.fsync(stream.fileno())
    if backup.read_bytes() != image:
        raise RecoveryRefused("Backup verification failed.")
    with closing(sqlite3.connect(backup.as_uri() + "?mode=ro", uri=True)) as saved:
        _check_source(saved)
    print(f"Verified backup saved at {backup}", flush=True)
    return backup


def _replace(db, tables, head, schema, statements):
    # Hold the same exclusive lock from validation through commit. Execute only
    # the dump of the pristine database. executescript would commit prematurely.
    for table in sorted(tables):
        db.execute(f'DROP TABLE "{table}"')
    for statement in statements:
        if statement not in ("BEGIN TRANSACTION;", "COMMIT;"):
            db.execute(statement)
    if (_schema(db) != schema or
            db.execute("SELECT version_num FROM alembic_version").fetchall() != [(head,)]):
        raise RecoveryRefused("Replacement schema verification failed.")
    _check_integrity(db)


def recover(path: Path, *, apply=False):
    if path.is_symlink() or not path.is_file():
        raise RecoveryRefused("Specify an existing SQLite server database file.")
    path = path.resolve()
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise RecoveryRefused("SQLite sidecar files present. Stop services and check the database.")
    mode = "rw" if apply else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=0)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=OFF")
        if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise RecoveryRefused("Recovery requires SQLite's default DELETE journal mode.")
        with db:
            db.execute("BEGIN EXCLUSIVE" if apply else "BEGIN")
            _check_source(db)
            tables, head, schema, statements = _prepare(db)
            if not apply:
                print(f"Eligible empty installation. Preview only. Target revision {head}.")
                return None
            backup = _backup(db, path)
            _replace(db, tables, head, schema, statements)
    print(f"Recovery complete. Verified revision {head}.")
    return backup


def main():
    parser = argparse.ArgumentParser(description="Recover an empty, failed 0021 SQLite installation. Stop services first.")
    parser.add_argument("--database", required=True, type=Path, help="Path to loghawk_server.sqlite3")
    parser.add_argument("--apply", action="store_true", help="Back up and recover the verified empty installation")
    args = parser.parse_args()
    print(f"Server database {args.database.absolute()}")
    try:
        recover(args.database, apply=args.apply)
    except (RecoveryRefused, OSError, sqlite3.Error, SQLAlchemyError, CommandError) as exc:
        print(f"Recovery stopped. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
