"""Exercise offline recovery only on disposable SQLite files."""
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

from loghawk.database import recover_partial_install as repair


class PartialInstallation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Config(str(repair.ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(repair.ROOT / "src/loghawk/database/migrations"))
        cls.head = ScriptDirectory.from_config(cfg).get_current_head()
        engine = create_engine("sqlite:///:memory:")
        try:
            with engine.connect() as connection:
                cfg.attributes.update(connection=connection, database_role="server")
                command.upgrade(cfg, repair.RELEASE_REVISION)
                # Reproduce the bad version marker and pre-created release tables.
                connection.exec_driver_sql("UPDATE alembic_version SET version_num=?",
                                           (repair.FAILED_REVISION,))
                connection.commit()
                cls.image = connection.connection.driver_connection.serialize()
        finally:
            engine.dispose()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "server with spaces.sqlite3"
        self.path.write_bytes(self.image)
        self.enterContext(redirect_stdout(StringIO()))

    def change(self, statement):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(statement)

    def assert_refused(self):
        original = self.path.read_bytes()
        with self.assertRaises(repair.RecoveryRefused):
            repair.recover(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_preview_never_writes(self):
        self.assertIsNone(repair.recover(self.path))
        self.assertEqual(self.path.read_bytes(), self.image)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_backup_recovery_and_second_attempt(self):
        backup = repair.recover(self.path, apply=True)
        self.assertEqual(backup.read_bytes(), self.image)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT version_num FROM alembic_version").fetchall(), [(self.head,)])
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
        with self.assertRaises(repair.RecoveryRefused):
            repair.recover(self.path, apply=True)

    def test_rejects_application_data(self):
        self.change("INSERT INTO rca_investigations (id,userid,problem,reported_context_json,"
                    "status,created_at,updated_at) VALUES ('i','alice','keep','{}','OPEN','t','t')")
        self.assert_refused()

    def test_rejects_unexpected_schema(self):
        self.change("CREATE TABLE extra_data (id TEXT)")
        self.assert_refused()

    def test_rejects_normal_0021_shape(self):
        self.change("ALTER TABLE rca_evidence_sources ADD COLUMN investigation_id TEXT")
        self.assert_refused()

    def test_rejects_existing_release(self):
        self.change("UPDATE alembic_version SET version_num='0031_remediation_executions'")
        self.assert_refused()

    def test_cannot_obtain_exclusive_lock(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                repair.recover(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), self.image)

    def test_backup_failure_prevents_writes(self):
        with patch.object(repair, "_backup", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                repair.recover(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), self.image)

    def test_failed_rebuild_rolls_back(self):
        def interrupt(db, *_):
            db.execute("DROP TABLE alembic_version")
            raise sqlite3.OperationalError("interrupted")

        with patch.object(repair, "_replace", side_effect=interrupt):
            with self.assertRaises(sqlite3.OperationalError):
                repair.recover(self.path, apply=True)
        self.assertEqual(self.path.read_bytes(), self.image)
        self.assertEqual(next(self.path.parent.glob("*.bak")).read_bytes(), self.image)
