"""Run LogHawk migrations without creating files or using the application database."""
from pathlib import Path
import unittest

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect

from loghawk.database.models import metadata_for_role

ROOT = Path(__file__).resolve().parents[1]


def reflection_signature(value):
    """Normalize reflected SQL types and predicates; ignore only row ordering."""
    def normalize(item):
        if isinstance(item, dict):
            return {key: normalize(entry) for key, entry in sorted(item.items())}
        if isinstance(item, (list, tuple)):
            # Column order within a composite constraint or index is significant.
            return [normalize(entry) for entry in item]
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        return str(item)

    normalized = normalize(value)
    return sorted(normalized, key=repr) if isinstance(normalized, list) else normalized


class DatabaseMigrations(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        self.addCleanup(self.engine.dispose)
        self.conn = self.engine.connect()
        self.addCleanup(self.conn.close)
        self.sql("PRAGMA foreign_keys=ON")
        self.conn.commit()
        self.cfg = Config(str(ROOT / "alembic.ini"))
        self.cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
        self.cfg.attributes["connection"] = self.conn
        self.head = ScriptDirectory.from_config(self.cfg).get_current_head()

    def sql(self, statement):
        return self.conn.exec_driver_sql(statement)

    def upgrade(self, target="head", role="server"):
        self.conn.commit()
        self.cfg.attributes["database_role"] = role
        command.upgrade(self.cfg, target)
        revision = self.sql("SELECT version_num FROM alembic_version").scalar_one()
        self.assertEqual(revision, self.head if target == "head" else target)
        self.assertEqual(self.sql("PRAGMA foreign_keys").scalar_one(), 1)
        self.assertEqual(self.sql("PRAGMA foreign_key_check").all(), [])

    def columns(self, table):
        return {col["name"]: col for col in inspect(self.conn).get_columns(table)}

    def check_current(self, role):
        """Compare the migrated schema with tables created from current metadata."""
        engine = create_engine("sqlite:///:memory:")
        try:
            with engine.connect() as reference:
                metadata_for_role(role).create_all(reference)
                expected = inspect(reference)
                actual = inspect(self.conn)
                tables = set(expected.get_table_names())
                self.assertEqual(set(actual.get_table_names()), tables | {"alembic_version"})
                for table in sorted(tables):
                    for method in ("get_columns", "get_pk_constraint", "get_foreign_keys",
                                   "get_unique_constraints", "get_check_constraints", "get_indexes"):
                        self.assertEqual(
                            reflection_signature(getattr(actual, method)(table)),
                            reflection_signature(getattr(expected, method)(table)),
                            f"{role}: {table}.{method}",
                        )
        finally:
            engine.dispose()
        self.assertEqual(self.sql("PRAGMA integrity_check").scalar_one(), "ok")
        self.assertEqual(self.sql("PRAGMA foreign_key_check").all(), [])

    def test_schema_parity_detects_missing_index(self):
        self.upgrade("0032_evidence_types")
        with self.assertRaises(AssertionError) as failure:
            self.check_current("server")
        self.assertIn("rca_incident_sources.get_indexes", str(failure.exception))
        self.upgrade()
        self.check_current("server")

    def test_fresh_server(self):
        self.upgrade()
        self.check_current("server")
        self.upgrade()
        self.check_current("server")

    def test_fresh_console(self):
        self.upgrade(role="console")
        self.check_current("console")
        self.upgrade(role="console")
        self.check_current("console")

    def test_evidence_membership(self):
        self.upgrade("0001_database_abstraction")
        self.assertNotIn("rca_evidence_sources", inspect(self.conn).get_table_names())
        self.assertNotIn("approved", self.columns("task_artifacts"))
        self.upgrade("0021_rca_investigations")
        self.assertFalse(self.columns("rca_evidence_sources")["investigation_id"]["nullable"])
        self.sql("INSERT INTO rca_investigations (id,userid,problem,reported_context_json,"
                 "status,created_at,updated_at) VALUES ('i','alice','keep','{}','OPEN','t','t')")
        self.sql("INSERT INTO rca_evidence_sources (id,userid,investigation_id,name,evidence_type,"
                 "format,status,mapping_json,record_count,created_at,updated_at) VALUES "
                 "('s','alice','i','demo.log','raw-logs','log','READY','{}',0,'t','t')")
        self.sql("INSERT INTO rca_investigation_evidence (id,investigation_id,source_id,"
                 "selection_json,created_at) VALUES ('l','i','s','[]','t')")
        self.upgrade("0022_standalone_incidents")
        self.assertTrue(self.columns("rca_evidence_sources")["investigation_id"]["nullable"])
        self.upgrade("0024_shared_evidence_source_membership")
        self.assertNotIn("investigation_id", self.columns("rca_evidence_sources"))
        self.upgrade("0032_evidence_types")
        for table in ("rca_incident_sources", "rca_investigation_sources"):
            self.assertNotIn(table + "_created_at", {
                item["name"] for item in inspect(self.conn).get_indexes(table)})
        # Simulate an installation that already has one of the correct indexes.
        self.sql("CREATE INDEX rca_incident_sources_created_at ON rca_incident_sources (created_at)")
        self.upgrade()
        self.assertEqual(self.sql("SELECT investigation_id,source_id FROM rca_investigation_sources").all(),
                         [("i", "s")])
        self.assertEqual(self.sql("SELECT name FROM rca_evidence_sources").scalar_one(), "demo.log")
        self.check_current("server")

    def test_upgrade_from_0031(self):
        self.upgrade("0031_remediation_executions")
        self.sql("INSERT INTO rca_investigations (id,userid,problem,reported_context_json,"
                 "status,created_at,updated_at) VALUES ('i','alice','keep','{}','OPEN','t','t')")
        self.upgrade()
        self.check_current("server")
        self.assertEqual(self.sql("SELECT userid,problem FROM rca_investigations").all(), [("alice", "keep")])

    def test_incremental_migrations(self):
        graph = ScriptDirectory.from_config(self.cfg)
        self.assertEqual(graph.get_bases(), ["0001_database_abstraction"])
        self.assertEqual(len(graph.get_heads()), 1)
        revisions = list(reversed(list(graph.walk_revisions())))
        for role in ("server", "console"):
            with self.subTest(role=role):
                fresh = self._snapshot(role, ["head"])
                incremental = self._snapshot(role, [item.revision for item in revisions])
                self.assertEqual(fresh, incremental)

    def _snapshot(self, role, revisions):
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        with engine.connect() as connection:
            cfg = Config(str(ROOT / "alembic.ini"))
            cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
            cfg.attributes.update(connection=connection, database_role=role)
            sql = connection.exec_driver_sql
            sql("PRAGMA foreign_keys=ON")
            for revision in revisions:
                connection.commit()
                command.upgrade(cfg, revision)
                if revision == "0001_database_abstraction":
                    sql("INSERT INTO tasks (id,name,userid,category,artifact_type,created_at,updated_at) "
                        "VALUES ('sample','keep','alice','example','python','t','t')")
                    sql("INSERT INTO task_artifacts (id,task_id,userid,version,content,created_at) "
                        "VALUES ('artifact','sample','alice',1,'sample code','t')")
                self.assertEqual(sql("PRAGMA foreign_key_check").all(), [], revision)
            if len(revisions) > 1:
                self.assertEqual(sql("SELECT content,approved,enabled FROM task_artifacts "
                                     "WHERE id='artifact'").all(), [("sample code", 0, 0)])
            return sql("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
                       "ORDER BY type,name").all()
