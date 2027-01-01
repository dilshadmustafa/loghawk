"""Test LogHawk initialization using isolated in-memory or temporary databases."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from threading import Barrier, local as local_state
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint, create_engine, inspect
from sqlalchemy.exc import IntegrityError

from loghawk.database import database_layer
from loghawk.database.database_state import classify_database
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

    def test_classify_fresh_and_versioned(self):
        for role in ("server", "console"):
            with self.subTest(role=role):
                self.assertEqual(classify_database(self.conn, role, self.cfg).kind, "fresh")
                self.assertEqual(inspect(self.conn).get_table_names(), [])
        self.upgrade("0021_rca_investigations")
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual((state.kind, state.revision), ("versioned", "0021_rca_investigations"))
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").scalar_one(),
                         "0021_rca_investigations")
        self.upgrade()
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual((state.kind, state.revision), ("versioned", self.head))

    def test_classify_unversioned_legacy(self):
        self.sql("CREATE TABLE cli_command_history (id INTEGER PRIMARY KEY, terminal_id TEXT NOT NULL, "
                 "command TEXT NOT NULL, created_at TEXT NOT NULL)")
        self.sql("INSERT INTO cli_command_history VALUES (1,'command-one','sample','t')")
        self.assertEqual(classify_database(self.conn, "console", self.cfg).kind, "legacy")
        self.assertEqual(self.sql("SELECT command FROM cli_command_history").scalar_one(), "sample")
        self.assertNotIn("alembic_version", inspect(self.conn).get_table_names())
        self.upgrade(role="console")
        self.assertEqual(classify_database(self.conn, "console", self.cfg).kind, "versioned")
        self.assertEqual(self.sql("SELECT command FROM cli_command_history").scalar_one(), "sample")

    def test_classify_unversioned_partial(self):
        self.sql("CREATE TABLE tasks (id TEXT PRIMARY KEY)")
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual(state.kind, "partial")
        self.assertIn("tasks missing legacy columns", state.reason)
        self.sql("CREATE TABLE rca_investigations (id TEXT PRIMARY KEY)")
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual(state.kind, "partial")
        self.assertIn("rca_investigations", state.reason)

    def test_classify_view_only_database(self):
        self.sql("CREATE VIEW unrelated_view AS SELECT 1")
        self.assertEqual(classify_database(self.conn, "server", self.cfg).kind, "partial")

    def test_classify_invalid_version_record(self):
        self.sql("CREATE TABLE alembic_version (version_num VARCHAR(32) PRIMARY KEY)")
        self.assertEqual(classify_database(self.conn, "server", self.cfg).kind, "partial")
        self.sql("INSERT INTO alembic_version VALUES ('unrecognized_revision')")
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual(state.kind, "partial")
        self.assertIn("Unknown Alembic revision", state.reason)
        self.sql("UPDATE alembic_version SET version_num='0001_database_abstraction'")
        self.assertIn("missing tables", classify_database(self.conn, "server", self.cfg).reason)

    def test_classify_known_interrupted_migration(self):
        self.upgrade("0031_remediation_executions")
        self.sql("UPDATE alembic_version SET version_num='0021_rca_investigations'")
        state = classify_database(self.conn, "server", self.cfg)
        self.assertEqual(state.kind, "partial")
        self.assertIn("rca_evidence_sources missing columns: investigation_id", state.reason)
        self.assertIn("unexpected LogHawk tables", state.reason)
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").scalar_one(),
                         "0021_rca_investigations")

    def bootstrap(self, role="server"):
        self.cfg.attributes["database_role"] = role
        database_layer._initialize_schema(self.conn, role, self.cfg)

    def _check_direct_creation(self, role):
        with patch.object(database_layer.command, "upgrade",
                          side_effect=AssertionError("Fresh bootstrap must not replay migrations")):
            self.bootstrap(role)
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").scalar_one(), self.head)
        self.assertEqual(self.sql("PRAGMA foreign_keys").scalar_one(), 1)
        self.check_current(role)
        self.assertEqual(classify_database(self.conn, role, self.cfg).kind, "versioned")

        # Compare actual table contents as well as schema parity, so future
        # migrations that introduce mandatory seed rows cannot be silently skipped.
        migrated_engine = create_engine("sqlite:///:memory:")
        self.addCleanup(migrated_engine.dispose)
        with migrated_engine.connect() as migrated:
            cfg = Config(str(ROOT / "alembic.ini"))
            cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
            cfg.attributes.update(connection=migrated, database_role=role)
            migrated.exec_driver_sql("PRAGMA foreign_keys=ON")
            migrated.commit()
            command.upgrade(cfg, "head")
            for table in metadata_for_role(role).tables.values():
                query = table.select()
                actual = self.conn.execute(query).mappings().all()
                expected = migrated.execute(query).mappings().all()
                self.assertEqual(actual, expected, table.name)

        # Initialization is idempotent when the database has already been stamped.
        self.bootstrap(role)
        self.check_current(role)

    def test_direct_fresh_server(self):
        self._check_direct_creation("server")

    def test_direct_fresh_console(self):
        self._check_direct_creation("console")

    def test_direct_creation_normal_entry_point(self):
        config = SimpleNamespace(PROJECT_ROOT=ROOT)
        with patch.dict(sys.modules, {"loghawk.config": config}), \
                patch.object(database_layer, "get_engine", return_value=self.engine), \
                patch.object(database_layer, "_MIGRATED", set()), \
                patch.object(database_layer.command, "upgrade",
                             side_effect=AssertionError("Fresh bootstrap replayed migrations")):
            database_layer.initialize_database("server")
            self.assertIn("server", database_layer._MIGRATED)
            database_layer.initialize_database("server")
        self.check_current("server")

    def test_direct_creation_rolls_back_validation_failure(self):
        with patch.object(database_layer, "_validate_fresh_schema",
                          side_effect=RuntimeError("validation failed")):
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                self.bootstrap()
        self.assertEqual(inspect(self.conn).get_table_names(), [])
        self.assertEqual(self.sql("PRAGMA foreign_keys").scalar_one(), 1)
        self.bootstrap()
        self.check_current("server")

    def test_direct_creation_rolls_back_stamp_failure(self):
        stamp = MigrationContext.stamp

        def fail_after_stamp(context, graph, revision):
            stamp(context, graph, revision)
            raise RuntimeError("stamping failed")

        with patch.object(MigrationContext, "stamp", fail_after_stamp):
            with self.assertRaisesRegex(RuntimeError, "stamping failed"):
                self.bootstrap()
        self.assertEqual(inspect(self.conn).get_table_names(), [])
        self.assertEqual(self.sql("PRAGMA foreign_keys").scalar_one(), 1)
        self.bootstrap()
        self.check_current("server")

    def test_bootstrap_upgrades_existing_versioned_data(self):
        self.upgrade("0031_remediation_executions")
        self.sql("INSERT INTO rca_investigations (id,userid,problem,reported_context_json,"
                 "status,created_at,updated_at) VALUES ('i','alice','keep','{}','OPEN','t','t')")
        self.conn.commit()
        self.bootstrap()
        self.assertEqual(self.sql("SELECT userid,problem FROM rca_investigations").all(), [("alice", "keep")])
        self.check_current("server")

    def test_bootstrap_legacy_preserves_records(self):
        self.sql("CREATE TABLE cli_command_history (id INTEGER PRIMARY KEY, terminal_id TEXT NOT NULL, "
                 "command TEXT NOT NULL, created_at TEXT NOT NULL)")
        self.sql("INSERT INTO cli_command_history VALUES (1,'command-one','sample','t')")
        self.conn.commit()
        self.bootstrap("console")
        self.assertEqual(self.sql("SELECT command FROM cli_command_history").scalar_one(), "sample")
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").scalar_one(), self.head)

    def test_bootstrap_refuses_partial_without_writing(self):
        self.sql("CREATE TABLE alembic_version (version_num VARCHAR(32) PRIMARY KEY)")
        self.conn.commit()
        with self.assertRaisesRegex(RuntimeError, "initialization blocked"):
            self.bootstrap()
        self.assertEqual(inspect(self.conn).get_table_names(), ["alembic_version"])
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").all(), [])

    def test_concurrent_fresh_initializers(self):
        # Make both connections observe the empty file before either locks it.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fresh.sqlite3"
            engine = create_engine(f"sqlite:///{path.as_posix()}")
            try:
                barrier = Barrier(2)
                local = local_state()

                def synchronized_classification(connection, role, cfg):
                    state = classify_database(connection, role, cfg)
                    if not getattr(local, "observed", False):
                        local.observed = True
                        self.assertEqual(state.kind, "fresh")
                        barrier.wait(timeout=15)
                    return state

                def initialize():
                    cfg = Config(str(ROOT / "alembic.ini"))
                    cfg.set_main_option("script_location", str(ROOT / "src/loghawk/database/migrations"))
                    with engine.connect() as connection:
                        cfg.attributes.update(connection=connection, database_role="server")
                        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
                        connection.commit()
                        database_layer._initialize_schema(connection, "server", cfg)
                        return connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one()

                with patch("loghawk.database.database_state.classify_database", synchronized_classification):
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        futures = [executor.submit(initialize) for _ in range(2)]
                        self.assertEqual([future.result(timeout=30) for future in futures], [self.head, self.head])
                with engine.connect() as connection:
                    self.assertEqual(set(inspect(connection).get_table_names()),
                                     set(metadata_for_role("server").tables) | {"alembic_version"})
                    self.assertEqual(connection.exec_driver_sql("PRAGMA integrity_check").scalar_one(), "ok")
            finally:
                engine.dispose()

    def test_schema_parity_detects_missing_index(self):
        self.upgrade()
        self.sql("DROP INDEX rca_incident_sources_created_at")
        with self.assertRaises(AssertionError) as failure:
            self.check_current("server")
        self.assertIn("rca_incident_sources.get_indexes", str(failure.exception))
        self.sql("CREATE INDEX rca_incident_sources_created_at ON rca_incident_sources (created_at)")
        self.check_current("server")

    def _seed_check_constraint_rows(self, role="server"):
        self.sql("INSERT INTO tasks (id,name,userid,category,artifact_type,created_at,updated_at) "
                 "VALUES ('task','task','alice','example','python','t','t')")
        self.sql("INSERT INTO task_messages (id,task_id,userid,role,content,created_at) "
                 "VALUES ('message','task','alice','user','keep','t')")
        if role == "server":
            self.sql("INSERT INTO config_sets (id,name,external_data_use,train_sources_json,"
                     "detect_sources_json,output_bucket,output_batch,created_at,updated_at) "
                     "VALUES ('config','config',0,'[]','[]','bucket','batch','t','t')")
            self.sql("INSERT INTO pipelines (id,name,config_set_id,run_mode,created_at,updated_at) "
                     "VALUES ('pipeline','pipeline','config','train-detect','t','t')")
            self.sql("INSERT INTO pipeline_runs (id,pipeline_id,workflow_id,status,started_at) "
                     "VALUES ('run','pipeline','workflow','COMPLETED','t')")
        self.conn.commit()

    def test_restore_check_constraints_preserves_server_rows(self):
        self.upgrade("0033_schema_indexes")
        self._seed_check_constraint_rows()
        self.upgrade()
        self.check_current("server")
        self.assertEqual(self.sql("SELECT role,content FROM task_messages").all(), [("user", "keep")])
        self.assertEqual(self.sql("SELECT run_mode FROM pipelines").scalar_one(), "train-detect")
        self.assertEqual(self.sql("SELECT pipeline_id FROM pipeline_runs").scalar_one(), "pipeline")
        with self.assertRaises(IntegrityError):
            self.sql("UPDATE task_messages SET role='invalid'")
        with self.assertRaises(IntegrityError):
            self.sql("UPDATE pipelines SET run_mode='invalid'")

    def test_restore_check_constraints_preserves_console_rows(self):
        self.upgrade("0033_schema_indexes", role="console")
        self._seed_check_constraint_rows("console")
        self.upgrade(role="console")
        self.check_current("console")
        self.assertEqual(self.sql("SELECT role,content FROM task_messages").all(), [("user", "keep")])
        with self.assertRaises(IntegrityError):
            self.sql("UPDATE task_messages SET role='invalid'")

    def test_restore_check_constraints_preserves_legacy_rules(self):
        self.upgrade("0033_schema_indexes")
        operations = Operations(MigrationContext.configure(self.conn))
        for table, condition in (
                ("task_messages", "role IN ('user', 'assistant')"),
                ("pipelines", "run_mode IN ('train', 'detect', 'train-detect')")):
            with operations.batch_alter_table(
                    table, recreate="always", table_args=(CheckConstraint(condition),)):
                pass
        self.conn.commit()
        self._seed_check_constraint_rows()
        before = {table: inspect(self.conn).get_check_constraints(table)
                  for table in ("task_messages", "pipelines")}
        self.assertTrue(all(len(checks) == 1 and checks[0]["name"] is None for checks in before.values()))
        self.upgrade()
        for table, checks in before.items():
            self.assertEqual(inspect(self.conn).get_check_constraints(table), checks)
        self.assertEqual(self.sql("SELECT content FROM task_messages").scalar_one(), "keep")
        self.assertEqual(self.sql("SELECT pipeline_id FROM pipeline_runs").scalar_one(), "pipeline")

    def test_restore_check_constraints_rejects_invalid_data_before_changes(self):
        self.upgrade("0033_schema_indexes")
        self._seed_check_constraint_rows()
        self.sql("UPDATE pipelines SET run_mode='invalid'")
        self.conn.commit()
        with self.assertRaisesRegex(RuntimeError, "invalid run_mode values"):
            self.upgrade()
        self.conn.rollback()
        for table in ("task_messages", "pipelines"):
            self.assertEqual(inspect(self.conn).get_check_constraints(table), [])
        self.assertEqual(self.sql("SELECT version_num FROM alembic_version").scalar_one(),
                         "0033_schema_indexes")
        self.assertEqual(self.sql("SELECT run_mode FROM pipelines").scalar_one(), "invalid")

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

    def test_evidence_import_metadata_upgrade(self):
        self.upgrade("0034_restore_check_constraints")
        self.sql("INSERT INTO rca_evidence_sources (id,userid,name,evidence_type,format,status,"
                 "mapping_json,record_count,created_at,updated_at) VALUES "
                 "('s','alice','demo.log','raw-logs','log','READY','{}',1,'t','t')")
        self.sql("INSERT INTO rca_evidence_records (id,source_id,record_number,source_line_number,"
                 "original_record_json,created_at) VALUES ('r','s',1,7,'{}','t')")
        self.upgrade()
        self.check_current("server")
        self.assertEqual(tuple(self.sql("SELECT id,evidence_type,evidence_type_revision_id,"
                                        "evidence_type_name FROM rca_evidence_sources").one()),
                         ("s", "raw-logs", None, None))
        self.assertEqual(tuple(self.sql("SELECT id,source_id,record_number,source_line_number,"
                                        "original_record_json,record_kind,location_json "
                                        "FROM rca_evidence_records").one()),
                         ("r", "s", 1, 7, "{}", None, "{}"))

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
            # SQLite batch rebuilding can emit equivalent constraints in a
            # different order. Compare reflected definitions on rebuilt tables
            # while retaining the existing exact comparison for other objects.
            inspector = inspect(connection)
            methods = ("get_columns", "get_pk_constraint", "get_foreign_keys",
                       "get_unique_constraints", "get_check_constraints", "get_indexes")
            objects = sql("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
                          "ORDER BY type,name").all()
            return [
                (kind, name, {method: reflection_signature(getattr(inspector, method)(name))
                              for method in methods}
                 if kind == "table" and name in {"pipelines", "task_messages"} else ddl)
                for kind, name, ddl in objects
            ]
