"""Isolated regression tests for failed database commit recovery."""

from datetime import UTC, datetime, timedelta
import json
import sqlite3
import tempfile
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine, event
from sqlalchemy.exc import OperationalError

import loghawk
from loghawk.database import database_layer as db
from loghawk.api.services import remediation_store


class FailedCommitRecovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="loghawk-failed-commit-")
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "transactions.sqlite3"
        self.engine = create_engine(
            f"sqlite:///{path.as_posix()}",
            connect_args={"timeout": 0.05, "check_same_thread": False},
            pool_pre_ping=True,
        )
        self.addCleanup(self.engine.dispose)
        with self.engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE example (value INTEGER NOT NULL)")
            connection.exec_driver_sql("INSERT INTO example VALUES (0)")

    def _write(self, value, *, explicit_begin):
        with db.connect("server") as connection:
            if explicit_begin:
                connection.execute("BEGIN IMMEDIATE")
            connection.execute("UPDATE example SET value=value+?", (value,))

    def _check_commit_lock(self, explicit_begin):
        checked_in = []

        @event.listens_for(self.engine, "checkin")
        def checkin(driver, _record):
            checked_in.append(None if driver is None else driver.in_transaction)

        with (patch.object(db, "get_engine", return_value=self.engine),
              patch.object(db, "initialize_database", return_value=None)):
            with self.engine.connect() as reader:
                reader.exec_driver_sql("BEGIN")
                reader.exec_driver_sql("SELECT value FROM example").all()
                # A concurrent reader in rollback-journal mode permits the
                # writer's UPDATE but blocks COMMIT.
                with self.assertRaises(OperationalError) as failure:
                    self._write(10, explicit_begin=explicit_begin)
                self.assertEqual(failure.exception.orig.sqlite_errorcode & 255, sqlite3.SQLITE_BUSY)
                self.assertIsNone(failure.exception.statement)
                self.assertIn(None, checked_in)  # Physical writer connection discarded.
                reader.rollback()
                # Keep the reader checked out so the pool must supply a clean
                # writer rather than masking a contaminated writer connection.
                self._write(1, explicit_begin=explicit_begin)
            with self.engine.connect() as connection:
                self.assertEqual(connection.exec_driver_sql("SELECT value FROM example").scalar_one(), 1)
        self.assertNotIn(True, checked_in)

    def test_remediation_style_write_after_failed_commit(self):
        self._check_commit_lock(explicit_begin=True)

    def test_rca_style_write_after_failed_commit(self):
        self._check_commit_lock(explicit_begin=False)

    def test_deferred_integrity_failure_preserves_memory_database(self):
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            connection.exec_driver_sql("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
            connection.exec_driver_sql("CREATE TABLE child (pid INTEGER REFERENCES parent(id) "
                                       "DEFERRABLE INITIALLY DEFERRED)")
            connection.exec_driver_sql("INSERT INTO parent VALUES (1)")
            connection.commit()
        with (patch.object(db, "get_engine", return_value=engine),
              patch.object(db, "initialize_database", return_value=None)):
            with self.assertRaises(db.DatabaseIntegrityError):
                with db.connect("server") as connection:
                    connection.execute("INSERT INTO child VALUES (999)")
            with db.connect("server") as connection:
                self.assertEqual(connection.execute("SELECT id FROM parent").fetchone()["id"], 1)
                self.assertEqual(connection.execute("SELECT pid FROM child").fetchall(), [])
                connection.execute("INSERT INTO child VALUES (1)")
            with db.connect("server") as connection:
                self.assertEqual(connection.execute("SELECT pid FROM child").fetchone()["pid"], 1)


class RemediationLeaseRecovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="loghawk-lease-")
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lease.sqlite3"
        self.engine = create_engine(
            f"sqlite:///{path.as_posix()}",
            connect_args={"timeout": 0.05, "check_same_thread": False},
        )
        self.addCleanup(self.engine.dispose)
        self.expires = datetime.now(UTC) + timedelta(seconds=90)
        timing = patch.object(remediation_store, "planning_lease_settings",
                              return_value={"heartbeat_seconds": 600, "lease_seconds": 900})
        timing.start()
        self.addCleanup(timing.stop)
        with self.engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE remediation_plan_revisions (id TEXT PRIMARY KEY, status TEXT, "
                "lease_token TEXT, lease_expires_at TEXT, heartbeat_at TEXT, planning_evidence_json TEXT)")
            connection.exec_driver_sql(
                "INSERT INTO remediation_plan_revisions VALUES (?, ?, ?, ?, ?, ?)",
                ("revision", "PLANNING", "owner", self.expires.isoformat(),
                 datetime.now(UTC).isoformat(), "{}"))
        for name, value in (("get_engine", self.engine), ("initialize_database", None)):
            mocker = patch.object(db, name, return_value=value)
            mocker.start()
            self.addCleanup(mocker.stop)

    def _row(self):
        with self.engine.connect() as connection:
            return connection.exec_driver_sql(
                "SELECT * FROM remediation_plan_revisions WHERE id='revision'").mappings().one()

    def test_heartbeat_and_checkpoint_use_ordinary_updates(self):
        statements = []

        @event.listens_for(self.engine, "before_cursor_execute")
        def capture(_conn, _cursor, statement, _params, _context, _many):
            statements.append(statement)

        self.assertTrue(remediation_store.heartbeat("revision", "owner"))
        row = self._row()
        self.assertGreater(datetime.fromisoformat(row["lease_expires_at"]), self.expires)
        duration = (datetime.fromisoformat(row["lease_expires_at"])
                    - datetime.fromisoformat(row["heartbeat_at"])).total_seconds()
        self.assertAlmostEqual(duration, 900, delta=1)
        remediation_store.checkpoint("revision", "owner", {"evidence": ["E1"]})
        self.assertEqual(json.loads(self._row()["planning_evidence_json"]), {"evidence": ["E1"]})
        self.assertFalse(any(statement.strip().upper().startswith("BEGIN IMMEDIATE")
                             for statement in statements))

    def test_expired_or_foreign_lease_is_not_renewed(self):
        original = dict(self._row())
        self.assertFalse(remediation_store.heartbeat("revision", "wrong-token"))
        with self.assertRaises(remediation_store.Conflict):
            remediation_store.checkpoint("revision", "wrong-token", {"discard": True})
        self.assertEqual(dict(self._row()), original)
        with self.engine.begin() as connection:
            connection.exec_driver_sql(
                "UPDATE remediation_plan_revisions SET lease_expires_at=?",
                ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(),))
        expired = dict(self._row())
        self.assertFalse(remediation_store.heartbeat("revision", "owner"))
        self.assertEqual(dict(self._row()), expired)

    def test_lease_expiring_while_update_waits_rolls_back(self):
        before = dict(self._row())
        timestamps = [(self.expires - timedelta(milliseconds=1)).isoformat(),
                      (self.expires + timedelta(milliseconds=1)).isoformat()]
        with patch.object(remediation_store, "utc_now", side_effect=timestamps):
            self.assertFalse(remediation_store.heartbeat("revision", "owner"))
        self.assertEqual(dict(self._row()), before)

    def test_concurrent_renewal_retries_conditional_update(self):
        renewals = []
        replacement = (datetime.now(UTC) + timedelta(seconds=105)).isoformat()

        @event.listens_for(self.engine, "before_cursor_execute")
        def race(_conn, _cursor, statement, _params, _context, _many):
            if statement.startswith("UPDATE remediation_plan_revisions SET heartbeat_at=") and not renewals:
                renewals.append(True)
                # A second worker activity renews the same revision between
                # our read and update. The old expiry must not overwrite it.
                with self.engine.begin() as other:
                    other.exec_driver_sql(
                        "UPDATE remediation_plan_revisions SET lease_expires_at=?", (replacement,))

        self.assertTrue(remediation_store.heartbeat("revision", "owner"))
        self.assertEqual(len(renewals), 1)
        self.assertGreater(datetime.fromisoformat(self._row()["lease_expires_at"]),
                           datetime.fromisoformat(replacement))

    def test_temporary_writer_contention_recovers(self):
        with self.engine.connect() as blocker:
            blocker.exec_driver_sql("BEGIN IMMEDIATE")
            # Release the competing writer when the bounded retry backs off.
            with patch.object(remediation_store, "sleep", side_effect=lambda _seconds: blocker.rollback()) as pause:
                self.assertTrue(remediation_store.heartbeat("revision", "owner"))
                pause.assert_called_once()
        self.assertGreater(datetime.fromisoformat(self._row()["lease_expires_at"]), self.expires)


class RemediationLeaseSettings(unittest.TestCase):
    def test_lease_settings_use_loaded_configuration(self):
        # Avoid importing the application configuration and creating its
        # storage directories in the isolated database CI job.
        config = SimpleNamespace(LH_REMEDIATION_PLANNING_HEARTBEAT_SECONDS=300,
                                 LH_REMEDIATION_PLANNING_LEASE_SECONDS=450)
        with patch.object(loghawk, "config", config, create=True):
            self.assertEqual(remediation_store.planning_lease_settings(),
                             {"heartbeat_seconds": 300, "lease_seconds": 450})
            before = datetime.now(UTC)
            expiry = datetime.fromisoformat(remediation_store._expiry())
            self.assertAlmostEqual((expiry - before).total_seconds(), 450, delta=1)


class RemediationInterruptionDiagnostics(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        self.addCleanup(self.engine.dispose)
        self.heartbeat = datetime.now(UTC) - timedelta(minutes=16)
        self.expiry = self.heartbeat + timedelta(minutes=15)
        with self.engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE remediation_plan_revisions (id TEXT PRIMARY KEY,status TEXT,lease_token TEXT,"
                "lease_expires_at TEXT,heartbeat_at TEXT,stop_reason TEXT,completed_at TEXT)")
            connection.exec_driver_sql(
                "CREATE TABLE remediation_plan_events (id TEXT PRIMARY KEY,revision_id TEXT,kind TEXT,"
                "status TEXT,title TEXT,details_json TEXT,created_at TEXT,completed_at TEXT)")
            connection.exec_driver_sql(
                "INSERT INTO remediation_plan_revisions VALUES (?,?,?,?,?,?,?)",
                ("revision", "PLANNING", "owner", self.expiry.isoformat(), self.heartbeat.isoformat(), None, None))
            connection.exec_driver_sql(
                "INSERT INTO remediation_plan_events VALUES (?,?,?,?,?,?,?,?)",
                ("model", "revision", "model", "RUNNING", "Finalizing plan", "{}",
                 self.heartbeat.isoformat(), None))
        for name, value in (("get_engine", self.engine), ("initialize_database", None)):
            mocker = patch.object(db, name, return_value=value)
            mocker.start()
            self.addCleanup(mocker.stop)

    def _row(self):
        with self.engine.connect() as connection:
            return dict(connection.exec_driver_sql("SELECT * FROM remediation_plan_revisions").mappings().one())

    def _control_events(self):
        with self.engine.connect() as connection:
            return [json.loads(row[0]) for row in connection.exec_driver_sql(
                "SELECT details_json FROM remediation_plan_events WHERE kind='control' ORDER BY created_at,id")]

    def test_expiry_records_utc_heartbeat_and_is_idempotent(self):
        remediation_store.expire_stale()
        row = self._row()
        self.assertEqual(row["status"], "INTERRUPTED")
        self.assertEqual(row["stop_reason"], remediation_store.LEASE_EXPIRED_REASON)
        events = self._control_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reason_code"], "lease_expired")
        self.assertEqual(events[0]["last_heartbeat_at"], self.heartbeat.isoformat())
        self.assertEqual(events[0]["lease_expires_at"], self.expiry.isoformat())
        with self.engine.connect() as connection:
            self.assertEqual(connection.exec_driver_sql(
                "SELECT status FROM remediation_plan_events WHERE id='model'").scalar_one(), "INTERRUPTED")
        remediation_store.expire_stale()
        self.assertEqual(self._control_events(), events)

    def test_specific_failure_enriches_prior_expiry_once(self):
        remediation_store.expire_stale()
        completed = self._row()["completed_at"]
        reason = "Planning interrupted because heartbeat failed: database is locked."
        self.assertTrue(remediation_store.record_interruption(
            "revision", "owner", reason=reason, details={"reason_code": "heartbeat_failed"}))
        self.assertEqual(self._row()["stop_reason"], reason)
        self.assertEqual(self._row()["completed_at"], completed)
        events = self._control_events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[-1]["reason_code"], "heartbeat_failed")
        self.assertFalse(remediation_store.record_interruption(
            "revision", "owner", reason=remediation_store.LEASE_EXPIRED_REASON, details={}))
        self.assertFalse(remediation_store.record_interruption(
            "revision", "owner", reason="another error", details={}))
        self.assertEqual(self._control_events(), events)

    def test_active_failure_records_owned_interruption(self):
        future = (datetime.now(UTC) + timedelta(minutes=15)).isoformat()
        with self.engine.begin() as connection:
            connection.exec_driver_sql("UPDATE remediation_plan_revisions SET lease_expires_at=?", (future,))
        reason = "Planning heartbeat failed."
        self.assertTrue(remediation_store.record_interruption(
            "revision", "owner", reason=reason, details={"reason_code": "heartbeat_failed"}))
        self.assertEqual(self._row()["status"], "INTERRUPTED")
        self.assertEqual(self._row()["stop_reason"], reason)
        event_data = self._control_events()[0]
        self.assertEqual(event_data["lease_expires_at"], future)

    def test_cancelled_completed_or_replaced_workers_cannot_overwrite_history(self):
        for status, token in (("CANCELLED", None), ("READY_FOR_REVIEW", None), ("PLANNING", "new-owner")):
            with self.subTest(status=status):
                with self.engine.begin() as connection:
                    connection.exec_driver_sql(
                        "UPDATE remediation_plan_revisions SET status=?,lease_token=?,stop_reason='preserve'",
                        (status, token))
                self.assertFalse(remediation_store.record_interruption(
                    "revision", "owner", reason="stale worker error", details={}))
                self.assertEqual(self._row()["stop_reason"], "preserve")
        self.assertEqual(self._control_events(), [])

    def test_database_error_details_exclude_query_and_parameters(self):
        original = sqlite3.OperationalError("database is locked")
        original.sqlite_errorcode = sqlite3.SQLITE_BUSY
        original.sqlite_errorname = "SQLITE_BUSY"
        try:
            try:
                raise OperationalError("UPDATE confidential_table", ("sensitive-token",), original)
            except OperationalError as exc:
                raise remediation_store.DatabaseBusy("database contention") from exc
        except remediation_store.DatabaseBusy as exc:
            details = remediation_store.interruption_error_details(exc)
        self.assertEqual(details["error_type"], "OperationalError")
        self.assertEqual(details["error_message"], "database is locked")
        self.assertEqual(details["sqlite_errorcode"], sqlite3.SQLITE_BUSY)
        self.assertEqual(details["sqlite_errorname"], "SQLITE_BUSY")
        self.assertNotIn("sensitive-token", json.dumps(details))
        self.assertNotIn("confidential_table", json.dumps(details))


if __name__ == "__main__":
    unittest.main()
