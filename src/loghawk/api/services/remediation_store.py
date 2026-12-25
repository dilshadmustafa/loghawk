"""Owned remediation plans and atomically claimed planning attempts.

Only completed revisions contain reviewable plans. No method executes a Task.
"""
from __future__ import annotations

from datetime import datetime, timedelta, UTC
from hashlib import sha256
from functools import wraps
import json
import logging
import sqlite3
from time import monotonic, sleep
from uuid import uuid4

from sqlalchemy.exc import OperationalError

from loghawk.database.database_layer import connect, DatabaseIntegrityError
from loghawk.database.timestamps import utc_now
from loghawk.api.services import remediation_verification as verification_contracts

ACTIVE = ("QUEUED", "PLANNING")
MANAGERS = {"Administrator", "Power User"}
LEASE_EXPIRED_REASON = (
    "Planning interrupted because the worker lease expired before another renewal was recorded. "
    "Generate a new revision to continue."
)
QUEUED_LEASE_EXPIRED_REASON = (
    "Planning interrupted because the queued revision was not claimed before its lease expired. "
    "Generate a new revision to continue."
)
LEGACY_LEASE_EXPIRED_REASON = "Planning was interrupted before completion. Generate a new revision to continue."
DB_ATTEMPTS = 2
LOG = logging.getLogger(__name__)


class DatabaseBusy(RuntimeError):
    """A short remediation database operation exhausted its lock retries."""


def _retry_db_busy(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        started = monotonic()
        for attempt in range(1, DB_ATTEMPTS + 1):
            try:
                return function(*args, **kwargs)
            except OperationalError as exc:
                original = exc.orig
                code = getattr(original, "sqlite_errorcode", 0) or 0
                if (not isinstance(original, sqlite3.OperationalError)
                        or (code & 255) not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}):
                    raise
                LOG.warning(
                    "Remediation DB contention operation=%s attempt=%s/%s elapsed=%.3fs code=%s",
                    function.__name__, attempt, DB_ATTEMPTS, monotonic()-started, code,
                )
                if attempt == DB_ATTEMPTS:
                    raise DatabaseBusy(
                        "Temporary database lock prevented remediation " + function.__name__
                        + " after bounded retries. Saved sources and activity remain available."
                    ) from exc
                # The failed connection has closed and rolled back before replay.
                sleep(0.25)
    return wrapped


class Conflict(ValueError):
    """A submission or revision conflicts with an existing attempt."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=str)


def digest(value):
    return sha256(encode(value).encode("utf-8")).hexdigest()


def planning_lease_settings():
    """Return the API process's validated planning worker timing settings."""
    from loghawk import config

    return {
        "heartbeat_seconds": config.LH_REMEDIATION_PLANNING_HEARTBEAT_SECONDS,
        "lease_seconds": config.LH_REMEDIATION_PLANNING_LEASE_SECONDS,
    }


def _expiry(seconds=None):
    if seconds is None:
        seconds = planning_lease_settings()["lease_seconds"]
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="microseconds")


def _plan(db, plan_id, user, *, write=False):
    row = db.execute("SELECT * FROM remediation_plans WHERE id=?", (plan_id,)).fetchone()
    if not row or (row["userid"] != user["userid"] and (write or user.get("role") not in MANAGERS)):
        raise PermissionError("Remediation plan not found or access denied.")
    return dict(row)


def _decode(row):
    result = dict(row)
    for key in list(result):
        if key.endswith("_json"):
            raw = result.pop(key)
            result[key[:-5]] = json.loads(raw) if raw is not None else None
    return result


def _public_revision(row, *, progress=False):
    result = _decode(row)
    for key in ("lease_token", "lease_expires_at", "submission_hash", "submission_id", "catalog"):
        result.pop(key, None)
    if progress:
        result.pop("source_snapshot", None)
        result.pop("prompt_snapshot", None)
    return result


def interruption_error_details(error):
    """Keep the underlying error and code without SQL text or bound parameters."""
    cause = error
    for _ in range(4):
        original = getattr(cause, "orig", None)
        if original is not None:
            cause = original
            break
        if cause.__cause__ is None:
            break
        cause = cause.__cause__
    details = {
        "error_type": type(cause).__name__,
        "error_message": (str(cause) or type(cause).__name__)[:1000],
    }
    if getattr(cause, "sqlite_errorcode", None) is not None:
        details["sqlite_errorcode"] = cause.sqlite_errorcode
        details["sqlite_errorname"] = getattr(cause, "sqlite_errorname", None)
    return details


def _record_interruption_event(db, revision_id, timestamp, title, reason, row, details):
    data = {**details, "reason": reason, "last_heartbeat_at": row["heartbeat_at"],
            "lease_expires_at": row["lease_expires_at"]}
    db.execute(
        "INSERT INTO remediation_plan_events "
        "(id,revision_id,kind,status,title,details_json,created_at,completed_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (uuid4().hex, revision_id, "control", "INTERRUPTED", title, encode(data), timestamp, timestamp),
    )


@_retry_db_busy
def expire_stale():
    """Expire only abandoned leases and retain an auditable observation."""
    timestamp = utc_now()
    # Close the read transaction before opening a cleanup write transaction.
    with connect("server") as db:
        stale = db.execute(
            "SELECT id,status,heartbeat_at,lease_expires_at FROM remediation_plan_revisions "
            "WHERE status IN ('QUEUED','PLANNING') AND lease_expires_at < ?",
            (timestamp,),
        ).fetchall()
        unfinished = db.execute(
            "SELECT e.id FROM remediation_plan_events e JOIN remediation_plan_revisions r "
            "ON r.id=e.revision_id WHERE e.status='RUNNING' AND r.status='INTERRUPTED' LIMIT 1"
        ).fetchone()
    if not stale and not unfinished:
        return
    with connect("server") as db:
        for row in stale:
            queued = row["status"] == "QUEUED"
            reason = QUEUED_LEASE_EXPIRED_REASON if queued else LEASE_EXPIRED_REASON
            updated = db.execute(
                "UPDATE remediation_plan_revisions SET status='INTERRUPTED', stop_reason=?, completed_at=? "
                "WHERE id=? AND status=? AND lease_expires_at=? AND lease_expires_at < ?",
                (reason, timestamp, row["id"], row["status"], row["lease_expires_at"], timestamp),
            )
            if updated.rowcount == 1:
                _record_interruption_event(
                    db, row["id"], timestamp, "Queued lease expired" if queued else "Planning lease expired",
                    reason, row, {"reason_code": "queued_lease_expired" if queued else "lease_expired",
                                  "previous_status": row["status"], "detected_at": timestamp},
                )
        db.execute(
            "UPDATE remediation_plan_events SET status='INTERRUPTED', completed_at=? "
            "WHERE status='RUNNING' AND revision_id IN "
            "(SELECT id FROM remediation_plan_revisions WHERE status='INTERRUPTED')",
            (timestamp,),
        )


@_retry_db_busy
def record_interruption(revision_id, token, *, reason, details):
    """Record an owned worker failure, or enrich an already expired attempt.

    A completed, cancelled, or replaced attempt is never overwritten. A generic
    expiry observation can be enriched once by the worker that owned the lease.
    """
    timestamp = utc_now()
    with connect("server") as db:
        condition = "status='PLANNING'"
        parameters = [reason, timestamp, revision_id, token]
        if reason not in {LEASE_EXPIRED_REASON, LEGACY_LEASE_EXPIRED_REASON}:
            condition += (" OR (status='INTERRUPTED' AND stop_reason IN (?,?))")
            parameters.extend((LEASE_EXPIRED_REASON, LEGACY_LEASE_EXPIRED_REASON))
        updated = db.execute(
            "UPDATE remediation_plan_revisions SET status='INTERRUPTED', stop_reason=?, "
            "completed_at=COALESCE(completed_at,?) WHERE id=? AND lease_token=? AND (" + condition + ")",
            parameters,
        )
        if updated.rowcount != 1:
            return False
        row = db.execute(
            "SELECT heartbeat_at,lease_expires_at FROM remediation_plan_revisions WHERE id=?",
            (revision_id,),
        ).fetchone()
        db.execute(
            "UPDATE remediation_plan_events SET status='INTERRUPTED',completed_at=? "
            "WHERE revision_id=? AND status='RUNNING'",
            (timestamp, revision_id),
        )
        _record_interruption_event(db, revision_id, timestamp, "Planning interruption recorded",
                                   reason, row, details)
    return True


def existing_submission(submission_id, submission_hash, user):
    with connect("server") as db:
        row = db.execute(
            "SELECT r.id,r.plan_id,r.submission_hash,p.userid FROM remediation_plan_revisions r "
            "JOIN remediation_plans p ON p.id=r.plan_id WHERE r.submission_id=?", (submission_id,)
        ).fetchone()
    if row is None:
        return None
    if row["userid"] != user["userid"] or row["submission_hash"] != submission_hash:
        raise Conflict("This submission ID was already used with different inputs.")
    return {"plan_id": row["plan_id"], "revision_id": row["id"], "created": False}


def save_revision(*, user, submission_id, submission_hash, title, investigation_id,
                  instructions, source_snapshot, settings, prompts, catalog,
                  plan_id=None, base_revision_id=None, model_plan=None, validated_plan=None,
                  planning_evidence=None):
    expire_stale()
    existing = existing_submission(submission_id, submission_hash, user)
    if existing:
        return existing
    key, revision_id, timestamp = plan_id or uuid4().hex, uuid4().hex, utc_now()
    status = validated_plan["status"] if validated_plan is not None else "QUEUED"
    try:
        with connect("server") as db:
            if plan_id:
                _plan(db, key, user, write=True)
                if not db.execute("SELECT id FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                                  (base_revision_id, key)).fetchone():
                    raise Conflict("The selected base revision does not belong to this plan.")
                if db.execute("SELECT id FROM remediation_plan_revisions WHERE plan_id=? "
                              "AND status IN ('QUEUED','PLANNING')", (key,)).fetchone():
                    raise Conflict("This plan already has an active planning attempt.")
                number = db.execute("SELECT COALESCE(MAX(number),0)+1 AS n FROM remediation_plan_revisions "
                                    "WHERE plan_id=?", (key,)).fetchone()["n"]
            else:
                number = 1
                db.execute("INSERT INTO remediation_plans "
                           "(id,userid,title,investigation_id,created_at,updated_at) VALUES (?,?,?,?,?,?)",
                           (key, user["userid"], title, investigation_id, timestamp, timestamp))
            db.execute(
                "INSERT INTO remediation_plan_revisions "
                "(id,plan_id,number,base_revision_id,submission_id,submission_hash,status,instructions,"
                "source_snapshot_json,settings_json,prompt_snapshot_json,catalog_json,planning_evidence_json,model_plan_json,"
                "plan_json,plan_sha256,created_at,completed_at,heartbeat_at,lease_expires_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (revision_id,key,number,base_revision_id,submission_id,submission_hash,status,instructions,
                 encode(source_snapshot),encode(settings),encode(prompts),encode(catalog),encode(planning_evidence or {}),
                 encode(model_plan) if model_plan is not None else None,
                 encode(validated_plan) if validated_plan is not None else None,
                 digest(validated_plan) if validated_plan is not None else None,
                 timestamp,timestamp if validated_plan is not None else None,timestamp,_expiry()),
            )
            db.execute("UPDATE remediation_plans SET updated_at=? WHERE id=?", (timestamp,key))
    except DatabaseIntegrityError as exc:
        duplicate = existing_submission(submission_id, submission_hash, user)
        if duplicate:
            return duplicate
        raise Conflict("Another revision was saved at the same time. Refresh this plan.") from exc
    return {"plan_id": key, "revision_id": revision_id, "created": True}


def private_revision(plan_id, revision_id, user):
    with connect("server") as db:
        _plan(db, plan_id, user, write=True)
        row = db.execute("SELECT * FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                         (revision_id,plan_id)).fetchone()
    if not row:
        raise PermissionError("Remediation revision not found.")
    return _decode(row)


def claim(revision_id):
    expire_stale()
    token, timestamp = uuid4().hex, utc_now()
    with connect("server") as db:
        claimed = db.execute(
            "UPDATE remediation_plan_revisions SET status='PLANNING', lease_token=?, "
            "started_at=?, heartbeat_at=?, lease_expires_at=? WHERE id=? AND status='QUEUED'",
            (token,timestamp,timestamp,_expiry(),revision_id),
        )
        if claimed.rowcount != 1:
            return None
        row = db.execute("SELECT * FROM remediation_plan_revisions WHERE id=?", (revision_id,)).fetchone()
    return token, _decode(row)


def request_stop(plan_id, revision_id, user):
    """Stop only the owner's selected active revision; repeated requests are harmless."""
    timestamp = utc_now()
    reason = ("Planning stopped by user. Saved sources and activity remain available. "
              "Generate a new revision to continue.")
    with connect("server") as db:
        _plan(db, plan_id, user, write=True)
        changed = db.execute(
            "UPDATE remediation_plan_revisions SET status='CANCELLED', stop_reason=?, "
            "completed_at=?, heartbeat_at=?, lease_token=NULL, lease_expires_at=NULL "
            "WHERE id=? AND plan_id=? AND status IN ('QUEUED','PLANNING')",
            (reason, timestamp, timestamp, revision_id, plan_id),
        )
        if changed.rowcount == 1:
            db.execute("UPDATE remediation_plan_events SET status='CANCELLED', completed_at=? "
                       "WHERE revision_id=? AND status='RUNNING'", (timestamp, revision_id))
            db.execute("INSERT INTO remediation_plan_events "
                       "(id,revision_id,kind,status,title,details_json,created_at,completed_at) "
                       "VALUES (?,?,?,?,?,?,?,?)",
                       (uuid4().hex, revision_id, "control", "COMPLETED", "Planning stopped by user",
                        encode({"reason": reason, "requested_by": user["userid"]}), timestamp, timestamp))
            db.execute("UPDATE remediation_plans SET updated_at=? WHERE id=?", (timestamp, plan_id))
        elif not db.execute("SELECT id FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                            (revision_id, plan_id)).fetchone():
            raise PermissionError("Remediation revision not found.")
    return detail(plan_id, user, revision_id)


@_retry_db_busy
def raise_if_inactive(revision_id, token):
    """Check persisted ownership so Stop also reaches workers in another API process."""
    with connect("server") as db:
        row = db.execute("SELECT status,lease_token,lease_expires_at "
                         "FROM remediation_plan_revisions WHERE id=?", (revision_id,)).fetchone()
    if not row or row["status"] != "PLANNING" or row["lease_token"] != token:
        raise Conflict("Remediation planning stopped or its lease was lost.")
    remaining = (datetime.fromisoformat(row["lease_expires_at"]) - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise Conflict("Remediation planning lease expired; this worker stopped.")
    return remaining


@_retry_db_busy
def _renew_planning_lease(revision_id, token, *, evidence_json=None):
    """Renew an owned lease using a conditional update and ordinary transaction."""
    for _ in range(5):
        with connect("server") as db:
            row = db.execute(
                "SELECT lease_expires_at FROM remediation_plan_revisions "
                "WHERE id=? AND lease_token=? AND status='PLANNING'",
                (revision_id, token),
            ).fetchone()
            if not row or not row["lease_expires_at"]:
                return False
            previous_expiry = row["lease_expires_at"]
            expiry = datetime.fromisoformat(previous_expiry)
            timestamp = utc_now()
            if expiry <= datetime.fromisoformat(timestamp):
                return False

            assignments = "heartbeat_at=?, lease_expires_at=?"
            values = [timestamp, _expiry()]
            if evidence_json is not None:
                assignments += ", planning_evidence_json=?"
                values.append(evidence_json)
            values.extend((revision_id, token, previous_expiry))
            updated = db.execute(
                f"UPDATE remediation_plan_revisions SET {assignments} "
                "WHERE id=? AND lease_token=? AND status='PLANNING' AND lease_expires_at=?",
                values,
            )
            if updated.rowcount != 1:
                # Another action may have renewed the same lease. Read its
                # current value and retry without overwriting newer ownership.
                continue
            # An ordinary UPDATE may wait for a writer lock. Never commit a
            # renewal (or evidence checkpoint) after its previous lease expired.
            if expiry <= datetime.fromisoformat(utc_now()):
                db.rollback()
                return False
            return True
    raise DatabaseBusy("Remediation planning lease changed concurrently; retry within its valid lease.")


def heartbeat(revision_id, token):
    return _renew_planning_lease(revision_id, token)


@_retry_db_busy
def event(revision_id, token, kind, title, details, *, status="RUNNING", event_id=None):
    key = event_id or uuid4().hex
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        timestamp = utc_now()
        # A lease heartbeat also serializes event writes against finalization.
        lease = db.execute("UPDATE remediation_plan_revisions SET heartbeat_at=?,lease_expires_at=? "
                           "WHERE id=? AND lease_token=? AND status='PLANNING' AND lease_expires_at>?",
                           (timestamp,_expiry(),revision_id,token,timestamp))
        if lease.rowcount != 1:
            raise Conflict("This planning attempt no longer owns its revision.")
        if event_id:
            updated = db.execute(
                "UPDATE remediation_plan_events SET status=?,details_json=?,completed_at=? "
                "WHERE id=? AND revision_id=?",
                (status,encode(details),timestamp if status != "RUNNING" else None,key,revision_id),
            )
            if updated.rowcount != 1:
                raise Conflict("Planning event no longer exists.")
        else:
            db.execute("INSERT INTO remediation_plan_events "
                       "(id,revision_id,kind,status,title,details_json,created_at,completed_at) "
                       "VALUES (?,?,?,?,?,?,?,?)",
                       (key,revision_id,kind,status,title,encode(details),timestamp,
                        timestamp if status != "RUNNING" else None))
    return key


def checkpoint(revision_id, token, planning_evidence):
    """Persist newly retrieved evidence and provenance while retaining lease ownership."""
    if not _renew_planning_lease(revision_id, token, evidence_json=encode(planning_evidence)):
        raise Conflict("This planning attempt no longer owns its revision.")


@_retry_db_busy
def finish(revision_id, token, *, model_plan=None, validated_plan=None, error=None, planning_evidence=None):
    status = validated_plan["status"] if validated_plan is not None else "FAILED"
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        timestamp = utc_now()
        result = db.execute(
            "UPDATE remediation_plan_revisions SET status=?,model_plan_json=?,plan_json=?,plan_sha256=?,"
            "stop_reason=?,completed_at=?,heartbeat_at=?,planning_evidence_json=?,lease_token=NULL WHERE id=? AND lease_token=? "
            "AND status='PLANNING' AND lease_expires_at>?",
            (status,encode(model_plan) if model_plan is not None else None,
             encode(validated_plan) if validated_plan is not None else None,
             digest(validated_plan) if validated_plan is not None else None,error,timestamp,timestamp,
             encode(planning_evidence or {}),
             revision_id,token,timestamp),
        )
        if result.rowcount != 1:
            return False
        db.execute("UPDATE remediation_plans SET updated_at=? WHERE id="
                   "(SELECT plan_id FROM remediation_plan_revisions WHERE id=?)", (timestamp,revision_id))
        db.execute("UPDATE remediation_plan_events SET status='FAILED',completed_at=? "
                   "WHERE revision_id=? AND status='RUNNING'", (timestamp,revision_id))
    return True


def _approval_revision(db, plan_id, revision_id, user, *, owner=False):
    _plan(db, plan_id, user, write=owner)
    row = db.execute("SELECT * FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                     (revision_id, plan_id)).fetchone()
    if row is None:
        raise PermissionError("Remediation revision not found.")
    return row


def _approval_ready(row):
    if row["status"] != "READY_FOR_REVIEW" or not row["plan_json"] or not row["plan_sha256"]:
        return False
    try:
        plan = json.loads(row["plan_json"])
        return (isinstance(plan, dict) and plan.get("status") == "READY_FOR_REVIEW"
                and bool(plan.get("steps")) and not plan.get("blockers")
                and not verification_contracts.plan_issues(plan)
                and digest(plan) == row["plan_sha256"])
    except (ValueError, TypeError, RecursionError):
        return False


def _current_approval(db, revision_id):
    # Follow the decision chain rather than assuming wall-clock ordering.
    return db.execute(
        "SELECT a.* FROM remediation_plan_approvals a WHERE a.revision_id=? "
        "AND NOT EXISTS (SELECT 1 FROM remediation_plan_approvals successor "
        "WHERE successor.revision_id=a.revision_id AND successor.previous_decision_id=a.id)",
        (revision_id,),
    ).fetchone()


def _public_approval(row):
    return {key: value for key, value in dict(row).items() if key != "submission_hash"} if row else None


def _approval_info(db, row, *, history=False):
    latest = _current_approval(db, row["id"])
    status = latest["decision"] if latest else "NOT_APPROVED"
    if status == "APPROVED" and (
            latest["plan_sha256"] != row["plan_sha256"] or not _approval_ready(row)):
        status = "STALE"
    result = {"status": status, "decision": _public_approval(latest)}
    if history:
        rows = db.execute(
            "SELECT * FROM remediation_plan_approvals WHERE revision_id=? "
            "ORDER BY created_at DESC,id DESC LIMIT 51", (row["id"],),
        ).fetchall()
        result.update(history=[_public_approval(item) for item in rows[:50]],
                      history_has_more=len(rows) > 50)
    return result


@_retry_db_busy
def record_approval(plan_id, revision_id, user, *, decision, submission_id,
                    expected_plan_sha256, expected_decision_id=None, comment=""):
    if user.get("role") not in MANAGERS:
        raise PermissionError("Only Administrators and Power Users can approve or revoke remediation plans.")
    if decision not in {"APPROVED", "REVOKED"}:
        raise ValueError("Unknown remediation approval decision.")
    fingerprint = digest({
        "plan_id": plan_id, "revision_id": revision_id, "userid": user["userid"],
        "decision": decision, "expected_plan_sha256": expected_plan_sha256,
        "expected_decision_id": expected_decision_id, "comment": comment,
    })
    try:
        with connect("server") as db:
            db.execute("BEGIN IMMEDIATE")
            _plan(db, plan_id, user)
            # Serialize decisions on this revision for SQLite and PostgreSQL.
            locked = db.execute(
                "UPDATE remediation_plan_revisions SET plan_sha256=plan_sha256 "
                "WHERE id=? AND plan_id=?", (revision_id, plan_id))
            if locked.rowcount != 1:
                raise PermissionError("Remediation revision not found.")
            row = _approval_revision(db, plan_id, revision_id, user)
            existing = db.execute("SELECT * FROM remediation_plan_approvals WHERE id=?",
                                  (submission_id,)).fetchone()
            if existing:
                if existing["submission_hash"] != fingerprint:
                    raise Conflict("This approval submission ID was already used with different inputs.")
                return {"decision_id": existing["id"], "created": False}
            latest = _current_approval(db, revision_id)
            if (latest["id"] if latest else None) != expected_decision_id:
                raise Conflict("Approval changed since this page was loaded. Refresh and review it again.")
            if decision == "APPROVED":
                issues = verification_contracts.plan_issues(json.loads(row["plan_json"] or "{}"))
                if issues:
                    raise Conflict("Verification requires review before approval: " + " ".join(issues[:3]))
                if not _approval_ready(row):
                    raise Conflict("Resolve the plan's NEEDS_INPUT items and save a ready revision before approval.")
                if row["plan_sha256"] != expected_plan_sha256:
                    raise Conflict("The reviewed plan hash does not match this revision. Refresh and review it again.")
                if latest and latest["decision"] == "APPROVED":
                    raise Conflict("This revision is already approved.")
            elif not latest or latest["decision"] != "APPROVED":
                raise Conflict("This revision has no active approval to revoke.")
            elif latest["plan_sha256"] != expected_plan_sha256:
                raise Conflict("The approval hash changed. Refresh and review it again.")
            db.execute(
                "INSERT INTO remediation_plan_approvals "
                "(id,revision_id,plan_sha256,decision,userid,role,comment,previous_decision_id,"
                "submission_hash,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (submission_id, revision_id, expected_plan_sha256, decision, user["userid"],
                 user["role"], comment, expected_decision_id, fingerprint, utc_now()),
            )
    except DatabaseIntegrityError as exc:
        raise Conflict("Approval changed concurrently. Refresh and review the saved decision.") from exc
    return {"decision_id": submission_id, "created": True}


def require_execution_approval(db, plan_id, revision_id, user, *, decision_id, plan_sha256):
    """Shared gate for the execution transaction; this function dispatches nothing."""
    _plan(db, plan_id, user, write=True)
    locked = db.execute(
        "UPDATE remediation_plan_revisions SET plan_sha256=plan_sha256 "
        "WHERE id=? AND plan_id=?", (revision_id, plan_id))
    if locked.rowcount != 1:
        raise PermissionError("Remediation revision not found.")
    row = _approval_revision(db, plan_id, revision_id, user, owner=True)
    issues = verification_contracts.plan_issues(json.loads(row["plan_json"] or "{}"))
    if issues:
        raise Conflict("Verification requires review before execution: " + " ".join(issues[:3]))
    approval = _approval_info(db, row)
    latest = approval["decision"]
    if (approval["status"] != "APPROVED" or not latest
            or latest["id"] != decision_id or row["plan_sha256"] != plan_sha256):
        raise Conflict("Execution requires the owner's exact approved, ready remediation revision.")
    return _decode(row)


def detail(plan_id, user, revision_id=None, *, progress=False):
    expire_stale()
    with connect("server") as db:
        result = _plan(db, plan_id, user)
        revisions = db.execute(
            "SELECT id,number,status,instructions,created_at,started_at,completed_at,stop_reason "
            "FROM remediation_plan_revisions WHERE plan_id=? ORDER BY number DESC", (plan_id,)
        ).fetchall()
        selected = revision_id or (revisions[0]["id"] if revisions else None)
        row = db.execute("SELECT * FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                         (selected,plan_id)).fetchone()
        if row is None:
            raise PermissionError("Remediation revision not found.")
        events = db.execute("SELECT * FROM remediation_plan_events WHERE revision_id=? ORDER BY created_at,id",
                            (selected,)).fetchall()
        approval = _approval_info(db, row, history=not progress)
    result.update(can_modify=result["userid"]==user["userid"],revisions=[dict(r) for r in revisions],
                  revision=_public_revision(row,progress=progress),events=[_decode(e) for e in events],
                  server_time=utc_now(), approval=approval,
                  verification_issues=verification_contracts.plan_issues(json.loads(row["plan_json"] or "{}"))
                                      if row["plan_json"] else [],
                  can_approve=user.get("role") in MANAGERS and _approval_ready(row)
                              and not (approval["decision"]
                                       and approval["decision"]["decision"] == "APPROVED"),
                  can_revoke_approval=user.get("role") in MANAGERS
                                      and bool(approval["decision"])
                                      and approval["decision"]["decision"] == "APPROVED")
    return result


def listing(user, *, query="", status="", offset=0, limit=25):
    expire_stale()
    clauses, values = [], []
    if user.get("role") not in MANAGERS:
        clauses.append("p.userid=?")
        values.append(user["userid"])
    if query.strip():
        # Escape LIKE metacharacters so search text cannot change search semantics.
        term = query.strip().lower().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        clauses.append("(LOWER(p.title) LIKE ? ESCAPE '!' OR LOWER(p.userid) LIKE ? ESCAPE '!')")
        values.extend(("%"+term+"%", "%"+term+"%"))
    if status:
        clauses.append("r.status=?")
        values.append(status)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect("server") as db:
        rows = db.execute(
            "SELECT p.*,r.status,r.number AS revision_number FROM remediation_plans p "
            "JOIN remediation_plan_revisions r ON r.plan_id=p.id AND r.number="
            "(SELECT MAX(r2.number) FROM remediation_plan_revisions r2 WHERE r2.plan_id=p.id)"
            +where+" ORDER BY p.updated_at DESC,p.id LIMIT ? OFFSET ?", (*values,limit+1,offset)
        ).fetchall()
    return {"items":[dict(r) for r in rows[:limit]],
            "next_offset":offset+limit if len(rows)>limit else None}
