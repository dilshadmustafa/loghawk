"""Durable direct execution claims and receipts; no tasks run in transactions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, UTC
import math
from uuid import uuid4

from loghawk.api.services import remediation_store as plans
from loghawk.database.database_layer import connect, DatabaseIntegrityError
from loghawk.database.timestamps import utc_now
from loghawk.lhrunner import DEFAULT_TIMEOUT_SECONDS

ACTIVE = ("QUEUED", "RUNNING")
SUCCESS = {"execute": "VERIFIED", "dry_run": "PREVIEW_COMPLETED"}
LEASE_SECONDS = max(900, DEFAULT_TIMEOUT_SECONDS + 120)


def _success_state(plan, step_id, mode):
    step = next(item for item in plan["steps"] if item["step_id"] == step_id)
    return ("PREVIEW_COMPLETED" if mode == "dry_run" else
            "VERIFIED" if step.get("verification_requested", True) else "APPLIED")


def _verification_summary(execution, snapshot):
    selected = set(execution["step_ids"])
    steps = [item for item in snapshot["plan"]["steps"] if item["step_id"] in selected]
    return {"requested_steps": sum(item.get("verification_requested", True) for item in steps),
            "not_requested_steps": sum(not item.get("verification_requested", True) for item in steps)}


def _expiry():
    return (datetime.now(UTC) + timedelta(seconds=LEASE_SECONDS)).isoformat(timespec="microseconds")


def _row(db, execution_id):
    row = db.execute("SELECT * FROM remediation_executions WHERE id=?", (execution_id,)).fetchone()
    if not row:
        raise ValueError("Remediation execution not found.")
    return plans._decode(row)


def _user(db, userid):
    user = db.execute("SELECT userid,role,active FROM auth_users WHERE userid=?", (userid,)).fetchone()
    if not user or not user["active"] or user["role"] not in {"Administrator", "Power User", "User"}:
        raise PermissionError("The execution owner is no longer an active authorized user.")
    return dict(user)


def _gate(db, execution):
    revision = plans.require_execution_approval(
        db, execution["plan_id"], execution["revision_id"], _user(db, execution["userid"]),
        decision_id=execution["approval_id"], plan_sha256=execution["plan_sha256"])
    if (plans.digest(execution["snapshot"]["plan"]) != execution["plan_sha256"]
            or revision["plan_sha256"] != execution["plan_sha256"]):
        raise plans.Conflict("The execution snapshot does not match the exact approved revision.")


def _lock(db, execution_id, *, gate=True):
    execution = _row(db, execution_id)
    if gate:
        _gate(db, execution)
    else:
        db.execute("UPDATE remediation_plan_revisions SET plan_sha256=plan_sha256 WHERE id=?",
                   (execution["revision_id"],))
    db.execute("UPDATE remediation_executions SET updated_at=updated_at WHERE id=?", (execution_id,))
    return _row(db, execution_id)


def _active(execution, token, *, permit_stop=False):
    if (execution["status"] != "RUNNING" or execution["worker_token"] != token
            or not execution["lease_expires_at"] or execution["lease_expires_at"] <= utc_now()):
        raise plans.Conflict("Execution stopped, was interrupted or its worker lease expired.")
    if execution["stop_requested"] and not permit_stop:
        raise plans.Conflict("Stop was requested; no further action will start.")


def _step(db, execution, step_id):
    row = db.execute("SELECT * FROM remediation_execution_steps WHERE revision_id=? AND step_id=? AND mode=?",
                     (execution["revision_id"], step_id, execution["mode"])).fetchone()
    return plans._decode(row) if row else None


def _ordered(plan):
    by_id = {step["step_id"]: step for step in plan["steps"]}
    result, visiting = [], set()
    def visit(key):
        if key in visiting:
            raise ValueError("Execution dependencies contain a cycle.")
        if key in result:
            return
        visiting.add(key)
        for dependency in by_id[key]["depends_on"]:
            visit(dependency)
        visiting.remove(key)
        result.append(key)
    for key in by_id:
        visit(key)
    return result


def _clean(execution, value):
    if execution["snapshot"]["redact_evidence"]:
        from loghawk.api.services.collector_tool_service import redact
        value = redact(value)
    else:
        value = deepcopy(value)
    def finite(item):
        if isinstance(item, float) and not math.isfinite(item):
            return "[NON_FINITE]"
        if isinstance(item, dict):
            return {key: finite(child) for key, child in item.items()}
        if isinstance(item, list):
            return [finite(child) for child in item]
        return item
    return finite(value)


@plans._retry_db_busy
def admit(plan_id, revision_id, user, body):
    expire_stale()
    fingerprint = plans.digest({"plan_id": plan_id, "revision_id": revision_id,
                                "userid": user["userid"], **body})
    try:
        with connect("server") as db:
            db.execute("BEGIN IMMEDIATE")
            plans._plan(db, plan_id, user, write=True)
            old = db.execute("SELECT * FROM remediation_executions WHERE id=?", (body["submission_id"],)).fetchone()
            if old:
                if old["request_hash"] != fingerprint or old["userid"] != user["userid"]:
                    raise plans.Conflict("Execution submission ID was already used with different inputs.")
                return old["id"]
            revision = plans.require_execution_approval(
                db, plan_id, revision_id, _user(db, user["userid"]),
                decision_id=body["approval_id"], plan_sha256=body["expected_plan_sha256"])
            plan = revision["plan"]
            mode = plan.get("execution_mode")
            if mode not in SUCCESS:
                raise plans.Conflict("Prepare and approve an explicit Dry run or Execute revision first.")
            selected = [body["step_id"]] if body["step_id"] else _ordered(plan)
            by_id = {step["step_id"]: step for step in plan["steps"]}
            if not set(selected) <= set(by_id):
                raise ValueError("The selected step does not belong to the approved plan.")
            operation = body["operation"]
            if operation not in {"execute", "verify", "rollback"}:
                raise ValueError("Unsupported execution operation.")
            if operation != "execute" and not body["step_id"]:
                raise ValueError("Verification retry and rollback require one explicit step.")
            for key in selected:
                if operation == "verify" and (not by_id[key].get("verification_requested", True) or not by_id[key]["verification"]):
                    raise ValueError("Verification was not selected in this approved revision.")
                if operation == "rollback" and (not by_id[key].get("rollback_requested", True) or not by_id[key].get("rollback")):
                    raise ValueError("Rollback was not selected in this approved revision.")
            if operation == "rollback" and body["confirm_rollback"] is not True:
                raise ValueError("Explicit rollback confirmation is required.")
            if body["preconditions_confirmed"] is not True:
                raise ValueError("Review and confirm the current target preconditions before execution.")
            if db.execute("SELECT id FROM remediation_executions WHERE plan_id=? AND status IN ('QUEUED','RUNNING')",
                          (plan_id,)).fetchone():
                raise plans.Conflict("This plan already has an active execution.")
            if db.execute("SELECT id FROM remediation_executions WHERE plan_id=? AND status='UNKNOWN'",
                          (plan_id,)).fetchone():
                raise plans.Conflict("A prior change has an uncertain outcome. Inspect its Task Run ID and target before further execution.")
            for key in selected:
                if operation != "rollback":
                    for dependency in by_id[key]["depends_on"]:
                        prior = _step(db, {"revision_id": revision_id, "mode": mode}, dependency)
                        if dependency not in selected and (not prior or prior["status"] != _success_state(plan, dependency, mode)):
                            raise plans.Conflict("Required dependency has not completed its approved checks: " + dependency)
                prior = _step(db, {"revision_id": revision_id, "mode": mode}, key)
                if prior and prior["status"] in {"APPLYING", "ROLLING_BACK", "UNKNOWN", "REJECTED", "ROLLED_BACK", "PREVIEW_FAILED"}:
                    raise plans.Conflict("This step cannot be replayed; inspect its saved outcome and review a new revision.")
                if operation in {"verify", "rollback"} and (
                        mode != "execute" or not prior or prior["status"] not in {"APPLIED", "VERIFICATION_FAILED", "VERIFIED"}):
                    raise plans.Conflict("This operation requires a successful Execute mutation receipt.")
            now, execution_id = utc_now(), body["submission_id"]
            snapshot = {"plan": plan, "redact_evidence": revision["settings"]["redact_evidence"]}
            snapshot["preconditions"] = _clean({"snapshot": snapshot}, {
                "confirmed_by": user["userid"], "confirmed_at": now,
                "note": body["precondition_note"], "step_ids": selected,
                "notice": "Human acknowledgement; not a server-verified current observation."})
            # The plan is already saved under its redaction preference. Do not
            # transform its immutable inputs or hash when taking this snapshot.
            db.execute("INSERT INTO remediation_executions "
                       "(id,plan_id,revision_id,approval_id,plan_sha256,userid,mode,operation,step_ids_json,"
                       "snapshot_json,request_hash,status,stop_requested,created_at,updated_at,lease_expires_at) "
                       "VALUES (?,?,?,?,?,?,?,?,?,?,?,'QUEUED',?,?,?,?)",
                       (execution_id,plan_id,revision_id,body["approval_id"],revision["plan_sha256"],user["userid"],
                        mode,operation,plans.encode(selected),plans.encode(snapshot),
                        fingerprint,False,now,now,_expiry()))
    except DatabaseIntegrityError as exc:
        raise plans.Conflict("Another execution was submitted concurrently. Refresh and retry the same submission ID.") from exc
    return execution_id


def _history_time(value, label):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError) as exc:
        raise ValueError(label + " must be a valid ISO-8601 timestamp.") from exc
    if parsed.utcoffset() is None:
        raise ValueError(label + " must include a timezone offset.")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def list_history(user, *, query="", status="", mode="", operation="", plan_id=None,
                 created_from=None, created_to=None, offset=0, limit=50):
    """Read authorized execution summaries; never clean up, claim or replay work."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid execution history page.")
    if len(query) > 200:
        raise ValueError("Execution history search exceeds 200 characters.")
    if status and status not in {*ACTIVE, "COMPLETED", "PREVIEW_COMPLETED", "ROLLED_BACK",
                                  "PAUSED", "UNKNOWN", "STOPPED", "INTERRUPTED"}:
        raise ValueError("Unknown execution status.")
    if mode and mode not in {"dry_run", "execute"}:
        raise ValueError("Unknown execution mode.")
    if operation and operation not in {"execute", "verify", "rollback"}:
        raise ValueError("Unknown execution operation.")
    lower = _history_time(created_from, "Created from")
    upper = _history_time(created_to, "Created before")
    if lower and upper and lower >= upper:
        raise ValueError("Created before must be later than Created from.")
    clauses, values = [], []
    if user.get("role") not in plans.MANAGERS:
        clauses.append("p.userid=?")
        values.append(user["userid"])
    if query.strip():
        term = query.strip().lower().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        pattern = "%" + term + "%"
        clauses.append(
            "(LOWER(p.title) LIKE ? ESCAPE '!' OR LOWER(e.userid) LIKE ? ESCAPE '!' "
            "OR LOWER(e.id) LIKE ? ESCAPE '!' OR EXISTS "
            "(SELECT 1 FROM remediation_execution_actions a WHERE a.execution_id=e.id "
            "AND LOWER(a.run_id) LIKE ? ESCAPE '!'))")
        values.extend([pattern] * 4)
    for column, value in (("status", status), ("mode", mode), ("operation", operation), ("plan_id", plan_id)):
        if value:
            clauses.append("e." + column + "=?")
            values.append(value)
    for comparison, value in ((">=", lower), ("<", upper)):
        if value:
            clauses.append("e.created_at" + comparison + "?")
            values.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect("server") as db:
        if plan_id:
            plans._plan(db, plan_id, user)
        rows = db.execute(
            "SELECT e.id,e.plan_id,e.revision_id,e.approval_id,e.plan_sha256,e.userid,e.mode,"
            "e.operation,e.status,e.step_ids_json,e.stop_requested,e.stop_reason,e.created_at,"
            "e.updated_at,e.started_at,e.completed_at,p.title AS plan_title,r.number AS revision_number "
            "FROM remediation_executions e JOIN remediation_plans p ON p.id=e.plan_id "
            "JOIN remediation_plan_revisions r ON r.id=e.revision_id AND r.plan_id=p.id"
            + where + " ORDER BY e.created_at DESC,e.id DESC LIMIT ? OFFSET ?",
            (*values, limit + 1, offset),
        ).fetchall()
    items = [plans._decode(row) for row in rows[:limit]]
    for item in items:
        item["stop_requested"] = bool(item["stop_requested"])
    return {"items": items, "next_offset": offset + limit if len(rows) > limit else None,
            "server_time": utc_now()}


def list_for_plan(plan_id, user, *, revision_id=None, offset=0, limit=25):
    """Read execution summaries without snapshots, arguments or lease tokens."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid execution history page.")
    with connect("server") as db:
        plans._plan(db, plan_id, user)
        if revision_id and not db.execute(
                "SELECT id FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                (revision_id, plan_id)).fetchone():
            raise ValueError("The selected revision does not belong to this plan.")
        clause = " AND revision_id=?" if revision_id else ""
        values = (plan_id, revision_id) if revision_id else (plan_id,)
        rows = db.execute(
            "SELECT id,plan_id,revision_id,approval_id,plan_sha256,userid,mode,operation,status,"
            "step_ids_json,stop_requested,stop_reason,created_at,updated_at,started_at,completed_at "
            "FROM remediation_executions WHERE plan_id=?" + clause
            + " ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?",
            (*values, limit+1, offset),
        ).fetchall()
    items = [plans._decode(row) for row in rows[:limit]]
    for item in items:
        item["stop_requested"] = bool(item["stop_requested"])
    return {"items": items, "next_offset": offset+limit if len(rows)>limit else None,
            "server_time": utc_now()}


def detail(execution_id, user, *, progress=False, offset=0, limit=50):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid execution activity page.")
    with connect("server") as db:
        execution = _row(db, execution_id)
        plan = plans._plan(db, execution["plan_id"], user)
        revision = db.execute("SELECT number FROM remediation_plan_revisions WHERE id=? AND plan_id=?",
                              (execution["revision_id"], execution["plan_id"])).fetchone()
        execution.update(plan_title=plan["title"], revision_number=revision["number"] if revision else None)
        fields = ("id,execution_id,step_id,kind,check_index,task_ref,run_id,status,"
                  "predicate_passed,timeout_seconds,late_result,created_at,started_at,completed_at") if progress else "*"
        actions = db.execute("SELECT "+fields+" FROM remediation_execution_actions WHERE execution_id=? "
                             "ORDER BY created_at,id LIMIT ? OFFSET ?", (execution_id,limit+1,offset)).fetchall()
        latest = db.execute(
            "SELECT id,execution_id,step_id,kind,check_index,task_ref,run_id,status,"
            "predicate_passed,timeout_seconds,late_result,created_at,started_at,completed_at "
            "FROM remediation_execution_actions WHERE execution_id=? "
            "ORDER BY CASE WHEN status IN ('CLAIMED','RUNNING') THEN 0 ELSE 1 END,"
            "created_at DESC,id DESC LIMIT 1", (execution_id,)).fetchone()
        steps = db.execute("SELECT revision_id,step_id,mode,status,updated_at FROM remediation_execution_steps "
                           "WHERE revision_id=? AND mode=?", (execution["revision_id"],execution["mode"])).fetchall()
    for key in ("request_hash", "worker_token"):
        execution.pop(key, None)
    snapshot = execution.pop("snapshot")
    execution["verification_summary"] = _verification_summary(execution, snapshot)
    execution["stop_requested"] = bool(execution["stop_requested"])
    execution["preconditions"] = snapshot["preconditions"]
    execution.update(actions=[plans._decode(row) for row in actions[:limit]],
                     actions_has_more=len(actions)>limit, actions_offset=offset,
                     steps=[dict(row) for row in steps], server_time=utc_now(),
                     can_stop=execution["userid"]==user["userid"] and execution["status"] in ACTIVE)
    execution["latest_action"] = plans._decode(latest) if latest else None
    for action in execution["actions"] + ([execution["latest_action"]] if latest else []):
        action["late_result"] = bool(action["late_result"])
        if action.get("predicate_passed") is not None:
            action["predicate_passed"] = bool(action["predicate_passed"])
    execution["lease_expired"] = execution["status"] in ACTIVE and (
        not execution["lease_expires_at"] or execution["lease_expires_at"] <= execution["server_time"])
    return execution


@plans._retry_db_busy
def claim(execution_id):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db, execution_id)
        if execution["status"] != "QUEUED":
            return None
        if execution["lease_expires_at"] <= utc_now():
            return None
        token, now = uuid4().hex, utc_now()
        db.execute("UPDATE remediation_executions SET status='RUNNING',worker_token=?,started_at=?,"
                   "updated_at=?,lease_expires_at=? WHERE id=?",
                   (token,now,now,_expiry(),execution_id))
        execution.update(worker_token=token,status="RUNNING")
        return execution


def check_active(execution_id, token):
    with connect("server") as db:
        execution = _row(db, execution_id)
    _active(execution, token)
    return execution


@plans._retry_db_busy
def renew(execution_id, token):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db, execution_id)
        _active(execution,token)
        db.execute("UPDATE remediation_executions SET lease_expires_at=?,updated_at=? WHERE id=?",
                   (_expiry(),utc_now(),execution_id))


@plans._retry_db_busy
def request_stop(execution_id, user):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db, execution_id, gate=False)
        plans._plan(db, execution["plan_id"], user, write=True)
        if execution["status"] == "QUEUED":
            now = utc_now()
            db.execute("UPDATE remediation_executions SET stop_requested=?,status='STOPPED',"
                       "stop_reason=?,completed_at=?,updated_at=?,lease_expires_at=NULL WHERE id=?",
                       (True,"Stopped before execution was claimed.",now,now,execution_id))
        elif execution["status"] == "RUNNING":
            db.execute("UPDATE remediation_executions SET stop_requested=?,updated_at=? WHERE id=?",
                       (True,utc_now(),execution_id))
    return detail(execution_id, user, progress=True)


@plans._retry_db_busy
def claim_action(execution_id, token, step_id, kind, index=0):
    from loghawk.api.services.remediation_preparation import resolve_arguments
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db, execution_id)
        _active(execution,token)
        if step_id not in execution["step_ids"]:
            raise ValueError("Step is outside the submitted execution scope.")
        plan = execution["snapshot"]["plan"]
        step = next(item for item in plan["steps"] if item["step_id"] == step_id)
        ledger = _step(db, execution, step_id)
        existing = db.execute("SELECT * FROM remediation_execution_actions WHERE execution_id=? "
                              "AND step_id=? AND kind=? AND check_index=?",
                              (execution_id,step_id,kind,index)).fetchone()
        if existing:
            existing = plans._decode(existing)
            if existing["status"] not in {"COMPLETED", "FAILED", "REJECTED"}:
                raise plans.Conflict("The action was already claimed; inspect its outcome rather than replaying it.")
            return {"cached": True, "result": {"status": existing["status"],
                    "passed": existing["predicate_passed"], "run_id": existing["run_id"]}}
        receipt = ledger.get("receipt") if ledger else None
        if kind == "remediation":
            if execution["operation"] != "execute":
                raise ValueError("This submission does not authorize remediation actions.")
            if ledger:
                if ledger["status"] in {"APPLIED", "VERIFICATION_FAILED", "VERIFIED", "PREVIEW_COMPLETED"}:
                    return {"cached": True, "result": {"status": "COMPLETED", "reused_receipt": True}}
                raise plans.Conflict("A prior mutation claim prevents replay.")
            for dependency in step["depends_on"]:
                prior = _step(db, execution, dependency)
                if not prior or prior["status"] != _success_state(plan, dependency, execution["mode"]):
                    raise plans.Conflict("Required dependency has not completed its approved checks: " + dependency)
            action, arguments = step["remediation"], deepcopy(step["remediation"]["arguments"])
        elif kind == "verification":
            if not step.get("verification_requested", True) or not 0 <= index < len(step["verification"]):
                raise ValueError("No selected verification check is available.")
            if execution["mode"] != "execute" or execution["operation"] not in {"execute", "verify"}:
                raise ValueError("Application verification requires an Execute receipt.")
            if not ledger or ledger["status"] not in {"APPLIED", "VERIFICATION_FAILED", "VERIFIED"}:
                raise plans.Conflict("No successful mutation receipt is available for verification.")
            action = step["verification"][index]["collector"]
            arguments = resolve_arguments(action, receipt, step_id=step_id)
        elif kind == "rollback":
            if not step.get("rollback_requested", True):
                raise ValueError("Rollback was not selected.")
            if execution["operation"] != "rollback" or not ledger or not receipt:
                raise ValueError("Explicit rollback and a captured remediation receipt are required.")
            def depends_on(item, target, seen=None):
                seen = set() if seen is None else seen
                if item["step_id"] in seen:
                    return False
                seen.add(item["step_id"])
                return target in item["depends_on"] or any(depends_on(
                    next(other for other in plan["steps"] if other["step_id"] == key), target, seen)
                    for key in item["depends_on"])
            for other in plan["steps"]:
                prior = _step(db, execution, other["step_id"])
                if prior and prior["status"] != "ROLLED_BACK" and depends_on(other,step_id):
                    raise plans.Conflict("Roll back dependent steps first: " + other["step_id"])
            action = step["rollback"]
            if action is None:
                raise ValueError("No reviewed rollback action is available.")
            arguments = resolve_arguments(action, receipt, step_id=step_id)
        else:
            raise ValueError("Unsupported execution action.")
        binding = action["binding"]
        if binding["task_kind"] != {"remediation":"remediation","rollback":"rollback","verification":"collector"}[kind]:
            raise ValueError("The registered task kind does not match the requested action.")
        if kind in {"remediation", "rollback"}:
            field = binding["schema"].get("properties", {}).get("dry_run")
            if execution["mode"] == "dry_run" and (not field or field.get("type") != "boolean"):
                raise ValueError("This task contract does not support dry run.")
            if field and arguments.get("dry_run") is not (execution["mode"] == "dry_run"):
                raise ValueError("The action mode does not match the exact approved revision.")
        now, action_id = utc_now(), uuid4().hex
        if kind == "remediation":
            db.execute("INSERT INTO remediation_execution_steps "
                       "(revision_id,step_id,mode,status,updated_at) VALUES (?,?,?,'APPLYING',?)",
                       (execution["revision_id"],step_id,execution["mode"],now))
        elif kind == "rollback":
            db.execute("UPDATE remediation_execution_steps SET status='ROLLING_BACK',updated_at=? "
                       "WHERE revision_id=? AND step_id=? AND mode=?",
                       (now,execution["revision_id"],step_id,execution["mode"]))
        db.execute("INSERT INTO remediation_execution_actions "
                   "(id,execution_id,step_id,kind,check_index,task_ref,run_id,status,arguments_json,"
                   "binding_json,timeout_seconds,late_result,created_at) "
                   "VALUES (?,?,?,?,?,?,?,'CLAIMED',?,?,?,?,?)",
                   (action_id,execution_id,step_id,kind,index,action["task_ref"],action_id,
                    plans.encode(_clean(execution,arguments)),plans.encode(binding),
                    DEFAULT_TIMEOUT_SECONDS,False,now))
        db.execute("UPDATE remediation_executions SET updated_at=?,lease_expires_at=? WHERE id=?",
                   (now,_expiry(),execution_id))
        return {"cached": False, "id": action_id, "execution": execution, "token": token,
                "step_id": step_id, "kind": kind, "action": action, "arguments": arguments,
                "predicate": step["verification"][index]["predicate"] if kind=="verification" else None,
                "timeout_seconds": DEFAULT_TIMEOUT_SECONDS}


@plans._retry_db_busy
def action_started(claim):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db, claim["execution"]["id"])
        _active(execution,claim["token"])
        changed = db.execute("UPDATE remediation_execution_actions SET status='RUNNING',started_at=? "
                             "WHERE id=? AND execution_id=? AND status='CLAIMED'",
                             (utc_now(),claim["id"],execution["id"]))
        if changed.rowcount != 1:
            raise plans.Conflict("The action is no longer uniquely claimed.")
        db.execute("UPDATE remediation_executions SET lease_expires_at=?,updated_at=? WHERE id=?",
                   (_expiry(),utc_now(),execution["id"]))


@plans._retry_db_busy
def save_result(claim, result, predicate=None, *, rejected=False):
    execution, action_id, now = claim["execution"], claim["id"], utc_now()
    receipt = {**result, "step_id": claim["step_id"], "run_id": action_id,
               "task_kind": claim["action"]["binding"]["task_kind"],
               "execution_mode": execution["mode"], "task_completed_at": result.get("completed_at"),
               "completed_at": now}
    receipt = _clean(execution,receipt)
    status = "REJECTED" if rejected else ("COMPLETED" if result.get("status")=="COMPLETED" else "FAILED")
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        current = _lock(db, execution["id"], gate=False)
        row = db.execute("SELECT * FROM remediation_execution_actions WHERE id=? AND execution_id=?",
                         (action_id,execution["id"])).fetchone()
        if not row:
            raise plans.Conflict("The claimed action was not found.")
        if row["status"] in {"COMPLETED", "FAILED", "REJECTED"}:
            return {"status": row["status"], "passed": row["predicate_passed"], "run_id": action_id}
        late = (current["status"] != "RUNNING" or current["worker_token"] != claim["token"]
                or not current["lease_expires_at"] or current["lease_expires_at"] <= now)
        db.execute("UPDATE remediation_execution_actions SET status=?,result_json=?,predicate_json=?,"
                   "predicate_passed=?,late_result=?,completed_at=? WHERE id=?",
                   (status,plans.encode(receipt),plans.encode(predicate) if predicate else None,
                    predicate["passed"] if predicate else None,late,now,action_id))
        if not late and claim["kind"] in {"remediation", "rollback"}:
            state = ("REJECTED" if rejected else ("PREVIEW_FAILED" if execution["mode"]=="dry_run" else "UNKNOWN") if status!="COMPLETED"
                     else "ROLLED_BACK" if claim["kind"]=="rollback"
                     else "PREVIEW_COMPLETED" if execution["mode"]=="dry_run" else "APPLIED")
            if claim["kind"] == "remediation":
                db.execute("UPDATE remediation_execution_steps SET status=?,receipt_json=?,updated_at=? "
                           "WHERE revision_id=? AND step_id=? AND mode=?",
                           (state,plans.encode(receipt),now,execution["revision_id"],claim["step_id"],execution["mode"]))
            else:
                db.execute("UPDATE remediation_execution_steps SET status=?,updated_at=? "
                           "WHERE revision_id=? AND step_id=? AND mode=?",
                           (state,now,execution["revision_id"],claim["step_id"],execution["mode"]))
    return {"status": "UNKNOWN" if late else status,
            "passed": predicate["passed"] if predicate else None, "run_id": action_id}


def verification_info(execution_id, token, step_id):
    with connect("server") as db:
        execution = _row(db, execution_id)
        _active(execution,token)
        step = next(item for item in execution["snapshot"]["plan"]["steps"] if item["step_id"]==step_id)
        ledger = _step(db, execution, step_id)
    delay = 0
    if ledger and ledger.get("receipt"):
        completed = datetime.fromisoformat(ledger["receipt"]["completed_at"])
        delay = max(0,step.get("verification_wait_seconds",0)-(datetime.now(UTC)-completed).total_seconds())
    requested = step.get("verification_requested", True)
    return {"count": len(step["verification"]) if requested else 0,
            "wait_seconds": delay if requested else 0, "requested": requested}


@plans._retry_db_busy
def finish_step(execution_id, token, step_id):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db,execution_id)
        _active(execution,token)
        step = next(item for item in execution["snapshot"]["plan"]["steps"] if item["step_id"]==step_id)
        rows = db.execute("SELECT check_index,status,predicate_passed FROM remediation_execution_actions "
                          "WHERE execution_id=? AND step_id=? AND kind='verification'", (execution_id,step_id)).fetchall()
        passed = (bool(rows) and len(rows)==len(step["verification"])
                  and all(row["status"]=="COMPLETED" and row["predicate_passed"] for row in rows))
        db.execute("UPDATE remediation_execution_steps SET status=?,updated_at=? "
                   "WHERE revision_id=? AND step_id=? AND mode=?",
                   ("VERIFIED" if passed else "VERIFICATION_FAILED",utc_now(),
                    execution["revision_id"],step_id,execution["mode"]))
    return passed


def _finish_locked(db, execution, status, reason):
    if execution["status"] not in ACTIVE:
        return {"status": execution["status"]}
    pending = db.execute("SELECT id,step_id,kind,status FROM remediation_execution_actions WHERE execution_id=? "
                         "AND status IN ('CLAIMED','RUNNING')", (execution["id"],)).fetchall()
    uncertain = db.execute("SELECT step_id FROM remediation_execution_actions WHERE execution_id=? "
                           "AND kind IN ('remediation','rollback') AND (status IN ('FAILED','UNKNOWN') OR late_result=?)",
                           (execution["id"],True)).fetchall()
    now = utc_now()
    for item in pending:
        # CLAIMED is fenced before a runner may start. RUNNING may already
        # have applied a change, even if no completion receipt was saved.
        action_status = "REJECTED" if item["status"]=="CLAIMED" else "UNKNOWN"
        db.execute("UPDATE remediation_execution_actions SET status=?,completed_at=? WHERE id=?",
                   (action_status,now,item["id"]))
        if item["kind"] in {"remediation","rollback"}:
            step_status = ("REJECTED" if action_status=="REJECTED" else
                           "PREVIEW_FAILED" if execution["mode"]=="dry_run" else "UNKNOWN")
            if step_status=="UNKNOWN":
                status = "UNKNOWN"
            db.execute("UPDATE remediation_execution_steps SET status=?,updated_at=? "
                       "WHERE revision_id=? AND step_id=? AND mode=?",
                       (step_status,now,execution["revision_id"],item["step_id"],execution["mode"]))
    if uncertain:
        if execution["mode"]=="execute":
            status = "UNKNOWN"
        for item in uncertain:
            step_status = "UNKNOWN" if execution["mode"]=="execute" else "PREVIEW_FAILED"
            db.execute("UPDATE remediation_execution_steps SET status=?,updated_at=? "
                       "WHERE revision_id=? AND step_id=? AND mode=?",
                       (step_status,now,execution["revision_id"],item["step_id"],execution["mode"]))
    if execution["stop_requested"] and status!="UNKNOWN":
        status = "STOPPED"
    if execution["lease_expires_at"] and execution["lease_expires_at"]<=now and status not in {"UNKNOWN","STOPPED"}:
        status = "INTERRUPTED"
    db.execute("UPDATE remediation_executions SET status=?,stop_reason=?,completed_at=?,updated_at=?,"
               "worker_token=NULL,lease_expires_at=NULL WHERE id=?",
               (status,str(_clean(execution,reason))[:1500],now,now,execution["id"]))
    return {"status": status}


@plans._retry_db_busy
def finish(execution_id, token, status, reason):
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        execution = _lock(db,execution_id,gate=False)
        if ((token is None and execution["status"] != "QUEUED")
                or (token is not None and execution["worker_token"] != token)):
            return {"status": execution["status"]}
        return _finish_locked(db,execution,status,reason)


@plans._retry_db_busy
def expire_stale():
    """Read preflight; never replay interrupted work or write during progress reads."""
    with connect("server") as db:
        rows = db.execute("SELECT id FROM remediation_executions WHERE status IN ('QUEUED','RUNNING') "
                          "AND lease_expires_at < ?", (utc_now(),)).fetchall()
    for row in rows:
        with connect("server") as db:
            db.execute("BEGIN IMMEDIATE")
            execution = _lock(db,row["id"],gate=False)
            if execution["status"] in ACTIVE and execution["lease_expires_at"] < utc_now():
                _finish_locked(db,execution,"INTERRUPTED",
                    "Execution worker lease expired. Inspect saved Task Run IDs and current target state; mutations are not replayed automatically.")
