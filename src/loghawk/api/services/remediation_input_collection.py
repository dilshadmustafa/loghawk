"""Saved-evidence suggestions and explicitly requested read-only preparation reads.

Collection uses the existing registered collector and runner. Preparation events
retain results separately from the immutable RCA snapshot and execution receipts.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, UTC
import json

from loghawk.api.services import remediation_store as store
from loghawk.database.database_layer import connect, DatabaseIntegrityError
from loghawk.database.timestamps import utc_now

KIND = "preparation_input_collection"
FIELDS = {
    "expected_deployment_uid": {"label": "Deployment identity", "path": ["uid"], "maximum": 100},
    "expected_image": {"label": "Application image", "path": ["image"], "maximum": 512},
    "expected_fault_until_utc": {"label": "Fault expiry (UTC)",
                              "path": ["fault_settings", "DEMO_PERSISTENT_FAULT_UNTIL_UTC"], "maximum": 40},
    "expected_fault_scenario": {"label": "Fault scenario",
                              "path": ["fault_settings", "DEMO_PERSISTENT_FAULT_SCENARIO"], "maximum": 100},
}
# A task-specific adapter, not a universal Kubernetes/service identity rule.
GUIDES = {
    "builtin:kind-demo-disable-payment-fault:1": {
        "id": "kind-demo-payment-fault-v1",
        "collector": "kubernetes-deployment-config",
        "target": {"context": "kind-loghawk", "namespace": "loghawk-demo",
                   "deployment": "payment-service", "container": "app"},
        "fields": FIELDS,
        "review_requirements": {
            "preconditions": [
                "The deployment is the LogHawk-owned payment-service app container in kind-loghawk / loghawk-demo.",
                "The deployment identity, application image, fault scenario and original fault expiry match the reviewed inputs.",
                "The fault mode is supported and the original UTC expiry is still in the future.",
            ],
            "required_previous_state": [
                "Capture the deployment identity and application image before making a change.",
                "Capture the original fault mode, UTC expiry and scenario for the reviewed rollback.",
            ],
        },
        "rollback_ref": "builtin:kind-demo-restore-payment-fault:1",
        "verification_ref": "builtin:kind-demo-application-recovery:1",
        "environment_names": ["DEMO_PERSISTENT_FAULT_MODE", "DEMO_PERSISTENT_FAULT_UNTIL_UTC",
                              "DEMO_PERSISTENT_FAULT_SCENARIO"],
    }
}


def fill_review_requirements(plan, catalog):
    """Fill empty review lists for a known inspected task; never assert checks ran.

    Templates describe this version's deterministic guards and before-state
    receipt. They are not generic defaults for other or custom task kinds.
    Existing authored lists are preserved, including their order.
    """
    changed = False
    for step in plan.get("steps", []):
        ref = step.get("remediation", {}).get("task_ref")
        guide, binding = GUIDES.get(ref), catalog.get(ref) or {}
        if (not guide or binding.get("kind") != "builtin"
                or binding.get("task_ref") != ref or binding.get("task_kind") != "remediation"
                or binding.get("version") != "1"):
            continue
        for key, requirements in guide["review_requirements"].items():
            if not step.get(key):
                step[key] = deepcopy(requirements)
                changed = True
    return changed


def _step(base, step_id):
    saved = base.get("plan") or base.get("model_plan") or {}
    step = next((s for s in saved.get("steps", []) if s["step_id"] == step_id), None)
    guide = GUIDES.get((step or {}).get("remediation", {}).get("task_ref"))
    if not guide:
        raise ValueError("This step has no automatic input guide. Use its labelled manual inputs.")
    return step, guide


def _instant(value):
    point = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if point.utcoffset() is None:
        raise ValueError("Timestamp has no timezone.")
    return point.astimezone(UTC)


def _data(value):
    """Unwrap only known collector payload envelopes, never arbitrary text."""
    for _ in range(7):
        if not isinstance(value, dict) or value.get("status") in {"FAILED", "REJECTED", "CANCELLED"}:
            return None
        if all(key in value for key in ("namespace", "deployment", "containers")):
            return value
        value = next((value[key] for key in ("payload", "result", "data")
                      if isinstance(value.get(key), dict)), None)
    return None


def _observation(data, guide, *, source_id, label, run_id=None, origin_revision_id=None):
    data = data or {}
    target, errors, issues = guide["target"], {}, []
    if any(data.get(k) != target[k] for k in ("namespace", "deployment")):
        issues.append("The saved deployment does not match this step's target.")
    if data.get("context") != target["context"]:
        issues.append("Cluster context was not recorded or differs from the target. Refresh deployment details.")
    if (data.get("labels") or {}).get("app.kubernetes.io/part-of") != "loghawk-incident-demo":
        issues.append("Demo ownership was not confirmed. Refresh deployment details.")
    containers = [c for c in data.get("containers", []) if c.get("name") == target["container"]]
    container = containers[0] if len(containers) == 1 else {}
    if len(containers) != 1:
        issues.append("Exactly one matching application container is required.")
    environment = container.get("environment", [])
    fault = {}
    for name in guide["environment_names"]:
        matches = [e for e in environment if e.get("name") == name]
        if (len(matches) == 1 and matches[0].get("status") == "literal"
                and not matches[0].get("omitted_chars", 0)):
            fault[name] = matches[0].get("value")
    arguments = {
        "expected_deployment_uid": data.get("uid"), "expected_image": container.get("image"),
        "expected_fault_until_utc": fault.get("DEMO_PERSISTENT_FAULT_UNTIL_UTC"),
        "expected_fault_scenario": fault.get("DEMO_PERSISTENT_FAULT_SCENARIO"),
    }
    for key, field in guide["fields"].items():
        value = arguments[key]
        if (not isinstance(value, str) or not value.strip() or len(value) > field["maximum"]
                or "[REDACTED]" in value.upper() or "[NON_FINITE]" in value.upper()):
            arguments.pop(key, None)
            errors[key] = field["label"] + " is unavailable, ambiguous, redacted or incomplete."
    expiry = arguments.get("expected_fault_until_utc")
    if expiry:
        try:
            if _instant(expiry) <= datetime.now(UTC):
                errors["expected_fault_until_utc"] = "The fault deadline has expired. Do not extend it to execute this plan."
        except (ValueError, TypeError):
            errors["expected_fault_until_utc"] = "The fault expiry needs a valid timestamp with a timezone."
    if fault.get("DEMO_PERSISTENT_FAULT_MODE") != "error":
        issues.append("The collected configuration does not declare the fault mode this action disables.")
    try:
        if _instant(data["observed_at"]) > datetime.now(UTC):
            raise ValueError("Future observation.")
    except (KeyError, TypeError, ValueError):
        issues.append("A usable UTC observation time was not recorded.")
    return {
        "id": source_id, "kind": "saved" if source_id.startswith("saved:") else "collection",
        "label": label, "run_id": run_id, "origin_revision_id": origin_revision_id,
        "observed_at": data.get("observed_at"), "context": data.get("context"),
        "arguments": arguments, "field_errors": errors, "issues": issues,
        "candidate_ids": {key: store.digest([source_id, [key], value]) for key, value in arguments.items()},
        "can_apply": not errors and not issues and len(arguments) == len(guide["fields"]),
    }


def saved_sources(base, source, guide):
    result = []
    for alias, item in source.get("evidence", {}).items():
        provenance = item.get("provenance") or {}
        if item.get("kind") != "collector_result" or provenance.get("collector_name") != guide["collector"]:
            continue
        data = _data(item)
        if not data or any(data.get(k) != guide["target"][k] for k in ("namespace", "deployment")):
            continue
        result.append(_observation(data, guide, source_id="saved:" + alias,
                                   label=item.get("label") or alias, run_id=provenance.get("run_id"),
                                   origin_revision_id=base["id"]))
    return sorted(result, key=lambda x: x.get("observed_at") or "", reverse=True)[:10]


def task_guide(task_ref):
    """Expose the static field mappings for a newly selected task without running a collector."""
    guide = GUIDES.get(task_ref)
    return {**deepcopy(guide), "saved_sources": [], "selected_source": None} if guide else None


def describe(base, source):
    guides = []
    for step in (base.get("plan") or {}).get("steps", []):
        if step["remediation"].get("task_ref") not in GUIDES:
            continue
        _, guide = _step(base, step["step_id"])
        value = deepcopy(guide)
        value["step_id"] = step["step_id"]
        value["saved_sources"] = saved_sources(base, source, guide)
        previous = (base["plan"].get("preparation_input_sources") or {}).get(step["step_id"])
        value["selected_source"] = None
        if previous:
            try:
                value["selected_source"] = resolve_source(base, source, step["step_id"], previous["source_id"])
            except (ValueError, PermissionError):
                pass  # Provenance can remain saved even if its source has been retained away.
        guides.append(value)
    return guides


def _read_event(base, collection_id):
    with connect("server") as db:
        row = db.execute(
            "SELECT e.*,r.plan_id FROM remediation_plan_events e "
            "JOIN remediation_plan_revisions r ON r.id=e.revision_id "
            "WHERE e.id=? AND e.kind=? AND r.plan_id=?",
            (collection_id, KIND, base["plan_id"])).fetchone()
    if row is None:
        raise ValueError("Saved input collection was not found for this plan.")
    return store._decode(row)


def _response(base, row):
    details = row["details"]
    _, guide = _step(base, details["step_id"])
    source = None
    if row["status"] == "COMPLETED":
        source = _observation(details.get("configuration"), guide, source_id=row["id"],
                              label="Refreshed deployment details", run_id=details.get("run_id"),
                              origin_revision_id=row["revision_id"])
    return {"collection_id": row["id"], "step_id": details["step_id"], "status": row["status"],
            "source": source, "error": details.get("error")}


def read(plan_id, revision_id, collection_id, user):
    base = store.private_revision(plan_id, revision_id, user)
    return _response(base, _read_event(base, collection_id))


def resolve_source(base, source, step_id, source_id):
    _, guide = _step(base, step_id)
    if source_id.startswith("saved:"):
        found = next((x for x in saved_sources(base, source, guide) if x["id"] == source_id), None)
        if found is None:
            raise ValueError("The selected saved evidence is unavailable for this step.")
        return found
    row = _read_event(base, source_id)
    if row["details"]["step_id"] != step_id or row["details"]["guide_id"] != guide["id"]:
        raise ValueError("The input collection belongs to a different step or guide.")
    result = _response(base, row)
    if result["source"] is None:
        raise ValueError("The input collection has not completed successfully.")
    return result["source"]


@store._retry_db_busy
def _claim(base, user, collection_id, details):
    try:
        with connect("server") as db:
            db.execute("BEGIN IMMEDIATE")
            store._plan(db, base["plan_id"], user, write=True)
            existing = db.execute("SELECT * FROM remediation_plan_events WHERE id=?", (collection_id,)).fetchone()
            if existing:
                saved = store._decode(existing)
                if (saved["kind"] != KIND or saved["revision_id"] != base["id"]
                        or saved["details"].get("submission_hash") != details["submission_hash"]):
                    raise store.Conflict("This collection ID was already used with different inputs.")
                return False
            latest = db.execute("SELECT id,status FROM remediation_plan_revisions WHERE plan_id=? "
                                "ORDER BY number DESC LIMIT 1", (base["plan_id"],)).fetchone()
            active = db.execute("SELECT id FROM remediation_executions WHERE plan_id=? "
                                "AND status IN ('QUEUED','RUNNING') LIMIT 1", (base["plan_id"],)).fetchone()
            if latest["id"] != base["id"] or latest["status"] in store.ACTIVE or active:
                raise store.Conflict("Refresh the latest finished revision and wait for active work before collecting.")
            db.execute("INSERT INTO remediation_plan_events "
                       "(id,revision_id,kind,status,title,details_json,created_at) VALUES (?,?,?,?,?,?,?)",
                       (collection_id, base["id"], KIND, "RUNNING", "Reading deployment inputs",
                        store.encode(details), utc_now()))
        return True
    except DatabaseIntegrityError as exc:
        raise store.Conflict("A collection with this ID already exists. Check its saved result.") from exc


@store._retry_db_busy
def _finish(base, collection_id, details, status):
    with connect("server") as db:
        db.execute("UPDATE remediation_plan_events SET details_json=?,status=?,completed_at=? "
                   "WHERE id=? AND revision_id=? AND kind=? AND status='RUNNING'",
                   (store.encode(details), status, utc_now(), collection_id, base["id"], KIND))


def collect(plan_id, revision_id, step_id, collection_id, user):
    from loghawk.api.services import remediation_catalog as catalog
    from loghawk.api.services import remediation_execution_runner as runner
    from loghawk.api.services.collector_tool_service import redact

    base = store.private_revision(plan_id, revision_id, user)
    if base["status"] in store.ACTIVE:
        raise store.Conflict("Wait for planning to finish before collecting inputs.")
    _, guide = _step(base, step_id)
    fingerprint = store.digest({"revision_id": revision_id, "step_id": step_id, "guide_id": guide["id"],
                                "plan_sha256": base.get("plan_sha256"), "userid": user["userid"]})
    # An explicit retry of an unconfirmed request never reruns the collector.
    try:
        existing = _read_event(base, collection_id)
    except ValueError:
        existing = None
    if existing:
        if existing["revision_id"] != revision_id or existing["details"].get("submission_hash") != fingerprint:
            raise store.Conflict("This collection ID was used for a different request.")
        return _response(base, existing)
    binding = catalog.build_catalog().get("builtin:" + guide["collector"] + ":2")
    if not binding or binding["blockers"]:
        raise ValueError("The deployment collector is unavailable or blocked by its current task policy.")
    arguments = {key: guide["target"][key] for key in ("context", "namespace", "deployment")}
    arguments["environment_names"] = guide["environment_names"]
    details = {"step_id": step_id, "guide_id": guide["id"], "submission_hash": fingerprint,
               "requested_by": user["userid"], "run_id": collection_id, "arguments": arguments,
               "binding": binding}
    if not _claim(base, user, collection_id, details):
        return _response(base, _read_event(base, collection_id))
    clean = redact if base["settings"].get("redact_evidence", True) else deepcopy
    status = "FAILED"
    try:
        result = runner.run(binding, arguments, user["userid"], collection_id, timeout=45)
        data = _data(result)
        # Capture only the target container and explicitly requested declarations.
        configuration = deepcopy(data) if data else {}
        configuration["containers"] = [c for c in configuration.get("containers", [])
                                       if c.get("name") == guide["target"]["container"]]
        details.update(configuration=clean(configuration),
                       outcome=clean({key: result.get(key) for key in
                                      ("status", "summary", "started_at", "completed_at", "error_type", "stderr")}))
        maximum = base["settings"].get("limits", {}).get("MAX_PLAN_CHARS", 200000)
        if len(store.encode(details)) > maximum:
            details.pop("configuration", None)
            details["outcome"] = {"status": result.get("status")}
            raise ValueError("Collection exceeded its audit capture budget; no values can be offered.")
        if result.get("status") == "COMPLETED" and data:
            status = "COMPLETED"
        else:
            details["error"] = str(details["outcome"].get("stderr") or "Deployment collection failed.")[:2000]
    except Exception as exc:
        details["error"] = clean(str(exc))[:2000]
    _finish(base, collection_id, details, status)
    return _response(base, _read_event(base, collection_id))


def validate_sources(base, source, selections, candidate):
    """Validate provenance against server-owned saved evidence or collection events."""
    provenance = {}
    for step_id, source_id in selections.items():
        step = next((s for s in candidate["steps"] if s["step_id"] == step_id), None)
        original, guide = _step(base, step_id)
        if step is None or step["remediation"]["task_ref"] != original["remediation"]["task_ref"]:
            raise ValueError("Collected input provenance does not match this remediation action.")
        observation = resolve_source(base, source, step_id, source_id)
        if not observation["can_apply"]:
            raise ValueError("The selected deployment evidence cannot supply usable inputs. Refresh deployment details.")
        if any(step["remediation"]["arguments"].get(k) != v for k, v in observation["arguments"].items()):
            raise ValueError("Inputs were edited after collection. Review them and remove the collected-source selection.")
        provenance[step_id] = {
            "source_id": source_id, "label": observation["label"], "run_id": observation["run_id"],
            "origin_revision_id": observation["origin_revision_id"],
            "observed_at": observation["observed_at"], "target": deepcopy(guide["target"]),
            "arguments": deepcopy(observation["arguments"]),
        }
    return provenance
