"""Versioned collector output contracts and explicit lab verification presets.

This module reads no live state and runs no collectors. Rules describe expected
result.data fields; evaluating them remains the execution runner's responsibility.
"""
from copy import deepcopy
import math
import re

RECOVERY_REF = "builtin:kind-demo-application-recovery:1"
REMEDIATION_REF = "builtin:kind-demo-disable-payment-fault:1"
SERVICE_ROOTS = ("services.order_service", "services.payment_service", "services.inventory_service")
COMMON_FIELDS = {
    "collection_complete": "boolean", "window_after_change": "boolean",
    "all_service_measurements_available": "boolean", "all_service_freshness_available": "boolean",
    "application_recovery_verified": "boolean",
    "deployment.fault_mode_disabled": "boolean", "deployment.rollout_complete": "boolean",
    "deployment.fault_expired": "boolean", "deployment.fault_active_by_config": "boolean",
    "observed_at": "string", "window_start": "string", "window_end": "string",
    "window_seconds": "number", "context": "string", "namespace": "string",
    "deployment_name": "string", "deployment.uid": "string", "deployment.image": "string",
    "not_before_utc": "string", "collection_started_at": "string", "collection_completed_at": "string",
    "deployment.observed_at": "string", "deployment.resource_version": "string",
    "deployment.generation": "number", "deployment.observed_generation": "number",
    "errors": "array", "limitations": "array", "services": "object",
    "deployment": "object", "queries": "object", "query_diagnostics": "object",
}
COMMON_FIELDS.update({"deployment.replicas." + key: "number" for key in
                      ("desired", "reported", "updated", "ready", "available", "unavailable")})
COMMON_FIELDS.update({"deployment." + group + "." + key: "string"
                      for group in ("fault_settings", "fault_setting_status")
                      for key in ("DEMO_PERSISTENT_FAULT_MODE", "DEMO_PERSISTENT_FAULT_UNTIL_UTC",
                                  "DEMO_PERSISTENT_FAULT_SCENARIO")})
SERVICE_FIELDS = {
    "measurements_available": "boolean", "freshness_available": "boolean",
    "estimated_successful_requests": "number", "estimated_failed_requests": "number",
    "estimated_total_requests": "number", "failure_fraction": "number",
    "mean_request_rate_per_second": "number", "sample_age_seconds": "number",
    "latest_sample_at": "string", "service": "string", "status_measurements": "object",
}
CONSTANTS = {"application_recovery_verified": False}
OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "nonempty", "is_true", "is_false"}
PATH = re.compile(r"^(?:\$\.)?[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$")
DEFAULTS = {"min_successful_requests": 20, "max_failure_percentage": 5,
            "max_sample_age_seconds": 60, "window_seconds": 300}


def result_contract(task_ref):
    if task_ref != RECOVERY_REF:
        return None
    return {
        "relative_to": "result.data", "fields": deepcopy(COMMON_FIELDS),
        "service_roots": list(SERVICE_ROOTS), "service_fields": deepcopy(SERVICE_FIELDS),
        "constant_values": deepcopy(CONSTANTS), "fraction_range": [0, 1],
        "note": "Expand service_root.field. Request counts are increase estimates; missing/null values never pass. "
                "The collector does not decide recovery. Use one all group to evaluate one observation.",
    }


def task_preset(task_ref):
    if task_ref != RECOVERY_REF:
        return None
    return {"remediation_ref": REMEDIATION_REF, "defaults": deepcopy(DEFAULTS),
            "predicate": lab_predicate(), "title": "Kind demo recovery checks",
            "notice": "Editable lab tolerances; review before applying. One collector observation evaluates all conditions."}


def _fields(task_ref):
    contract = result_contract(task_ref)
    if contract is None:
        return None
    fields = dict(contract["fields"])
    fields.update({root + "." + key: value for root in SERVICE_ROOTS for key, value in SERVICE_FIELDS.items()})
    return fields


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def condition_issues(task_ref, predicate):
    """Structural checks always apply; path/type checks apply to declared outputs."""
    if not isinstance(predicate, dict):
        return ["Verification needs a structured condition."]
    if "all" in predicate:
        atoms = predicate["all"]
        if set(predicate) != {"all"} or not isinstance(atoms, list) or not 1 <= len(atoms) <= 32:
            return ["An all group must contain 1–32 simple conditions and no other fields."]
    else:
        atoms = [predicate]
    fields, issues = _fields(task_ref), []
    for atom in atoms:
        if (not isinstance(atom, dict) or not {"path", "operator"} <= set(atom)
                or set(atom) - {"path", "operator", "value"}):
            issues.append("Each grouped condition must be a simple path/operator/value comparison.")
            continue
        path, op, expected = atom["path"], atom["operator"], atom.get("value")
        if not isinstance(path, str) or len(path) > 250 or not PATH.fullmatch(path) or not isinstance(op, str) or op not in OPS:
            issues.append("Verification has an unsupported field path or operator.")
            continue
        path = path.removeprefix("$.")
        if op in {"is_true", "is_false", "nonempty"} and expected is not None:
            issues.append(path + ": this operator takes no comparison value.")
        if op in {"gt", "gte", "lt", "lte"} and not _number(expected):
            issues.append(path + ": numeric comparisons need a finite numeric value.")
        if fields is None:
            continue  # Preserve existing custom-collector behavior; no schema is invented.
        kind = fields.get(path)
        if kind is None:
            issues.append("Collector " + str(task_ref) + " does not declare result field '" + path
                          + "'. Paths are relative to result.data, not metric names.")
            continue
        permitted = {"boolean": {"eq", "ne", "is_true", "is_false"},
                     "number": {"eq", "ne", "gt", "gte", "lt", "lte"},
                     "string": {"eq", "ne", "nonempty"},
                     "array": {"nonempty"}, "object": {"nonempty"}}[kind]
        if op not in permitted:
            issues.append(path + ": operator " + op + " is incompatible with its " + kind + " output.")
        if kind in {"boolean", "number", "string"} and op in {"eq", "ne", "gt", "gte", "lt", "lte"}:
            matches = (type(expected) is bool if kind == "boolean" else
                       _number(expected) if kind == "number" else isinstance(expected, str))
            if not matches:
                issues.append(path + ": the comparison value must match its " + kind + " output.")
            elif kind == "number" and (path.endswith(".failure_fraction") and not 0 <= expected <= 1):
                issues.append(path + ": failure_fraction uses 0–1; 5% is 0.05, not 5.")
            elif kind == "number" and path.startswith("services.") and expected < 0:
                issues.append(path + ": request and freshness comparisons cannot be negative.")
        if path in CONSTANTS and ((op == "is_true") or (op == "eq" and expected is True)
                                  or (op == "ne" and expected is False)):
            issues.append(path + " is always false; evaluate measurements instead of asking the collector to declare recovery.")
    return list(dict.fromkeys(issues))[:32]


def plan_issues(plan):
    if not isinstance(plan, dict):
        return ["The saved verification plan is invalid."]
    issues = []
    steps = plan.get("steps", [])
    if not isinstance(steps, list):
        return ["The saved verification steps are invalid."]
    for step in steps:
        if not isinstance(step, dict):
            issues.append("A saved plan step is invalid.")
            continue
        checks = step.get("verification", [])
        if not isinstance(checks, list):
            issues.append("A saved step has invalid verification checks.")
            continue
        if step.get("verification_requested", True) is False and (checks or step.get("verification_wait_seconds", 0)):
            issues.append("Unselected verification must not contain checks or an observation wait.")
        if step.get("rollback_requested", True) is False and (step.get("rollback") is not None or step.get("rollback_unavailable_reason") is not None):
            issues.append("Unselected rollback must not contain a task or an unavailable reason.")
        for index, check in enumerate(checks):
            if not isinstance(check, dict):
                issues.append("A saved verification check is invalid.")
                continue
            collector = check.get("collector")
            if not isinstance(collector, dict):
                issues.append("A verification collector must be specified.")
                continue
            ref = collector.get("task_ref")
            issues.extend(str(step.get("step_id", "Step")) + " · Check " + str(index + 1) + ": " + error
                          for error in condition_issues(ref, check.get("predicate")))
    return list(dict.fromkeys(issues))[:32]


def lab_predicate():
    atoms = [{"path": path, "operator": "is_true", "value": None} for path in (
        "collection_complete", "window_after_change", "deployment.fault_mode_disabled",
        "deployment.rollout_complete", "all_service_measurements_available", "all_service_freshness_available")]
    for root in SERVICE_ROOTS:
        atoms.extend([
            {"path": root + ".estimated_successful_requests", "operator": "gte", "value": 20},
            {"path": root + ".failure_fraction", "operator": "lte", "value": 0.05},
            {"path": root + ".sample_age_seconds", "operator": "lte", "value": 60},
        ])
    return {"all": atoms}


def preparation_guides(base):
    result = []
    for step in (base.get("plan") or {}).get("steps", []):
        if step.get("remediation", {}).get("task_ref") != REMEDIATION_REF:
            continue
        checks = step.get("verification", [])
        matches = [i for i, c in enumerate(checks) if (c.get("collector") or {}).get("task_ref") == RECOVERY_REF]
        binding = base.get("catalog", {}).get(RECOVERY_REF) or {}
        if not matches or binding.get("task_kind") != "collector" or binding.get("version") != "1":
            continue
        result.append({
            "step_id": step["step_id"], "collector_ref": RECOVERY_REF, "check_index": matches[0],
            "title": "Kind demo recovery checks", "defaults": deepcopy(DEFAULTS),
            "predicate": lab_predicate(), "contract": result_contract(RECOVERY_REF),
            "notice": "Reviewed lab preset, not a universal production threshold. Replaces checks using this recovery "
                      "collector; other collectors remain unchanged. All conditions use one collected observation.",
        })
    return result
