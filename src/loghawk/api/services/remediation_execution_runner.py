"""Resolve exact reviewed task versions and evaluate bounded data predicates."""
from __future__ import annotations

from hashlib import sha256
import json
import math

from loghawk.api.services import task_runner, task_store2
from loghawk.builtin_tasks import builtin_task_registry as registry
from loghawk.builtin_tasks.contracts import validate_arguments, validate_schema
from loghawk.builtin_tasks.loader import load_definitions, source_code
from loghawk.lhrunner import DEFAULT_TIMEOUT_SECONDS
from loghawk.api.services.remediation_verification import condition_issues


def resolve(binding):
    if binding["kind"] == "builtin":
        task = registry.get_task(binding["name"])
        installed = load_definitions().get(binding["name"])
        if not task or not installed or any(str(task.get(key)) != str(installed.get(key))
                                             for key in ("version", "task_kind", "artifact_type")):
            raise ValueError("The installed built-in task no longer matches its registration.")
        schema, content = task["arguments_schema"], source_code(binding["name"])
        if schema != installed["arguments_schema"]:
            raise ValueError("The built-in task schema changed.")
        artifact = None
        approved, enabled = task["approved"], task["enabled"]
    elif binding["kind"] == "custom":
        task = task_store2.get_task(binding["task_id"])
        artifact = task_store2.get_artifact_version(binding["task_id"], binding["artifact_id"])
        if not task or not artifact:
            raise ValueError("The reviewed task version is unavailable.")
        schema, content = artifact["arguments_schema"], artifact["content"]
        approved, enabled = artifact["approved"], artifact["enabled"]
        if artifact["id"] != binding["artifact_id"] or str(artifact["version"]) != binding["version"]:
            raise ValueError("The reviewed custom task version changed.")
    else:
        raise ValueError("Unsupported task binding.")
    policy = task.get("execution_policy")
    if (not approved or not enabled or policy not in {"manual", "ai-assisted", "auto-approved"}
            or policy != binding["policy"] or task["task_kind"] != binding["task_kind"]
            or task["artifact_type"] != binding["artifact_type"]
            or (binding["kind"] == "builtin" and str(task["version"]) != binding["version"])):
        raise PermissionError("The task's current kind, version, permissions or policy changed; review a new revision.")
    normalized = validate_schema(schema)
    schema_hash = sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (sha256(content.encode("utf-8")).hexdigest() != binding["artifact_sha256"]
            or schema_hash != binding["schema_sha256"]):
        raise ValueError("The reviewed task artifact or argument schema changed.")
    return task, artifact


def run(binding, arguments, userid, run_id, *, timeout=DEFAULT_TIMEOUT_SECONDS):
    task, artifact = resolve(binding)
    arguments = validate_arguments(binding["schema"], arguments)
    if binding["kind"] == "builtin":
        return registry.run_task(binding["name"], arguments, userid, timeout=timeout,
                                 expected_version=binding["version"], origin="Human",
                                 origin_software="web", confirmed=True, run_id=run_id)
    return task_runner.run_version(task, artifact, userid, arguments, timeout=timeout, run_id=run_id)


def evaluate(data, predicate):
    """Traverse dictionary keys only. Missing, redacted and invalid values never pass."""
    issues = condition_issues(None, predicate)
    if issues:
        return {"passed": False, "reason": "Invalid verification condition: " + issues[0]}
    if "all" in predicate:
        results = [{"path": atom["path"], "operator": atom["operator"], **evaluate(data, atom)}
                   for atom in predicate["all"]]
        passed = all(item["passed"] for item in results)
        return {"passed": passed,
                "reason": "All verification conditions passed." if passed else "One or more verification conditions did not pass.",
                "conditions": results}
    value = data
    for key in predicate["path"].removeprefix("$.").split("."):
        if not isinstance(value, dict) or key not in value:
            return {"passed": False, "reason": "Verification path is absent."}
        value = value[key]
    if value is None or (isinstance(value, str) and ("[REDACTED]" in value.upper()
                                                   or "[NON_FINITE]" in value.upper())):
        return {"passed": False, "reason": "Verification value is unavailable."}
    if isinstance(value, float) and not math.isfinite(value):
        return {"passed": False, "reason": "Verification value is not finite."}
    operator, expected = predicate["operator"], predicate.get("value")
    numeric = lambda item: type(item) is int or (type(item) is float and math.isfinite(item))
    if operator in {"gt", "gte", "lt", "lte"}:
        if not numeric(value) or not numeric(expected):
            return {"passed": False, "reason": "Verification requires finite numeric values."}
        passed = {"gt": value > expected, "gte": value >= expected,
                  "lt": value < expected, "lte": value <= expected}[operator]
    elif operator in {"eq", "ne"}:
        if not (type(value) is type(expected) or (numeric(value) and numeric(expected))):
            return {"passed": False, "reason": "Verification value types differ."}
        passed = value == expected
        if operator == "ne":
            passed = not passed
    elif operator == "is_true":
        passed = value is True
    elif operator == "is_false":
        passed = value is False
    elif operator == "nonempty":
        passed = isinstance(value, (str, list, dict)) and bool(value)
    else:
        raise ValueError("Unsupported verification operator.")
    return {"passed": passed, "reason": "Predicate passed." if passed else "Predicate did not pass."}
