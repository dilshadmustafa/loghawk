"""Validate skill declarations and resolve contracts from a supplied eligible catalog.

This module does not access databases, discover metrics or execute collectors.
The caller must supply the server's eligible collector catalog; matching a
capability grants no permission and does not choose an environment.
"""

from copy import deepcopy
import json
import re

from loghawk.builtin_tasks.contracts import validate_schema

MAX_CAPABILITIES = 32
MAX_METRICS = 32
MAX_MATCHES_PER_CAPABILITY = 8
MAX_RESOLUTION_BYTES = 32 * 1024
_CAPABILITY = re.compile(r"[a-z][a-z0-9_-]*(?:\.[a-z][a-z0-9_-]*)+")
_METRIC = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_LABEL = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_PROFILE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SKILL_EXCLUDED_COLLECTORS = {"prometheus-discover"}


def validate_capabilities(value):
    """Validate explicit capability IDs; never infer them from collector names."""
    if not isinstance(value, list) or len(value) > MAX_CAPABILITIES:
        raise ValueError("Capabilities must be a list of at most 32 IDs.")
    if any(not isinstance(item, str) or len(item) > 128
           or not _CAPABILITY.fullmatch(item) for item in value):
        raise ValueError("Capability IDs must be bounded, lowercase dotted identifiers.")
    if len(set(value)) != len(value):
        raise ValueError("Capability declarations cannot contain duplicates.")
    return list(value)


def validate_capability_declaration(value):
    """Validate LogHawk-specific sidecar metadata and exact metric contracts."""
    allowed = {"version", "required_capabilities", "optional_capabilities", "metric_contract"}
    if (not isinstance(value, dict) or set(value) - allowed
            or type(value.get("version")) is not int or value["version"] != 1):
        raise ValueError("Unsupported LogHawk skill capability declaration.")
    required = validate_capabilities(value.get("required_capabilities", []))
    optional = validate_capabilities(value.get("optional_capabilities", []))
    if set(required) & set(optional):
        raise ValueError("A capability cannot be both required and optional.")
    result = {"version": 1, "required_capabilities": required,
              "optional_capabilities": optional}
    if "metric_contract" not in value:
        return result
    contract = value["metric_contract"]
    if not isinstance(contract, dict) or set(contract) != {"profile", "metrics"}:
        raise ValueError("Metric contracts require exactly profile and metrics.")
    profile = contract["profile"]
    if not isinstance(profile, str) or len(profile) > 64 or not _PROFILE.fullmatch(profile):
        raise ValueError("Metric contract profile must be a bounded lowercase profile name.")
    metrics = contract["metrics"]
    if not isinstance(metrics, list) or not 1 <= len(metrics) <= MAX_METRICS:
        raise ValueError("A metric contract requires 1-32 exact metric declarations.")
    names = set()
    checked = []
    for metric in metrics:
        if not isinstance(metric, dict) or set(metric) != {"name", "type", "labels"}:
            raise ValueError("Each metric requires exactly name, type and labels.")
        name, kind, labels = metric["name"], metric["type"], metric["labels"]
        if (not isinstance(name, str) or len(name) > 128 or not _METRIC.fullmatch(name)
                or name in names):
            raise ValueError("Metric names must be exact, unique Prometheus identifiers.")
        if not isinstance(kind, str) or kind not in {"counter", "gauge", "histogram_bucket"}:
            raise ValueError("Metric type must be counter, gauge or histogram_bucket.")
        if (not isinstance(labels, list) or len(labels) > 16
                or any(not isinstance(label, str) or len(label) > 128
                       or not _LABEL.fullmatch(label) or label == "__name__" for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Metric labels must be distinct, exact label names (at most 16).")
        names.add(name)
        checked.append({"name": name, "type": kind, "labels": list(labels)})
    result["metric_contract"] = {"profile": profile, "metrics": checked}
    return result


def snapshot_selection_valid(snapshot):
    """Read the captured selection limit, preserving older three-skill snapshots."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("skills"), list):
        return False
    limit = snapshot.get("max_selected_skills", 3)
    return type(limit) is int and limit >= 1 and len(snapshot["skills"]) <= limit


def resolve_capabilities(skill_snapshot, eligible_collectors):
    """Project all eligible matches without executing, auto-selecting or granting access."""
    if (not isinstance(skill_snapshot, dict) or type(skill_snapshot.get("format_version")) is not int
            or skill_snapshot["format_version"] not in {1, 2}
            or not isinstance(skill_snapshot.get("skills"), list)
            or not snapshot_selection_valid(skill_snapshot)):
        raise ValueError("Expected a bounded skill snapshot with format_version=1.")
    if not isinstance(eligible_collectors, dict):
        raise ValueError("Expected the server's eligible collector catalog.")
    requirements = []
    seen_skills = set()
    for skill in skill_snapshot["skills"]:
        if not isinstance(skill, dict) or not isinstance(skill.get("name"), str):
            raise ValueError("Invalid skill snapshot entry.")
        identity = skill.get("skill_id", skill["name"])
        if not isinstance(identity, str) or identity in seen_skills:
            raise ValueError("Skill snapshots must not repeat Skill identities.")
        seen_skills.add(identity)
        declaration = validate_capability_declaration(skill.get("capability_contract", {"version": 1}))
        requirements.append((skill, declaration))
    requested = {capability for _, declaration in requirements
                 for field in ("required_capabilities", "optional_capabilities")
                 for capability in declaration[field]}
    matches = {capability: [] for capability in sorted(requested)}
    contracts = []
    for collector_id, target in sorted(eligible_collectors.items(), key=lambda item: str(item[0])):
        if not isinstance(collector_id, str) or not isinstance(target, dict):
            raise ValueError("Eligible collector entries must have string IDs and object contracts.")
        if (target.get("name") in _SKILL_EXCLUDED_COLLECTORS
                or target.get("policy") not in {"auto-approved", "ai-assisted"}):
            continue
        capabilities = validate_capabilities(target.get("capabilities", []))
        shared = sorted(requested & set(capabilities))
        if not shared:
            continue
        if (target.get("kind") not in {"builtin", "custom"}
                or not isinstance(target.get("name"), str) or not target["name"]
                or not isinstance(target.get("version"), str) or not target["version"]):
            raise ValueError("Matched collector is missing its kind, name or exact version.")
        contract = {"collector_id": collector_id, "name": target["name"],
                    "version": target["version"], "kind": target["kind"],
                    "execution_policy": target["policy"],
                    "arguments_schema": validate_schema(target.get("schema")),
                    "capabilities": capabilities}
        contracts.append(contract)
        for capability in shared:
            matches[capability].append(collector_id)
            if len(matches[capability]) > MAX_MATCHES_PER_CAPABILITY:
                raise ValueError("Too many eligible capability matches; narrow the supplied catalog. No contract was selected.")
    result = {"format_version": 1, "resolution_scope": "supplied_eligible_collector_catalog",
              "skills": [], "collectors": contracts, "missing_required_capabilities": []}
    for skill, declaration in requirements:
        row = {"name": skill["name"], "version": skill.get("version"),
               "package_sha256": skill.get("package_sha256")}
        row.update({key: skill[key] for key in ("skill_id", "revision_id", "revision_number", "userid", "builtin")
                    if key in skill})
        for field in ("required_capabilities", "optional_capabilities"):
            row[field] = [{"capability": capability,
                           "status": "AVAILABLE" if matches[capability] else "UNAVAILABLE",
                           "collector_ids": list(matches[capability]),
                           "selection_required": len(matches[capability]) > 1}
                          for capability in declaration[field]]
        if "metric_contract" in declaration:
            row["metric_contract"] = deepcopy(declaration["metric_contract"])
        result["skills"].append(row)
        result["missing_required_capabilities"].extend(
            capability for capability in declaration["required_capabilities"] if not matches[capability])
    result["missing_required_capabilities"] = sorted(set(result["missing_required_capabilities"]))
    result["required_capabilities_available"] = not result["missing_required_capabilities"]
    result["notice"] = (
        "No collector was selected or executed. All matches come from the supplied eligible catalog; "
        "do not infer target environment from capability alone. Metric contracts declare expected "
        "instrumentation, not available samples or application health. Execution permissions and "
        "confirmation must be rechecked by the existing runner. No discovery fallback is provided.")
    try:
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Capability resolution must contain finite JSON data.") from exc
    if len(encoded.encode("utf-8")) > MAX_RESOLUTION_BYTES:
        raise ValueError("Capability resolution exceeds 32 KiB; narrow the skill or catalog selection. Schemas were not truncated.")
    return result
