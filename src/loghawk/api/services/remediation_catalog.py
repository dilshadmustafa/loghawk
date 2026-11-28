"""Read-only planning catalog for registered remediation, rollback and collector Tasks.

Only metadata is exposed to the model. Source is read solely to pin its digest;
this module never imports or executes task artifacts.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import re

from loghawk.api.services import task_store2
from loghawk.builtin_tasks import builtin_task_registry as registry
from loghawk.builtin_tasks.contracts import validate_schema
from loghawk.builtin_tasks.loader import load_definitions, source_code


TASK_KINDS = frozenset({"remediation", "rollback", "collector"})
EXECUTABLE_TYPES = frozenset({"python", "bash", "powershell", "windows-cmd"})
POLICIES = frozenset({"manual", "ai-assisted", "auto-approved", "disabled"})


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _binding(*, task_ref: str, kind: str, name: str, version: str,
             task_kind: str, artifact_type: str, policy: str,
             approved: bool, enabled: bool, schema: dict | None,
             description: str, content: str | None, task_id: str | None = None,
             artifact_id: str | None = None, extra_blockers: list[str] | None = None) -> dict:
    blockers = list(extra_blockers or [])
    if not enabled:
        blockers.append("Task version is disabled.")
    if not approved:
        blockers.append("Task version has not been approved.")
    if policy == "disabled":
        blockers.append("Task execution policy is disabled.")
    elif policy not in POLICIES:
        blockers.append("Task execution policy is unsupported.")
    if artifact_type not in EXECUTABLE_TYPES:
        blockers.append("This artifact type is not supported by the remediation runner.")
    normalized_schema = None
    if schema is None:
        blockers.append("Task version has no arguments schema.")
    else:
        try:
            normalized_schema = validate_schema(schema)
        except ValueError as exc:
            blockers.append("Task arguments schema is invalid: " + str(exc)[:300])
    if not content:
        blockers.append("Task artifact is unavailable or empty.")
    return {
        "task_ref": task_ref, "kind": kind, "task_id": task_id,
        "name": name, "version": version, "artifact_id": artifact_id,
        "artifact_sha256": _digest(content) if content is not None else None,
        "task_kind": task_kind, "artifact_type": artifact_type,
        "policy": policy, "approved": bool(approved), "enabled": bool(enabled),
        "schema": normalized_schema,
        "schema_sha256": _digest(json.dumps(normalized_schema, sort_keys=True,
                                              separators=(",", ":"))) if normalized_schema is not None else None,
        "description": str(description or "")[:2000],
        "blockers": list(dict.fromkeys(blockers)),
    }


def build_catalog() -> dict[str, dict]:
    """Snapshot current definitions, including unavailable Tasks for honest planning.

The normal registry synchronizes packaged registrations. No task executes and no
task permissions are changed. A plan binding must be rechecked before execution.
"""
    catalog = {}
    definitions = load_definitions()
    for item in registry.list_tasks():
        if item.get("task_kind") not in TASK_KINDS:
            continue
        name, version = str(item["name"]), str(item["version"])
        installed = definitions.get(name)
        blockers = []
        content = None
        if installed is None or any(str(installed.get(key)) != str(item.get(key))
                                    for key in ("version", "task_kind", "artifact_type")):
            blockers.append("Installed artifact does not match its registered task version.")
        else:
            content = source_code(name)
            if installed.get("arguments_schema") != item.get("arguments_schema"):
                blockers.append("Installed arguments schema does not match the registered version.")
        ref = f"builtin:{name}:{version}"
        catalog[ref] = _binding(
            task_ref=ref, kind="builtin", name=name, version=version,
            task_kind=item["task_kind"], artifact_type=item["artifact_type"],
            policy=item.get("execution_policy", "manual"),
            approved=item.get("approved", False), enabled=item.get("enabled", False),
            schema=item.get("arguments_schema"), description=item.get("description", ""),
            content=content, extra_blockers=blockers,
        )
    for item in task_store2.list_tasks():
        if item.get("task_kind") not in TASK_KINDS:
            continue
        artifact = item.get("latest_artifact") or {}
        version = str(artifact.get("version", "unversioned"))
        ref = f"custom:{item['id']}:{version}"
        catalog[ref] = _binding(
            task_ref=ref, kind="custom", name=item["name"], version=version,
            task_id=item["id"], artifact_id=artifact.get("id"),
            task_kind=item["task_kind"], artifact_type=item.get("artifact_type", ""),
            policy=item.get("execution_policy", "manual"),
            approved=artifact.get("approved", False), enabled=artifact.get("enabled", False),
            schema=artifact.get("arguments_schema"), description=item.get("description", ""),
            content=artifact.get("content"),
            extra_blockers=[] if artifact else ["Task has no saved version."],
        )
    return catalog


def _search(catalog: dict[str, dict], task_kind: str, query: str,
            limit: int, offset: int) -> dict:
    if task_kind not in TASK_KINDS:
        raise ValueError("Task kind is not available to remediation planning.")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer between 1 and 20.")
    if type(offset) is not int or not 0 <= offset <= 10000:
        raise ValueError("offset must be an integer between 0 and 10000.")
    if not isinstance(query, str) or len(query) > 300:
        raise ValueError("query must be text of at most 300 characters.")
    terms = query.casefold().split()
    matches = []
    for binding in catalog.values():
        if binding["task_kind"] != task_kind:
            continue
        name = binding["name"].casefold()
        description = binding["description"].casefold()
        score = sum(4 * (term in name) + (term in description) for term in terms)
        if terms and not score:
            continue
        matches.append((score, binding))
    matches.sort(key=lambda row: (-row[0], row[1]["name"].casefold(), row[1]["task_ref"]))
    tasks = []
    for _, binding in matches[offset:offset + limit]:
        tasks.append({key: deepcopy(binding[key]) for key in (
            "task_ref", "name", "version", "task_kind", "artifact_type", "policy",
            "approved", "enabled", "description", "blockers")})
    next_offset = offset + len(tasks)
    return {"tasks": tasks, "total": len(matches), "offset": offset,
            "next_offset": next_offset if next_offset < len(matches) else None}


def list_tasks(catalog: dict[str, dict], task_kind: str, query: str = "",
               limit: int = 5, offset: int = 0) -> dict:
    if task_kind not in {"remediation", "rollback"}:
        raise ValueError("list_tasks accepts only remediation or rollback.")
    return _search(catalog, task_kind, query, limit, offset)


def verification_collectors(catalog: dict[str, dict], query: str = "",
                            limit: int = 5, offset: int = 0) -> dict:
    return _search(catalog, "collector", query, limit, offset)


def inspect_task(catalog: dict[str, dict], task_ref: str) -> dict:
    if task_ref not in catalog:
        raise ValueError("Unknown task reference; discover the task first.")
    return deepcopy(catalog[task_ref])


def redacted_catalog(catalog: dict[str, dict], redact_fn) -> dict[str, dict]:
    """Redact catalog content without erasing a contract's property definitions.

    Generic dictionary redaction treats a property named ``password`` as a
    credential value and replaces its entire schema. Here property names and
    structural constraints survive. Sensitive defaults/enums are removed and
    the original schema digest is retained for provenance, never recomputed as
    though the redacted representation were the registered contract.
    """
    sensitive = re.compile(r"password|secret|token|api.?key|authorization|credential", re.I)
    result = deepcopy(catalog)

    def safe_text(value):
        redacted = redact_fn(value)
        return redacted if isinstance(redacted, str) else "[REDACTED]"

    def data_value(value):
        if isinstance(value, str):
            return safe_text(value)
        if isinstance(value, list):
            return [data_value(item) for item in value]
        if isinstance(value, dict):
            return {key: "[REDACTED]" if sensitive.search(key) else data_value(item)
                    for key, item in value.items()}
        return value

    for binding in result.values():
        for field in ("name", "description"):
            if isinstance(binding.get(field), str):
                binding[field] = safe_text(binding[field])
        binding["blockers"] = [safe_text(str(item)) for item in binding.get("blockers", [])]
        original_schema = binding.get("schema")
        if original_schema is None:
            continue
        schema = deepcopy(original_schema)
        removed_sensitive_values = False

        def visit(node, sensitive_parent=False):
            nonlocal removed_sensitive_values
            if isinstance(node.get("description"), str):
                node["description"] = safe_text(node["description"])
            for field in ("default", "enum"):
                if field not in node:
                    continue
                if sensitive_parent:
                    node.pop(field)
                    removed_sensitive_values = True
                else:
                    cleaned = data_value(node[field])
                    if cleaned != node[field]:
                        # A changed default or choice is no longer the task's
                        # declared value. Remove it rather than inventing one.
                        node.pop(field)
                    else:
                        node[field] = cleaned
            if node.get("type") == "object":
                for name, child in node.get("properties", {}).items():
                    visit(child, sensitive_parent or bool(sensitive.search(name)))
            elif node.get("type") == "array":
                visit(node["items"], sensitive_parent)

        visit(schema)
        binding["schema"] = schema
        if schema != original_schema:
            binding["schema_redacted"] = True
            binding["blockers"].append(
                "Argument contract was redacted; review the original registered contract before execution.")
        if removed_sensitive_values:
            binding["blockers"].append(
                "Sensitive argument defaults or choices were omitted; supply credentials securely before execution.")
        binding["blockers"] = list(dict.fromkeys(binding["blockers"]))
    return result
