"""Prepare immutable skill activation and bounded model context; execute nothing."""

from copy import deepcopy
from hashlib import sha256
import json

from .loader import snapshot_skills
from .capabilities import resolve_capabilities, snapshot_selection_valid


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def skill_metadata(snapshot):
    return [{key: skill[key] for key in ("name", "version", "package_sha256")}
            for skill in snapshot.get("skills", [])]


def activate(snapshot, eligible_collectors):
    """Resolve all eligible contracts without selecting an environment or executing."""
    if not snapshot.get("skills"):
        return None
    for skill in snapshot["skills"]:
        original = {key: value for key, value in skill.items() if key != "package_sha256"}
        if sha256(_json(original).encode("utf-8")).hexdigest() != skill.get("package_sha256"):
            raise ValueError("Skill snapshot package hash does not match its captured content.")
    resolution = resolve_capabilities(snapshot, eligible_collectors)
    metadata = {
        "skills": skill_metadata(snapshot),
        "collector_ids": [item["collector_id"] for item in resolution["collectors"]],
        "collector_count": len(resolution["collectors"]),
        "missing_required_capabilities": resolution["missing_required_capabilities"],
        "collector_executions": 0,
    }
    return {"snapshot": deepcopy(snapshot), "resolution": resolution, "metadata": metadata}


def model_context(activation, *, include_contracts):
    """Return one instruction block and one data block from the frozen activation."""
    if not activation:
        return "", None
    snapshot, resolution = activation["snapshot"], activation["resolution"]
    instructions = "\n\n".join(
        "Skill: " + skill["name"] + " · version " + skill["version"] + "\n" + skill["instructions"]
        for skill in snapshot["skills"])
    instructions = "Activated LogHawk skill instructions (not incident evidence):\n" + instructions
    data = {
        "active_skills": deepcopy(activation["metadata"]["skills"]),
        "mode": "investigation" if include_contracts else "explanation",
        "collector_execution_available": include_contracts,
        "metric_contracts": [
            {"skill": skill["name"], "contract": deepcopy(skill["metric_contract"])}
            for skill in resolution["skills"] if "metric_contract" in skill],
        "capability_availability": [
            {key: deepcopy(skill[key]) for key in
             ("name", "required_capabilities", "optional_capabilities")}
            for skill in resolution["skills"]],
        "reference_inventory": [
            {"skill": skill["name"], "path": reference["path"],
             "content_sha256": reference["content_sha256"]}
            for skill in snapshot["skills"] for reference in skill.get("references", [])],
        "missing_required_capabilities": list(resolution["missing_required_capabilities"]),
        "collector_executions_during_activation": 0,
    }
    if include_contracts:
        data["resolved_collector_contracts"] = deepcopy(resolution["collectors"])
    return instructions, data


def input_metadata(activation, instructions, data):
    if not activation:
        return {"active_skills": [], "instruction_chars": 0, "data_chars": 0}
    return {"active_skills": deepcopy(activation["metadata"]["skills"]),
            "instruction_chars": len(instructions), "data_chars": len(_json(data)),
            "collector_contracts_supplied": len(data.get("resolved_collector_contracts", [])),
            "missing_required_capabilities": list(activation["metadata"]["missing_required_capabilities"])}


def raw_log_model_context(snapshot):
    """Apply only explicitly selected, captured raw-stage instructions; no tools."""
    if snapshot is None:
        return "", None  # Older requests never selected raw-log skills.
    if (not isinstance(snapshot, dict) or snapshot.get("format_version") != 1
            or snapshot.get("category") != "raw_log_correlation"
            or not snapshot_selection_valid(snapshot)):
        raise ValueError("Invalid saved raw-log skill snapshot.")
    if not snapshot["skills"]:
        return "", None
    for skill in snapshot["skills"]:
        original = {key: value for key, value in skill.items() if key != "package_sha256"}
        if sha256(_json(original).encode("utf-8")).hexdigest() != skill.get("package_sha256"):
            raise ValueError("Raw-log skill package hash does not match its captured content.")
    instructions = "Selected raw-log correlation skills (instructions, not incident evidence):\n" + "\n\n".join(
        "Skill: " + skill["name"] + " · version " + skill["version"] + "\n" + skill["instructions"]
        for skill in snapshot["skills"])
    return instructions, {"collection": "SkillsBuiltin-RawLogCorrelation", "mode": "raw_log_correlation",
                          "active_skills": skill_metadata(snapshot), "collector_execution_available": False}


def remediation_model_context(snapshot):
    """Prepare explicitly selected frozen planning instructions; execute nothing."""
    if snapshot is None:
        return "", None
    if (not isinstance(snapshot, dict) or snapshot.get("format_version") != 1
            or snapshot.get("category") != "remediation"
            or not snapshot_selection_valid(snapshot)):
        raise ValueError("Invalid saved remediation skill snapshot.")
    blocks = []
    for skill in snapshot["skills"]:
        if not isinstance(skill, dict):
            raise ValueError("Invalid saved remediation skill package.")
        original = {key: value for key, value in skill.items() if key != "package_sha256"}
        if sha256(_json(original).encode("utf-8")).hexdigest() != skill.get("package_sha256"):
            raise ValueError("Remediation skill package hash does not match its captured content.")
        blocks.append("Skill: " + skill["name"] + " · version " + skill["version"]
                      + "\n" + skill["instructions"])
        for reference in skill.get("references", []):
            blocks.append("Supporting instructions: " + skill["name"] + "/"
                          + reference["path"] + "\n" + reference["content"])
    if not blocks:
        return "", None
    return ("Selected remediation skills (instructions, not incident evidence):\n"
            + "\n\n".join(blocks),
            {"collection": "SkillsBuiltin-Remediation", "mode": "remediation_planning",
             "active_skills": skill_metadata(snapshot), "task_execution_available": False})
