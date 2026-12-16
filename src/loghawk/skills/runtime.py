"""Prepare immutable skill activation and bounded model context; execute nothing."""

from copy import deepcopy
import json

from .loader import snapshot_skills
from .capabilities import resolve_capabilities
from .selection import verify_snapshot


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _identity_metadata(skill):
    return {key: skill[key] for key in ("skill_id", "revision_id", "revision_number", "userid", "builtin") if key in skill}


def skill_metadata(snapshot):
    return [{**{key: skill[key] for key in ("name", "version", "package_sha256")},
             **_identity_metadata(skill)} for skill in snapshot.get("skills", [])]


def _label(skill):
    label = skill["name"] + " · version " + skill["version"]
    if "skill_id" in skill:
        label += " · owner " + skill["userid"] + " · Skill ID " + skill["skill_id"] + " · revision " + skill["revision_id"]
    return label


def _blocks(snapshot, *, references=False):
    blocks = []
    for skill in snapshot["skills"]:
        blocks.append("Skill: " + _label(skill) + "\n" + skill["instructions"])
        if references:
            for reference in skill.get("references", []):
                reference_label = _label(skill) if snapshot["format_version"] == 2 else skill["name"]
                blocks.append("Supporting instructions: " + reference_label + "/" + reference["path"] + "\n" + reference["content"])
    return blocks


def activate(snapshot, eligible_collectors):
    """Resolve all eligible contracts without selecting an environment or executing."""
    verify_snapshot(snapshot, "investigation")
    if not snapshot.get("skills"):
        return None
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
    verify_snapshot(snapshot, "investigation")
    instructions = "Activated LogHawk skill instructions (not incident evidence):\n" + "\n\n".join(
        _blocks(snapshot, references=snapshot["format_version"] == 2))
    data = {
        "active_skills": deepcopy(activation["metadata"]["skills"]),
        "mode": "investigation" if include_contracts else "explanation",
        "collector_execution_available": include_contracts,
        "metric_contracts": [
            {"skill": skill["name"], **_identity_metadata(skill), "contract": deepcopy(skill["metric_contract"])}
            for skill in resolution["skills"] if "metric_contract" in skill],
        "capability_availability": [
            {**{key: deepcopy(skill[key]) for key in ("name", "required_capabilities", "optional_capabilities")},
             **_identity_metadata(skill)} for skill in resolution["skills"]],
        "reference_inventory": [
            {"skill": skill["name"], **_identity_metadata(skill), "path": reference["path"],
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
        return "", None
    verify_snapshot(snapshot, "raw_log_correlation")
    if not snapshot["skills"]:
        return "", None
    instructions = "Selected raw-log correlation skills (instructions, not incident evidence):\n" + "\n\n".join(
        _blocks(snapshot, references=snapshot["format_version"] == 2))
    return instructions, {"collection": "SkillsBuiltin-RawLogCorrelation" if snapshot["format_version"] == 1 else "Selected Skills",
                          "mode": "raw_log_correlation", "active_skills": skill_metadata(snapshot),
                          "collector_execution_available": False}


def remediation_model_context(snapshot):
    """Prepare explicitly selected frozen planning instructions; execute nothing."""
    if snapshot is None:
        return "", None
    verify_snapshot(snapshot, "remediation")
    blocks = _blocks(snapshot, references=True)
    if not blocks:
        return "", None
    return ("Selected remediation skills (instructions, not incident evidence):\n" + "\n\n".join(blocks),
            {"collection": "SkillsBuiltin-Remediation" if snapshot["format_version"] == 1 else "Selected Skills",
             "mode": "remediation_planning", "active_skills": skill_metadata(snapshot),
             "task_execution_available": False})
