"""Human preparation of immutable remediation revisions; no task or model calls."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from loghawk.api.services import remediation_basis as basis
from loghawk.api.services import remediation_plan as contracts
from loghawk.api.services.remediation_input_collection import describe as input_guides, fill_review_requirements
from loghawk.database.timestamps import utc_now
from loghawk.builtin_tasks.contracts import validate_arguments
from loghawk.api.services.remediation_verification import preparation_guides


class SourceReviewWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_basis_sha256: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1500)] = ""


class TaskSelectionWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_ref: contracts.TaskRef
    contract_sha256: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


FieldPath = Annotated[list[contracts.ShortText | Annotated[int, Field(ge=0, le=32000)]], Field(max_length=7)]


class ArgumentQuery(contracts.StrictProposal):
    task_ref: contracts.TaskRef
    path: FieldPath = Field(default_factory=list)
    scope: Literal["suggested", "rca", "plan"] = "suggested"
    search: Annotated[str, StringConstraints(max_length=200)] = ""
    offset: int = Field(default=0, ge=0, le=20000)


class ArgumentSource(contracts.StrictProposal):
    step_id: contracts.StepId
    kind: Literal["remediation", "rollback", "verification"]
    check_index: int | None = Field(default=None, ge=0, le=9)
    task_ref: contracts.TaskRef
    path: FieldPath
    candidate_id: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class PreparationWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["dry_run", "execute"]
    input_sources: dict[contracts.StepId, Annotated[str, StringConstraints(
        pattern=r"^(?:saved:[A-Za-z0-9_-]{1,200}|[a-f0-9]{32})$")]] = Field(default_factory=dict, max_length=50)
    source_review: SourceReviewWrite | None = None
    task_selections: list[TaskSelectionWrite] = Field(default_factory=list, max_length=600)
    argument_sources: list[ArgumentSource] = Field(default_factory=list, max_length=1000)
    reviewed_evidence_labels: list[contracts.Label] = Field(default_factory=list, max_length=1000)


def _basis_digest(source):
    value = source.get("remediation_basis") or basis.build(source)
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, default=str).encode("utf-8")).hexdigest()


def _mutations(plan):
    for step in plan.get("steps", []):
        for kind in ("remediation", "rollback"):
            if step.get(kind) is not None:
                yield step, kind, step[kind]


def _dry_run_field(action, catalog):
    schema = (catalog.get(action.get("task_ref")) or {}).get("schema") or {}
    field = schema.get("properties", {}).get("dry_run")
    return field if field and field.get("type") == "boolean" else None


def describe(base, source):
    saved = base.get("plan") or base.get("model_plan")
    if not saved:
        raise ValueError("A saved plan is required before preparing execution inputs.")
    draft = contracts.model_input(saved)
    suggested_changes = fill_review_requirements(draft, base["catalog"])
    mutations = list(_mutations(draft))
    unavailable, modes, actions = [], [], []
    for step, kind, action in mutations:
        field = _dry_run_field(action, base["catalog"])
        if field is None or ("enum" in field and True not in field["enum"]):
            unavailable.append(step["step_id"] + " / " + kind)
        modes.append(action.get("arguments", {}).get("dry_run", field.get("default") if field else None))
    for step in draft["steps"]:
        entries = [(kind, None, step[kind]) for kind in ("remediation", "rollback") if step.get(kind)]
        entries.extend(("verification", index, check["collector"]) for index, check in enumerate(step["verification"]))
        for kind, index, action in entries:
            binding = base["catalog"].get(action.get("task_ref")) or {}
            actions.append({"step_id": step["step_id"], "kind": kind, "check_index": index,
                            "task_ref": action.get("task_ref"), "schema": deepcopy(binding.get("schema"))})
    current_mode = saved.get("execution_mode")
    if current_mode is None and modes and all(value is True for value in modes):
        current_mode = "dry_run"
    elif current_mode is None and modes and all(value is False for value in modes):
        current_mode = "execute"
    return {"base_revision_id": base["id"], "draft": draft,
            "max_steps": base["settings"]["limits"]["MAX_PLAN_STEPS"],
            "evidence_labels": {key: str(item.get("label") or key)[:500]
                                for key, item in source["evidence"].items()
                                if item.get("evidence_ref") in source["references"]}, "actions": actions,
            "guides": input_guides(base, source), "suggested_changes": suggested_changes,
            "verification_guides": preparation_guides(base),
            "mode": current_mode, "dry_run_available": bool(mutations) and not unavailable,
            "dry_run_unavailable_for": unavailable,
            "source_review": {"basis_sha256": _basis_digest(source),
                              "limitations": basis.source_limitations(source)},
            "notice": "Preparation saves a new revision. It does not execute tasks or approve the plan."}


def prepare(value, options, catalog, source, user, *, max_plan_chars):
    options = PreparationWrite.model_validate(options).model_dump()
    contracts._bounded_json(value, max_plan_chars)
    try:
        candidate = contracts.ProposedPlan.model_validate(value).model_dump()
    except ValidationError as exc:
        details = exc.errors(include_url=False, include_input=False)
        errors = [".".join(str(part) for part in item["loc"]) + ": " + item["msg"] for item in details[:8]]
        raise ValueError("Invalid reviewed plan: " + "; ".join(errors)) from exc
    fill_review_requirements(candidate, catalog)
    mutations = list(_mutations(candidate))
    if not mutations:
        raise ValueError("The plan needs a remediation action before choosing an execution mode.")
    for step, kind, action in mutations:
        field = _dry_run_field(action, catalog)
        if options["mode"] == "dry_run" and field is None:
            raise ValueError("Dry run is unavailable for " + step["step_id"] + " / " + kind)
        if field is not None:
            action.setdefault("arguments", {})["dry_run"] = options["mode"] == "dry_run"
    review = None
    if options["source_review"] is not None:
        submitted = options["source_review"]
        if submitted["expected_basis_sha256"] != _basis_digest(source):
            raise ValueError("The source basis changed. Refresh and review its limitations again.")
        limitations = basis.source_limitations(source)
        review = {"basis_sha256": submitted["expected_basis_sha256"],
                  "note": submitted["note"] or (
                      "I reviewed the displayed source limitations. This acknowledgement "
                      "is not a current-state check or execution approval."), "reviewed_by": user["userid"],
                  "reviewed_at": utc_now(), "acknowledged_limitations": limitations,
                  "current_checks_completed": False}
        # Remove only this exact server-generated condition, preserving other gaps.
        inherited = " ".join(limitations)
        candidate["missing_evidence"] = [item for item in candidate.get("missing_evidence", []) if item != inherited]
    return candidate, review, options["mode"]


def resolve_arguments(action, receipt, *, step_id):
    """Consume the execution coordinator's server-owned receipt, never client-submitted results."""
    if receipt.get("step_id") != step_id or receipt.get("task_kind") != "remediation":
        raise ValueError("The receipt does not belong to this remediation step.")
    values = deepcopy(action["arguments"])
    for key, item in action.get("input_bindings", {}).items():
        if key in values:
            raise ValueError("An input has both a concrete value and receipt binding: " + key)
        if item["source"] == "remediation_completed_at":
            if (receipt.get("status") != "COMPLETED" or not receipt.get("completed_at")
                    or receipt.get("execution_mode") != "execute"):
                raise ValueError("Post-change verification needs a successful Apply execution receipt.")
            value = receipt["completed_at"]
        elif item["source"] == "remediation_previous_state":
            data = receipt.get("data")
            value = data.get("previous_state") if isinstance(data, dict) else None
            for part in item["path"]:
                if not isinstance(value, dict) or part not in value:
                    raise ValueError("Captured previous state does not supply input " + key)
                value = value[part]
        else:
            raise ValueError("Unknown execution receipt binding.")
        values[key] = value
    return validate_arguments(action["binding"]["schema"], values)
