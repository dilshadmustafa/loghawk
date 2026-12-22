"""Bounded remediation proposals, resolved against server-owned saved references.

Validation produces a reviewable plan. It never approves or executes an action,
evaluates a predicate, or treats a successful task as verified recovery.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from loghawk.builtin_tasks.contracts import validate_arguments, validate_schema
from loghawk.api.services.remediation_verification import condition_issues


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
Label = Annotated[str, StringConstraints(pattern=r"^E[1-9][0-9]*$", max_length=24)]
StepId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")]
TaskRef = Annotated[str, StringConstraints(min_length=1, max_length=240)]


class StrictProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ReceiptInput(StrictProposal):
    source: Literal["remediation_completed_at", "remediation_previous_state"]
    path: list[ShortText] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def compatible_path(self):
        if self.source == "remediation_completed_at" and self.path:
            raise ValueError("A completion-time binding takes no field path.")
        if self.source == "remediation_previous_state" and not self.path:
            raise ValueError("A previous-state binding requires an explicit field path.")
        return self


class ProposedAction(StrictProposal):
    task_ref: TaskRef | None = None
    arguments: dict[str, Any] = Field(default_factory=dict, max_length=50)
    input_bindings: dict[ShortText, ReceiptInput] = Field(default_factory=dict, max_length=50)
    unresolved_inputs: list[ShortText] = Field(default_factory=list, max_length=30)
    missing_task_description: Text | None = None

    @model_validator(mode="after")
    def missing_task_explained(self):
        if self.task_ref is None and not self.missing_task_description:
            raise ValueError("An action without a registered task needs missing_task_description.")
        if self.task_ref is not None and self.missing_task_description is not None:
            raise ValueError("A registered task cannot also be described as missing.")
        _bounded_json(self.arguments, 32000)
        _bounded_json({key: value.model_dump() for key, value in self.input_bindings.items()}, 32000)
        return self


class VerificationPredicate(StrictProposal):
    path: Annotated[str, StringConstraints(
        pattern=r"^(?:\$\.)?[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$",
        max_length=250)]
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte", "nonempty", "is_true", "is_false"]
    value: str | int | float | bool | None = None

    @model_validator(mode="after")
    def compatible_value(self):
        if self.operator in {"gt", "gte", "lt", "lte"}:
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ValueError("Numeric comparison predicates need a numeric value.")
        if self.operator in {"nonempty", "is_true", "is_false"} and self.value is not None:
            raise ValueError("This predicate operator does not take a value.")
        if isinstance(self.value, str) and len(self.value) > 1000:
            raise ValueError("Predicate text value exceeds 1000 characters.")
        return self


class AllVerificationPredicates(StrictProposal):
    all: list[VerificationPredicate] = Field(min_length=1, max_length=32)


class VerificationCheck(StrictProposal):
    description: Text
    collector: ProposedAction
    predicate: VerificationPredicate | AllVerificationPredicates
    unresolved_inputs: list[ShortText] = Field(default_factory=list, max_length=20)


class RemediationStep(StrictProposal):
    step_id: StepId
    title: ShortText
    rationale: Text
    evidence_references: list[Label] = Field(min_length=1, max_length=20)
    target_description: Text
    depends_on: list[StepId] = Field(default_factory=list, max_length=50)
    remediation: ProposedAction
    rollback_requested: bool = True
    verification_requested: bool = True
    rollback: ProposedAction | None = None
    rollback_unavailable_reason: Text | None = None
    required_previous_state: list[Text] = Field(default_factory=list, max_length=20)
    preconditions: list[Text] = Field(default_factory=list, max_length=20)
    verification: list[VerificationCheck] = Field(default_factory=list, max_length=10)
    verification_wait_seconds: int = Field(default=0, ge=0, le=3600)

    @model_validator(mode="after")
    def rollback_explained(self):
        # Missing selected components remain NEEDS_INPUT; explicit opt-outs are not omissions.
        if not self.rollback_requested and (self.rollback is not None or self.rollback_unavailable_reason is not None):
            raise ValueError("Unselected rollback must have rollback=null and rollback_unavailable_reason=null.")
        if not self.verification_requested and (self.verification or self.verification_wait_seconds):
            raise ValueError("Unselected verification must have verification=[] and verification_wait_seconds=0.")
        if self.rollback is not None and self.rollback_unavailable_reason is not None:
            raise ValueError("Provide a rollback action or an unavailable reason, not both.")
        return self


class AlternativeRemedy(StrictProposal):
    title: ShortText
    rationale: Text
    evidence_references: list[Label] = Field(min_length=1, max_length=20)
    replaces_steps: list[StepId] = Field(default_factory=list, max_length=50)
    suggested_action: Text


class ProposedPlan(StrictProposal):
    title: ShortText
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)]
    steps: list[RemediationStep] = Field(default_factory=list, max_length=50)
    alternatives: list[AlternativeRemedy] = Field(default_factory=list, max_length=10)
    missing_evidence: list[Text] = Field(default_factory=list, max_length=20)


def _bounded_json(value: Any, limit: int) -> None:
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Plan values must be finite JSON data.") from exc
    if len(encoded) > limit:
        raise ValueError(f"Plan data exceeds its {limit}-character limit.")

    def visit(item, depth=0):
        if depth > 12:
            raise ValueError("Plan data is nested too deeply.")
        if isinstance(item, dict):
            if any(not isinstance(key, str) or len(key) > 300 for key in item):
                raise ValueError("Plan object keys must be bounded strings.")
            for child in item.values():
                visit(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                visit(child, depth + 1)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Plan numbers must be finite.")
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise ValueError("Plan values must be JSON data.")

    visit(value)


def plan_schema(max_steps: int = 10) -> dict:
    if type(max_steps) is not int or not 1 <= max_steps <= 50:
        raise ValueError("Maximum plan steps must be between 1 and 50.")
    schema = ProposedPlan.model_json_schema()
    schema["properties"]["steps"]["maxItems"] = max_steps
    return schema


def _partial_arguments(schema: dict, arguments: dict) -> tuple[dict, list[str]]:
    """Validate all supplied values, allowing absent required inputs for review.

    A missing value is never invented. Defaults explicitly declared by the task
    contract retain their existing contract behavior.
    """
    schema = validate_schema(schema)
    missing = []

    def remove_required(node):
        if node["type"] == "object":
            node["required"] = []
            for spec in node.get("properties", {}).values():
                remove_required(spec)
        elif node["type"] == "array":
            remove_required(node["items"])

    def validate_node(node, value, path):
        relaxed = deepcopy(node)
        remove_required(relaxed)
        if node["type"] == "object" and isinstance(value, dict):
            properties = node.get("properties", {})
            values = dict(value)
            for key, spec in properties.items():
                if key not in values and "default" in spec:
                    values[key] = deepcopy(spec["default"])
            for key in node.get("required", []):
                if key not in values:
                    missing.append(f"{path}.{key}")
            for key, child in list(values.items()):
                if key in properties:
                    values[key] = validate_node(properties[key], child, f"{path}.{key}")
            return validate_arguments(relaxed, values)
        if node["type"] == "array" and isinstance(value, list):
            value = [validate_node(node["items"], child, f"{path}[{index}]")
                     for index, child in enumerate(value)]
        return validate_arguments({"type": "object", "properties": {"value": relaxed},
                                   "required": ["value"], "additionalProperties": False},
                                  {"value": value})["value"]

    normalized = validate_node(schema, arguments, "arguments")
    return normalized, list(dict.fromkeys(missing))


def _resolve_action(action: dict, expected_kind: str, catalog: dict,
                    inspected: set[str]) -> dict:
    action = deepcopy(action)
    ref = action["task_ref"]
    blockers = []
    if ref is None:
        action.update(binding=None, readiness="TASK_REQUIRED", blockers=["A registered task is required."])
        return action
    if ref not in catalog or ref not in inspected:
        raise ValueError("Task reference was not discovered and inspected: " + ref)
    binding = catalog[ref]
    if binding["task_kind"] != expected_kind:
        raise ValueError(f"Task {ref} must have kind {expected_kind}.")
    action["binding"] = deepcopy(binding)
    blockers.extend(binding.get("blockers", []))
    deferred = action.get("input_bindings", {})
    schema = binding.get("schema")
    if deferred:
        if expected_kind == "remediation":
            raise ValueError("Remediation inputs must be concrete before approval.")
        if schema is None:
            raise ValueError("Deferred inputs require a registered arguments schema.")
        for key, item in deferred.items():
            field = schema.get("properties", {}).get(key)
            if not field or field["type"] in {"object", "array"} or key == "dry_run":
                raise ValueError("A receipt binding must target a declared scalar input other than dry_run.")
            if key in action["arguments"]:
                raise ValueError("Supply an argument value or a receipt binding, not both: " + key)
            if item["source"] == "remediation_completed_at" and (
                    expected_kind != "collector" or field["type"] != "string"):
                raise ValueError("Completion-time bindings are only for verification collector string inputs.")
    if schema is not None:
        action["arguments"], missing = _partial_arguments(schema, action["arguments"])
        for key in deferred:
            action["arguments"].pop(key, None)  # Receipt values replace schema defaults.
        resolved = set(action["arguments"]) | set(deferred)
        action["unresolved_inputs"] = [
            item for item in action["unresolved_inputs"]
            if item not in resolved and item not in {"arguments." + key for key in resolved}
        ]
        missing = [item for item in missing if item not in {"arguments." + key for key in deferred}]
        action["unresolved_inputs"] = list(dict.fromkeys([*action["unresolved_inputs"], *missing]))
    if _has_redacted_value(action["arguments"]):
        action["unresolved_inputs"] = list(dict.fromkeys([
            *action["unresolved_inputs"], "Replace redacted argument values securely before execution."]))
        blockers.append("Redacted arguments are placeholders, not resolved execution inputs.")
    if action["unresolved_inputs"]:
        blockers.append("Required inputs must be resolved before execution.")
    action["blockers"] = list(dict.fromkeys(blockers))
    action["readiness"] = (
        "BLOCKED_BY_POLICY" if binding.get("blockers") else
        "NEEDS_INPUT" if action["unresolved_inputs"] else "READY_FOR_REVIEW"
    )
    return action


def _has_redacted_value(value):
    if isinstance(value, dict):
        return any(_has_redacted_value(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_redacted_value(item) for item in value)
    return isinstance(value, str) and "[REDACTED]" in value.upper()


def validate_plan(value: dict, *, catalog: dict, inspected_task_refs: set[str],
                  evidence_aliases: dict[str, str], visible_evidence_labels: set[str],
                  max_steps: int = 10, max_plan_chars: int = 200000) -> dict:
    """Resolve and validate a model proposal; resulting states are for review only."""
    plan_schema(max_steps)
    if type(max_plan_chars) is not int or max_plan_chars < 1:
        raise ValueError("Maximum plan characters must be an integer >= 1.")
    _bounded_json(value, max_plan_chars)
    try:
        result = ProposedPlan.model_validate(value).model_dump()
    except ValidationError as exc:
        details = exc.errors(include_url=False, include_input=False)
        errors = [".".join(str(part) for part in item["loc"]) + ": " + item["msg"]
                  for item in details[:8]]
        raise ValueError("Invalid remediation plan: " + "; ".join(errors)) from exc
    if len(result["steps"]) > max_steps:
        raise ValueError(f"The plan exceeds the {max_steps}-step limit.")
    ids = [step["step_id"] for step in result["steps"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Step IDs must be unique.")
    by_id = {step["step_id"]: step for step in result["steps"]}
    alias_map = {alias: reference for reference, alias in evidence_aliases.items()
                 if alias in visible_evidence_labels}

    def references(item):
        labels = list(dict.fromkeys(item["evidence_references"]))
        unknown = set(labels) - set(alias_map)
        if unknown:
            raise ValueError("Unknown or unseen evidence labels: " + ", ".join(sorted(unknown)))
        item["evidence_labels"] = labels
        item["evidence_references"] = [alias_map[label] for label in labels]

    for step in result["steps"]:
        references(step)
        step["depends_on"] = list(dict.fromkeys(step["depends_on"]))
        unknown = set(step["depends_on"]) - set(by_id)
        if unknown:
            raise ValueError("Unknown dependency steps: " + ", ".join(sorted(unknown)))
    visited, visiting = set(), set()

    def visit(step_id):
        if step_id in visiting:
            raise ValueError("Plan dependencies contain a cycle.")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in by_id[step_id]["depends_on"]:
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)

    for step_id in ids:
        visit(step_id)

    blockers = []
    for step in result["steps"]:
        step_blockers = []
        step["remediation"] = _resolve_action(step["remediation"], "remediation", catalog, inspected_task_refs)
        step_blockers.extend("Remediation: " + reason for reason in step["remediation"]["blockers"])
        if step["rollback"] is not None:
            step["rollback"] = _resolve_action(step["rollback"], "rollback", catalog, inspected_task_refs)
            step_blockers.extend("Rollback: " + reason for reason in step["rollback"]["blockers"])
        elif step["rollback_requested"]:
            step_blockers.append(
                "Rollback is unavailable; review the stated limitation and recovery strategy before execution."
                if step["rollback_unavailable_reason"] else
                "Rollback has not been supplied; define a supported rollback or explain why unavailable.")
        step["warnings"] = []
        if not step["rollback_requested"]:
            step["warnings"].append("Rollback not selected.")
        elif not step["rollback"]:
            step["warnings"].append(
                "No automatic rollback available: " + step["rollback_unavailable_reason"]
                if step["rollback_unavailable_reason"] else
                "No rollback action or unavailability explanation was supplied.")
        if not step["preconditions"]:
            step_blockers.append("Current target preconditions have not been specified.")
        if step["verification_requested"] and not step["verification"]:
            step_blockers.append("Recovery verification has not been specified.")
        if not step["verification_requested"]:
            step["warnings"].append("Verification not requested; task completion will not establish recovery.")
        for check in step["verification"]:
            check["collector"] = _resolve_action(check["collector"], "collector", catalog, inspected_task_refs)
            check["contract_issues"] = condition_issues(check["collector"]["task_ref"], check["predicate"])
            step_blockers.extend("Verification contract: " + issue for issue in check["contract_issues"])
            resolved = set(check["collector"]["arguments"]) | set(check["collector"].get("input_bindings", {}))
            check["unresolved_inputs"] = [
                item for item in check["unresolved_inputs"]
                if item not in resolved and item not in {"arguments." + key for key in resolved}
            ]
            step_blockers.extend("Verification: " + reason for reason in check["collector"]["blockers"])
            if _has_redacted_value(check["predicate"]):
                check["unresolved_inputs"] = list(dict.fromkeys([
                    *check["unresolved_inputs"], "Resolve the redacted verification predicate before execution."]))
                step_blockers.append("Verification predicate contains redacted values and cannot establish recovery.")
            if check["unresolved_inputs"]:
                step_blockers.append("Verification inputs must be resolved before execution.")
        step["blockers"] = list(dict.fromkeys(step_blockers))
        step["readiness"] = "NEEDS_INPUT" if step_blockers else "READY_FOR_REVIEW"
        blockers.extend(f"{step['step_id']}: {reason}" for reason in step["blockers"])
    for alternative in result["alternatives"]:
        references(alternative)
        alternative["replaces_steps"] = list(dict.fromkeys(alternative["replaces_steps"]))
        if set(alternative["replaces_steps"]) - set(ids):
            raise ValueError("An alternative refers to an unknown step.")
        alternative["readiness"] = "ALTERNATIVE_REQUIRES_REVISION"
    if not result["steps"]:
        blockers.append("No remediation steps have been proposed.")
    if result["missing_evidence"]:
        blockers.append("The plan identifies missing evidence for review.")
    result["blockers"] = list(dict.fromkeys(blockers))
    result["status"] = "NEEDS_INPUT" if blockers else "READY_FOR_REVIEW"
    return result


def model_input(value: dict) -> dict:
    """Remove server enrichment and restore saved E labels for a revision draft."""
    result = {key: deepcopy(value[key]) for key in ProposedPlan.model_fields if key in value}

    def action_input(action):
        proposed = {field: item for field, item in action.items() if field in ProposedAction.model_fields}
        # Saved validation may enumerate more required fields (or longer nested
        # paths) than the bounded model suggestion list allows. This is only a
        # revision hint: validation recomputes every missing field from schema.
        proposed["unresolved_inputs"] = list(dict.fromkeys(
            str(item)[:300] for item in proposed.get("unresolved_inputs", []) if str(item).strip()))[:30]
        return proposed

    for step in result.get("steps", []):
        step["evidence_references"] = list(step.get("evidence_labels", step.get("evidence_references", [])))
        for key in list(step):
            if key not in RemediationStep.model_fields:
                step.pop(key)
        for key in ("remediation", "rollback"):
            if step.get(key) is not None:
                step[key] = action_input(step[key])
        for check in step.get("verification", []):
            for key in list(check):
                if key not in VerificationCheck.model_fields:
                    check.pop(key)
            check["collector"] = action_input(check["collector"])
            check["unresolved_inputs"] = list(dict.fromkeys(
                str(item)[:300] for item in check.get("unresolved_inputs", []) if str(item).strip()))[:20]
    for alternative in result.get("alternatives", []):
        alternative["evidence_references"] = list(alternative.get("evidence_labels", alternative.get("evidence_references", [])))
        for key in list(alternative):
            if key not in AlternativeRemedy.model_fields:
                alternative.pop(key)
    return result
