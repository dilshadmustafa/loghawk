"""Bounded, read-only AI remediation planning over frozen RCA evidence.

Tasks are discovered and pinned, never dispatched. Background attempts own a
renewable database lease; a lost worker cannot overwrite a later revision.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, UTC
import json
import logging
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from loghawk import config
from loghawk.api.services import remediation_catalog as catalog_service
from loghawk.api.services import remediation_context as context
from loghawk.api.services import remediation_basis
from loghawk.api.services import remediation_argument_evidence as argument_evidence
from loghawk.api.services import remediation_preparation as preparation
from loghawk.api.services import remediation_input_collection as input_collection
from loghawk.api.services.remediation_verification import result_contract, task_preset
from loghawk.api.services import remediation_plan as contracts
from loghawk.api.services import remediation_store as store
from loghawk.api.services.collector_evidence import bounded_json
from loghawk.api.services.collector_tool_service import redact, _input_tokens
from loghawk.builtin_tasks.contracts import validate_arguments
from loghawk.llm.client import get_llm_client
from loghawk.prompts.resolver import prompt_snapshot
from loghawk.skills.loader import list_skills, MAX_SELECTED_SKILLS
from loghawk.skills.selection import normalize_selections, snapshot_selections
from loghawk.api.services import skill_selection
from loghawk.skills.runtime import remediation_model_context, skill_metadata

LOG = logging.getLogger(__name__)
LIMIT_KEYS = (
    "CONTEXT_LENGTH", "MAX_TOKENS", "TIMEOUT_SECONDS", "MODEL_CALL_TIMEOUT_SECONDS",
    "MAX_MODEL_TURNS", "MAX_DISCOVERY_CALLS", "MAX_EVIDENCE_READS", "MAX_RAG_SEARCHES",
    "MAX_RESULT_CHARS", "MAX_PLAN_STEPS", "MAX_PLAN_CHARS",
    "MAX_REJECTED_PLAN_CHARS", "MAX_VALIDATION_REPAIRS",
)


class PlanRecoveryExhausted(RuntimeError):
    """Stop bounded validation recovery without treating it as a tool failure."""


def profiles():
    models = list(config.LH_LLM_REMEDIATION_MODEL_LIST) or [config.LH_LLM_REMEDIATION_MODEL]
    return {"models": models, "default_model": models[0],
            "limits": {key: getattr(config, "LH_LLM_REMEDIATION_" + key) for key in LIMIT_KEYS},
            "available_skills": list_skills(category="remediation"),
            "max_selected_skills": MAX_SELECTED_SKILLS}


def _planning_limits(settings):
    # New revisions pin all limits. Older snapshots use loaded values for absent keys.
    return {**{key: getattr(config, "LH_LLM_REMEDIATION_" + key) for key in LIMIT_KEYS},
            **settings["limits"]}


def _settings(model, redaction, skill_snapshot=None):
    profile = profiles()
    selected = model or profile["default_model"]
    if selected not in profile["models"]:
        raise ValueError("Select a configured remediation model. Refresh the available models.")
    remediation_model_context(skill_snapshot)
    return {"model": selected, "provider": config.LH_LLM_PROVIDER,
            "limits": profile["limits"], "redact_evidence": bool(redaction),
            "planning_lease": store.planning_lease_settings(),
            "skill_snapshot": deepcopy(skill_snapshot),
            "skills": skill_metadata(skill_snapshot or {}),
            "skill_names": [skill["name"] for skill in (skill_snapshot or {}).get("skills", [])],
            **({"skill_selections": snapshot_selections(skill_snapshot)}
               if (skill_snapshot or {}).get("format_version") == 2 else {})}


def _prompts():
    return {name: prompt_snapshot("remediation/" + name + ".txt")
            for name in ("planning", "finish_plan")}


def _catalog(redaction):
    result = catalog_service.build_catalog()
    return catalog_service.redacted_catalog(result, redact) if redaction else result


def _working_source(snapshot, planning):
    source = deepcopy(snapshot)
    for alias, item in planning.get("entries", {}).items():
        source["evidence"][alias] = deepcopy(item)
        source["aliases"][item["evidence_ref"]] = alias
        source["references"][item["evidence_ref"]] = item["label"]
    return source


def _validate(value, source, catalog, inspected, seen, max_steps, max_plan_chars=None, *, source_review=None):
    result = contracts.validate_plan(
        value, catalog=catalog, inspected_task_refs=set(inspected),
        evidence_aliases=source["aliases"], visible_evidence_labels=set(seen),
        max_steps=max_steps, max_plan_chars=(config.LH_LLM_REMEDIATION_MAX_PLAN_CHARS
                                            if max_plan_chars is None else max_plan_chars))
    cited = {ref for item in [*result["steps"], *result["alternatives"]]
             for ref in item["evidence_references"]}
    result["citation_labels"] = {ref: source["references"][ref] for ref in cited}
    return remediation_basis.apply_plan_requirements(result, source, source_review=source_review)


def create(body, user):
    # Keep historical submission fingerprints when the new optional field is absent.
    submission_body = {key: value for key, value in body.items()
                       if (key != "skill_selections" or value is not None)
                       and not (key in {"include_rollback", "include_verification"} and value is True)}
    fingerprint = store.digest({"operation": "create", "user": user["userid"], "body": submission_body})
    existing = store.existing_submission(body["submission_id"], fingerprint, user)
    if existing:
        return existing
    skills = skill_selection.capture(user, "remediation", body.get("skill_selections"), body.get("skill_names", []))
    settings = _settings(body.get("model"), body["redact_evidence"], skills)
    settings["planning_options"] = {"rollback_requested": body.get("include_rollback", True),
                                    "verification_requested": body.get("include_verification", True)}
    snapshot = context.capture(body["investigation_id"], body["source_request_id"],
                               body.get("explanation_attempt_id"), user, body["redact_evidence"])
    if not snapshot.get("provisional_assessment") and not snapshot.get("selected_explanation"):
        raise ValueError("Select an RCA request with a saved assessment or a completed explanation.")
    clean = redact if settings["redact_evidence"] else deepcopy
    return store.save_revision(
        user=user, submission_id=body["submission_id"], submission_hash=fingerprint,
        title=clean(body.get("title", "").strip() or str(snapshot.get("problem") or "Remediation plan")[:300]),
        investigation_id=body["investigation_id"], instructions=clean(body["instructions"]),
        source_snapshot=snapshot, settings=settings, prompts=_prompts(),
        catalog=_catalog(settings["redact_evidence"]))


def revise(plan_id, body, user):
    submission_body = {key: value for key, value in body.items()
                       if key not in {"skill_selections", "preparation"} or value is not None}
    if submission_body.get("preparation") is not None:
        submission_body["preparation"] = deepcopy(submission_body["preparation"])
        if not submission_body["preparation"].get("input_sources"):
            submission_body["preparation"].pop("input_sources", None)
        for field in ("task_selections", "argument_sources", "reviewed_evidence_labels"):
            if not submission_body["preparation"].get(field):
                submission_body["preparation"].pop(field, None)
    if body.get("preparation") is not None and body.get("edited_plan") is None:
        raise ValueError("Execution preparation requires reviewed plan edits.")
    fingerprint = store.digest({"operation": "revise", "plan_id": plan_id,
                                "user": user["userid"], "body": submission_body})
    existing = store.existing_submission(body["submission_id"], fingerprint, user)
    if existing:
        return existing
    base = store.private_revision(plan_id, body["base_revision_id"], user)
    if base["status"] in store.ACTIVE:
        raise store.Conflict("Wait for the selected planning revision to finish.")
    selected = body.get("skill_names")
    selections = body.get("skill_selections")
    if selections is not None:
        if selected:
            raise ValueError("Supply Skill ID/revision selections or legacy built-in names, not both.")
        selected = None  # An empty legacy field is not a second selection.
    base_snapshot = base["settings"].get("skill_snapshot")
    base_names = [skill["name"] for skill in (base_snapshot or {}).get("skills", [])]
    if body.get("edited_plan") is not None:
        changed = ((selected is not None and selected != base_names)
                   or (selections is not None and normalize_selections(selections) != snapshot_selections(base_snapshot)))
        if changed:
            raise ValueError("Reviewed edits retain the base revision's skills. "
                             "Generate an AI revision to change skills.")
        skills = deepcopy(base_snapshot)
    elif selected is None and selections is None:
        skills = deepcopy(base_snapshot)
    else:
        skills = skill_selection.capture(user, "remediation", selections, selected)
    settings = _settings(body.get("model"), base["settings"]["redact_evidence"], skills)
    settings["planning_options"] = deepcopy(base["settings"].get("planning_options", {
        "rollback_requested": True, "verification_requested": True}))
    clean = redact if settings["redact_evidence"] else deepcopy
    planning = deepcopy(base.get("planning_evidence") or {})
    source = _working_source(base["source_snapshot"], planning)
    catalog = _catalog(settings["redact_evidence"])
    current = store.detail(plan_id, user)
    edited = body.get("edited_plan")
    validated = None
    if edited is not None:
        # New selections must match an eligible server-inspected contract by digest.
        inspected = set(planning.get("inspected", []))
        # Unused discoveries are not execution contracts. In particular, a
        # read-only refresh collector upgrade must not invalidate an unrelated
        # pinned remediation/rollback/verification action.
        referenced = set()
        for step in edited.get("steps", []) if isinstance(edited.get("steps"), list) else []:
            if not isinstance(step, dict):
                continue  # The proposal validator reports malformed input below.
            actions = [step.get("remediation"), step.get("rollback")]
            checks = step.get("verification")
            if isinstance(checks, list):
                actions.extend(check.get("collector") for check in checks if isinstance(check, dict))
            referenced.update(action.get("task_ref") for action in actions if isinstance(action, dict))
        selected_refs = set()
        selections = (body.get("preparation") or {}).get("task_selections", [])
        if selections:
            for selection in selections:
                selection = preparation.TaskSelectionWrite.model_validate(selection).model_dump()
                ref = selection["task_ref"]
                binding = catalog.get(ref)
                if ref not in referenced or not binding or binding["task_kind"] not in {"remediation", "rollback", "collector"}:
                    raise ValueError("The selected task must be referenced by a step in this revision.")
                if binding.get("blockers") or store.digest(binding) != selection["contract_sha256"]:
                    raise store.Conflict("A selected task contract changed or is unavailable. Select and review it again.")
                selected_refs.add(ref)
            inspected.update(selected_refs)
            planning["inspected"] = sorted(inspected)
            planning["human_task_selections"] = [
                {"task_ref": ref, "contract_sha256": store.digest(catalog[ref]),
                 "reviewed_by": user["userid"], "reviewed_at": store.utc_now()}
                for ref in sorted(selected_refs)]
        for ref in (inspected & referenced) - selected_refs:
            previous = base["catalog"].get(ref)
            if previous != catalog.get(ref):
                raise store.Conflict("A referenced inspected task changed. Generate a new AI revision before editing.")
        edited = clean(edited)
        source_review, execution_mode, input_sources = None, None, {}
        if body.get("preparation") is not None:
            edited, source_review, execution_mode = preparation.prepare(
                edited, clean(body["preparation"]), catalog, source, user,
                max_plan_chars=settings["limits"]["MAX_PLAN_CHARS"])
            input_sources = input_collection.validate_sources(
                base, source, body["preparation"].get("input_sources", {}), edited)
        # Explicit human citations are separate from the evidence visible to the planning model.
        reviewed = set((body.get("preparation") or {}).get("reviewed_evidence_labels", []))
        cited = {label for step in edited.get("steps", []) for label in step["evidence_references"]} if reviewed else set()
        if reviewed - cited or reviewed - source["evidence"].keys():
            raise ValueError("Choose supporting evidence from this saved RCA result or plan.")
        visible = set(planning.get("seen", [])) | reviewed | set((base.get("plan") or {}).get("reviewed_evidence_labels", []))
        validated = _validate(edited, source, catalog, inspected, visible,
                              settings["limits"]["MAX_PLAN_STEPS"],
                              settings["limits"]["MAX_PLAN_CHARS"], source_review=source_review)
        if execution_mode is not None:
            validated["execution_mode"] = execution_mode
            validated["prepared_by"] = user["userid"]
            validated["prepared_at"] = store.utc_now()
            validated["preparation_input_sources"] = input_sources
            validated["reviewed_evidence_labels"] = sorted(visible - set(planning.get("seen", [])))
            validated["argument_sources"] = argument_evidence.validate_sources(
                base, source, body["preparation"].get("argument_sources", []), validated)
        proposed = contracts.model_input(validated)
    else:
        proposed = contracts.model_input(base["plan"]) if base.get("plan") else base.get("model_plan")
    prior = base["settings"].get("previous_instructions", "")
    previous = "\n".join(part for part in (prior, base["instructions"]) if part)
    if len(previous) > 24000:
        raise ValueError("The accumulated instructions are too long. Create a new plan with consolidated constraints.")
    settings["previous_instructions"] = previous
    return store.save_revision(
        user=user, submission_id=body["submission_id"], submission_hash=fingerprint,
        title=current["title"], investigation_id=current["investigation_id"],
        instructions=clean(body["instructions"]), source_snapshot=base["source_snapshot"],
        settings=settings, prompts=_prompts(), catalog=catalog, plan_id=plan_id,
        base_revision_id=body["base_revision_id"], model_plan=proposed,
        validated_plan=validated, planning_evidence=planning)


def preparation_detail(plan_id, revision_id, user):
    base = store.private_revision(plan_id, revision_id, user)
    if base["status"] in store.ACTIVE:
        raise store.Conflict("Wait for planning to finish before preparing execution inputs.")
    source = _working_source(base["source_snapshot"], base.get("planning_evidence") or {})
    return preparation.describe(base, source)


def _preparation_catalog(plan_id, revision_id, user):
    base = store.private_revision(plan_id, revision_id, user)
    if base["status"] in store.ACTIVE or not base.get("plan"):
        raise store.Conflict("A saved plan is required before selecting execution tasks.")
    catalog = _catalog(base["settings"]["redact_evidence"])
    return {ref: binding for ref, binding in catalog.items()
            if binding["task_kind"] in {"remediation", "rollback", "collector"} and not binding.get("blockers")}


def preparation_tasks(plan_id, revision_id, user, *, kind, query="", offset=0):
    if kind not in {"remediation", "rollback", "verification"}:
        raise ValueError("Select a remediation, rollback or verification task.")
    catalog = _preparation_catalog(plan_id, revision_id, user)
    listing = (catalog_service.list_tasks(catalog, kind, query, 20, offset)
               if kind != "verification" else catalog_service.verification_collectors(catalog, query, 20, offset))
    return listing


def inspect_preparation_task(plan_id, revision_id, user, task_ref):
    catalog = _preparation_catalog(plan_id, revision_id, user)
    binding = catalog.get(task_ref)
    if binding is None:
        raise ValueError("This task is unavailable for execution preparation.")
    return {"binding": deepcopy(binding), "contract_sha256": store.digest(binding),
            "input_guide": input_collection.task_guide(task_ref),
            "result_contract": result_contract(task_ref), "verification_preset": task_preset(task_ref)}


def preparation_argument_values(plan_id, revision_id, user, query):
    base = store.private_revision(plan_id, revision_id, user)
    if base["status"] in store.ACTIVE or not base.get("plan"):
        raise store.Conflict("Select a saved plan before browsing evidence.")
    binding = _catalog(base["settings"]["redact_evidence"]).get(query.task_ref)
    if not binding or binding.get("blockers") or not binding.get("schema"):
        raise ValueError("Select an eligible task with a declared input schema.")
    return argument_evidence.browse(base, base["source_snapshot"], binding, query)


def _planned_components(value, settings, previous=None):
    """The saved human choices, rather than model guesses, select optional work."""
    candidate = deepcopy(value)
    defaults = settings.get("planning_options", {"rollback_requested": True, "verification_requested": True})
    prior = {step["step_id"]: step for step in (previous or {}).get("steps", []) if isinstance(step, dict) and "step_id" in step}
    for step in candidate.get("steps", []):
        if not isinstance(step, dict):
            continue  # The proposal validator reports malformed content.
        choices = prior.get(step.get("step_id"), defaults)
        for field in ("rollback_requested", "verification_requested"):
            step[field] = choices.get(field, defaults.get(field, True))
        if not step["rollback_requested"]:
            step.update(rollback=None, rollback_unavailable_reason=None)
        if not step["verification_requested"]:
            step.update(verification=[], verification_wait_seconds=0)
    return candidate


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _tool(name, description, schema):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


def _tools(limits, counts):
    page = {"query": {"type": "string", "maxLength": 300, "default": ""},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            "offset": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 0}}
    result = []
    if counts["discovery"] < limits["MAX_DISCOVERY_CALLS"]:
        result.extend([
            _tool("list_tasks", "Discover registered remediation or rollback task versions. Never executes them.",
                  _object({**page, "task_kind": {"type": "string", "enum": ["remediation", "rollback"]}}, ["task_kind"])),
            _tool("list_verification_collectors", "Discover collectors for proposed verification; does not run them.", _object(page)),
            _tool("inspect_task", "Read an exact previously discovered task contract and pinned version.",
                  _object({"task_ref": {"type": "string", "minLength": 1, "maxLength": 240}}, ["task_ref"])),
        ])
    if counts["evidence"] < limits["MAX_EVIDENCE_READS"]:
        result.append(_tool("read_saved_evidence", "Read only the frozen source evidence by its E labels.",
            _object({"references": {"type": "array", "minItems": 1, "maxItems": 20,
                                   "items": {"type": "string", "minLength": 1, "maxLength": 240}}}, ["references"])))
    if counts["knowledge"] < limits["MAX_RAG_SEARCHES"]:
        result.append(_tool("search_knowledge", "Search indexed runbooks for background guidance.",
            _object({"query": {"type": "string", "minLength": 1, "maxLength": 1000},
                     "limit": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3}}, ["query"])))
    result.append(_tool("finish_plan", "Submit a complete plan for server validation and human review.",
                        contracts.plan_schema(limits["MAX_PLAN_STEPS"])))
    return result


def _small(value, limit):
    return json.loads(bounded_json(value, limit))


def _discovery_page(value, limit):
    result = deepcopy(value)
    count = len(result["tasks"])
    result["omitted_from_page"] = 0
    while result["tasks"] and len(store.encode(result)) > limit:
        result["tasks"].pop()
        result["omitted_from_page"] = count - len(result["tasks"])
    if count and not result["tasks"]:
        raise ValueError("One task description cannot fit the result budget. Increase LH_LLM_REMEDIATION_MAX_RESULT_CHARS.")
    result["next_offset"] = (result["offset"] + len(result["tasks"])
                             if result["offset"] + len(result["tasks"]) < result["total"] else None)
    return result


def _validation_recovery(raw, error, previous, inspected, clean, limits):
    """Retain the rejected JSON and exact error using the revision's redaction policy."""
    text, message = clean(str(raw)), clean(str(error))[:4000]
    capture_limit = limits["MAX_REJECTED_PLAN_CHARS"]
    maximum_repairs = limits["MAX_VALIDATION_REPAIRS"]
    captured = text[:capture_limit]
    refs = set()
    try:
        value = json.loads(captured)
    except (ValueError, TypeError):
        value = None
    steps = value.get("steps") if isinstance(value, dict) else None
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        actions = [step.get("remediation"), step.get("rollback")]
        checks = step.get("verification")
        if isinstance(checks, list):
            actions.extend(check.get("collector") for check in checks if isinstance(check, dict))
        for action in actions:
            ref = action.get("task_ref") if isinstance(action, dict) else None
            if isinstance(ref, str) and 0 < len(ref) <= 240:
                refs.add(ref)
    signature = store.digest({"proposal": text, "error": message})
    attempt = (previous or {}).get("validation_attempt", 0) + 1
    repeated = signature == (previous or {}).get("signature")
    truncated = len(text) > len(captured)
    return {"rejected_proposal_json": captured, "validation_error": message,
            "proposal_characters": len(text), "proposal_capture_truncated": truncated,
            "proposal_capture_limit_chars": capture_limit,
            "validation_attempt": attempt,
            "remaining_repair_attempts": max(0, maximum_repairs-attempt+1),
            "same_proposal_and_error": repeated, "signature": signature,
            "uninspected_task_refs": sorted(refs-set(inspected)),
            "recovery_exhausted": repeated or attempt > maximum_repairs or truncated}


def _prepare(revision, source, groups, toolset, counts, final, feedback, recovery=None):
    limits = _planning_limits(revision["settings"])
    ceiling = limits["MAX_RESULT_CHARS"]
    budget = limits["CONTEXT_LENGTH"] - limits["MAX_TOKENS"]
    base_limit, retained = ceiling, list(groups)
    prompt = revision["prompt_snapshot"]["planning"]["text"]
    if final:
        prompt += "\n\n" + revision["prompt_snapshot"]["finish_plan"]["text"]
    skill_text, skill_data = remediation_model_context(revision["settings"].get("skill_snapshot"))
    if skill_text:
        prompt += "\n\n" + skill_text
    while True:
        projection = context.prepare(source, base_limit)
        instructions = {"instructions": revision["instructions"],
                        "previous_instructions": revision["settings"].get("previous_instructions", ""),
                        "previous_proposal": _small(revision["model_plan"], ceiling) if revision.get("model_plan") else None,
                        "source": projection, "budgets_used": counts, "limits": limits,
                        "last_feedback": feedback,
                        "planning_options": revision["settings"].get("planning_options", {
                            "rollback_requested": True, "verification_requested": True})}
        if recovery:
            instructions["validation_recovery"] = {
                key: deepcopy(value) for key, value in recovery.items()
                if key not in {"signature", "recovery_exhausted"}}
            instructions["contract_inspection_recovery"] = not final
        if skill_data:
            instructions["remediation_skills"] = skill_data
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": store.encode(instructions)}]
        for group in retained:
            messages.extend(group["messages"])
        counted_tools = toolset or [_tool("finish_plan", "Final structured proposal",
                                         contracts.plan_schema(limits["MAX_PLAN_STEPS"]))]
        estimated = _input_tokens(messages, counted_tools, revision["settings"]["model"])
        if estimated <= budget:
            return messages, retained, projection, {
                "estimated_input_tokens": estimated, "input_budget_tokens": budget,
                "reserved_output_tokens": limits["MAX_TOKENS"], "context_length_tokens": limits["CONTEXT_LENGTH"],
                "source_limit_chars": base_limit, "dropped_tool_batches": len(groups)-len(retained),
                "visible_evidence_labels": projection["visible_evidence_labels"],
                "remediation_skill_context": {
                    "active_skills": (skill_data or {}).get("active_skills", []),
                    "instruction_chars": len(skill_text)},
            }
        if len(retained) > 1:
            retained.pop(0)  # Entire assistant batch plus all its replies; never split tool pairs.
        elif base_limit > 1024:
            base_limit = max(1024, base_limit // 2)
        elif retained:
            retained.pop(0)
        else:
            raise ValueError("The remediation prompt cannot fit with its task schema and source inventory. "
                             "Increase LH_LLM_REMEDIATION_CONTEXT_LENGTH, shorten the instructions or select fewer skills.")


def run_revision(revision_id):
    claimed = store.claim(revision_id)
    if claimed is None:
        return
    token, revision = claimed
    stopped, lost = Event(), Event()
    timing = store.planning_lease_settings()
    heartbeat_interval = timing["heartbeat_seconds"]
    lease_seconds = timing["lease_seconds"]
    lease_deadline = [monotonic() + max(0, (
        datetime.fromisoformat(revision["lease_expires_at"]) - datetime.now(UTC)
    ).total_seconds())]

    interruption_lock = Lock()
    interruption = None

    def report_interruption(reason, code, error=None):
        nonlocal interruption
        details = {"reason_code": code, "planning_lease": timing}
        if error is not None:
            diagnostics = store.interruption_error_details(error)
            details.update(diagnostics)
            if reason != store.LEASE_EXPIRED_REASON:
                reason += f" {diagnostics['error_type']}: {diagnostics['error_message']}."
        if reason != store.LEASE_EXPIRED_REASON:
            reason += " Generate a new revision to continue."
        if revision["settings"]["redact_evidence"]:
            reason, details = str(redact(reason)), redact(details)
        # Publish the specific cause before signalling cancellation. The main
        # worker can retry the same diagnostic if the heartbeat write fails.
        with interruption_lock:
            if interruption is None or (interruption[0] == store.LEASE_EXPIRED_REASON
                                         and reason != store.LEASE_EXPIRED_REASON):
                interruption = (reason[:4000], details)
            saved_reason, saved_details = interruption
        lost.set()
        try:
            store.record_interruption(revision_id, token, reason=saved_reason, details=saved_details)
        except Exception:
            LOG.exception("Could not persist remediation interruption for revision %s", revision_id)

    def renew():
        delay = heartbeat_interval
        while not stopped.wait(delay):
            try:
                started = monotonic()
                # Persisted ownership is authoritative. A recent activity
                # write may have renewed the lease since our local estimate.
                if not store.heartbeat(revision_id, token):
                    report_interruption(store.LEASE_EXPIRED_REASON, "heartbeat_lease_lost")
                    return
                # Conservative lower bound: renewal writes cannot precede this call.
                lease_deadline[0] = max(lease_deadline[0], started + lease_seconds)
                delay = heartbeat_interval
            except store.DatabaseBusy as exc:
                if monotonic() >= lease_deadline[0]:
                    LOG.error("Remediation lease expired during DB contention revision=%s", revision_id)
                    report_interruption(
                        "Planning interrupted because database contention prevented heartbeat renewal before lease expiry.",
                        "heartbeat_database_contention", exc)
                    return
                LOG.warning("Remediation heartbeat deferred during DB contention revision=%s", revision_id)
                delay = min(2, heartbeat_interval)
            except Exception as exc:
                LOG.exception("Remediation heartbeat failed for revision %s", revision_id)
                report_interruption("Planning interrupted because the heartbeat failed.",
                                    "heartbeat_failed", exc)
                return

    heartbeat = Thread(target=renew, daemon=True, name="remediation-lease-" + revision_id)
    heartbeat.start()
    planning = deepcopy(revision.get("planning_evidence") or {})
    planning.setdefault("entries", {})
    # Visibility belongs to this model session, not to an earlier revision.
    planning["seen"], planning["inspected"] = [], []
    try:
        _run(revision_id, token, revision, planning, lost, lease_deadline)
    except store.Conflict as exc:
        LOG.warning("Remediation planning lease lost for revision %s", revision_id)
        report_interruption(store.LEASE_EXPIRED_REASON, "planning_lease_lost", exc)
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        if revision["settings"]["redact_evidence"]:
            reason = redact(reason)
        try:
            if not store.finish(revision_id, token, error=reason[:4000], planning_evidence=planning):
                report_interruption("Planning interrupted before its failure could be saved.",
                                    "failure_save_lease_lost", exc)
        except store.DatabaseBusy as busy:
            LOG.error("Could not save remediation failure during DB contention revision=%s", revision_id)
            report_interruption("Planning interrupted because database contention prevented saving its failure.",
                                "failure_save_database_contention", busy)
        LOG.warning("Remediation planning failed for revision %s (%s)", revision_id, type(exc).__name__)
    finally:
        stopped.set()
        heartbeat.join(timeout=1)


def _run(revision_id, token, revision, planning, lost, lease_deadline):
    limits = _planning_limits(revision["settings"])
    deadline = monotonic() + limits["TIMEOUT_SECONDS"]
    clean = redact if revision["settings"]["redact_evidence"] else deepcopy
    source = _working_source(revision["source_snapshot"], planning)
    catalog = revision["catalog"]
    seen, inspected, discovered = set(), set(), set()
    counts = {"model": 0, "discovery": 0, "evidence": 0, "knowledge": 0}
    groups, cache = [], {}
    feedback, force_final = "", False
    recovery, recovery_inspection_pending = None, False
    client = get_llm_client()

    def check_alive():
        if lost.is_set():
            raise store.Conflict("Planning lease was lost or expired; this worker stopped.")
        checked_at = monotonic()
        try:
            remaining_lease = store.raise_if_inactive(revision_id, token)
        except store.DatabaseBusy:
            # Continue waiting only within the last confirmed lease.
            if monotonic() >= lease_deadline[0]:
                raise store.Conflict("Planning lease expired during database contention.")
        else:
            lease_deadline[0] = max(lease_deadline[0], checked_at + remaining_lease)
        if monotonic() >= deadline:
            raise TimeoutError("Remediation planning reached LH_LLM_REMEDIATION_TIMEOUT_SECONDS. "
                               "Saved sources and activity remain available; generate a new revision.")

    def submit(value):
        value = _planned_components(clean(value), revision["settings"], revision.get("model_plan"))
        validated = _validate(value, source, catalog, inspected, seen,
                              limits["MAX_PLAN_STEPS"], limits["MAX_PLAN_CHARS"])
        proposed = contracts.model_input(validated)
        return proposed, validated

    def reject_proposal(raw, error, event_id, details):
        nonlocal recovery, recovery_inspection_pending, feedback, force_final
        recovery = _validation_recovery(raw, error, recovery, inspected, clean, limits)
        planning["validation_recovery"] = deepcopy(recovery)
        feedback = recovery["validation_error"]
        details.update(error=feedback, validation_recovery=deepcopy(recovery),
                       budgets_used=deepcopy(counts))
        store.event(revision_id, token, "validation", "", details,
                    status="REJECTED", event_id=event_id)
        store.checkpoint(revision_id, token, planning)
        if recovery["recovery_exhausted"]:
            raise PlanRecoveryExhausted(
                "Remediation plan validation recovery stopped after "
                + str(recovery["validation_attempt"]) + " rejected submission(s). "
                + ("The same proposal and error were repeated. " if recovery["same_proposal_and_error"] else "")
                + ("The proposal exceeded the audit capture ceiling. " if recovery["proposal_capture_truncated"] else "")
                + "Last validation error: " + feedback
                + " Review the rejected proposal and contract inspections in Activity, "
                  "then generate a new revision with the missing contracts or corrected fields.")
        force_final = True
        recovery_inspection_pending = bool(recovery["uninspected_task_refs"])

    for turn in range(limits["MAX_MODEL_TURNS"]):
        check_alive()
        remaining = deadline - monotonic()
        inspection_recovery = (recovery_inspection_pending
                               and counts["discovery"] < limits["MAX_DISCOVERY_CALLS"]
                               and turn + 1 < limits["MAX_MODEL_TURNS"] and remaining > 5)
        recovery_inspection_pending = False
        final = not inspection_recovery and (force_final or turn == limits["MAX_MODEL_TURNS"] - 1
                                             or remaining <= limits["MODEL_CALL_TIMEOUT_SECONDS"])
        toolset = [] if final else _tools(limits, counts)
        if inspection_recovery:
            toolset = [tool for tool in toolset if tool["function"]["name"]
                       in {"list_tasks", "list_verification_collectors", "inspect_task"}]
        messages, retained, projection, preparation = _prepare(
            revision, source, groups, toolset, counts, final, feedback, recovery)
        seen.update(projection["visible_evidence_labels"])
        for group in retained:
            seen.update(group["seen"])
            inspected.update(group["inspected"])
            discovered.update(group["discovered"])
        planning["seen"], planning["inspected"] = sorted(seen), sorted(inspected)
        store.checkpoint(revision_id, token, planning)
        check_alive()
        timeout = min(limits["MODEL_CALL_TIMEOUT_SECONDS"], deadline-monotonic())
        counts["model"] += 1
        audit = {"turn": counts["model"], "model": revision["settings"]["model"],
                 "provider": revision["settings"]["provider"], "effective_timeout_seconds": timeout,
                 "planning_lease": store.planning_lease_settings(),
                 "context_preparation": preparation, "budgets_used": deepcopy(counts),
                 "finalization": final, "contract_inspection_recovery": inspection_recovery,
                 "validation_attempts": (recovery or {}).get("validation_attempt", 0)}
        event_id = store.event(revision_id, token, "model",
                               "Inspecting contracts for plan recovery" if inspection_recovery else
                               "Finalizing remediation plan" if final else "Assessing evidence and planning", audit)
        try:
            response = client.complete_tool_turn(
                messages, toolset, timeout=timeout, require_tool=not final,
                response_schema=contracts.plan_schema(limits["MAX_PLAN_STEPS"]) if final else None,
                model=revision["settings"]["model"], context_length=limits["CONTEXT_LENGTH"],
                max_tokens=limits["MAX_TOKENS"], audit_callback=lambda data: audit.update(data),
                cancel_check=check_alive)
            check_alive()
        except (store.Conflict, store.DatabaseBusy):
            raise
        except Exception as exc:
            audit["error"] = clean(str(exc))[:2000]
            store.event(revision_id, token, "model", "", audit, status="FAILED", event_id=event_id)
            # Every recovery is counted; transport/output failures remain honest.
            if turn + 1 < limits["MAX_MODEL_TURNS"] and deadline-monotonic() > 5 and not lost.is_set():
                force_final = True
                feedback = audit["error"]
                continue
            raise
        store.event(revision_id, token, "model", "", audit, status="COMPLETED", event_id=event_id)
        calls = response.get("tool_calls") or []
        if final:
            event_id = store.event(revision_id, token, "validation", "Validating remediation plan", {})
            try:
                if calls:
                    raise ValueError("The final response requested tools instead of returning the plan JSON.")
                proposed, validated = submit(json.loads(response.get("content") or ""))
            except (ValueError, TypeError) as exc:
                raw = (store.encode({"tool_calls": calls, "content": response.get("content")})
                       if calls else response.get("content") or "")
                reject_proposal(raw, exc, event_id, {})
                continue
            store.event(revision_id, token, "validation", "", {"status": validated["status"], "blockers": validated["blockers"]},
                        status="COMPLETED", event_id=event_id)
            if not store.finish(revision_id, token, model_plan=proposed, validated_plan=validated,
                                planning_evidence=planning):
                raise store.Conflict("Planning lease was lost before saving the validated plan.")
            return
        if not calls:
            feedback = "The model returned narration instead of a planning tool call. Return the complete plan JSON."
            store.event(revision_id, token, "control", "Preparing structured plan recovery", {"reason": feedback}, status="COMPLETED")
            force_final = True
            continue
        if len(calls) > 20:
            feedback = "Too many tool calls in one response; the entire batch was rejected. Return the final plan."
            store.event(revision_id, token, "control", "Tool batch rejected", {"reason": feedback}, status="REJECTED")
            force_final = True
            continue
        group = {"messages": [clean(response)], "seen": [], "inspected": [], "discovered": []}
        offered = {tool["function"]["name"]: tool["function"]["parameters"] for tool in toolset}
        for call in calls:
            check_alive()
            function = call.get("function") or {}
            name, raw = function.get("name"), function.get("arguments", "")
            kind = ("discovery" if name in {"list_tasks", "list_verification_collectors", "inspect_task"} else
                    "evidence" if name == "read_saved_evidence" else
                    "knowledge" if name == "search_knowledge" else "validation")
            details = {"tool": name, "arguments": clean(raw)[:32000] if isinstance(raw, str) else clean(raw)}
            event_id = store.event(revision_id, token, kind, str(name or "Planning tool request"), details)
            meta = {"seen": [], "inspected": [], "discovered": []}
            try:
                if name not in offered:
                    raise ValueError("This tool is not available in the remaining planning budget.")
                argument_limit = limits["MAX_PLAN_CHARS"] if name == "finish_plan" else 200000
                if not isinstance(raw, str) or len(raw) > argument_limit:
                    raise ValueError("Tool arguments must be JSON text within "
                                     + str(argument_limit) + " characters.")
                arguments = json.loads(raw)
                details["arguments"] = clean(arguments)
                if name == "finish_plan":
                    proposed, validated = submit(arguments)
                    details.update(status=validated["status"], blockers=validated["blockers"])
                    store.event(revision_id, token, kind, "", details, status="COMPLETED", event_id=event_id)
                    if not store.finish(revision_id, token, model_plan=proposed, validated_plan=validated,
                                        planning_evidence=planning):
                        raise store.Conflict("Planning lease was lost before saving the validated plan.")
                    return
                arguments = validate_arguments(offered[name], arguments)
                signature = store.digest({"tool": name, "arguments": arguments})
                if signature in cache:
                    output, meta = deepcopy(cache[signature])
                    details["reused_saved_result"] = True
                else:
                    maximum = limits[{"discovery": "MAX_DISCOVERY_CALLS", "evidence": "MAX_EVIDENCE_READS",
                                      "knowledge": "MAX_RAG_SEARCHES"}[kind]]
                    if counts[kind] >= maximum:
                        raise ValueError("This tool batch exceeds the remaining " + kind + " budget.")
                    counts[kind] += 1
                    output, meta = _read_tool(
                        name, arguments, catalog, source, planning, discovered,
                        limits["MAX_RESULT_CHARS"], deadline, clean, event_id)
                    store.checkpoint(revision_id, token, planning)
                    cache[signature] = deepcopy((output, meta))
                details["result"] = output
                details["budgets_used"] = deepcopy(counts)
                status = "COMPLETED"
            except (store.Conflict, store.DatabaseBusy, PlanRecoveryExhausted):
                raise
            except (ValueError, TypeError, RuntimeError, TimeoutError, KeyError) as exc:
                if name == "finish_plan":
                    reject_proposal(raw, exc, event_id, details)
                output = {"error": clean(str(exc))[:2000], "executed": False}
                details["error"] = output["error"]
                feedback = output["error"]
                status = "REJECTED" if isinstance(exc, (ValueError, TypeError, KeyError)) else "FAILED"
            details["budgets_used"] = deepcopy(counts)
            if "validation_recovery" not in details:
                store.event(revision_id, token, kind, "", details, status=status, event_id=event_id)
            for key in meta:
                group[key].extend(meta[key])
            group["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": store.encode(output)})
        groups.append(group)
    raise RuntimeError("Remediation planning ended without a valid plan after the model-turn limit. "
                       + (feedback or "Review the saved activity and generate a new revision."))


def _read_tool(name, arguments, catalog, source, planning, discovered, ceiling, deadline, clean, event_id):
    meta = {"seen": [], "inspected": [], "discovered": []}
    if name in {"list_tasks", "list_verification_collectors"}:
        fn = catalog_service.list_tasks if name == "list_tasks" else catalog_service.verification_collectors
        result = _discovery_page(fn(catalog, **arguments), ceiling)
        meta["discovered"] = [item["task_ref"] for item in result["tasks"]]
    elif name == "inspect_task":
        ref = arguments["task_ref"]
        if ref not in discovered:
            raise ValueError("Discover this exact task reference before inspecting it.")
        result = catalog_service.inspect_task(catalog, ref)
        contract = result_contract(ref)
        if contract is not None:
            result["result_contract"] = contract
        if len(store.encode(result)) > ceiling:
            raise ValueError("The task contract exceeds LH_LLM_REMEDIATION_MAX_RESULT_CHARS. "
                             "It was not inspected; increase the limit or choose a smaller contract.")
        meta["inspected"] = [ref]
    elif name == "read_saved_evidence":
        result = context.read_evidence(source, arguments["references"], ceiling)
        meta["seen"] = result["visible_evidence_labels"]
    elif name == "search_knowledge":
        from loghawk.api.services.rag_service import search_knowledge
        answer = clean(search_knowledge(arguments["query"], arguments["limit"],
                                        timeout=max(0.01, deadline-monotonic())))
        # Historical aliases reserve their labels even when their payloads are unavailable.
        next_number = max((int(label[1:]) for label in source["aliases"].values()), default=0) + 1
        labels = []
        for index, chunk in enumerate(answer.get("chunks") or [], 1):
            if not isinstance(chunk, dict) or not str(chunk.get("text") or "").strip():
                continue
            alias, reference = "E" + str(next_number), f"remediation-rag:{event_id}:{index}"
            next_number += 1
            entry = {"evidence_ref": reference, "label": alias + " — Runbook · " + str(chunk.get("source") or "Indexed guidance"),
                     "kind": "background_knowledge", "payload": chunk,
                     "provenance": {"background_only": True, "event_id": event_id}}
            planning["entries"][alias] = entry
            source["evidence"][alias] = entry
            source["aliases"][reference] = alias
            source["references"][reference] = entry["label"]
            labels.append(alias)
        result = (context.read_evidence(source, labels, ceiling) if labels else
                  {"evidence": [], "visible_evidence_labels": [], "notice": "No matching runbook excerpts returned."})
        meta["seen"] = result["visible_evidence_labels"]
    else:
        raise ValueError("Unknown planning tool.")
    return result, meta
