"""Frozen RCA-to-remediation basis; no inference, collection or execution."""

from copy import deepcopy
import json


NOTICE = "AI conclusions and chains are interpretations, not execution approval. Historical evidence does not verify current target state."
NON_PRIMARY_KINDS = frozenset({"ai_correlation_report", "background_knowledge", "collector_diagnostic", "user_finding"})


def build(snapshot, selected_review=None):
    """Derive explicit provenance and gaps without parsing prose into facts."""
    selected = snapshot.get("selected_explanation") or {}
    source = snapshot.get("source", {})
    review = deepcopy(selected_review or {})
    review_status = review.get("status", "NOT_AVAILABLE" if selected else "NOT_SELECTED")
    outcome = review.get("outcome")
    reviewed = review_status == "COMPLETED" and outcome in {"ACCEPTED", "CORRECTED", "INCONCLUSIVE"}
    decision = deepcopy(review.get("assessment") if reviewed else snapshot.get("provisional_assessment"))
    limits = snapshot.get("source_limitations", {})
    progress = limits.get("loop_progress") or {}
    partial = bool(progress.get("partial") or source.get("provisional_status") == "PARTIAL"
                   or source.get("request_status") != "COMPLETED")
    services, windows, chains, coverage = [], [], [], []
    for item in snapshot.get("evidence", {}).values():
        if item.get("kind") == "incident":
            incident = item.get("payload") or {}
            details = incident.get("primary_details") or {}
            reported = details.get("services", [])
            if isinstance(reported, str):
                reported = [value.strip() for value in reported.split(",") if value.strip()]
            if isinstance(reported, list):
                services.extend(value for value in reported if isinstance(value, str) and value)
            if details.get("primary_service"):
                services.append(str(details["primary_service"]))
            windows.append({"reference": item["evidence_ref"],
                "recorded_start_time": details.get("start_time"), "recorded_end_time": details.get("end_time"),
                "evidence_start": details.get("evidence_start_time"),
                "evidence_end": details.get("evidence_end_time"),
                "end_exclusive": details.get("evidence_end_exclusive"),
                "provisional_window": deepcopy(incident.get("provisional_evidence_window"))})
        elif item.get("kind") == "ai_correlation_report":
            report = item.get("payload") or {}
            if not isinstance(report, dict):
                continue
            coverage.append({"report_reference": item["evidence_ref"], "status": report.get("status"),
                "coverage": deepcopy(report.get("coverage", {})),
                "next_cursor": report.get("next_cursor"), "error": report.get("error"),
                "limitations": deepcopy(report.get("correlation_limitations", []))})
            for chain in report.get("correlations", []):
                chains.append({"report_reference": item["evidence_ref"], "chain": deepcopy(chain)})
    current = deepcopy(review.get("current_status")) if reviewed else None
    if not isinstance(current, dict) or current.get("status") not in {"ONGOING", "RECOVERY_OBSERVED", "UNKNOWN"}:
        current = {"status": "UNKNOWN", "as_of": "", "references": [],
                   "reason": "No completed current-status review is available for this selected attempt.", "limitations": []}
    gaps = list((decision or {}).get("missing_evidence", []))
    if partial:
        gaps.append("The source investigation is partial; retain its stop reason and unverified findings.")
    if progress.get("stop_reason"):
        gaps.append(str(progress["stop_reason"]))
    if review_status != "COMPLETED" or outcome not in {"ACCEPTED", "CORRECTED"}:
        gaps.append("The selected explanation has no completed accepted/corrected AI review; review status is " + str(review_status) + ".")
    gaps.append("Current target impact and execution preconditions have not been independently checked by remediation planning.")
    return {
        "schema_version": 1, "source_request_id": source.get("request_id"),
        "selected_attempt_id": selected.get("attempt_id"),
        "review": {"status": review_status, "outcome": outcome,
                   "invocation_id": review.get("invocation_id"), "reason": review.get("reason")},
        "partial": partial, "stop_reason": progress.get("stop_reason"),
        "reported_affected_services": list(dict.fromkeys(services)),
        "service_scope_notice": "Services reported by incident metadata; not independently confirmed current remediation targets.",
        "incident_windows": windows,
        "assessment_origin": "selected_review" if reviewed else "provisional_assessment",
        "assessment": decision,
        "root_cause_verification": "Not independently established by schema, citation or AI-review validation.",
        "current_status": current,
        "correlation_chains": chains, "correlation_coverage": coverage,
        "unresolved_questions": list(dict.fromkeys(gaps)),
        "required_current_checks": [
            "Confirm current application impact and target identity with recent observations.",
            "Check the proposed action's current configuration preconditions.",
            "Capture previous state needed for rollback before making changes.",
            "Specify application recovery verification and rollback criteria.",
        ],
        "notice": NOTICE,
    }


def header(basis, limit, aliases):
    """Keep review/current-state flags; admit other complete fields with counts."""
    def model(value):
        if isinstance(value, dict):
            return {key: model(item) for key, item in value.items()}
        if isinstance(value, list):
            return [model(item) for item in value]
        return aliases.get(value, value) if isinstance(value, str) else value
    size = lambda value: len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))
    result = {"schema_version": 1, "partial": basis.get("partial", True),
              "review": {key: basis.get("review", {}).get(key) for key in ("status", "outcome")},
              "current_status": {key: model(basis.get("current_status", {}).get(key))
                                 for key in ("status", "as_of", "references")},
              "notice": NOTICE, "reported_affected_services": [], "incident_windows": [],
              "unresolved_questions": [], "required_current_checks": [],
              "omitted_services": len(basis.get("reported_affected_services", [])),
              "omitted_windows": len(basis.get("incident_windows", [])),
              "omitted_questions": len(basis.get("unresolved_questions", [])),
              "omitted_current_checks": len(basis.get("required_current_checks", [])),
              "assessment_omitted": basis.get("assessment") is not None,
              "saved_chain_count": len(basis.get("correlation_chains", []))}
    current = basis.get("current_status") or {}
    if current.get("format_version") == 2:
        result["current_status"]["format_version"] = 2
        result["current_status"]["status_scope"] = "investigated_incident"
        result["current_status"]["application_outcomes"] = {
            key: model((current.get("application_outcomes") or {}).get(key))
            for key in ("status", "as_of", "references")}
    if size(result) > limit:
        raise ValueError("Remediation context cannot retain review, current-status and coverage flags.")
    for field, counter in (("required_current_checks", "omitted_current_checks"),
                           ("unresolved_questions", "omitted_questions"),
                           ("reported_affected_services", "omitted_services"),
                           ("incident_windows", "omitted_windows")):
        for value in basis.get(field, []):
            result[field].append(model(value)); result[counter] -= 1
            if size(result) > limit:
                result[field].pop(); result[counter] += 1
    if basis.get("assessment"):
        result["assessment"] = model(basis["assessment"])
        result["assessment_omitted"] = False
        if size(result) > limit:
            result.pop("assessment"); result["assessment_omitted"] = True
    return result


def chain_packets(snapshot, basis):
    """Resolve AI-selected event citations, without matching new identifiers."""
    lookup = {item["evidence_ref"]: item for item in snapshot.get("evidence", {}).values()}
    packets = []
    for entry in basis.get("correlation_chains", []):
        references = list(dict.fromkeys(event["reference"] for event in entry["chain"]["events"]))
        packets.append({**entry, "records": [lookup[reference] for reference in references if reference in lookup],
                        "complete": all(reference in lookup for reference in references)})
    return packets


def _primary_observation(item):
    if item.get("kind") in NON_PRIMARY_KINDS:
        return False
    if item.get("kind") in {"collector_result", "attached_collector"}:
        payload = item.get("payload") or {}
        if not isinstance(payload, dict):
            return False
        status = payload.get("status")
        if status is None and isinstance(payload.get("result"), dict):
            status = payload["result"].get("status")
        return status == "COMPLETED"
    return True


def source_limitations(source):
    basis = source.get("remediation_basis") or build(source)
    review = basis.get("review", {})
    uncertain = (basis.get("partial", True) or review.get("status") != "COMPLETED"
                 or review.get("outcome") not in {"ACCEPTED", "CORRECTED"})
    warnings = []
    if uncertain:
        warnings.append("RCA is partial, unreviewed or inconclusive; proposed actions remain conditional on resolving the source gaps.")
    if basis.get("current_status", {}).get("status", "UNKNOWN") == "UNKNOWN":
        warnings.append("Verify current application impact and target configuration before any execution; planning did not perform these checks.")
    return warnings


def apply_plan_requirements(result, source, *, source_review=None):
    """Retain limitations; a human acknowledgement establishes no current facts."""
    basis = source.get("remediation_basis") or build(source)
    evidence = {item["evidence_ref"]: item for item in source.get("evidence", {}).values()}
    warnings = source_limitations(source)
    if source_review:
        result["source_review"] = deepcopy(source_review)
        result["source_limitations"] = warnings
        result["required_current_checks"] = deepcopy(basis.get("required_current_checks", []))
    if warnings and not source_review:
        gap = " ".join(warnings)
        if gap not in result["missing_evidence"]:
            if len(result["missing_evidence"]) < 20:
                result["missing_evidence"].append(gap)
            else:
                result["blockers"].append(gap)
        result["blockers"].extend(warnings)
    for step in result["steps"]:
        step["warnings"] = list(dict.fromkeys([*step.get("warnings", []), *warnings]))
        if not any(ref in evidence and _primary_observation(evidence[ref])
                   for ref in step["evidence_references"]):
            step["blockers"].append("A proposed action needs primary saved observations; AI interpretations, runbooks and failure diagnostics alone are insufficient.")
        if not step.get("required_previous_state"):
            step["blockers"].append("Specify the previous state to capture for restoration, or explain why no restorable state is available.")
        step["blockers"] = list(dict.fromkeys(step["blockers"]))
        if step["blockers"]:
            step["readiness"] = "NEEDS_INPUT"
            result["blockers"].extend(f"{step['step_id']}: {reason}" for reason in step["blockers"])
    result["blockers"] = list(dict.fromkeys(result["blockers"]))
    if result["blockers"]:
        result["status"] = "NEEDS_INPUT"
    return result
