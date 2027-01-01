const evidenceToolLabels: Record<string, string> = {
  list_evidence: "List evidence",
  search_evidence: "Search evidence",
  read_evidence: "Read evidence",
  compare_evidence: "Compare evidence",
};

export function evidenceToolLabel(kind: string | undefined, name: string) {
  if (kind !== "evidence_read" && kind !== "evidence_replay") return null;
  const label = evidenceToolLabels[name] ?? "Read evidence";
  return kind === "evidence_replay" ? label + " · Saved result reused" : label;
}

export function evidenceReadSummary(text?: string | null) {
  if (!text) return "Saved request evidence";
  try {
    const result = JSON.parse(text);
    if (result.reused) return "Reused a saved result. No additional read was charged.";
    if (typeof result.equal === "boolean") {
      return `Compared field ${result.field} · Values ${result.equal ? "match" : "differ"}`;
    }
    const unit = result.sources ? "sources" : "matches";
    const partial = result.records?.some((row: { truncated?: boolean }) => row.truncated);
    return `${result.total_items} ${unit} · ${result.included_items} returned · ${result.omitted_items} omitted`
      + (partial ? " · Partial record" : "");
  } catch {
    return "See the saved evidence details.";
  }
}

interface CorrelationEvent {
  id: string;
  collector_name: string;
  tool_type?: string;
}
interface LinkedInvocation {
  id: string;
  stage: string;
  tool_call_id?: string | null;
}

export const isRawCorrelationEvent = (event: CorrelationEvent) =>
  event.tool_type === "raw_correlation" || event.collector_name === "analyze_raw_logs";

interface CurrentCheckEvent {
  id: string;
  collector_name: string;
  tool_type?: string;
  status: string;
  arguments?: Record<string, unknown> | null;
}

// A completed audit write is not a completed application-outcome check.
export function currentCheckPresentation(
  event: CurrentCheckEvent,
  events: readonly CurrentCheckEvent[],
) {
  if (event.tool_type !== "current_check" && event.collector_name !== "record_current_check") return null;
  const auditNote = event.status === "COMPLETED"
    ? "Audit event: COMPLETED — checkpoint saved."
    : `Audit event: ${event.status}.`;
  if (event.status === "PARTIAL") return {
    status: "Current impact unverified", auditNote,
    summary: "The unfinished or skipped checkpoint was saved at finalization. Current application impact remains unverified.",
  };
  // Rejected arguments describe a proposal, not an accepted checkpoint state.
  if (event.status !== "COMPLETED") return {
    status: event.status.replaceAll("_", " "), auditNote,
    summary: event.status === "REJECTED"
      ? "Checkpoint update rejected. Inspect the recorded arguments and rejection reason."
      : "Checkpoint update was not recorded as completed. Inspect its audit details.",
  };
  const states: Record<string, { status: string; summary: string }> = {
    pending: { status: "Awaiting collection", summary: "Requirement recorded. Application-outcome collection has not yet been confirmed." },
    attempted: { status: "Collection attempted", summary: "An application-outcome collector attempt was recorded. Inspect its success or failure; ongoing impact or recovery still requires evidence interpretation." },
    skipped: { status: "Collection skipped", summary: "Collection was skipped with a recorded reason. Current application impact remains unverified." },
    not_required: { status: "Not required", summary: "This request was classified as not requiring a current application check." },
  };
  const checkpoint = typeof event.arguments?.status === "string" ? event.arguments.status : "";
  if (checkpoint === "attempted") {
    const ids = event.arguments?.collector_call_ids;
    const references = Array.isArray(ids) && ids.length > 0 &&
      ids.every((id): id is string => typeof id === "string") ? ids : [];
    const byId = new Map(events.map(item => [item.id, item]));
    const outcomes = references.map(id => byId.get(id));
    const known = references.length > 0 && outcomes.every(item => item &&
      item.tool_type === "collector" && ["COMPLETED", "FAILED"].includes(item.status));
    if (!known) {
      states.attempted = {
        status: "Collection attempted — outcome unavailable",
        summary: "A collection attempt was recorded, but its referenced execution outcomes are unavailable in this view.",
      };
    } else {
      const successes = outcomes.filter(item => item?.status === "COMPLETED").length;
      states.attempted = successes === outcomes.length ? {
        status: "Collection completed",
        summary: "Application outcomes were collected successfully. See the assessment for application status and observation time.",
      } : successes === 0 ? {
        status: "Collection failed",
        summary: "The referenced application-outcome collector executions failed. These attempts do not establish application impact or recovery.",
      } : {
        status: "Collection partially completed",
        summary: "Some referenced application-outcome collector executions succeeded and others failed. See their results and the assessment for coverage and application status.",
      };
    }
  }
  const display = states[checkpoint] ?? {
    status: "Checkpoint recorded", summary: "A checkpoint was saved; its collection state is not available in this audit record.",
  };
  const reason = typeof event.arguments?.reason === "string" ? event.arguments.reason : "";
  return { ...display, auditNote, summary: display.summary + (reason ? ` Reason: ${reason}` : "") };
}

// Only explicit server audit links join rows. Unmatched calls remain visible.
export function groupRawCorrelationInvocations<I extends LinkedInvocation>(
  events: readonly CorrelationEvent[],
  invocations: readonly I[],
) {
  const eventIds = new Set(events.filter(isRawCorrelationEvent).map(event => event.id));
  const byEvent = new Map<string, I[]>();
  const standalone: I[] = [];
  for (const invocation of invocations) {
    const eventId = invocation.tool_call_id;
    if (invocation.stage === "raw_log_correlation" && eventId && eventIds.has(eventId)) {
      const children = byEvent.get(eventId) ?? [];
      children.push(invocation);
      byEvent.set(eventId, children);
    } else {
      standalone.push(invocation);
    }
  }
  return { byEvent, standalone };
}
