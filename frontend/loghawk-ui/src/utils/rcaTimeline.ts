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
