<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import { evidenceToolLabel, groupRawCorrelationInvocations, isRawCorrelationEvent, currentCheckPresentation } from "../utils/rcaTimeline";
import type { RcaProgressInvocation, RcaLiveProgress, RcaLimits } from "../types/api";
const props = defineProps<{
  requestId: string;
  investigationId: string;
  mode: string;
  progress: RcaLiveProgress | null;
  startedAt: string;
  checkedAt: number | null;
  connectionMessage: string;
  waitingForAction: boolean;
  operationLabel: string;
  finalResponse: { status: string; receivedAt: number } | null;
}>();
const now = ref(Date.now());
const ticker = window.setInterval(() => { now.value = Date.now(); }, 1000);
onBeforeUnmount(() => window.clearInterval(ticker));
const live = computed(() => props.progress?.live_progress ?? {});
const terminal = computed(() => !!props.finalResponse ||
  (!!props.progress?.answer && !props.progress.answer.pending && !props.waitingForAction));
const serverNow = computed(() => now.value + (props.progress && props.checkedAt
  ? Date.parse(props.progress.server_time) - props.checkedAt : 0));
const duration = (seconds: number) => {
  const value = Math.max(0, Math.floor(seconds));
  return value < 60 ? `${value}s` : `${Math.floor(value / 60)}m ${value % 60}s`;
};
const age = (at: unknown, end = serverNow.value) => typeof at === "string" && Number.isFinite(Date.parse(at))
  ? duration((end - Date.parse(at)) / 1000) : "Not recorded";
const remaining = (at: unknown) => typeof at === "string" && Number.isFinite(Date.parse(at))
  ? duration((Date.parse(at) - serverNow.value) / 1000) : null;
const limits = computed(() => (live.value.limits ?? props.progress?.settings?.effective_limits ?? {}) as Partial<RcaLimits>);
const phaseLabels: Record<string, string> = {
  preparing_context: "Preparing investigation context",
  preparing_model_input: "Preparing model input",
  waiting_for_model: "Waiting for model response",
  discovering_collectors: "Discovering collectors",
  searching_knowledge: "Searching runbooks",
  executing_collector: "Running collector",
  awaiting_confirmation: "Awaiting collector confirmation",
  preparing_raw_correlation: "Preparing raw-log correlation",
  waiting_for_raw_correlation: "Waiting for raw-log correlation",
  raw_correlation_completed: "Raw-log correlation saved",
  preparing_explanation: "Preparing explanation",
  waiting_for_explanation: "Waiting for explanation from the model",
  reviewing_conclusion: "Reviewing the conclusion against saved evidence",
  stopping: "Stopping RCA…",
  stopped: "Stopped by user",
  completed: "Investigation completed",
  failed: "Investigation ended with an error",
};
const finalResponseLabel = computed(() => {
  const refresh = props.connectionMessage ? "timeline refresh interrupted" : "refreshing recorded activity";
  if (props.finalResponse?.status === "COMPLETED") return `Request completed; ${refresh}`;
  if (props.finalResponse?.status === "FAILED") return `Request failed; ${refresh}`;
  if (props.finalResponse?.status === "CANCELLED") return `Stopped by user; ${refresh}`;
  return `Server response received; ${refresh}`;
});
const label = computed(() => props.finalResponse && props.waitingForAction
  ? finalResponseLabel.value
  : props.waitingForAction || !props.progress
    ? props.operationLabel : String(live.value.detail || phaseLabels[String(live.value.phase)] || props.progress.status.replaceAll("_", " ")));
const phaseStarted = computed(() => props.finalResponse
  ? live.value.phase_started_at || props.startedAt : props.waitingForAction ? props.startedAt : live.value.phase_started_at);
const elapsedEnd = computed(() => props.finalResponse?.receivedAt ??
  (terminal.value ? Date.parse(props.progress!.updated_at) : serverNow.value));
const hasRawCorrelation = computed(() => !!(props.investigationId || props.progress?.investigation_id ||
  props.progress?.events.some(e => e.tool_type === "raw_correlation" || e.collector_name === "analyze_raw_logs") || Number(live.value.raw_correlation_calls) > 0));
const counters = computed(() => [
  { label: "Model turns", used: live.value.model_turns, max: limits.value.MAX_MODEL_TURNS },
  { label: "Discovery", used: live.value.discovery_calls, max: limits.value.MAX_DISCOVERY_CALLS },
  { label: "Executions", used: live.value.execution_requests, max: limits.value.MAX_EXECUTION_REQUESTS },
  { label: "RAG searches", used: live.value.knowledge_searches, max: limits.value.MAX_RAG_SEARCHES },
  ...(limits.value.MAX_EVIDENCE_READS != null
    ? [{ label: "Evidence reads", used: live.value.evidence_reads ?? 0, max: limits.value.MAX_EVIDENCE_READS }] : []),
  ...(hasRawCorrelation.value && (live.value.raw_correlation_calls != null || limits.value.MAX_RAW_CORRELATION_CALLS != null)
    ? [{ label: "Raw-log correlations", used: live.value.raw_correlation_calls, max: limits.value.MAX_RAW_CORRELATION_CALLS }] : []),
]);
const lastActivity = computed(() => {
  const p = props.progress;
  if (!p) return null;
  return [p.updated_at, String(live.value.updated_at || p.created_at),
    ...p.events.flatMap(e => [e.started_at, e.completed_at || e.started_at]),
    ...p.invocations.flatMap(i => [i.started_at, i.completed_at || i.started_at])].sort().at(-1);
});
const modelWaiting = computed(() => !props.waitingForAction &&
  ["waiting_for_model", "waiting_for_explanation", "waiting_for_raw_correlation", "reviewing_conclusion"].includes(String(live.value.phase)));
const slowModel = computed(() => modelWaiting.value && typeof phaseStarted.value === "string" &&
  serverNow.value - Date.parse(phaseStarted.value) >= 30000);
const stageLabel = (stage: string) => ({
  investigation_evaluation: "Assessing evidence and selecting the next action",
  raw_log_correlation: "Raw-log correlation",
  conclusion_review: "Reviewing conclusion and evidence",
  initial_explanation: "Generating explanation",
  explanation_retry: "Retrying explanation",
  explanation_regeneration: "Regenerating explanation",
  narration_correction: "Correcting model response",
  no_progress_recovery: "Choosing a useful next action after stalled turns",
  finish_recovery: "Requesting final assessment",
  time_budget_finish: "Finalizing within the time budget",
  empty_response_recovery: "Recovering an empty model response",
} as Record<string, string>)[stage] ?? stage.replaceAll("_", " ");
const timeline = computed(() => {
  const p = props.progress;
  if (!p) return [];
  const grouped = groupRawCorrelationInvocations(p.events, p.invocations);
  return [
    ...p.events.filter(e => e.collector_name !== "request_settings").map(e => ({
      id: e.id, at: e.started_at, status: currentCheckPresentation(e, p.events)?.status ?? e.status,
      auditNote: currentCheckPresentation(e, p.events)?.auditNote ?? null,
      label: evidenceToolLabel(e.tool_type, e.collector_name) ?? (e.tool_type === "tool_batch" ? "Model tool-call batch" : e.tool_type === "discovery_replay" ? "Saved collector contracts reused" : e.tool_type === "skill_activation" ? "Investigation skill activated" : isRawCorrelationEvent(e) ? "Raw-log correlation" : e.tool_type === "knowledge_search" ? "Runbook search" : e.collector_name === "list_collectors" ? "Collector discovery" : e.collector_name === "record_current_check" ? "Current application check" : e.collector_name),
      summary: currentCheckPresentation(e, p.events)?.summary ?? e.summary,
      arguments: e.arguments, runId: e.run_id,
      context: null as Record<string, unknown> | null, timeout: undefined as number | undefined,
      completed: e.completed_at, models: grouped.byEvent.get(e.id) ?? [],
    })),
    ...grouped.standalone.map(i => ({
      id: i.id, at: i.started_at, status: i.status, label: stageLabel(i.stage),
      auditNote: null as string | null,
      summary: [["time_budget_finish", "finish_recovery"].includes(i.stage)
        ? String(i.settings?.context_preparation?.finalization_summary ?? "") : "", i.error_text ||
        (i.status === "RUNNING" ? "Waiting for model response" : "")].filter(Boolean).join(" "),
      arguments: null as Record<string, unknown> | null, runId: null as string | null,
      context: i.settings?.context_preparation ?? null, timeout: i.settings?.effective_timeout_seconds,
      completed: i.completed_at, models: [] as RcaProgressInvocation[],
    })),
  ].sort((a, b) => a.at.localeCompare(b.at) || a.id.localeCompare(b.id));
});
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
</script>

<template>
  <section class="live-progress" aria-label="Live investigation">
    <header>
      <h2>Live investigation</h2>
      <span class="mode">{{ mode }}</span>
      <RouterLink :to="`/rca/history/${requestId}`">View RCA History</RouterLink>
      <slot name="actions" />
    </header>
    <p class="request-id">Request: <code>{{ requestId }}</code></p>
    <p v-if="investigationId" class="request-id">Request investigation:
      <RouterLink :to="`/rca/investigations/${investigationId}`">{{ investigationId }}</RouterLink></p>
    <p v-else class="request-id">This request has no linked investigation.</p>
    <div class="current-step" role="status" aria-live="polite">
      <span class="status-dot" :class="{ complete: terminal }" aria-hidden="true"></span>
      <strong>{{ label }}</strong>
    </div>
    <p class="timers">This step: {{ age(phaseStarted, elapsedEnd) }} · Total elapsed: {{ age(progress?.created_at ?? startedAt, elapsedEnd) }}</p>
    <div v-if="!waitingForAction && !terminal" class="budgets">
      <span v-if="live.processing_deadline_at">Investigation budget remaining: {{ remaining(live.processing_deadline_at) }}</span>
      <span v-else-if="live.phase === 'awaiting_confirmation'">Investigation budget paused for confirmation</span>
      <span v-if="hasRawCorrelation && live.raw_correlation_deadline_at">Raw-log correlation budget remaining: {{ remaining(live.raw_correlation_deadline_at) }}</span>
      <span v-else-if="hasRawCorrelation && typeof live.raw_correlation_remaining_seconds === 'number'">Raw-log correlation budget at last update: {{ duration(live.raw_correlation_remaining_seconds) }}</span>
      <span v-if="live.explanation_deadline_at">Explanation budget remaining: {{ remaining(live.explanation_deadline_at) }}</span>
      <span v-if="modelWaiting && live.model_call_deadline_at">Model call timeout in: {{ remaining(live.model_call_deadline_at) }}</span>
    </div>
    <p v-if="slowModel" class="slow-notice">Still waiting for the model response ({{ age(phaseStarted) }}).
      <template v-if="live.model_call_deadline_at">This call's timeout is at {{ new Date(String(live.model_call_deadline_at)).toLocaleTimeString() }}.</template>
    </p>
    <dl class="counters">
      <div v-for="counter in counters" :key="counter.label">
        <dt>{{ counter.label }}</dt><dd>{{ counter.used ?? '—' }} / {{ counter.max ?? '—' }}</dd>
      </div>
    </dl>
    <p class="freshness">Status checked {{ checkedAt ? duration((now - checkedAt) / 1000) + ' ago' : '—' }}
      · Last recorded activity {{ lastActivity ? age(lastActivity) + ' ago' : '—' }}</p>
    <p v-if="connectionMessage" class="connection-notice" role="status">{{ connectionMessage }}</p>
    <p v-if="finalResponse && waitingForAction" class="connection-notice">
      The saved activity below may be out of date until the timeline refreshes.
    </p>
    <slot />
    <details :open="!terminal">
      <summary>Activity · {{ timeline.length }} recorded steps</summary>
      <ol class="activity">
        <li v-for="entry in timeline" :key="entry.id">
          <details>
            <summary><strong>{{ entry.label }}</strong> · {{ entry.status.replaceAll('_', ' ') }}</summary>
            <p>{{ new Date(entry.at).toLocaleTimeString() }}<template v-if="entry.completed"> — {{ new Date(entry.completed).toLocaleTimeString() }}</template></p>
            <p v-if="entry.auditNote">{{ entry.auditNote }}</p>
            <p v-if="entry.runId">Run: <code>{{ entry.runId }}</code></p>
            <p v-if="entry.timeout">Model call timeout: {{ entry.timeout }} seconds</p>
            <div v-if="entry.arguments"><strong>Recorded arguments</strong><pre>{{ pretty(entry.arguments) }}</pre></div>
            <div v-if="entry.context"><strong>Context prepared for model input</strong><pre>{{ pretty(entry.context) }}</pre></div>
            <section v-for="model in entry.models" :key="model.id" class="model-call-details">
              <h3>Model call {{ model.invocation_number }} · {{ model.status.replaceAll('_', ' ') }}</h3>
              <p>Model: {{ model.configured_model || 'Not recorded' }}</p>
              <p>{{ new Date(model.started_at).toLocaleTimeString() }}<template v-if="model.completed_at"> — {{ new Date(model.completed_at).toLocaleTimeString() }}</template>
                <template v-if="model.duration_ms != null"> · Duration: {{ duration(model.duration_ms / 1000) }}</template></p>
              <p v-if="model.settings?.effective_timeout_seconds != null">Model call timeout: {{ model.settings.effective_timeout_seconds.toFixed(1) }} seconds</p>
              <p v-if="model.error_text" class="model-call-error">{{ model.error_text }}</p>
              <details v-if="model.settings?.context_preparation">
                <summary>Prepared input and coverage</summary>
                <pre>{{ pretty(model.settings.context_preparation) }}</pre>
              </details>
            </section>
            <RouterLink :to="`/rca/history/${requestId}`">View saved evidence and details</RouterLink>
          </details>
          <p v-if="entry.summary" class="activity-summary">{{ entry.summary }}</p>
        </li>
      </ol>
      <p v-if="!timeline.length">Waiting for the first recorded activity.</p>
    </details>
  </section>
</template>

<style scoped>
.live-progress { border: 1px solid #7cbcb4; border-left: 4px solid #0f766e; border-radius: .65rem; padding: 1rem; margin: 1rem 0; }
header { display: flex; align-items: center; flex-wrap: wrap; gap: .75rem; }
h2 { font-size: 1.1rem; margin: 0; } header a { margin-left: auto; }
.mode { border: 1px solid #7cbcb4; border-radius: 1rem; padding: .15rem .65rem; text-transform: capitalize; }
.request-id, .freshness, .timers { font-size: .9rem; }
.current-step { display: flex; gap: .6rem; align-items: center; margin-top: 1rem; }
.status-dot { width: .65rem; height: .65rem; background: #0f766e; border-radius: 50%; flex-shrink: 0; }
.status-dot.complete { background: #54756f; }
.budgets { display: flex; flex-wrap: wrap; gap: .5rem 1.25rem; font-size: .9rem; }
.counters { display: grid; grid-template-columns: repeat(auto-fit, minmax(8rem, 1fr)); gap: .5rem; }
.counters > div { border: 1px solid #a9c9c5; border-radius: .4rem; padding: .6rem; }
dt { font-size: .85rem; } dd { margin: .35rem 0 0; font-weight: 700; }
.slow-notice, .connection-notice { border-left: 3px solid #b78c35; padding-left: .75rem; }
.activity { padding-left: 1.5rem; } .activity li { margin: .8rem 0; } .activity-summary { margin: .3rem 0; font-size: .9rem; }
summary { cursor: pointer; } pre { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 18rem; overflow: auto; }
code { overflow-wrap: anywhere; }
.model-call-details { margin: .75rem 0; padding-left: .75rem; border-left: 2px solid #51716f; }
.model-call-details h3 { font-size: .95rem; margin: .4rem 0; }
.model-call-error { white-space: pre-wrap; overflow-wrap: anywhere; }
@media (max-width: 580px) { .counters { grid-template-columns: repeat(2, minmax(0, 1fr)); } header a { margin-left: 0; } }
</style>
