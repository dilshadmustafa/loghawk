<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import type { RemediationDetail } from "../types/api";
const props = defineProps<{ detail: RemediationDetail; checkedAt: number | null; connectionMessage: string }>();
const now = ref(Date.now());
const timer = window.setInterval(() => { now.value = Date.now(); }, 1000);
onBeforeUnmount(() => window.clearInterval(timer));
const point = (value: unknown): number | null => {
  const parsed = typeof value === "string" ? Date.parse(value)
    : typeof value === "number" ? value : NaN;
  return Number.isFinite(parsed) ? parsed : null;
};
const duration = (seconds: number) => {
  if (!Number.isFinite(seconds)) return "Not recorded";
  const value = Math.max(0, Math.floor(seconds));
  return value < 60 ? value + "s" : Math.floor(value / 60) + "m " + value % 60 + "s";
};
const serverNow = computed(() => {
  const server = point(props.detail.server_time);
  return now.value + (server !== null && props.checkedAt !== null ? server - props.checkedAt : 0);
});
const age = (at: unknown, end: number | null = serverNow.value) => {
  const start = point(at);
  return start !== null && end !== null ? duration((end - start) / 1000) : "Not recorded";
};
const remaining = (deadline: number) => duration((deadline - serverNow.value) / 1000);
const running = computed(() => ["QUEUED", "PLANNING"].includes(props.detail.revision.status));
const labels: Record<string, string> = { QUEUED: "Planning queued", PLANNING: "Preparing remediation plan", READY_FOR_REVIEW: "Plan ready for review", NEEDS_INPUT: "Plan needs input", FAILED: "Planning failed", INTERRUPTED: "Planning interrupted", CANCELLED: "Planning stopped by user" };
const lastEvent = computed(() => props.detail.events.at(-1));
const activeEvent = computed(() => running.value
  ? props.detail.events.filter(event => event.status === "RUNNING").at(-1) : undefined);
const waitingModel = computed(() => activeEvent.value?.kind === "model");
const phase = computed(() => {
  if (!running.value) return labels[props.detail.revision.status] || props.detail.revision.status;
  if (waitingModel.value) return "Waiting for model response";
  return activeEvent.value?.title || labels[props.detail.revision.status] || props.detail.revision.status;
});
const lastActivity = computed(() => {
  const revision = props.detail.revision;
  const dates = [revision.created_at, revision.started_at, revision.completed_at,
    ...props.detail.events.flatMap(event => [event.created_at, event.completed_at])]
    .map(point).filter((value): value is number => value !== null);
  return dates.length ? Math.max(...dates) : null;
});
const elapsedEnd = computed(() => running.value ? serverNow.value
  : point(props.detail.revision.completed_at) ?? lastActivity.value);
const phaseStarted = computed(() => activeEvent.value?.created_at ||
  (running.value ? lastEvent.value?.completed_at : lastEvent.value?.created_at) ||
  props.detail.revision.started_at || props.detail.revision.created_at);
const stepEnd = computed(() => running.value ? serverNow.value
  : point(lastEvent.value?.completed_at) ?? elapsedEnd.value);
const planningDeadline = computed(() => {
  const start = point(props.detail.revision.started_at);
  const limit = props.detail.revision.settings.limits.TIMEOUT_SECONDS;
  return start !== null && typeof limit === "number" && Number.isFinite(limit) && limit > 0
    ? start + limit * 1000 : null;
});
const modelDeadline = computed(() => {
  const event = waitingModel.value ? activeEvent.value : undefined;
  const start = point(event?.created_at), timeout = event?.details.effective_timeout_seconds;
  return start !== null && typeof timeout === "number" && Number.isFinite(timeout) && timeout >= 0
    ? start + timeout * 1000 : null;
});
const slowModel = computed(() => waitingModel.value &&
  serverNow.value - (point(phaseStarted.value) ?? serverNow.value) >= 30000);
const modelTimeoutElapsed = computed(() => modelDeadline.value !== null &&
  serverNow.value >= modelDeadline.value);
const recordedCounts = computed(() => {
  const counts: Record<string, number> = {};
  for (const event of props.detail.events) {
    const value = event.details.budgets_used;
    if (!value || typeof value !== "object" || Array.isArray(value)) continue;
    for (const [kind, used] of Object.entries(value)) if (typeof used === "number" && Number.isFinite(used)) counts[kind] = used;
  }
  return counts;
});
const counters = computed(() => [
  { label: "Model turns", kind: "model", maximum: "MAX_MODEL_TURNS" },
  { label: "Task discovery", kind: "discovery", maximum: "MAX_DISCOVERY_CALLS" },
  { label: "Evidence reads", kind: "evidence", maximum: "MAX_EVIDENCE_READS" },
  { label: "Runbook searches", kind: "knowledge", maximum: "MAX_RAG_SEARCHES" },
].map(counter => ({ ...counter, used: recordedCounts.value[counter.kind] ?? 0,
  max: props.detail.revision.settings.limits[counter.maximum] })));
const date = (value: string) => new Date(value).toLocaleString();
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
</script>

<template>
  <section class="card live" :class="{ running }" aria-label="Live remediation planning">
    <header><h2>Planning activity</h2><span class="pill">Revision {{ detail.revision.number }}</span><slot name="actions" /></header>
    <p class="phase" role="status" aria-live="polite"><span class="dot" :class="{ pulsing: running }" aria-hidden="true"></span>{{ phase }}</p>
    <p v-if="waitingModel && activeEvent" class="muted">{{ activeEvent.title }}</p>
    <p class="timers">This step: {{ age(phaseStarted, stepEnd) }} · Total elapsed: {{ age(detail.revision.created_at, elapsedEnd) }}</p>
    <div v-if="running" class="budgets">
      <span v-if="detail.revision.status === 'QUEUED'">Planning budget starts when planning begins.</span>
      <span v-else-if="planningDeadline !== null">Planning budget remaining (estimated): {{ remaining(planningDeadline) }}</span>
      <span v-else>Planning budget: Not recorded</span>
      <span v-if="waitingModel" aria-hidden="true">·</span>
      <span v-if="waitingModel && modelDeadline !== null">Model call timeout in (estimated): {{ remaining(modelDeadline) }}</span>
      <span v-else-if="waitingModel">Model call timeout: Not recorded</span>
    </div>
    <p v-if="slowModel" class="connection slow-notice">
      Still waiting for the model response ({{ age(phaseStarted) }}).
      <template v-if="modelTimeoutElapsed">The estimated model-call timeout has elapsed; awaiting server confirmation.</template>
      <template v-else-if="modelDeadline !== null">This call's estimated timeout is at {{ new Date(modelDeadline).toLocaleTimeString() }}.</template>
    </p>
    <p class="freshness">Status checked {{ checkedAt !== null ? duration((now - checkedAt) / 1000) + ' ago' : '—' }}
      · Last recorded activity {{ lastActivity !== null ? age(lastActivity) + ' ago' : '—' }}</p>
    <div class="counters"><div v-for="counter in counters" :key="counter.kind"><span>{{ counter.label }}</span><strong>{{ counter.used }} / {{ counter.max ?? "—" }}</strong></div></div>
    <p v-if="connectionMessage" class="connection" role="status">{{ connectionMessage }}</p>
    <p v-if="detail.revision.stop_reason" class="connection">{{ detail.revision.stop_reason }}</p>
    <details class="timeline" :open="running"><summary>Activity · {{ detail.events.length }} recorded steps</summary>
      <ol><li v-for="event in detail.events" :key="event.id"><details><summary><strong>{{ event.title }}</strong> <span class="pill">{{ event.status.replaceAll("_", " ") }}</span></summary><p class="muted">{{ date(event.created_at) }}<template v-if="event.completed_at"> — {{ date(event.completed_at) }}</template></p><pre>{{ pretty(event.details) }}</pre></details></li></ol>
      <p v-if="!detail.events.length" class="muted">Waiting for the first recorded activity…</p>
    </details>
  </section>
</template>

<style scoped>
.live{border:2px solid #60a5fa;border-radius:.65rem;min-width:0}.timers,.freshness{font-size:.9rem}.budgets{display:flex;flex-wrap:nowrap;gap:.4rem;font-size:.9rem;margin-bottom:.75rem;white-space:nowrap;overflow-x:auto}.budgets>span{flex-shrink:0}.slow-notice{white-space:nowrap;overflow-x:auto}header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:1rem}header h2{margin:0}.phase{font-weight:700;display:flex;align-items:center;gap:.6rem}.dot{width:.55rem;height:.55rem;border-radius:50%;background:#6bd7bb}.pulsing{animation:pulse 2s ease-in-out infinite}.counters{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem}.counters>div{display:grid;gap:.35rem;padding:.7rem;border:1px solid #39505a;border-radius:.5rem}.counters span{font-size:.78rem;color:#b0c2cc}.connection{border-left:3px solid #d6a758;padding-left:.75rem;color:#efd2a0}.timeline{margin-top:1rem}.timeline li{margin:.8rem 0}.timeline ol{padding-left:1.5rem}summary{cursor:pointer;line-height:1.6}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:450px;overflow:auto;font-size:.8rem;padding:.75rem;background:#0b151c;border-radius:.4rem}summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@keyframes pulse{50%{opacity:.35}}@media(prefers-reduced-motion:reduce){.pulsing{animation:none}}@media(max-width:850px){.counters{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
