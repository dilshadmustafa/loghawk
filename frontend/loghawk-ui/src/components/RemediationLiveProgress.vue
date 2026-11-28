<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import type { RemediationDetail } from "../types/api";
const props = defineProps<{ detail: RemediationDetail; checkedAt: number | null; connectionMessage: string }>();
const now = ref(Date.now());
const timer = window.setInterval(() => { now.value = Date.now(); }, 1000);
onBeforeUnmount(() => window.clearInterval(timer));
const running = computed(() => ["QUEUED", "PLANNING"].includes(props.detail.revision.status));
const labels: Record<string, string> = { QUEUED: "Planning queued", PLANNING: "Preparing remediation plan", READY_FOR_REVIEW: "Plan ready for review", NEEDS_INPUT: "Plan needs input", FAILED: "Planning failed", INTERRUPTED: "Planning interrupted" };
const elapsed = computed(() => {
  const revision = props.detail.revision;
  const start = Date.parse(revision.started_at || revision.created_at);
  const end = running.value ? now.value : Date.parse(revision.completed_at || props.detail.updated_at);
  const seconds = Math.max(0, Math.floor((end - start) / 1000));
  return Number.isFinite(seconds) ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : "Not recorded";
});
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
const lastEvent = computed(() => props.detail.events.at(-1));
const date = (value: string) => new Date(value).toLocaleString();
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
</script>

<template>
  <section class="card live" :class="{ running }" aria-label="Live remediation planning">
    <header><h2>Planning activity</h2><span class="pill">Revision {{ detail.revision.number }}</span></header>
    <p class="phase" role="status"><span class="dot" :class="{ pulsing: running }" aria-hidden="true"></span>{{ labels[detail.revision.status] || detail.revision.status }}</p>
    <p v-if="running && lastEvent" class="muted">{{ lastEvent.title }}</p>
    <p class="muted">Elapsed: {{ elapsed }} <span v-if="checkedAt">· Last checked {{ new Date(checkedAt).toLocaleTimeString() }}</span></p>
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
.live{border-left:3px solid #57827b}.live.running{border-left-color:#6bd7bb}header{display:flex;justify-content:space-between;align-items:center;gap:1rem}header h2{margin:0}.phase{font-weight:700;display:flex;align-items:center;gap:.6rem}.dot{width:.55rem;height:.55rem;border-radius:50%;background:#6bd7bb}.pulsing{animation:pulse 2s ease-in-out infinite}.counters{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem}.counters>div{display:grid;gap:.35rem;padding:.7rem;border:1px solid #39505a;border-radius:.5rem}.counters span{font-size:.78rem;color:#b0c2cc}.connection{border-left:3px solid #d6a758;padding-left:.75rem;color:#efd2a0}.timeline{margin-top:1rem}.timeline li{margin:.8rem 0}.timeline ol{padding-left:1.5rem}summary{cursor:pointer;line-height:1.6}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:450px;overflow:auto;font-size:.8rem;padding:.75rem;background:#0b151c;border-radius:.4rem}summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@keyframes pulse{50%{opacity:.35}}@media(prefers-reduced-motion:reduce){.pulsing{animation:none}}@media(max-width:850px){.counters{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
