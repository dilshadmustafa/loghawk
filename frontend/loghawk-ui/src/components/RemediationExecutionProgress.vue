<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import type { RemediationExecutionDetail } from "../types/api";
const props = defineProps<{ execution: RemediationExecutionDetail; checkedAt: number; error: string; busy: boolean; readOnly?: boolean }>();
defineEmits<{ refresh: []; stop: []; page: [offset: number] }>();
const now = ref(Date.now()), copied = ref("");
const timer = window.setInterval(() => { now.value = Date.now(); }, 1000);
onBeforeUnmount(() => window.clearInterval(timer));
const active = computed(() => ["QUEUED", "RUNNING"].includes(props.execution.status));
const serverNow = computed(() => now.value + (Date.parse(props.execution.server_time) - props.checkedAt));
const action = computed(() => props.execution.latest_action);
const running = computed(() => action.value?.status === "RUNNING");
const stepClock = computed(() => {
  const latest = action.value;
  return {
    start: (active.value && latest?.completed_at
      ? latest.completed_at
      : latest?.started_at || latest?.created_at)
      || props.execution.started_at || props.execution.created_at,
    end: active.value ? null
      : latest?.completed_at || props.execution.completed_at,
  };
});
const duration = (ms: number) => {
  const value = Math.max(0, Math.floor(ms / 1000));
  return value >= 3600 ? Math.floor(value / 3600) + "h " + Math.floor(value % 3600 / 60) + "m " + value % 60 + "s" : Math.floor(value / 60) + "m " + value % 60 + "s";
};
const elapsed = (start: string | null, end?: string | null) => start ? duration((end ? Date.parse(end) : serverNow.value) - Date.parse(start)) : "Not started";
const deadline = computed(() => running.value && action.value?.started_at ? Date.parse(action.value.started_at) + action.value.timeout_seconds * 1000 : null);
const lastActivity = computed(() => Math.max(Date.parse(props.execution.updated_at), ...props.execution.actions.map(item => Date.parse(item.completed_at || item.started_at || item.created_at)), action.value ? Date.parse(action.value.completed_at || action.value.started_at || action.value.created_at) : 0));
const completedStatus = computed(() => {
  const summary = props.execution.verification_summary;
  return summary?.requested_steps === 0 ? "Execution completed · verification not requested"
    : summary?.not_requested_steps ? "Execution completed · selected verification passed; some steps not verified"
    : "Execution completed · verification passed";
});
const status = computed(() => ({
  PREVIEW_COMPLETED: "Dry run completed · no changes applied", COMPLETED: completedStatus.value,
  ROLLED_BACK: "Rollback completed · application health not established", UNKNOWN: "Outcome unknown · inspect target before further execution",
  PAUSED: "Execution paused · inspect saved results", STOPPED: "Execution stopped", INTERRUPTED: "Execution interrupted"
}[props.execution.status] || props.execution.status.replaceAll("_", " ").toLowerCase()));
const date = (value: string | number) => new Date(value).toLocaleString();
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
async function copy(value: string) { try { await navigator.clipboard.writeText(value); copied.value = value; } catch { copied.value = "Copy unavailable; select the ID to copy."; } }
</script>

<template>
  <section class="execution-progress" aria-labelledby="execution-progress-title">
    <header><div><h2 id="execution-progress-title">{{ readOnly ? active ? 'Live execution · read-only' : 'Recorded execution' : 'Live execution' }}</h2><p><strong>{{ status }}</strong></p></div><div class="actions"><button class="btn" type="button" :disabled="busy" @click="$emit('refresh')">Refresh</button><button v-if="execution.can_stop && !readOnly" class="btn stop" type="button" :disabled="busy || execution.stop_requested" @click="$emit('stop')">{{ execution.stop_requested ? 'Stopping…' : 'Stop execution' }}</button></div></header>
    <p class="mode">{{ execution.mode === 'dry_run' ? 'DRY RUN — preview only' : 'EXECUTE — apply changes' }} · {{ execution.operation }} · {{ execution.step_ids.join(', ') }}</p>
    <p>Execution ID: <code>{{ execution.id }}</code></p>
    <p v-if="active" role="status"><strong>{{ execution.stop_requested ? 'Stop requested; the current task may still finish.' : running ? 'Waiting for task result' : execution.status === 'QUEUED' ? 'Execution queued' : 'Preparing the next task or waiting for verification' }}</strong></p>
    <p>This step: {{ elapsed(stepClock.start, stepClock.end) }} · Total elapsed: {{ elapsed(execution.started_at || execution.created_at, execution.completed_at) }}</p>
    <p v-if="deadline !== null">Task timeout in (estimated): {{ duration(deadline - serverNow) }} · Estimated timeout at {{ date(deadline) }}</p>
    <p v-if="running && action">Still waiting for the task result ({{ elapsed(action.started_at) }}). {{ serverNow >= (deadline || Infinity) ? 'The estimated timeout has passed; waiting for a saved outcome.' : '' }}</p>
    <p class="muted">Status checked {{ duration(now - checkedAt) }} ago · Last recorded activity {{ duration(serverNow - lastActivity) }} ago</p>
    <p v-if="execution.lease_expired" class="warning">The worker lease has expired. Refresh or inspect the saved Task Run IDs and target state. This page will not replay tasks.</p>
    <p v-if="error" class="warning" role="alert">Refresh failed: {{ error }}. The saved execution remains authoritative.</p>
    <p v-if="execution.stop_reason" class="warning">{{ execution.stop_reason }}</p>
    <p v-if="execution.status === 'UNKNOWN'" class="warning">A change may have started without a confirmed outcome. Automatic replay is blocked. Inspect the target and saved receipts.</p>
    <details><summary>Recorded operator confirmation</summary><p>{{ execution.preconditions.confirmed_by }} · {{ date(execution.preconditions.confirmed_at) }}</p><p>{{ execution.preconditions.note || 'No additional note.' }}</p><p class="muted">This records human acknowledgement; it does not verify the preconditions.</p></details>
    <h3>Activity</h3>
    <p v-if="!execution.actions.length" class="muted">No task started on this activity page.</p>
    <article v-for="item in execution.actions" :key="item.id" class="task">
      <div class="task-title"><strong>{{ item.step_id }} · {{ item.kind }}{{ item.kind === 'verification' ? ' ' + (item.check_index + 1) : '' }}</strong><span class="pill">{{ item.status }}</span></div>
      <p>{{ item.task_ref }}</p>
      <p>Task Run ID: <code>{{ item.run_id }}</code> <button class="copy" type="button" @click="copy(item.run_id)">Copy</button></p>
      <p class="muted">{{ date(item.started_at || item.created_at) }}{{ item.completed_at ? ' — ' + date(item.completed_at) : '' }}</p>
      <p v-if="item.predicate_passed !== null">Verification condition: {{ item.predicate_passed ? 'Passed' : 'Not passed' }}</p>
      <p v-if="item.late_result" class="warning">Late result retained. It does not automatically advance the execution.</p>
      <details v-if="readOnly && item.binding"><summary>Saved task version, schema and execution policy</summary><pre>{{ pretty(item.binding) }}</pre></details>
      <details><summary>Saved arguments, result and condition</summary><pre>{{ pretty({ arguments: item.arguments, result: item.result, predicate: item.predicate }) }}</pre></details>
    </article>
    <p v-if="copied" class="muted" role="status">{{ copied.length === 32 ? 'Task Run ID copied.' : copied }}</p>
    <div class="actions pagination"><button class="btn" type="button" :disabled="busy || execution.actions_offset === 0" @click="$emit('page', Math.max(0, execution.actions_offset - 50))">Previous activity</button><span class="muted">Page {{ Math.floor(execution.actions_offset / 50) + 1 }}</span><button class="btn" type="button" :disabled="busy || !execution.actions_has_more" @click="$emit('page', execution.actions_offset + 50)">Next activity</button></div>
    <p class="muted">Times are shown in your browser's timezone. Timeout estimates do not confirm task completion.</p>
  </section>
</template>

<style scoped>
.execution-progress{border:1px solid #078ed0;border-radius:.7rem;padding:1.2rem;background:#101d28;min-width:0}.execution-progress header,.task-title{display:flex;justify-content:space-between;gap:1rem;align-items:start;flex-wrap:wrap}h2{margin:0}h3{margin-top:1.4rem}.mode{color:#9bdcff;font-size:.85rem;font-weight:700}.task{padding:1rem;border:1px solid #304b60;border-radius:.5rem;margin:.7rem 0;overflow-wrap:anywhere}.muted{color:#aebbc7;font-size:.8rem;line-height:1.5}.warning{color:#f1ca84;line-height:1.6}.stop{border-color:#ae6d6d;color:#ffb5b5}.copy{background:transparent;color:#8bd4fb;border:0;text-decoration:underline;cursor:pointer}.pagination{justify-content:space-between}code{overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;background:#0b151c;padding:.7rem}summary{cursor:pointer;color:#9bdcff}button:focus-visible,summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}
</style>
