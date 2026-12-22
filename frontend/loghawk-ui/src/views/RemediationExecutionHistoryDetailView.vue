<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useRoute } from "vue-router";
import { getRemediationExecution } from "../services/api";
import RemediationExecutionProgress from "../components/RemediationExecutionProgress.vue";
import type { RemediationExecutionDetail } from "../types/api";

const route = useRoute();
const execution = ref<RemediationExecutionDetail | null>(null), busy = ref(false), error = ref(""), copied = ref("");
const checkedAt = ref(0), activityOffset = ref(0);
const executionId = computed(() => typeof route.params.executionId === "string" ? route.params.executionId : "");
const keys = ["q", "status", "mode", "operation", "plan_id", "created_from", "created_to", "offset"];
const filters = computed(() => Object.fromEntries(keys.filter(key => typeof route.query[key] === "string").map(key => [key, route.query[key] as string])));
const date = (timestamp: string | null) => timestamp ? new Date(timestamp).toLocaleString() : "Not recorded";
const active = (status: string) => ["QUEUED", "RUNNING"].includes(status);
let controller: AbortController | undefined, timer: number | undefined, generation = 0, failures = 0;
function cancel() { ++generation; controller?.abort(); window.clearTimeout(timer); }
async function load(offset = activityOffset.value) {
  cancel(); const current = generation, selected = executionId.value;
  controller = new AbortController(); const requestController = controller;
  const timeout = window.setTimeout(() => requestController.abort(), 20000);
  busy.value = true;
  if (execution.value?.id !== selected) { execution.value = null; error.value = ""; activityOffset.value = 0; }
  try {
    const result = await getRemediationExecution(selected, offset, requestController.signal);
    if (current !== generation || selected !== executionId.value) return;
    execution.value = result; activityOffset.value = offset; checkedAt.value = Date.now(); failures = 0; error.value = "";
    if (active(result.status)) timer = window.setTimeout(() => void load(), 3000);
  } catch (e) {
    if (current !== generation || selected !== executionId.value) return;
    error.value = requestController.signal.aborted ? "The status request timed out." : e instanceof Error ? e.message : String(e);
    failures += 1;
    if (execution.value && active(execution.value.status)) timer = window.setTimeout(() => void load(), Math.min(30000, 3000 * 2 ** Math.min(failures, 4)));
  } finally { window.clearTimeout(timeout); if (current === generation) busy.value = false; }
}
async function copy(value: string, label: string) {
  try { await navigator.clipboard.writeText(value); copied.value = label + " copied."; }
  catch { copied.value = "Clipboard unavailable. Select the displayed value to copy it."; }
}
watch(executionId, () => { failures = 0; copied.value = ""; void load(0); }, { immediate: true });
onBeforeUnmount(cancel);
</script>

<template>
  <section class="view history-detail">
    <header class="view-header"><div><h1>Remediation Execution Details</h1><p>Inspect the recorded execution and its saved task results.</p></div><RouterLink class="btn" :to="{ path: '/remediations/execution-history', query: filters }">← Back to Execution History</RouterLink></header>
    <section class="detail-shell">
      <p v-if="busy && !execution" role="status">Loading the saved execution…</p>
      <div v-if="!execution && error" class="error" role="alert"><p>{{ error }}</p><button class="btn" type="button" :disabled="busy" @click="load(0)">Retry loading</button></div>
      <template v-if="execution">
        <header class="record-header"><div><h2>{{ execution.plan_title || 'Saved remediation plan' }}</h2><p>Revision {{ execution.revision_number ?? 'not recorded' }} · Owner: {{ execution.userid }}</p><p>Created {{ date(execution.created_at) }}</p></div><div class="actions"><RouterLink class="btn" :to="{ path: '/remediations/' + execution.plan_id, query: { revision: execution.revision_id } }">View saved plan revision</RouterLink><RouterLink class="btn" :to="{ path: '/remediations/execute', query: { plan: execution.plan_id, revision: execution.revision_id, execution: execution.id } }">Open execution workspace</RouterLink></div></header>
        <p class="read-only">Read-only history. Operational controls are available in the execution workspace, subject to ownership and approval.</p>
        <dl class="identifiers">
          <div><dt>Execution ID</dt><dd><code>{{ execution.id }}</code><button class="link" type="button" @click="copy(execution.id, 'Execution ID')">Copy</button></dd></div>
          <div><dt>Plan revision ID</dt><dd><code>{{ execution.revision_id }}</code><button class="link" type="button" @click="copy(execution.revision_id, 'Revision ID')">Copy</button></dd></div>
          <div><dt>Recorded approval ID</dt><dd><code>{{ execution.approval_id }}</code><button class="link" type="button" @click="copy(execution.approval_id, 'Approval ID')">Copy</button></dd></div>
          <div><dt>Executed plan SHA-256</dt><dd><code>{{ execution.plan_sha256 }}</code><button class="link" type="button" @click="copy(execution.plan_sha256, 'Plan hash')">Copy</button></dd></div>
        </dl>
        <p class="muted">These identifiers link this execution to its exact saved revision and approval. Later approval changes do not erase this record. Each task's Run ID appears in Activity.</p>
        <p v-if="copied" class="muted" role="status">{{ copied }}</p>
        <RemediationExecutionProgress :execution="execution" :checked-at="checkedAt" :error="error" :busy="busy" read-only @refresh="load()" @page="load($event)" />
        <p class="muted">Activity shows this execution's saved actions. A later verification retry or rollback is a separate execution record.</p>
      </template>
    </section>
  </section>
</template>

<style scoped>
.history-detail{max-width:1400px}.detail-shell{border:2px solid #078ed0;border-radius:.8rem;padding:1.3rem;background:#111e28;display:grid;gap:1rem;min-width:0}.view-header,.record-header{display:flex;justify-content:space-between;align-items:start;gap:1rem;flex-wrap:wrap}.record-header h2{margin:0}.record-header p{margin:.6rem 0}.read-only{color:#a7dcff;background:#14324a;padding:.8rem;border-radius:.4rem;line-height:1.6}.identifiers{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:0}.identifiers>div{padding:.8rem;background:#132936;border:1px solid #304b60;border-radius:.4rem;min-width:0}dt{font-size:.8rem;color:#aebbc7;margin-bottom:.5rem}dd{margin:0;display:flex;align-items:start;gap:.6rem;flex-wrap:wrap}code{overflow-wrap:anywhere;min-width:0;font-size:.8rem}.link{background:none;border:0;color:#9bdcff;text-decoration:underline;cursor:pointer;font:inherit;font-size:.8rem}.muted{color:#aebbc7;font-size:.8rem;line-height:1.6}button:focus-visible,a:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@media(max-width:800px){.identifiers{grid-template-columns:1fr}.detail-shell{padding:.85rem}}
</style>
