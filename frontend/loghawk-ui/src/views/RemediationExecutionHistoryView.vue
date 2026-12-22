<script setup lang="ts">
import { computed, onBeforeUnmount, reactive, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { listRemediationExecutions } from "../services/api";
import type { RemediationExecutionHistoryItem } from "../types/api";

const route = useRoute(), router = useRouter();
const items = ref<RemediationExecutionHistoryItem[]>([]), busy = ref(false), error = ref("");
const nextOffset = ref<number | null>(null), checkedAt = ref(""), loadedQuery = ref("");
const fields = reactive({ q: "", status: "", mode: "", operation: "", from: "", before: "" });
const statuses: Record<string, string> = {
  QUEUED: "Queued", RUNNING: "Running", COMPLETED: "Completed", PREVIEW_COMPLETED: "Dry run completed",
  ROLLED_BACK: "Rollback completed", PAUSED: "Paused", UNKNOWN: "Outcome unknown", STOPPED: "Stopped", INTERRUPTED: "Interrupted"
};
const keys = ["q", "status", "mode", "operation", "plan_id", "created_from", "created_to", "offset"];
const timezone = Intl.DateTimeFormat().resolvedOptions().timeZone || "browser local timezone";
const value = (key: string) => typeof route.query[key] === "string" ? route.query[key] as string : "";
const offset = computed(() => /^\d+$/.test(value("offset")) && Number.isSafeInteger(Number(value("offset"))) ? Number(value("offset")) : 0);
const scopedPlan = computed(() => value("plan_id"));
const savedFilters = computed(() => Object.fromEntries(keys.filter(key => value(key)).map(key => [key, value(key)])));
const date = (timestamp: string | null) => timestamp ? new Date(timestamp).toLocaleString() : "Not started";
const operation = (item: RemediationExecutionHistoryItem) => item.operation === "verify" ? "Verification retry" : item.operation === "rollback" ? "Rollback" : item.mode === "dry_run" ? "Preview steps" : "Execute steps";
const duration = (item: RemediationExecutionHistoryItem) => {
  if (!item.started_at) return "Not started";
  if (!item.completed_at) return "Awaiting saved completion";
  const seconds = Math.max(0, Math.floor((Date.parse(item.completed_at) - Date.parse(item.started_at)) / 1000));
  return seconds >= 3600 ? Math.floor(seconds / 3600) + "h " + Math.floor(seconds % 3600 / 60) + "m" : Math.floor(seconds / 60) + "m " + seconds % 60 + "s";
};
let generation = 0, controller: AbortController | undefined;
function localTime(timestamp: string) {
  if (!timestamp) return "";
  const parsed = new Date(timestamp); if (!Number.isFinite(parsed.getTime())) return "";
  const pad = (number: number) => String(number).padStart(2, "0");
  return parsed.getFullYear() + "-" + pad(parsed.getMonth() + 1) + "-" + pad(parsed.getDate()) + "T" + pad(parsed.getHours()) + ":" + pad(parsed.getMinutes()) + ":" + pad(parsed.getSeconds());
}
function restoreFields() {
  fields.q = value("q"); fields.status = value("status"); fields.mode = value("mode"); fields.operation = value("operation");
  fields.from = localTime(value("created_from")); fields.before = localTime(value("created_to"));
}
async function load() {
  controller?.abort(); controller = new AbortController();
  const current = ++generation, requestController = controller;
  const timeout = window.setTimeout(() => requestController.abort(), 20000);
  const params = new URLSearchParams({ ...savedFilters.value, offset: String(offset.value), limit: "50" });
  const selectedQuery = params.toString();
  if (loadedQuery.value !== selectedQuery) { items.value = []; nextOffset.value = null; checkedAt.value = ""; }
  busy.value = true; error.value = "";
  try {
    const result = await listRemediationExecutions(params, requestController.signal);
    if (current !== generation) return;
    items.value = result.items; nextOffset.value = result.next_offset; checkedAt.value = result.server_time; loadedQuery.value = selectedQuery;
  } catch (e) {
    if (current === generation) error.value = requestController.signal.aborted ? "The history request timed out. Refresh to try again." : e instanceof Error ? e.message : String(e);
  } finally { window.clearTimeout(timeout); if (current === generation) busy.value = false; }
}
async function applyFilters() {
  error.value = "";
  const query: Record<string, string> = {};
  for (const key of ["q", "status", "mode", "operation"] as const) if (fields[key].trim()) query[key] = fields[key].trim();
  if (scopedPlan.value) query.plan_id = scopedPlan.value;
  for (const [key, input] of [["created_from", fields.from], ["created_to", fields.before]]) {
    if (!input) continue;
    const parsed = new Date(input);
    if (!Number.isFinite(parsed.getTime())) { error.value = "Enter a valid date and time."; return; }
    query[key!] = parsed.toISOString();
  }
  if (query.created_from && query.created_to && Date.parse(query.created_from) >= Date.parse(query.created_to)) { error.value = "Created before must be later than Created from."; return; }
  if (JSON.stringify(query) === JSON.stringify(savedFilters.value)) await load();
  else await router.push({ path: "/remediations/execution-history", query });
}
async function page(next: number) {
  await router.push({ path: "/remediations/execution-history", query: { ...savedFilters.value, offset: String(next) } });
}
async function clearFilters() {
  if (!Object.keys(savedFilters.value).length) { restoreFields(); await load(); }
  else await router.push("/remediations/execution-history");
}
function onlyPlan(plan: string) { return { path: "/remediations/execution-history", query: { ...savedFilters.value, plan_id: plan, offset: "0" } }; }
async function removePlanFilter() {
  const query = { ...savedFilters.value }; delete query.plan_id; delete query.offset;
  await router.push({ path: "/remediations/execution-history", query });
}
watch(() => route.fullPath, () => { restoreFields(); void load(); }, { immediate: true });
onBeforeUnmount(() => { ++generation; controller?.abort(); });
</script>

<template>
  <section class="view history-view">
    <header class="view-header"><div><h1>Remediation Execution History</h1><p>Review saved previews, changes, verification retries and rollbacks.</p></div><div class="actions"><RouterLink class="btn" to="/remediations">List Remediation</RouterLink><RouterLink class="btn" to="/remediations/execute">Execute Remediation</RouterLink></div></header>
    <section class="history-shell">
      <form @submit.prevent="applyFilters">
        <label class="field search">Search plan, owner, Execution ID or Task Run ID<input v-model="fields.q" type="search" maxlength="200" placeholder="Find an execution or task run…" /></label>
        <div class="filters">
          <label class="field">Status<select v-model="fields.status"><option value="">All statuses</option><option v-for="(label, key) in statuses" :key="key" :value="key">{{ label }}</option></select></label>
          <label class="field">Mode<select v-model="fields.mode"><option value="">All modes</option><option value="dry_run">Dry run — preview only</option><option value="execute">Execute</option></select></label>
          <label class="field">Operation<select v-model="fields.operation"><option value="">All operations</option><option value="execute">Run steps</option><option value="verify">Verification retry</option><option value="rollback">Rollback</option></select></label>
          <label class="field">Created from (included)<input v-model="fields.from" type="datetime-local" step="1" /></label>
          <label class="field">Created before (excluded)<input v-model="fields.before" type="datetime-local" step="1" /></label>
        </div>
        <p class="muted">Date inputs and displayed times use your browser's timezone: <strong>{{ timezone }}</strong>. Filters are sent to the server in UTC.</p>
        <p v-if="scopedPlan" class="plan-filter">Filtered to plan <code>{{ scopedPlan }}</code> <button class="link" type="button" @click="removePlanFilter">Remove plan filter</button></p>
        <div class="actions"><button class="btn primary" type="submit" :disabled="busy">Search</button><button class="btn" type="button" :disabled="busy" @click="clearFilters">Clear filters</button><button class="btn" type="button" :disabled="busy" @click="load">Refresh saved records</button></div>
      </form>
      <section :aria-busy="busy" class="results">
        <p v-if="busy" role="status">Loading saved executions…</p>
        <p v-if="error" class="error" role="alert">{{ error }} <span v-if="items.length">Previously loaded records remain visible.</span></p>
        <p v-if="checkedAt" class="muted">Last refreshed {{ date(checkedAt) }} · Results follow your access permissions.</p>
        <div v-if="!busy && !error && !items.length" class="empty"><h2>No matching executions</h2><p>Only submitted executions appear here. Creating or approving a plan does not execute it.</p><RouterLink class="btn" to="/remediations/execute">Open execution workspace</RouterLink></div>
        <div v-if="items.length" class="table-wrap"><table>
          <caption class="sr-only">Saved remediation executions</caption>
          <thead><tr><th>Plan / revision</th><th>Owner</th><th>Mode / operation</th><th>Status</th><th>Created / elapsed</th><th>Details</th></tr></thead>
          <tbody><tr v-for="item in items" :key="item.id">
            <td><RouterLink :to="{ path: '/remediations/' + item.plan_id, query: { revision: item.revision_id } }">{{ item.plan_title }}</RouterLink><small>Revision {{ item.revision_number }} · {{ item.step_ids.join(', ') }}</small><RouterLink class="plan-only" :to="onlyPlan(item.plan_id)">Only this plan</RouterLink></td>
            <td>{{ item.userid }}</td>
            <td><span class="pill" :class="{ preview: item.mode === 'dry_run' }">{{ item.mode === 'dry_run' ? 'Dry run' : 'Execute' }}</span><small>{{ operation(item) }}</small></td>
            <td><span class="pill" :class="{ attention: ['UNKNOWN','PAUSED','STOPPED','INTERRUPTED'].includes(item.status), active: ['QUEUED','RUNNING'].includes(item.status), complete: ['COMPLETED','PREVIEW_COMPLETED'].includes(item.status) }">{{ statuses[item.status] || item.status }}</span><small v-if="item.stop_requested && ['QUEUED','RUNNING'].includes(item.status)">Stop requested</small><small v-if="item.status === 'COMPLETED'">{{ item.stop_reason }}</small><small v-if="item.status === 'PREVIEW_COMPLETED'">No changes applied</small><small v-if="item.status === 'UNKNOWN'" class="warning">Inspect the saved outcome and target.</small></td>
            <td>{{ date(item.created_at) }}<small>{{ duration(item) }}</small></td>
            <td><RouterLink class="btn" :to="{ path: '/remediations/execution-history/' + item.id, query: savedFilters }">View details</RouterLink><small class="execution-id">Execution {{ item.id }}</small></td>
          </tr></tbody>
        </table></div>
        <div class="actions pagination"><button class="btn" type="button" :disabled="busy || offset === 0" @click="page(Math.max(0, offset - 50))">Previous</button><span class="muted">Page {{ Math.floor(offset / 50) + 1 }} · {{ items.length }} shown</span><button class="btn" type="button" :disabled="busy || nextOffset === null" @click="page(nextOffset!)">Next</button></div>
        <p class="muted">Dry run completion means a preview finished. Completed execution means the selected actions and any requested verification finished. When verification was not requested, completion does not establish recovery. It is not continuous health monitoring.</p>
      </section>
    </section>
  </section>
</template>

<style scoped>
.history-view{max-width:1500px}.history-shell{border:2px solid #078ed0;border-radius:.8rem;padding:1.3rem;background:#111e28;min-width:0}.view-header{flex-wrap:wrap}.filters{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:.8rem 0}.field{min-width:0}.search{max-width:850px}.muted{color:#aebbc7;font-size:.8rem;line-height:1.6}.results{border-top:1px solid #365267;margin-top:1.2rem;padding-top:.8rem}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:left}th,td{border-bottom:1px solid #304b60;padding:.9rem .6rem;vertical-align:top}th{font-size:.8rem;color:#b5ccdc}td{min-width:100px;font-size:.9rem}td:first-child{min-width:200px}small{display:block;margin-top:.45rem;font-size:.75rem;color:#aebbc7;line-height:1.5}.execution-id{max-width:220px;overflow-wrap:anywhere}.plan-only{display:inline-block;font-size:.75rem;margin-top:.5rem}.pill{white-space:nowrap}.preview{background:#19394e;color:#b6e1ff}.attention{background:#493d29;color:#f1cc91}.active{background:#173f5c;color:#b6e1ff}.complete{background:#203e39;color:#8fe5ce}.warning{color:#f1ca84}.pagination{justify-content:space-between;margin-top:1rem}.empty{text-align:center;padding:2rem 1rem;color:#b3c4cc}.plan-filter{padding:.6rem;background:#173b50;border-radius:.4rem;font-size:.85rem;overflow-wrap:anywhere}.link{background:none;border:0;color:#9bdcff;text-decoration:underline;font:inherit;cursor:pointer}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}button:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@media(max-width:950px){.filters{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:650px){.filters{grid-template-columns:1fr}.history-shell{padding:.85rem}.pagination{flex-wrap:wrap}}
</style>
