<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { listRemediations } from "../services/api";
import type { RemediationListItem } from "../types/api";
const items = ref<RemediationListItem[]>([]);
const search = ref(""), status = ref(""), error = ref("");
const busy = ref(false), offset = ref(0), nextOffset = ref<number | null>(null);
const filters = ref({ q: "", status: "" });
let controller: AbortController | undefined;
let generation = 0;
const statuses: Record<string, string> = { QUEUED: "Queued", PLANNING: "Planning", READY_FOR_REVIEW: "Ready for review", NEEDS_INPUT: "Needs input", FAILED: "Failed", INTERRUPTED: "Interrupted", CANCELLED: "Stopped by user" };
const date = (value: string) => new Date(value).toLocaleString();
async function load(next = 0) {
  controller?.abort(); controller = new AbortController();
  const current = ++generation;
  busy.value = true; error.value = "";
  try {
    const query = new URLSearchParams({ offset: String(next), limit: "50", ...filters.value });
    const result = await listRemediations(query, controller.signal);
    if (current !== generation) return;
    items.value = result.items; nextOffset.value = result.next_offset; offset.value = next;
  } catch (e) {
    if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e);
  } finally { if (current === generation) busy.value = false; }
}
function applyFilters() { filters.value = { q: search.value.trim(), status: status.value }; void load(0); }
function clearFilters() { search.value = ""; status.value = ""; applyFilters(); }
onMounted(() => void load());
onBeforeUnmount(() => { ++generation; controller?.abort(); });
</script>

<template>
  <section class="view remediation-list">
    <header class="view-header"><div><h1>List Remediation</h1><p>Review saved plans, paired rollback steps and planning activity.</p></div><RouterLink class="btn primary" to="/remediations/new">Create Remediation</RouterLink></header>
    <form class="card" @submit.prevent="applyFilters"><h2>Find remediation plans</h2><div class="form-grid">
      <label class="field">Search title or owner<input v-model="search" type="search" maxlength="200" placeholder="Search remediation plans…" /></label>
      <label class="field">Planning status<select v-model="status"><option value="">All statuses</option><option v-for="(label, value) in statuses" :key="value" :value="value">{{ label }}</option></select></label>
    </div><div class="actions filters-actions"><button class="btn primary" type="submit" :disabled="busy">Search</button><button class="btn" type="button" :disabled="busy" @click="clearFilters">Clear filters</button><button class="btn" type="button" :disabled="busy" @click="load(offset)">Refresh</button></div></form>
    <section class="card" :aria-busy="busy">
      <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="busy" class="muted" role="status">Loading plans…</p>
      <div v-if="!items.length && !busy && !error" class="empty"><h2>{{ filters.q || filters.status ? "No matching plans" : "No remediation plans yet" }}</h2><p>Select an investigation and a saved RCA result to create a plan.</p><RouterLink class="btn primary" to="/remediations/new">Create Remediation</RouterLink></div>
      <div v-if="items.length" class="table-wrap"><table><caption class="sr-only">Saved remediation plans</caption><thead><tr><th>Plan</th><th>Status</th><th>Owner</th><th>Revision</th><th>Updated</th><th>Action</th></tr></thead><tbody><tr v-for="item in items" :key="item.id"><td><RouterLink :to="`/remediations/${item.id}`">{{ item.title }}</RouterLink><small><RouterLink :to="`/rca/investigations/${item.investigation_id}`">View investigation</RouterLink></small></td><td><span class="pill" :class="{ ready: item.status === 'READY_FOR_REVIEW', attention: ['FAILED', 'INTERRUPTED', 'NEEDS_INPUT', 'CANCELLED'].includes(item.status) }">{{ statuses[item.status] || item.status }}</span></td><td>{{ item.userid }}</td><td>{{ item.revision_number }}</td><td>{{ date(item.updated_at) }}</td><td><RouterLink class="btn" :to="{ path: '/remediations/execute', query: { plan: item.id } }">Prepare / execute</RouterLink></td></tr></tbody></table></div>
      <div class="actions pagination"><button class="btn" :disabled="busy || offset === 0" @click="load(Math.max(0, offset - 50))">Previous</button><span class="muted">Page {{ Math.floor(offset / 50) + 1 }} · {{ items.length }} shown</span><button class="btn" :disabled="busy || nextOffset === null" @click="nextOffset !== null && load(nextOffset)">Next</button></div>
      <p class="muted timezone">Dates are shown in your browser's local timezone.</p>
    </section>
  </section>
</template>

<style scoped>
.remediation-list{max-width:1400px}.view-header{flex-wrap:wrap}.filters-actions{margin-top:1rem}.empty{text-align:center;padding:2rem;color:#b3c4cc}.empty p{margin-bottom:1.5rem}.pagination{justify-content:space-between;margin-top:1rem}.timezone{font-size:.8rem}small{display:block;margin-top:.4rem}.ready{background:#203e39;color:#8fe5ce}.attention{background:#493d29;color:#f1cc91}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@media(max-width:800px){.form-grid{grid-template-columns:1fr}}
</style>
