<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { deletePromptSet, getPromptSetCatalog, listPromptSets } from "../services/api";
import type { PromptSetListing, PromptSetSummary } from "../types/api";
import ConfirmDialog from "../components/ConfirmDialog.vue";
const results = ref<PromptSetListing | null>(null);
const query = ref(""); const offset = ref(0); const loading = ref(false); const error = ref("");
const canCreate = ref(false); const deleting = ref(false); const target = ref<PromptSetSummary | null>(null);
let controller: AbortController | undefined; let generation = 0;
async function load() {
  controller?.abort(); controller = new AbortController(); const current = ++generation;
  loading.value = true; error.value = "";
  try {
    const [listing, catalog] = await Promise.all([listPromptSets(query.value, offset.value, controller.signal), getPromptSetCatalog(controller.signal)]);
    if (current !== generation) return;
    results.value = listing; canCreate.value = catalog.permissions.can_create;
  } catch (e) { if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === generation) loading.value = false; }
}
function search() { offset.value = 0; void load(); }
function page(delta: number) { offset.value = Math.max(0, offset.value + delta * 24); void load(); }
async function remove() {
  if (!target.value || deleting.value) return;
  deleting.value = true;
  try { await deletePromptSet(target.value.id); target.value = null; if (results.value?.items.length === 1 && offset.value) offset.value -= 24; await load(); }
  catch (e) { error.value = e instanceof Error ? e.message : String(e); target.value = null; }
  finally { deleting.value = false; }
}
const date = (value: string | null) => value ? new Date(value).toLocaleString() : "Packaged with LogHawk";
onMounted(() => void load()); onBeforeUnmount(() => { ++generation; controller?.abort(); });
</script>
<template>
  <section class="view">
    <header class="view-header"><div><h1>Prompt Sets</h1><p>Explore the instructions that guide investigation, evidence analysis and remediation planning.</p></div><RouterLink v-if="canCreate" class="btn primary" to="/prompt-sets/new">Create Prompt Set</RouterLink></header>
    <form class="card actions" @submit.prevent="search"><label class="field search">Search by name, description or owner<input v-model="query" maxlength="200" placeholder="Find a prompt set…" /></label><button class="btn" :disabled="loading">Search</button><button class="btn" type="button" :disabled="loading" @click="load">Refresh</button></form>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="loading" role="status">Loading prompt sets…</p>
    <template v-if="results && !loading">
      <p class="muted">{{ results.total }} prompt set{{ results.total === 1 ? '' : 's' }} · Built-in content is read-only; clone it to make it your own.</p>
      <div class="set-grid"><article v-for="set in results.items" :key="set.id" class="card set-card" :class="{ builtin: set.builtin }">
        <div class="actions"><span class="pill">{{ set.builtin ? 'Built-in · Read-only' : 'Custom' }}</span><span class="pill" :class="{ ready: set.revision?.status === 'READY' }">{{ set.revision?.status ?? 'No revision' }}</span></div>
        <h2>{{ set.name }}</h2><p class="description">{{ set.description || 'No description provided.' }}</p>
        <p class="muted">{{ set.userid }} · Revision {{ set.revision?.number ?? '—' }}<br />{{ date(set.updated_at) }}</p>
        <p v-if="set.revision?.status === 'DRAFT' && set.ready_revision_id" class="muted">An earlier ready revision is retained.</p>
        <div class="actions card-actions"><RouterLink class="btn" :to="'/prompt-sets/' + set.id">{{ set.permissions.can_edit ? 'View / Edit' : 'View' }}</RouterLink><RouterLink v-if="set.permissions.can_clone" class="btn" :to="{ path: '/prompt-sets/new', query: { source: set.id, revision: set.head_revision_id } }">Clone</RouterLink><button v-if="set.permissions.can_delete" class="btn delete" :disabled="deleting" @click="target = set">Delete</button></div>
      </article></div>
      <p v-if="!results.items.length" class="card muted">No prompt sets match your search.</p>
      <nav class="actions" aria-label="Prompt-set pages"><button class="btn" :disabled="offset === 0" @click="page(-1)">Previous</button><span>{{ results.total ? offset + 1 : 0 }}–{{ Math.min(offset + results.items.length, results.total) }} of {{ results.total }}</span><button class="btn" :disabled="offset + results.items.length >= results.total" @click="page(1)">Next</button></nav>
    </template>
    <ConfirmDialog v-if="target" title="Delete this prompt set?" :message="'Delete ' + target.name + '? Its saved revisions and history will be retained.'" :confirm-label="deleting ? 'Deleting…' : 'Delete Prompt Set'" cancel-label="Keep Prompt Set" @confirm="remove" @cancel="!deleting && (target = null)" />
  </section>
</template>
<style scoped>
.search{flex:1;min-width:15rem}.set-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr));gap:1rem}.set-card{display:flex;flex-direction:column;gap:.65rem;min-width:0}.set-card h2{margin:.2rem 0;font-size:1.15rem;overflow-wrap:anywhere}.set-card p{margin:0;line-height:1.6}.description{white-space:pre-wrap;overflow-wrap:anywhere}.builtin{border-top:3px solid #6bd7bb}.ready{color:#8fe5ce;background:#1d3a36}.card-actions{margin-top:auto;padding-top:.5rem}.delete{color:#ffb4b4}
</style>
