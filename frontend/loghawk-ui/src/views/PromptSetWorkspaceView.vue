<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from "vue-router";
import { ApiError, createPromptSet, getPromptSet, getPromptSetCatalog, listPromptSets, savePromptSetRevision, validatePromptSet } from "../services/api";
import type { PromptSetDetail, PromptSetListing, PromptValidation } from "../types/api";
import ConfirmDialog from "../components/ConfirmDialog.vue";
const route = useRoute(); const router = useRouter();
const creating = computed(() => route.path === "/prompt-sets/new");
const data = ref<PromptSetDetail | null>(null); const loading = ref(false); const busy = ref(false);
const error = ref(""); const notice = ref(""); const canCreate = ref(false);
const name = ref(""); const description = ref(""); const prompts = ref<Record<string, string>>({});
const validation = ref<PromptValidation | null>(null); const selected = ref(""); const filter = ref("");
const tab = ref<"workspace" | "history">("workspace"); const compare = ref(false);
const comparison = ref<PromptSetDetail | null>(null); const comparisonBusy = ref(false);
const sourceQuery = ref(""); const sources = ref<PromptSetListing | null>(null); const sourceOffset = ref(0); const sourceBusy = ref(false);
const baseline = ref(""); let controller: AbortController | undefined; let generation = 0;
let sourceController: AbortController | undefined; let sourceGeneration = 0;
let comparisonController: AbortController | undefined; let comparisonGeneration = 0;
const snapshot = () => JSON.stringify({ name: name.value, description: description.value, prompts: prompts.value });
const dirty = computed(() => !!data.value && snapshot() !== baseline.value);
const historical = computed(() => !!data.value && data.value.revision.id !== data.value.head_revision_id);
const editable = computed(() => !!data.value && !creating.value && !historical.value && data.value.permissions.can_edit && !data.value.deleted_at);
const entry = computed(() => data.value?.catalog.prompts.find(item => item.path === selected.value));
const bytes = (text: string) => new TextEncoder().encode(text).length;
const totalBytes = computed(() => Object.values(prompts.value).reduce((sum, text) => sum + bytes(text), 0));
const oversized = computed(() => !!data.value && (totalBytes.value > data.value.limits.max_collection_bytes || Object.values(prompts.value).some(text => bytes(text) > data.value!.limits.max_prompt_bytes)));
const groups = computed(() => [
  { id: "collector_tools", title: "Collector tools", description: "Tool use, recovery and execution guidance" },
  { id: "investigation", title: "Investigation", description: "Evidence, correlation and conclusions" },
  { id: "remediation", title: "Remediation", description: "Planning and validated action proposals" },
].map(group => ({ ...group, entries: (data.value?.catalog.prompts ?? []).filter(item => item.stage === group.id && (item.title + " " + item.path + " " + item.purpose).toLowerCase().includes(filter.value.toLowerCase())) })));
const selectedIssues = computed(() => validation.value?.errors.filter(item => item.path === selected.value) ?? []);
const changed = (path: string) => prompts.value[path] !== data.value?.revision.prompts[path];
const comparisonText = computed(() => (comparison.value ?? data.value)?.revision.prompts[selected.value] ?? "");
const date = (value: string | null) => value ? new Date(value).toLocaleString() : "Packaged with LogHawk";
function adopt(value: PromptSetDetail) {
  data.value = value; description.value = creating.value ? "" : value.description;
  name.value = creating.value ? "" : value.name; prompts.value = { ...value.revision.prompts };
  validation.value = value.revision.validation; comparison.value = null; compare.value = false;
  if (!value.catalog.prompts.some(item => item.path === selected.value)) selected.value = value.catalog.prompts[0]?.path ?? "";
  baseline.value = snapshot();
}
async function load() {
  controller?.abort(); controller = new AbortController(); const current = ++generation;
  loading.value = true; error.value = ""; notice.value = ""; data.value = null;
  comparisonController?.abort(); ++comparisonGeneration; comparisonBusy.value = false;
  sourceController?.abort(); ++sourceGeneration; sourceBusy.value = false;
  try {
    const catalog = await getPromptSetCatalog(controller.signal);
    const id = creating.value ? (typeof route.query.source === "string" ? route.query.source : "promptsetbuiltin") : String(route.params.id);
    const revision = typeof route.query.revision === "string" ? route.query.revision : undefined;
    const value = await getPromptSet(id, revision, controller.signal);
    if (current !== generation) return;
    canCreate.value = catalog.permissions.can_create; adopt(value);
    if (creating.value && !canCreate.value) error.value = "Administrator or Power User role required to create prompt sets.";
  } catch (e) { if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === generation) loading.value = false; }
}
async function findSources(reset = false) {
  if (reset) sourceOffset.value = 0;
  sourceController?.abort(); sourceController = new AbortController(); const current = ++sourceGeneration;
  sourceBusy.value = true; error.value = "";
  try { const value = await listPromptSets(sourceQuery.value, sourceOffset.value, sourceController.signal); if (current === sourceGeneration) sources.value = value; }
  catch (e) { if (current === sourceGeneration && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === sourceGeneration) sourceBusy.value = false; }
}
function sourcePage(delta: number) { sourceOffset.value = Math.max(0, sourceOffset.value + delta * 24); void findSources(); }
function updateText(event: Event) {
  prompts.value = { ...prompts.value, [selected.value]: (event.target as HTMLTextAreaElement).value };
  validation.value = null; notice.value = "";
}
async function validate() {
  busy.value = true; error.value = ""; notice.value = "";
  try { validation.value = await validatePromptSet({ ...prompts.value }); notice.value = validation.value.status === "READY" ? "All prompts pass format validation. Their meaning still needs author review." : "Draft: review the listed prompt issues."; }
  catch (e) { error.value = e instanceof Error ? e.message : String(e); }
  finally { busy.value = false; }
}
async function save() {
  if (!data.value || busy.value || oversized.value || (creating.value && !name.value.trim())) return;
  busy.value = true; error.value = ""; notice.value = "";
  try {
    const value = creating.value
      ? await createPromptSet({ name: name.value.trim(), description: description.value, source_set_id: data.value.id, source_revision_id: data.value.revision.id })
      : await savePromptSetRevision(data.value.id, { base_revision_id: data.value.revision.id, prompts: { ...prompts.value }, description: description.value });
    if (creating.value) { baseline.value = snapshot(); busy.value = false; await router.replace('/prompt-sets/' + value.id); }
    else { adopt(value); notice.value = 'Revision ' + value.revision.number + ' saved as ' + value.revision.status + '.'; }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e);
    if (e instanceof ApiError && e.status === 409) error.value += " Your edits are retained. Compare with the latest saved revision before reapplying them; reload only when ready to discard local edits.";
  } finally { busy.value = false; }
}
async function compareRevision(id?: string) {
  if (!data.value) return;
  comparisonController?.abort(); comparisonController = new AbortController(); const current = ++comparisonGeneration;
  comparisonBusy.value = true; error.value = "";
  try { const value = await getPromptSet(data.value.id, id, comparisonController.signal); if (current === comparisonGeneration) { comparison.value = value; compare.value = true; tab.value = "workspace"; } }
  catch (e) { if (current === comparisonGeneration && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === comparisonGeneration) comparisonBusy.value = false; }
}
const leaveDialog = ref(false); let resolveLeave: ((value: boolean) => void) | undefined;
function allowNavigation() {
  if (busy.value) return false;
  if (!dirty.value) return true;
  if (resolveLeave) return false;
  leaveDialog.value = true; return new Promise<boolean>(resolve => { resolveLeave = resolve; });
}
function finishLeave(value: boolean) { leaveDialog.value = false; resolveLeave?.(value); resolveLeave = undefined; }
onBeforeRouteLeave(allowNavigation); onBeforeRouteUpdate(allowNavigation);
function beforeUnload(event: BeforeUnloadEvent) { if (dirty.value || busy.value) { event.preventDefault(); event.returnValue = ""; } }
onMounted(() => { window.addEventListener("beforeunload", beforeUnload); void load(); });
watch(() => route.fullPath, () => { tab.value = "workspace"; sources.value = null; void load(); });
onBeforeUnmount(() => { ++generation; ++sourceGeneration; ++comparisonGeneration; controller?.abort(); sourceController?.abort(); comparisonController?.abort(); window.removeEventListener("beforeunload", beforeUnload); resolveLeave?.(false); });
</script>
<template>
  <section class="view workspace-view">
    <RouterLink to="/prompt-sets">← List Prompt Sets</RouterLink>
    <header class="view-header"><div><h1>{{ creating ? 'Create Prompt Set' : data?.name ?? 'Prompt Set' }}</h1><p>{{ creating ? 'Start with a complete set, then tailor its prompts in the workspace.' : 'Browse instructions by stage, compare content and preserve every saved revision.' }}</p></div>
      <div v-if="data && !creating" class="actions"><RouterLink v-if="data.permissions.can_clone" class="btn" :to="{ path: '/prompt-sets/new', query: { source: data.id, revision: data.revision.id } }">Clone</RouterLink><button v-if="editable" class="btn primary" :disabled="busy || !dirty || oversized" @click="save">{{ busy ? 'Working…' : 'Save revision' }}</button></div>
    </header>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="notice" role="status" class="success">{{ notice }}</p><p v-if="loading" role="status">Loading prompt workspace…</p>
    <template v-if="data && !loading">
      <section v-if="creating" class="card">
        <div class="form-grid"><label class="field">Prompt-set name<input v-model="name" maxlength="80" required :disabled="busy || !canCreate" placeholder="For example: Production RCA" /></label><label class="field">Description<input v-model="description" maxlength="2000" :disabled="busy || !canCreate" placeholder="When should your team use this set?" /></label></div>
        <p>Starting point: <strong>{{ data.name }}</strong> · Revision {{ data.revision.number }} · <span class="pill">{{ data.revision.status }}</span></p>
        <details><summary>Choose a different starting point</summary><form class="actions source-search" @submit.prevent="findSources(true)"><label class="field">Search prompt sets<input v-model="sourceQuery" maxlength="200" :disabled="busy" placeholder="Name or owner…" /></label><button class="btn" :disabled="sourceBusy || busy">Search</button></form>
          <p v-if="sourceBusy" role="status">Finding prompt sets…</p>
          <div v-if="sources" class="source-options"><RouterLink v-for="source in sources.items" :key="source.id" :to="{ path: '/prompt-sets/new', query: { source: source.id, revision: source.head_revision_id } }" class="source-choice" :class="{ chosen: source.id === data.id }"><strong>{{ source.name }}</strong><span>{{ source.userid }} · Revision {{ source.revision?.number }} · {{ source.revision?.status }}</span></RouterLink><p v-if="!sources.items.length">No matching prompt sets.</p><div class="actions"><button type="button" class="btn" :disabled="sourceBusy || busy || sourceOffset === 0" @click="sourcePage(-1)">Previous</button><span>{{ sources.total }} matching sets</span><button type="button" class="btn" :disabled="sourceBusy || busy || sourceOffset + sources.items.length >= sources.total" @click="sourcePage(1)">Next</button></div></div>
        </details>
        <p class="muted">Creates a complete copy of this exact revision. Edit the individual prompts after creation.</p><button class="btn primary" :disabled="busy || !canCreate || !name.trim() || oversized" @click="save">{{ busy ? 'Creating…' : 'Create Prompt Set' }}</button>
      </section>
      <section v-else class="card metadata"><div class="actions"><span class="pill">{{ data.builtin ? 'Built-in · Read-only' : 'Custom' }}</span><span class="pill" :class="{ ready: data.revision.status === 'READY' }">{{ data.revision.status }}</span><strong>Revision {{ data.revision.number }}</strong><span class="muted">{{ data.userid }} · {{ date(data.revision.created_at) }}</span><span v-if="dirty" class="unsaved">Unsaved changes</span></div>
        <label class="field">Description<textarea v-model="description" rows="2" maxlength="2000" :readonly="!editable" :disabled="busy" /></label>
        <p v-if="data.builtin" class="muted">PromptSetBuiltin cannot be edited or deleted. Clone it to author your own set.</p><p v-else-if="historical" class="muted">Viewing an immutable historical revision. <RouterLink :to="'/prompt-sets/' + data.id">Open latest revision</RouterLink>.</p><p v-else-if="!editable" class="muted">View only. Administrators can edit custom sets; Power Users can edit their own sets.</p>
      </section>
      <nav class="actions tabs" aria-label="Prompt-set sections"><button class="btn" :aria-pressed="tab === 'workspace'" @click="tab = 'workspace'">Prompt Workspace</button><button v-if="!creating" class="btn" :aria-pressed="tab === 'history'" @click="tab = 'history'">Revision History</button></nav>
      <template v-if="tab === 'workspace'">
        <div class="actions budget"><span>{{ totalBytes.toLocaleString() }} / {{ data.limits.max_collection_bytes.toLocaleString() }} collection bytes</span><span class="muted">UTF-8 text size; separate from model tokens.</span><button v-if="editable" class="btn" :disabled="busy || oversized" @click="validate">Validate prompts</button></div>
        <p v-if="oversized" class="error" role="alert">Content exceeds an authoring byte limit. Reduce the prompt or collection size before saving.</p>
        <p v-if="editable" class="muted">Save revision preserves a new version. Complete content and valid markers produce Ready; missing content or markers produce Draft.</p>
        <details v-if="validation?.errors.length" class="card issues"><summary>{{ validation.errors.length }} validation issue(s) · Draft</summary><button v-for="(issue, i) in validation.errors" :key="i" class="issue-link" @click="selected = issue.path">{{ issue.path }} — {{ issue.message }}</button></details>
        <div class="prompt-workspace">
          <aside class="card prompt-browser"><label class="field">Find a prompt<input v-model="filter" placeholder="Title, purpose or file path…" /></label>
            <section v-for="group in groups" :key="group.id" class="prompt-group"><h2>{{ group.title }} <span class="pill">{{ group.entries.length }}</span></h2><p class="muted">{{ group.description }}</p><button v-for="item in group.entries" :key="item.path" class="prompt-choice" :class="{ selected: selected === item.path }" :aria-pressed="selected === item.path" @click="selected = item.path"><strong>{{ item.title }}<span v-if="changed(item.path)" class="unsaved"> ●</span></strong><small>{{ item.path.split('/').pop() }}</small><small v-if="!(item.path in prompts)" class="error">Missing · select to add content</small><small v-else-if="validation?.errors.some(issue => issue.path === item.path)" class="error">Needs attention</small></button></section>
            <p v-if="groups.every(group => !group.entries.length)" class="muted">No prompts match your search.</p>
          </aside>
          <section v-if="entry" class="card prompt-editor"><header><h2>{{ entry.title }}</h2><code class="path">{{ entry.path }}</code><p class="muted">{{ entry.purpose }}</p></header>
            <details class="guidance" open><summary>Usage and format guidance</summary><p>{{ entry.usage }}</p><p v-if="entry.required_markers.length">Keep each marker exactly once, in this order: <code v-for="marker in entry.required_markers" :key="marker">{{ marker }} </code></p><p v-else class="muted">No section markers required. Preserve instructions appropriate to this prompt’s role.</p></details>
            <div class="actions"><button class="btn" :aria-pressed="!compare" @click="compare = false">Content</button><button class="btn" :aria-pressed="compare" @click="compare = true">Compare changes</button><button v-if="!creating && !data.builtin" class="btn" :disabled="comparisonBusy" @click="compareRevision()">Compare with latest</button><span class="muted">{{ bytes(prompts[selected] ?? '').toLocaleString() }} / {{ data.limits.max_prompt_bytes.toLocaleString() }} bytes</span></div>
            <p v-for="issue in selectedIssues" :key="issue.message" class="error">{{ issue.message }}</p>
            <div v-if="compare" class="comparison"><section><h3>Saved revision {{ (comparison ?? data).revision.number }}</h3><pre>{{ comparisonText || '(No content)' }}</pre></section><section><h3>{{ dirty ? 'Working copy' : 'Viewed content' }} {{ comparisonText === (prompts[selected] ?? '') ? '· Identical' : '· Different' }}</h3><pre>{{ prompts[selected] || '(No content)' }}</pre></section></div>
            <label v-else class="editor-label">{{ editable ? 'Prompt content' : 'Saved prompt content' }}<textarea :value="prompts[selected] ?? ''" :readonly="!editable" :disabled="busy" spellcheck="false" rows="24" @input="updateText" /></label>
            <p class="muted">Prompt slots follow the LogHawk catalog. Custom filenames cannot introduce new application behavior.</p>
          </section>
        </div>
      </template>
      <section v-else class="card history"><h2>Immutable revisions</h2><p class="muted">View an earlier revision or compare it with the content currently loaded. Old revisions remain read-only.</p><p v-if="data.omitted_revision_count" class="muted">Showing the latest {{ data.revisions.length }} of {{ data.revision_count }} revisions.</p>
        <article v-for="revision in data.revisions" :key="revision.id" class="revision"><div><strong>Revision {{ revision.number }}</strong> <span class="pill">{{ revision.status }}</span><p class="muted">{{ revision.created_by }} · {{ date(revision.created_at) }}</p><details><summary>Content fingerprint</summary><code class="path">{{ revision.content_sha256 }}</code></details></div><div class="actions"><RouterLink class="btn" :to="{ path: '/prompt-sets/' + data.id, query: revision.id === data.head_revision_id ? {} : { revision: revision.id } }">View</RouterLink><button class="btn" :disabled="comparisonBusy" @click="compareRevision(revision.id)">Compare</button></div></article>
        <details v-if="data.cloned_from_set_id"><summary>Starting-point revision</summary><RouterLink :to="{ path: '/prompt-sets/' + data.cloned_from_set_id, query: { revision: data.cloned_from_revision_id ?? undefined } }">View the source revision used when creating this set</RouterLink></details>
        <details v-if="data.events?.length" class="audit"><summary>Authoring activity · {{ data.events.length }} retained entries shown</summary><article v-for="event in data.events" :key="event.id" class="revision"><div>{{ event.action }} · {{ event.actor_userid }} · {{ date(event.created_at) }}<details><summary>Recorded details</summary><pre>{{ JSON.stringify(event.details, null, 2) }}</pre></details></div></article><p v-if="data.omitted_event_count">{{ data.omitted_event_count }} older events are not shown.</p></details>
      </section>
    </template>
    <ConfirmDialog v-if="leaveDialog" title="Discard unsaved changes?" message="Your changes have not been saved as a revision. Leave this workspace and discard them?" confirm-label="Discard and leave" cancel-label="Keep editing" @confirm="finishLeave(true)" @cancel="finishLeave(false)" />
  </section>
</template>
<style scoped>
.workspace-view{width:min(1450px,100%)}.view-header{flex-wrap:wrap}.metadata{display:grid;gap:.9rem}.metadata p{margin:0}.field textarea,.editor-label textarea{width:100%;color:#e8edf2;background:#101a23;border:1px solid #405665;border-radius:.45rem;padding:.8rem;resize:vertical;font:inherit}.tabs{border-bottom:1px solid #344553;padding-bottom:.65rem}.tabs [aria-pressed=true]{color:#8fe5ce;border-color:#6bd7bb;background:#1d3a36}.ready{color:#8fe5ce}.unsaved{color:#f3cb80}.budget{font-size:.85rem}.prompt-workspace{display:grid;grid-template-columns:minmax(210px,280px) minmax(0,1fr);gap:1rem;align-items:start}.prompt-browser{position:sticky;top:1rem;max-height:85vh;overflow:auto;padding:1rem}.prompt-group{margin-top:1.3rem}.prompt-group h2{margin:0;font-size:.9rem}.prompt-group>p{font-size:.76rem;margin:.4rem 0}.prompt-choice{display:grid;gap:.3rem;width:100%;padding:.65rem;margin:.4rem 0;text-align:left;background:#17232d;color:#e8edf2;border:1px solid #344553;border-radius:.4rem;cursor:pointer}.prompt-choice small{color:#aebbc7;overflow-wrap:anywhere}.prompt-choice.selected{background:#1d3a36;border-color:#6bd7bb}.prompt-editor{display:grid;gap:1rem;min-width:0}.prompt-editor h2{margin:0 0 .5rem}.path{display:block;overflow-wrap:anywhere;white-space:pre-wrap;color:#aebbc7;font-size:.8rem}.guidance{padding:.75rem;border-left:3px solid #577d86;background:#17232d;font-size:.85rem;line-height:1.6}.guidance p{margin:.5rem 0}.guidance code{color:#8fe5ce}.editor-label{display:grid;gap:.5rem;font-size:.85rem}.editor-label textarea{font-family:ui-monospace,Consolas,monospace;font-size:.85rem;line-height:1.6;tab-size:2}.comparison{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.75rem}.comparison h3{font-size:.85rem}.comparison pre,.audit pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#101a23;padding:.8rem;font-size:.8rem;line-height:1.6;max-height:65vh;overflow:auto}.revision{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;padding:1rem 0;border-bottom:1px solid #344553}.revision p{margin:.4rem 0}.history>details{margin-top:1rem}.source-search{margin:.75rem 0}.source-options{display:grid;gap:.5rem;margin:.75rem 0}.source-choice{display:grid;gap:.35rem;padding:.7rem;border:1px solid #405665;border-radius:.4rem;text-decoration:none}.source-choice span{color:#aebbc7;font-size:.8rem}.source-choice.chosen{border-color:#6bd7bb;background:#1d3a36}.issue-link{display:block;text-align:left;background:transparent;border:0;color:#ffb4b4;cursor:pointer;padding:.5rem;overflow-wrap:anywhere}summary{cursor:pointer}button:focus-visible,a:focus-visible,textarea:focus-visible,input:focus-visible{outline:2px solid #6bd7bb;outline-offset:2px}@media(max-width:1100px){.prompt-workspace{grid-template-columns:1fr}.prompt-browser{position:static;max-height:24rem}.comparison{grid-template-columns:1fr}}@media(max-width:520px){.view-header .actions{width:100%}.revision .actions{width:100%}}
</style>
