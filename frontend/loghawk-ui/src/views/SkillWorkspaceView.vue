<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from "vue-router";
import { ApiError, buildSkillDocument, cloneSkill, createSkill, getSkill, getSkillCatalog, inspectSkill, listSkills, saveSkillRevision, validateSkill } from "../services/api";
import { packageText, skillCategory, skillDate, skillUrl, utf8Bytes, validReference } from "../services/skillWorkspace";
import type { SkillCapabilities, SkillCatalog, SkillDetail, SkillInspection, SkillListing, SkillMetadata, SkillValidation } from "../types/api";
import ConfirmDialog from "../components/ConfirmDialog.vue";
import SkillComparison from "../components/SkillComparison.vue";
type Metric = NonNullable<SkillCapabilities["metric_contract"]>["metrics"][number];
const route = useRoute(), router = useRouter();
const category = computed(() => skillCategory(String(route.params.category)));
const creating = computed(() => !route.params.id);
const cloneMode = computed(() => creating.value && typeof route.query.source === "string");
const data = ref<SkillDetail | null>(null), catalog = ref<SkillCatalog | null>(null);
const loading = ref(false), busy = ref(false), building = ref(false), error = ref(""), notice = ref(""), buildError = ref("");
const name = ref(""), resources = ref<Record<string, string>>({}), metadata = ref<SkillMetadata>({ name: "", description: "" }), instructions = ref("");
const formSupported = ref(true), formPending = ref(false), capabilitiesEditable = ref(true);
const capabilities = ref<SkillCapabilities>({ version: 1, required_capabilities: [], optional_capabilities: [] });
const validation = ref<SkillValidation | null>(null), validationSnapshot = ref("");
const tab = ref<"build" | "preview" | "history" | "compare">("build"), selected = ref("overview");
const referenceName = ref(""), newReference = ref(""), removeTarget = ref("");
const sourceQuery = ref(""), sources = ref<SkillListing | null>(null), sourceOffset = ref(0), sourceBusy = ref(false);
const compareChoice = ref("saved"), comparison = ref<SkillDetail | null>(null), comparisonBusy = ref(false);
const baseline = ref(""); let internalNavigation = false;
let controller: AbortController | undefined, generation = 0, sourceController: AbortController | undefined, sourceGeneration = 0;
let buildController: AbortController | undefined, buildGeneration = 0, buildTimer: ReturnType<typeof setTimeout> | undefined;
let compareController: AbortController | undefined, compareGeneration = 0;
const historical = computed(() => !!data.value && data.value.revision.id !== data.value.head_revision_id);
const editable = computed(() => creating.value ? !cloneMode.value && !!catalog.value?.permissions.can_create : !!data.value?.permissions.can_edit && !historical.value && !data.value?.deleted_at);
const snapshot = () => JSON.stringify({ name: name.value, resources: packageText(resources.value), metadata: metadata.value, instructions: instructions.value });
const dirty = computed(() => !!baseline.value && snapshot() !== baseline.value);
const validName = computed(() => /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(name.value) && name.value.length <= 64);
const referencePaths = computed(() => Object.keys(resources.value).filter(path => path.startsWith("references/")).sort());
const filePaths = computed(() => Object.keys(resources.value).sort());
const totalBytes = computed(() => Object.values(resources.value).reduce((sum, text) => sum + utf8Bytes(text), 0));
const oversized = computed(() => !!catalog.value && (totalBytes.value > catalog.value.limits.max_package_bytes || Object.entries(resources.value).some(([path, text]) => utf8Bytes(text) > (path === "SKILL.md" ? catalog.value!.limits.max_skill_bytes : path === "loghawk.yaml" ? catalog.value!.limits.max_capability_bytes : catalog.value!.limits.max_reference_bytes))));
const validationCurrent = computed(() => !!validation.value && !formPending.value && validationSnapshot.value === packageText(resources.value));
const description = computed({ get: () => typeof metadata.value.description === "string" ? metadata.value.description : "", set: value => setMetadata("description", value) });
const version = computed({ get: () => typeof metadata.value.metadata === "object" ? metadata.value.metadata.version ?? "" : "", set: value => { const extra = typeof metadata.value.metadata === "object" ? { ...metadata.value.metadata } : {}; if (value) extra.version = value; else delete extra.version; metadata.value = { ...metadata.value, metadata: extra }; markForm(); } });
const license = computed({ get: () => typeof metadata.value.license === "string" ? metadata.value.license : "", set: value => setMetadata("license", value) });
const compatibility = computed({ get: () => typeof metadata.value.compatibility === "string" ? metadata.value.compatibility : "", set: value => setMetadata("compatibility", value) });
const allowedTools = computed({ get: () => typeof metadata.value["allowed-tools"] === "string" ? metadata.value["allowed-tools"] : "", set: value => setMetadata("allowed-tools", value) });
const splitIds = (value: string) => value.split(/[\s,]+/).filter(Boolean);
const requiredCapabilities = computed({ get: () => capabilities.value.required_capabilities.join(", "), set: value => { capabilities.value.required_capabilities = splitIds(value); writeCapabilities(); } });
const optionalCapabilities = computed({ get: () => capabilities.value.optional_capabilities.join(", "), set: value => { capabilities.value.optional_capabilities = splitIds(value); writeCapabilities(); } });
const compareSource = computed(() => compareChoice.value === "source" ? data.value?.clone_source : null);
const beforeResources = computed(() => compareSource.value?.resources ?? comparison.value?.revision.resources ?? data.value?.revision.resources ?? {});
const beforeName = computed(() => compareSource.value?.name ?? comparison.value?.name ?? data.value?.name ?? name.value);
const beforeLabel = computed(() => compareSource.value ? compareSource.value.userid + " · Clone source " + compareSource.value.revision_id.slice(0, 12) : (comparison.value ?? data.value) ? (comparison.value ?? data.value)!.revision.created_by + " · Revision " + (comparison.value ?? data.value)!.revision.number + " · " + skillDate((comparison.value ?? data.value)!.revision.created_at) : "Empty package");
const afterLabel = computed(() => dirty.value ? "Working copy · Unsaved" : data.value ? "Viewed revision " + data.value.revision.number : "New skill");
function setMetadata(field: string, value: string) { metadata.value = { ...metadata.value, [field]: value }; markForm(); }
function setName(event: Event) { name.value = (event.target as HTMLInputElement).value; if (!cloneMode.value) markForm(); }
function markForm() {
  formPending.value = true; notice.value = ""; buildError.value = ""; clearTimeout(buildTimer);
  buildController?.abort(); ++buildGeneration; building.value = false;
  if (editable.value && validName.value) buildTimer = setTimeout(() => void flushForm(), 400);
}
async function flushForm(): Promise<boolean> {
  clearTimeout(buildTimer);
  if (!formPending.value || !formSupported.value) return true;
  if (!validName.value) { buildError.value = "Use a name of 1–64 lowercase letters/digits separated by single hyphens."; return false; }
  buildController?.abort(); buildController = new AbortController(); const current = ++buildGeneration;
  building.value = true; buildError.value = "";
  try {
    const value = await buildSkillDocument({ ...metadata.value, name: name.value }, instructions.value, buildController.signal);
    if (current !== buildGeneration) return false;
    // Preserve the instruction body exactly when editing metadata. The builder
    // endpoint inserts a presentation blank line that is not part of this body.
    const closing = value.text.indexOf("\n---\n", 4);
    if (closing < 0) throw new Error("The generated skill document has no closing frontmatter delimiter.");
    const document = value.text.slice(0, closing + 5) + instructions.value;
    metadata.value = { ...metadata.value, name: name.value }; resources.value = { ...resources.value, "SKILL.md": document }; formPending.value = false;
    return true;
  } catch (e) { if (current === buildGeneration && !(e instanceof DOMException && e.name === "AbortError")) buildError.value = e instanceof Error ? e.message : String(e); return false; }
  finally { if (current === buildGeneration) building.value = false; }
}
function adoptInspection(value: SkillInspection) {
  validation.value = value.validation; validationSnapshot.value = packageText(resources.value); formSupported.value = !!value.form;
  if (value.form) { metadata.value = value.form.metadata; instructions.value = value.form.instructions; }
  capabilities.value = value.capabilities ?? { version: 1, required_capabilities: [], optional_capabilities: [] };
  capabilitiesEditable.value = value.capabilities_editable; formPending.value = false;
}
async function adopt(value: SkillDetail, signal?: AbortSignal) {
  data.value = value; name.value = creating.value ? "" : value.name; resources.value = { ...value.revision.resources };
  const inspected = await inspectSkill({ category: value.category, name: value.name, resources: resources.value }, signal);
  if (signal?.aborted) return;
  adoptInspection(inspected); baseline.value = snapshot();
}
async function load() {
  controller?.abort(); controller = new AbortController(); const current = ++generation;
  clearTimeout(buildTimer); buildController?.abort(); ++buildGeneration; building.value = false;
  sourceController?.abort(); ++sourceGeneration; sourceBusy.value = false;
  compareController?.abort(); ++compareGeneration; comparisonBusy.value = false;
  loading.value = true; error.value = ""; notice.value = ""; buildError.value = ""; data.value = null; baseline.value = ""; comparison.value = null; compareChoice.value = "saved";
  name.value = ""; resources.value = {}; metadata.value = { name: "", description: "" }; instructions.value = ""; validation.value = null; formPending.value = false; formSupported.value = true;
  try {
    const info = await getSkillCatalog(controller.signal); if (current !== generation) return; catalog.value = info;
    if (!creating.value || cloneMode.value) {
      const id = cloneMode.value ? String(route.query.source) : String(route.params.id);
      const value = await getSkill(id, typeof route.query.revision === "string" ? route.query.revision : undefined, controller.signal);
      if (current !== generation) return;
      if (value.category !== category.value.id) throw new Error("This skill belongs to a different category. Open it from its category library.");
      await adopt(value, controller.signal);
    } else {
      name.value = ""; resources.value = {}; metadata.value = { name: "", description: "" }; instructions.value = "";
      formSupported.value = true; formPending.value = true; capabilitiesEditable.value = true; capabilities.value = { version: 1, required_capabilities: [], optional_capabilities: [] }; validation.value = null;
      baseline.value = snapshot();
    }
  } catch (e) { if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === generation) loading.value = false; }
}
async function inspectFiles() {
  if (busy.value || !validName.value) return;
  busy.value = true; error.value = "";
  try { if (!await flushForm()) return; adoptInspection(await inspectSkill({ category: category.value.id, name: name.value, resources: { ...resources.value } })); }
  catch (e) { error.value = e instanceof Error ? e.message : String(e); }
  finally { busy.value = false; }
}
function editResource(path: string, event: Event) {
  if (!editable.value) return;
  resources.value = { ...resources.value, [path]: (event.target as HTMLTextAreaElement).value }; notice.value = "";
  if (path === "SKILL.md") { buildController?.abort(); ++buildGeneration; clearTimeout(buildTimer); building.value = false; formPending.value = false; formSupported.value = false; }
  if (path === "loghawk.yaml") capabilitiesEditable.value = false;
}
function referencePath(value: string) { return value.startsWith("references/") ? value : "references/" + value; }
function checkReference(path: string, previous?: string) {
  if (!validReference(path)) { error.value = "Use a direct Markdown filename, for example payment-errors.md. Nested paths and reserved characters are not supported."; return false; }
  if (Object.keys(resources.value).some(key => key !== previous && key.toLowerCase() === path.toLowerCase())) { error.value = "That filename already exists (including differences in letter case)."; return false; }
  return true;
}
function addReference() {
  if (!editable.value || !catalog.value) return;
  const path = referencePath(newReference.value.trim());
  if (!checkReference(path)) return;
  if (referencePaths.value.length >= catalog.value.limits.max_references) { error.value = "The reference count limit has been reached."; return; }
  resources.value = { ...resources.value, [path]: "" }; selected.value = path; newReference.value = ""; error.value = "";
}
function renameReference() {
  const path = referencePath(referenceName.value.trim()), previous = selected.value;
  if (!editable.value || !checkReference(path, previous)) return;
  const next = { ...resources.value }; next[path] = next[previous] ?? ""; if (path !== previous) delete next[previous]; resources.value = next; selected.value = path; error.value = "";
}
function removeFile() { const next = { ...resources.value }; delete next[removeTarget.value]; resources.value = next; if (selected.value === removeTarget.value) selected.value = "instructions"; removeTarget.value = ""; }
function writeCapabilities() { if (editable.value) { resources.value = { ...resources.value, "loghawk.yaml": JSON.stringify(capabilities.value, null, 2) + "\n" }; notice.value = ""; } }
function enableCapabilities() { capabilitiesEditable.value = true; capabilities.value = { version: 1, required_capabilities: [], optional_capabilities: [] }; writeCapabilities(); }
function toggleMetricContract(event: Event) {
  if ((event.target as HTMLInputElement).checked) capabilities.value.metric_contract = { profile: "", metrics: [] };
  else delete capabilities.value.metric_contract;
  writeCapabilities();
}
function addMetric() { capabilities.value.metric_contract?.metrics.push({ name: "", type: "counter", labels: [] }); writeCapabilities(); }
function removeMetric(index: number) { capabilities.value.metric_contract?.metrics.splice(index, 1); writeCapabilities(); }
function metricLabels(metric: Metric, event: Event) { metric.labels = splitIds((event.target as HTMLInputElement).value); writeCapabilities(); }
function insertSection(kind: string) {
  const content: Record<string, string> = { Steps: "## Steps\n\n1. ", "Evidence rules": "## Evidence rules\n\n- ", "Worked example": "## Worked example\n\nInput:\n\nExpected analysis:\n", Limitations: "## Limitations\n\n- " };
  instructions.value += (instructions.value ? "\n\n" : "") + content[kind]; markForm();
}
async function validate() {
  if (busy.value) return;
  busy.value = true; error.value = ""; notice.value = "";
  try {
    if (!await flushForm()) return;
    validation.value = await validateSkill({ category: category.value.id, name: name.value, resources: { ...resources.value } }); validationSnapshot.value = packageText(resources.value);
    notice.value = validation.value.status === "READY" ? "Package format is Ready. Review the instructions for accuracy." : "Draft: review the file issues in Readiness.";
  } catch (e) { error.value = e instanceof Error ? e.message : String(e); }
  finally { busy.value = false; }
}
async function save(requireReady = false) {
  if (busy.value || !validName.value || (!editable.value && !cloneMode.value)) return;
  busy.value = true; error.value = ""; notice.value = "";
  try {
    let value: SkillDetail;
    if (cloneMode.value && data.value) value = await cloneSkill(data.value.id, name.value, data.value.revision.id);
    else {
      if (!await flushForm()) return;
      validation.value = await validateSkill({ category: category.value.id, name: name.value, resources: { ...resources.value } }); validationSnapshot.value = packageText(resources.value);
      if (requireReady && validation.value.status !== "READY") { notice.value = "Not saved: resolve the Draft issues or use Save revision to retain incomplete content."; return; }
      value = creating.value ? await createSkill({ category: category.value.id, name: name.value, resources: { ...resources.value } }) : await saveSkillRevision(data.value!.id, data.value!.revision.id, { ...resources.value });
    }
    if (creating.value) { internalNavigation = true; try { await router.replace(skillUrl(value.category, value.id)); } finally { internalNavigation = false; } }
    else { await adopt(value); notice.value = "Revision " + value.revision.number + " saved as " + value.revision.status + "."; }
  } catch (e) { error.value = e instanceof Error ? e.message : String(e); if (e instanceof ApiError && e.status === 409) error.value += " Your edits are retained. Use Compare changes → Latest saved revision before reapplying them."; }
  finally { busy.value = false; }
}
async function findSources(reset = false) {
  if (reset) sourceOffset.value = 0;
  sourceController?.abort(); sourceController = new AbortController(); const current = ++sourceGeneration; sourceBusy.value = true;
  try { const value = await listSkills(category.value.id, sourceQuery.value, sourceOffset.value, "all", "", sourceController.signal); if (current === sourceGeneration) sources.value = value; }
  catch (e) { if (current === sourceGeneration && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === sourceGeneration) sourceBusy.value = false; }
}
function sourcePage(delta: number) { sourceOffset.value = Math.max(0, sourceOffset.value + delta * 24); void findSources(); }
async function loadComparison() {
  compareController?.abort(); const current = ++compareGeneration; comparison.value = null; comparisonBusy.value = false;
  if (!data.value || compareChoice.value === "saved" || compareChoice.value === "source") return;
  compareController = new AbortController(); comparisonBusy.value = true; error.value = "";
  try { const value = await getSkill(data.value.id, compareChoice.value === "latest" ? undefined : compareChoice.value, compareController.signal); if (current === compareGeneration) comparison.value = value; }
  catch (e) { if (current === compareGeneration && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === compareGeneration) comparisonBusy.value = false; }
}
async function showTab(value: typeof tab.value) { if (!await flushForm()) return; tab.value = value; if (value === "compare") await loadComparison(); }
const leaveDialog = ref(false); let resolveLeave: ((value: boolean) => void) | undefined;
function allowNavigation() { if (internalNavigation) return true; if (busy.value) return false; if (!dirty.value) return true; if (resolveLeave) return false; leaveDialog.value = true; return new Promise<boolean>(resolve => { resolveLeave = resolve; }); }
function finishLeave(value: boolean) { leaveDialog.value = false; resolveLeave?.(value); resolveLeave = undefined; }
function beforeUnload(event: BeforeUnloadEvent) { if (dirty.value || busy.value) { event.preventDefault(); event.returnValue = ""; } }
onBeforeRouteLeave(allowNavigation); onBeforeRouteUpdate(allowNavigation);
watch(selected, () => { referenceName.value = selected.value.startsWith("references/") ? selected.value.slice(11) : ""; });
watch(() => route.fullPath, () => { tab.value = "build"; selected.value = "overview"; sources.value = null; void load(); });
onMounted(() => { window.addEventListener("beforeunload", beforeUnload); void load(); });
onBeforeUnmount(() => { ++generation; ++sourceGeneration; ++buildGeneration; ++compareGeneration; controller?.abort(); sourceController?.abort(); buildController?.abort(); compareController?.abort(); clearTimeout(buildTimer); window.removeEventListener("beforeunload", beforeUnload); resolveLeave?.(false); });
</script>
<template>
  <section class="view skill-workspace">
    <RouterLink :to="skillUrl(category.id)">← {{ category.plural }}</RouterLink>
    <header class="view-header"><div><p class="eyebrow">Skill Builder · {{ category.label }}</p><h1>{{ creating ? (cloneMode ? 'Clone Skill' : 'Create ' + category.label + ' Skill') : data?.name ?? 'Skill' }}</h1><p>{{ category.purpose }}</p></div>
      <div v-if="catalog && !loading" class="actions">
        <RouterLink v-if="data && !creating && data.permissions.can_clone" class="btn" :to="{ path: skillUrl(category.id) + '/new', query: { source: data.id, revision: data.revision.id } }">Clone</RouterLink>
        <button class="btn" :disabled="busy || building" @click="showTab('compare')">Compare changes</button>
        <button v-if="cloneMode" class="btn primary" :disabled="busy || !validName || !data?.permissions.can_clone" @click="save()">{{ busy ? 'Creating…' : 'Create Clone' }}</button>
        <template v-else-if="editable"><button class="btn" :disabled="busy || !validName || oversized || (!creating && !dirty)" @click="save()">{{ busy ? 'Saving…' : creating ? 'Create Skill' : 'Save revision' }}</button><button class="btn primary" :disabled="busy || !validName || oversized || (!creating && !dirty)" @click="save(true)">Validate &amp; Save</button></template>
      </div>
    </header>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="buildError" class="error" role="alert">{{ buildError }}</p><p v-if="notice" class="success" role="status">{{ notice }}</p><p v-if="loading" role="status">Loading Skill Builder…</p>
    <template v-if="catalog && !loading">
      <section v-if="creating" class="card starting-point">
        <div class="actions"><RouterLink class="btn" :to="skillUrl(category.id) + '/new'">Start blank</RouterLink><span class="muted">or clone an existing skill</span></div>
        <label class="field">New skill name<input :value="name" maxlength="64" :disabled="busy || !catalog.permissions.can_create" placeholder="For example: payment-analysis" @input="setName" /><small>1–64 lowercase letters/digits, with single separating hyphens. The owner, category and name stay fixed after creation.</small></label>
        <p v-if="cloneMode && data">Starting point: <strong>{{ data.name }}</strong> · {{ data.userid }} · Revision {{ data.revision.number }} · {{ data.revision.status }}<br /><span class="muted">Create the named clone first, then edit its files. The exact source revision is retained for comparison.</span></p>
        <details @toggle="($event.target as HTMLDetailsElement).open && !sources && findSources()"><summary>Find a starting point</summary><form class="actions source-search" @submit.prevent="findSources(true)"><label class="field grow">Search skills<input v-model="sourceQuery" maxlength="200" :disabled="busy" placeholder="Name or owner…" /></label><button class="btn" :disabled="sourceBusy || busy">Search</button></form><p v-if="sourceBusy" role="status">Finding skills…</p><div v-if="sources" class="source-grid"><RouterLink v-for="source in sources.items" :key="source.id" class="source-choice" :to="{ path: skillUrl(category.id) + '/new', query: { source: source.id, revision: source.head_revision_id } }"><strong>{{ source.name }}</strong><span>{{ source.userid }} · Revision {{ source.revision.number }} · {{ source.revision.status }}</span><small>{{ source.builtin ? 'SkillsBuiltin' : 'Custom' }}</small></RouterLink></div><p v-if="sources && !sources.items.length" class="muted">No matching skills.</p><nav v-if="sources" class="actions" aria-label="Starting point pages"><button class="btn" type="button" :disabled="sourceBusy || sourceOffset === 0" @click="sourcePage(-1)">Previous</button><span>{{ sources.total }} matching skills</span><button class="btn" type="button" :disabled="sourceBusy || sourceOffset + sources.items.length >= sources.total" @click="sourcePage(1)">Next</button></nav></details>
      </section>
      <section v-else-if="data" class="card identity"><div class="actions"><span class="pill">{{ data.builtin ? 'SkillsBuiltin · Read-only' : 'Custom · ' + data.userid }}</span><strong>Revision {{ data.revision.number }}</strong><span class="pill" :class="{ ready: data.revision.status === 'READY' }">{{ data.revision.status }}</span><span class="muted">{{ skillDate(data.revision.created_at) }}</span><span v-if="dirty" class="unsaved">Unsaved changes</span></div><p v-if="data.builtin">Clone this built-in skill to author your own version.</p><p v-else-if="data.deleted_at" class="muted">This skill was deleted. Its saved revision remains read-only.</p><p v-else-if="historical" class="muted">Viewing an immutable historical revision. <RouterLink :to="skillUrl(category.id, data.id)">Open latest revision</RouterLink>.</p><p v-else-if="!editable" class="muted">View only. The owner or an Administrator can edit this custom skill.</p><p v-if="data.revision.status === 'DRAFT' && data.ready_revision_id" class="unsaved">An earlier Ready revision is retained.</p></section>
      <nav class="actions workspace-tabs" aria-label="Skill workspace sections"><button class="btn" :aria-pressed="tab === 'build'" :disabled="busy" @click="showTab('build')">Build</button><button class="btn" :aria-pressed="tab === 'preview'" :disabled="busy" @click="showTab('preview')">Model Preview</button><button v-if="data && !creating" class="btn" :aria-pressed="tab === 'history'" :disabled="busy" @click="showTab('history')">Versions &amp; Audit</button><button v-if="tab === 'compare'" class="btn" aria-pressed="true">Compare changes</button></nav>
      <div v-if="tab === 'build'" class="builder-layout">
        <nav class="card outline" aria-label="Skill content"><p class="eyebrow">Skill content</p><button type="button" :aria-pressed="selected === 'overview'" @click="selected = 'overview'">Overview<small>Name, purpose and version</small></button><button type="button" :aria-pressed="selected === 'instructions'" @click="selected = 'instructions'">Instructions<small>Steps and evidence guidance</small></button><h2>References <span class="pill">{{ referencePaths.length }}</span></h2><button v-for="path in referencePaths" :key="path" type="button" :aria-pressed="selected === path" @click="selected = path">{{ path.slice(11) }}<small v-if="!resources[path]?.trim()" class="error">Empty · Draft</small></button><p v-if="!referencePaths.length" class="muted small">Optional supporting Markdown files.</p><form v-if="editable" @submit.prevent="addReference"><label class="field">Add reference<input v-model="newReference" :disabled="busy" placeholder="guidance.md" /></label><button class="btn" :disabled="busy || !newReference.trim()">Add reference</button></form><button v-if="category.id === 'investigation'" type="button" :aria-pressed="selected === 'capabilities'" @click="selected = 'capabilities'">Capabilities<small>Tools and exact metric names</small></button></nav>
        <section class="card editor">
          <template v-if="selected === 'overview'"><h2>Overview</h2><p class="muted">Explain when this skill should be selected and what it helps the model do.</p><template v-if="formSupported"><label class="field">Skill name<input :value="name || (cloneMode ? data?.name : '')" readonly /><small>{{ category.label }} · {{ data?.userid ?? 'Your account' }}</small></label><label class="field">Description<textarea v-model="description" rows="4" maxlength="1024" :readonly="!editable" :disabled="busy" placeholder="When should someone choose this skill?" /></label><label class="field">Version<input v-model="version" maxlength="200" :readonly="!editable" :disabled="busy" placeholder="For example: 1.0" /><small>Optional author version; each saved revision also has its own number and content fingerprint.</small></label><details><summary>Advanced metadata</summary><div class="advanced-fields"><label class="field">License<input v-model="license" maxlength="1024" :readonly="!editable" :disabled="busy" /></label><label class="field">Compatibility<textarea v-model="compatibility" rows="2" maxlength="500" :readonly="!editable" :disabled="busy" /></label><label class="field">Allowed tools guidance<input v-model="allowedTools" maxlength="2048" :readonly="!editable" :disabled="busy" /><small>Instruction metadata does not grant permission to run a task.</small></label><details><summary>All metadata fields</summary><pre>{{ JSON.stringify(metadata, null, 2) }}</pre></details></div></details></template><p v-else class="muted">This document cannot populate the form. Repair its exact text below, then load the form fields.</p><details :open="!formSupported"><summary>Exact SKILL.md text</summary><label class="field">{{ editable ? 'Edit saved document format' : 'Saved document' }}<textarea :value="resources['SKILL.md'] ?? ''" :readonly="!editable" :disabled="busy || formPending" spellcheck="false" rows="18" @input="editResource('SKILL.md', $event)" /></label><button v-if="editable" class="btn" :disabled="busy || !validName" @click="inspectFiles">Load form fields</button></details></template>
          <template v-else-if="selected === 'instructions'"><h2>Instructions</h2><p class="muted">Write the steps, evidence requirements and limits the model should follow.</p><template v-if="formSupported"><div v-if="editable" class="actions snippets"><button v-for="kind in ['Steps', 'Evidence rules', 'Worked example', 'Limitations']" :key="kind" type="button" class="btn" :disabled="busy" @click="insertSection(kind)">+ {{ kind }}</button></div><label class="field">Markdown instructions<textarea v-model="instructions" :readonly="!editable" :disabled="busy" spellcheck="false" rows="24" placeholder="Describe how the model should analyse the supplied evidence…" @input="markForm" /></label></template><template v-else><p class="muted">Repair SKILL.md to restore form editing. The original content is retained.</p><label class="field">Exact SKILL.md<textarea :value="resources['SKILL.md'] ?? ''" :readonly="!editable" :disabled="busy" spellcheck="false" rows="24" @input="editResource('SKILL.md', $event)" /></label><button v-if="editable" class="btn" :disabled="busy || !validName" @click="inspectFiles">Load form fields</button></template><p v-if="category.id === 'raw_log_correlation'" class="muted">Guide correlation using the supplied records, timestamps and identifiers. A skill does not add logs that were not supplied.</p><p v-if="category.id === 'remediation'" class="muted">Guide planning with registered tasks and their contracts. Creating a skill does not execute remediation or rollback.</p></template>
          <template v-else-if="selected.startsWith('references/')"><h2>Reference document</h2><code>{{ selected }}</code><form v-if="editable" class="actions" @submit.prevent="renameReference"><label class="field grow">Filename<input v-model="referenceName" :disabled="busy" /></label><button class="btn" :disabled="busy">Rename</button><button type="button" class="btn delete" :disabled="busy" @click="removeTarget = selected">Remove</button></form><label class="field">Supporting Markdown<textarea :value="resources[selected] ?? ''" :readonly="!editable" :disabled="busy" rows="24" spellcheck="false" @input="editResource(selected, $event)" /></label></template>
          <template v-else-if="selected === 'capabilities'"><h2>Capabilities &amp; exact metrics</h2><p class="muted">Declare capability identifiers and metric names appropriate to this skill. Available tools still follow server permissions.</p><template v-if="!('loghawk.yaml' in resources)"><p>No capability declaration.</p><button v-if="editable" class="btn" :disabled="busy" @click="enableCapabilities">Add capability declaration</button></template><template v-else-if="capabilitiesEditable"><label class="field">Required capabilities<input v-model="requiredCapabilities" :readonly="!editable" :disabled="busy" placeholder="Comma-separated capability IDs" /></label><label class="field">Optional capabilities<input v-model="optionalCapabilities" :readonly="!editable" :disabled="busy" placeholder="Comma-separated capability IDs" /></label><label class="check-label"><input type="checkbox" :checked="!!capabilities.metric_contract" :disabled="!editable || busy" @change="toggleMetricContract" /> Include an exact metric contract</label><section v-if="capabilities.metric_contract" class="metric-contract"><label class="field">Metric profile<input v-model="capabilities.metric_contract.profile" :readonly="!editable" :disabled="busy" placeholder="For example: application-metrics" @input="writeCapabilities" /></label><article v-for="(metric, index) in capabilities.metric_contract.metrics" :key="index" class="metric-row"><label class="field">Exact metric name<input v-model="metric.name" :readonly="!editable" :disabled="busy" @input="writeCapabilities" /></label><label class="field">Type<select v-model="metric.type" :disabled="!editable || busy" @change="writeCapabilities"><option value="counter">Counter</option><option value="gauge">Gauge</option><option value="histogram_bucket">Histogram bucket</option></select></label><label class="field">Exact labels<input :value="metric.labels.join(', ')" :readonly="!editable" :disabled="busy" placeholder="Comma-separated label names" @input="metricLabels(metric, $event)" /></label><button v-if="editable" type="button" class="btn delete" :disabled="busy" @click="removeMetric(index)">Remove metric</button></article><button v-if="editable" type="button" class="btn" :disabled="busy" @click="addMetric">Add exact metric</button></section><details><summary>Generated loghawk.yaml</summary><pre>{{ resources['loghawk.yaml'] }}</pre></details></template><template v-else><p class="muted">This declaration needs repair before it can populate the form.</p><label class="field">Exact loghawk.yaml<textarea :value="resources['loghawk.yaml'] ?? ''" :readonly="!editable" :disabled="busy" rows="18" spellcheck="false" @input="editResource('loghawk.yaml', $event)" /></label><button v-if="editable" class="btn" :disabled="busy || !validName" @click="inspectFiles">Load form fields</button></template><button v-if="editable && 'loghawk.yaml' in resources" type="button" class="btn delete" :disabled="busy" @click="removeTarget = 'loghawk.yaml'">Remove capability declaration</button></template>
        </section>
        <aside class="card readiness" aria-label="Package readiness"><p class="eyebrow">Readiness</p><strong v-if="building" role="status">Preparing document…</strong><strong v-else-if="formPending || !validationCurrent">{{ dirty ? 'Changed · Validate to check' : 'Not yet validated' }}</strong><strong v-else :class="validation?.status === 'READY' ? 'success' : 'unsaved'">{{ validation?.status }}</strong><p class="muted small">Ready checks package structure. Review instruction quality before use.</p><button v-if="editable" class="btn" :disabled="busy || !validName || oversized" @click="validate">Validate package</button><div class="meters"><label>SKILL.md <span>{{ utf8Bytes(resources['SKILL.md'] ?? '').toLocaleString() }} / {{ catalog.limits.max_skill_bytes.toLocaleString() }}</span><meter :value="utf8Bytes(resources['SKILL.md'] ?? '')" :max="catalog.limits.max_skill_bytes" /></label><label>Package <span>{{ totalBytes.toLocaleString() }} / {{ catalog.limits.max_package_bytes.toLocaleString() }}</span><meter :value="totalBytes" :max="catalog.limits.max_package_bytes" /></label><label>Reference files <span>{{ referencePaths.length }} / {{ catalog.limits.max_references }}</span><meter :value="referencePaths.length" :max="catalog.limits.max_references" /></label></div><details><summary>Per-file sizes</summary><p v-for="path in filePaths" :key="path" class="file-size"><code>{{ path }}</code><span>{{ utf8Bytes(resources[path] ?? '').toLocaleString() }} / {{ (path === 'SKILL.md' ? catalog.limits.max_skill_bytes : path === 'loghawk.yaml' ? catalog.limits.max_capability_bytes : catalog.limits.max_reference_bytes).toLocaleString() }}</span></p></details><p class="muted small">Sizes are UTF-8 bytes, separate from model tokens.</p><p v-if="oversized" class="error" role="alert">A file or package exceeds its size limit.</p><div v-if="validationCurrent && validation?.errors.length" class="issues"><h3>{{ validation.errors.length }} issue(s)</h3><button v-for="(issue, index) in validation.errors" :key="index" type="button" @click="selected = issue.path === 'SKILL.md' ? 'overview' : issue.path === 'loghawk.yaml' ? 'capabilities' : issue.path"><strong>{{ issue.path }}</strong>{{ issue.message }}</button></div><p v-if="editable" class="muted small">Save revision preserves incomplete content as Draft. Valid content becomes Ready.</p></aside>
      </div>
      <section v-else-if="tab === 'preview'" class="card preview"><h2>Model Preview</h2><p class="muted">Exact authored files. The selected stage controls how instructions and supporting references enter model context.</p><p v-if="!filePaths.length">No package files yet. Add instructions in Build.</p><details v-for="path in filePaths" :key="path" :open="path === 'SKILL.md'"><summary>{{ path }} · {{ utf8Bytes(resources[path] ?? '').toLocaleString() }} bytes</summary><pre>{{ resources[path] || '(Empty file)' }}</pre></details></section>
      <section v-else-if="tab === 'compare'" class="card"><h2>Compare changes</h2><label class="field comparison-select">Baseline<select v-model="compareChoice" :disabled="comparisonBusy" @change="loadComparison"><option value="saved">{{ data ? 'Viewed saved revision ' + data.revision.number : 'Empty package' }}</option><template v-if="data && !creating"><option value="latest">Latest saved revision</option><option v-for="revision in data.revisions" :key="revision.id" :value="revision.id">Revision {{ revision.number }} · {{ revision.created_by }} · {{ skillDate(revision.created_at) }}</option></template><option v-if="data?.clone_source" value="source">Original clone source · {{ data.clone_source.name }}</option></select></label><p v-if="comparisonBusy" role="status">Loading comparison…</p><SkillComparison v-else :category="category.id" :before-name="beforeName || name || 'new-skill'" :after-name="name || 'new-skill'" :before="beforeResources" :after="resources" :before-label="beforeLabel" :after-label="afterLabel" /></section>
      <section v-else-if="tab === 'history' && data" class="card history"><h2>Immutable revisions</h2><p class="muted">Open a saved revision to view it, or compare a revision against the working copy.</p><p v-if="data.omitted_revision_count">Showing the latest {{ data.revisions.length }} of {{ data.revision_count }} revisions.</p><article v-for="revision in data.revisions" :key="revision.id" class="revision"><div><strong>Revision {{ revision.number }}</strong> <span class="pill">{{ revision.status }}</span><p class="muted">{{ revision.created_by }} · {{ skillDate(revision.created_at) }}</p><details><summary>Content fingerprint</summary><code>{{ revision.content_sha256 }}</code></details></div><div class="actions"><RouterLink class="btn" :to="{ path: skillUrl(category.id, data.id), query: revision.id === data.head_revision_id ? {} : { revision: revision.id } }">View</RouterLink><button class="btn" :disabled="comparisonBusy || busy" @click="compareChoice = revision.id; showTab('compare')">Compare</button></div></article><p v-if="data.clone_source" class="muted">Cloned from {{ data.clone_source.name }} · {{ data.clone_source.userid }}. Its exact source package is retained.</p><details v-if="data.clone_source"><summary>Captured clone source</summary><button class="btn" @click="compareChoice = 'source'; showTab('compare')">Compare with original source</button><code>{{ data.clone_source.content_sha256 }}</code></details><details v-if="data.events.length" class="audit"><summary>Authoring activity · {{ data.events.length }} entries shown</summary><article v-for="event in data.events" :key="event.id" class="revision"><div><strong>{{ event.action }}</strong> · {{ event.actor_userid }} · {{ skillDate(event.created_at) }}<details><summary>Recorded details</summary><pre>{{ JSON.stringify(event.details, null, 2) }}</pre></details></div></article><p v-if="data.omitted_event_count">{{ data.omitted_event_count }} older events are not shown.</p></details></section>
    </template>
    <ConfirmDialog v-if="leaveDialog" title="Discard unsaved changes?" message="Your changes have not been saved as a revision. Leave this workspace and discard them?" confirm-label="Discard and leave" cancel-label="Keep editing" @confirm="finishLeave(true)" @cancel="finishLeave(false)" />
    <ConfirmDialog v-else-if="removeTarget" title="Remove this file?" :message="'Remove ' + removeTarget + ' from the working copy? The removal is saved only when you save a revision.'" confirm-label="Remove file" cancel-label="Keep file" @confirm="removeFile" @cancel="removeTarget = ''" />
  </section>
</template>
<style scoped>
.skill-workspace{width:min(1550px,100%)}.view-header{flex-wrap:wrap}.eyebrow{font-size:.73rem;text-transform:uppercase;letter-spacing:.1em;color:#6bd7bb;margin:0 0 .6rem!important}.identity p{margin:.8rem 0 0}.starting-point{display:grid;gap:1rem}.starting-point>.field{max-width:38rem}.workspace-tabs{padding-bottom:.65rem;border-bottom:1px solid #344553}.workspace-tabs [aria-pressed=true],.outline [aria-pressed=true]{background:#1d3a36;color:#8fe5ce;border-color:#6bd7bb}.builder-layout{display:grid;grid-template-columns:minmax(170px,215px) minmax(0,1fr) minmax(210px,255px);gap:1rem;align-items:start}.outline,.readiness{position:sticky;top:1rem;padding:1rem;max-height:85vh;overflow:auto}.outline{display:grid;gap:.65rem}.outline button:not(.btn){display:grid;gap:.3rem;width:100%;padding:.7rem;text-align:left;border:1px solid #344553;border-radius:.4rem;background:#17232d;color:inherit;overflow-wrap:anywhere;cursor:pointer}.outline button small{font-size:.72rem;color:#aebbc7}.outline h2{font-size:.85rem;margin:1rem 0 0}.outline form{display:grid;gap:.5rem}.outline input{min-width:0}.editor{display:grid;gap:1rem;min-width:0}.editor>h2{margin:0}.editor>p{margin:0;line-height:1.6}.field textarea{width:100%;min-width:0;color:#e8edf2;background:#101a23;border:1px solid #405665;border-radius:.45rem;padding:.8rem;resize:vertical;font:inherit;line-height:1.65}.field textarea[spellcheck=false]{font-family:ui-monospace,Consolas,monospace;font-size:.85rem}.field small{line-height:1.6}.advanced-fields{display:grid;gap:1rem;margin-top:1rem}.small{font-size:.78rem;line-height:1.6}.grow{flex:1;min-width:min(100%,12rem)}.snippets .btn{font-size:.78rem;padding:.45rem .6rem}.readiness{display:grid;gap:.9rem}.readiness p{margin:0}.meters{display:grid;gap:.8rem}.meters label{display:grid;gap:.3rem;font-size:.8rem}.meters span{font-size:.75rem;color:#aebbc7}.meters meter{width:100%;height:.65rem;accent-color:#6bd7bb}.file-size{display:grid;gap:.25rem;font-size:.72rem;margin:.7rem 0!important}.file-size span{color:#aebbc7}.issues h3{font-size:.8rem}.issues button{display:grid;gap:.4rem;width:100%;padding:.65rem;text-align:left;border:1px solid #76575b;background:#302329;color:#ffb4b4;border-radius:.4rem;font:inherit;font-size:.75rem;cursor:pointer;overflow-wrap:anywhere}.issues{display:grid;gap:.5rem}.metric-contract{display:grid;gap:1rem;border-left:2px solid #405665;padding-left:1rem}.metric-row{display:grid;gap:.6rem;border:1px solid #344553;border-radius:.45rem;padding:.8rem}.metric-row .delete{justify-self:start}.check-label{display:flex;gap:.6rem;align-items:center;font-size:.85rem}.source-search{margin:1rem 0}.source-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:.7rem;margin:1rem 0}.source-choice{display:grid;gap:.4rem;padding:.8rem;border:1px solid #405665;border-radius:.45rem;text-decoration:none;overflow-wrap:anywhere}.source-choice span,.source-choice small{font-size:.8rem;color:#aebbc7}.revision{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;padding:1rem 0;border-bottom:1px solid #344553}.revision p{margin:.4rem 0}.history>details{margin-top:1rem}.comparison-select{max-width:38rem;margin-bottom:1rem}.delete{color:#ffb4b4}.unsaved{color:#f3cb80}.ready{background:#1d3a36;color:#8fe5ce}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d171e;padding:1rem;max-height:65vh;overflow:auto;font:12px/1.7 ui-monospace,Consolas,monospace}code{overflow-wrap:anywhere;white-space:pre-wrap;font-size:.8rem}.preview details{margin-top:1rem}summary{cursor:pointer;line-height:1.6}button:focus-visible,a:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid #6bd7bb;outline-offset:2px}@media(max-width:1450px){.builder-layout{grid-template-columns:minmax(170px,215px) minmax(0,1fr)}.readiness{position:static;grid-column:1/-1;max-height:none;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}.readiness>.issues{grid-column:1/-1}}@media(max-width:1050px){.builder-layout{grid-template-columns:1fr}.outline{position:static;max-height:none;grid-template-columns:repeat(auto-fit,minmax(140px,1fr))}.outline>.eyebrow,.outline>h2,.outline>form{grid-column:1/-1}.outline form{grid-template-columns:minmax(0,1fr) auto;align-items:end}.readiness{grid-template-columns:1fr}.view-header .actions{width:100%}}
</style>
