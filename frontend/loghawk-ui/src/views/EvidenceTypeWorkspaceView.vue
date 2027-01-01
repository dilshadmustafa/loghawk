<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from "vue-router";
import EvidenceParsingPreview from "../components/EvidenceParsingPreview.vue";
import EvidencePositionEditor from "../components/EvidencePositionEditor.vue";
import {
  ApiError, cloneEvidenceType, createEvidenceType, getEvidenceType, saveEvidenceTypeRevision, validateEvidenceType,
} from "../services/api";
import type { EvidenceFormat, EvidenceTypeDefinition, EvidenceTypeDetail } from "../types/api";

const formats: Record<EvidenceFormat, string> = {
  csv: "CSV", docx: "DOCX", ini: "INI", json: "JSON", jsonl: "JSONL", log: "LOG", parquet: "Parquet",
  pdf: "PDF", pos: "POS · Fixed width", txt: "TXT", xml: "XML", yaml: "YAML",
};
const instructions = [
  { key: "interpretation", label: "Interpretation instructions",
    hint: "How should someone read the records? Explain fields, units and timestamps.",
    example: "Each row represents a request. Duration is in milliseconds and timestamps are UTC." },
  { key: "rca_instructions", label: "RCA investigation instructions",
    hint: "Which questions should the investigator ask? Specify what this evidence can establish.",
    example: "Match request IDs across services. Compare failures with successful requests in the same window." },
] as const;
type Draft = Omit<EvidenceTypeDefinition, "file_format"> & { file_format: EvidenceFormat | "" };
function emptyDraft(): Draft {
  return { name: "", file_format: "", description: "", interpretation: "", rca_instructions: "", positions: [] };
}

const route = useRoute();
const router = useRouter();
const creating = computed(() => route.name === "evidence-type-create");
const cloning = computed(() => creating.value && route.query.source !== undefined);
const current = ref<EvidenceTypeDetail>();
const draft = ref<Draft>(emptyDraft());
const baseline = ref("");
const loading = ref(false);
const loadError = ref("");
const error = ref("");
const notice = ref("");
const conflict = ref(false);
const validated = ref(false);
const testing = ref(false);
let openingCreatedId = "";
const busy = ref<"validate" | "save" | "">("");
const positions = ref<InstanceType<typeof EvidencePositionEditor>>();
const pinned = computed(() => !creating.value && !!current.value &&
  (route.query.revision !== undefined || current.value.revision.id !== current.value.head_revision_id));
const editable = computed(() => creating.value ? !cloning.value :
  !!current.value?.permissions.can_edit && !current.value.builtin && !current.value.deleted_at && !pinned.value);
const canSave = computed(() => editable.value || (cloning.value && !!current.value?.permissions.can_clone));
const snapshot = computed(() => JSON.stringify(draft.value));
const dirty = computed(() => !!baseline.value && snapshot.value !== baseline.value);
const owner = computed(() => creating.value ? route.meta.sessionUser?.userid || "You" : current.value?.userid);
const checks = computed(() => [
  { id: "type-name", label: "Name", done: !!draft.value.name.trim() && !draft.value.name.includes("\0") },
  { id: "format", label: "File format", done: !!draft.value.file_format },
  { id: "description", label: "Description", done: !!draft.value.description.trim() },
  ...(draft.value.file_format === "pos" ? [{ id: "positions", label: "Fixed-width fields", done: !!positions.value?.valid }] : []),
  ...instructions.map(({ key, label }) => ({ id: key, label, done: !!draft.value[key].trim() })),
]);
const unfinished = computed(() => checks.value.filter(item => !item.done));
const progressLabel = computed(() => {
  if (unfinished.value.length) return "Fields complete";
  if (!creating.value && !dirty.value) return "Saved definition";
  return validated.value ? "Validated" : "Ready to validate";
});
const actions: Record<string, string> = {
  create: "created", save_revision: "updated", clone: "cloned", delete: "deleted",
};
function focusInput(id: string) {
  document.getElementById(id)?.focus();
}
const dates = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
function dateLabel(date: string | null) { return date ? dates.format(new Date(date)) : "Built-in"; }
function message(e: unknown) { return e instanceof Error ? e.message : String(e); }

const dialog = ref<HTMLDialogElement>();
const panel = ref<"Compare changes" | "Revision history" | "Audit history">("Compare changes");
const comparison = ref<EvidenceTypeDetail>();
const compareId = ref("");
const comparing = ref(false);
const compareError = ref("");
let comparisonRequest: AbortController | undefined;
const differences = computed(() => {
  const before = comparison.value?.revision.definition;
  if (!before) return [];
  const fields = [
    { key: "name", label: "Name" }, { key: "file_format", label: "File format" },
    { key: "description", label: "Description" }, ...instructions,
    { key: "positions", label: "Fixed-width fields" },
  ] as const;
  function display(value: Draft, key: keyof Draft) {
    if (key === "positions") return value.file_format === "pos"
      ? value.positions.map(field => field.name + " · " + field.start + "–" + field.end).join("\n") : "";
    if (key === "file_format") return value.file_format && formats[value.file_format];
    return value[key];
  }
  return fields.map(({ key, label }) => ({
    label, before: display(before, key), after: display(draft.value, key),
  })).filter(field => field.before !== field.after);
});
async function compare() {
  comparisonRequest?.abort();
  const saved = current.value;
  if (!saved) return;
  comparisonRequest = new AbortController();
  const { signal } = comparisonRequest;
  comparing.value = true;
  compareError.value = "";
  comparison.value = undefined;
  try {
    const other = compareId.value === saved.revision.id ? saved
      : await getEvidenceType(saved.id, compareId.value || undefined, signal);
    if (!signal.aborted) comparison.value = other;
  } catch (e) {
    if (!signal.aborted) compareError.value = message(e);
  } finally {
    if (!signal.aborted) comparing.value = false;
  }
}
function openPanel(title: typeof panel.value) {
  const saved = current.value;
  if (!saved) return;
  panel.value = title;
  if (title === "Compare changes") {
    const earlier = saved.revisions.find(revision => revision.number < saved.revision.number);
    compareId.value = conflict.value ? "" : dirty.value || cloning.value ? saved.revision.id
      : earlier?.id ?? saved.revision.id;
    void compare();
  }
  dialog.value?.showModal();
}
function revisionLabel(id: string) {
  const revision = current.value?.revisions.find(item => item.id === id);
  return revision ? "Revision " + revision.number : "View revision";
}

let request: AbortController | undefined;
function adopt(value?: EvidenceTypeDetail) {
  current.value = value;
  const definition = value?.revision.definition;
  // Keep the saved definition intact for comparisons while the working copy changes.
  draft.value = definition ? { ...definition, positions: definition.positions.map(field => ({ ...field })) } : emptyDraft();
  if (cloning.value && definition) draft.value.name = ("Copy of " + definition.name).slice(0, 120);
  baseline.value = snapshot.value;
  conflict.value = false;
}
async function load() {
  testing.value = false;
  request?.abort();
  comparisonRequest?.abort();
  dialog.value?.close();
  request = new AbortController();
  const { signal } = request;
  loading.value = true;
  loadError.value = error.value = notice.value = "";
  current.value = undefined;
  baseline.value = "";
  try {
    if (creating.value && !cloning.value) {
      adopt();
      const name = route.query.name;
      if (typeof name === "string") draft.value.name = name.trim().slice(0, 120);
      return;
    }
    const id = cloning.value ? route.query.source : route.params.id;
    const revision = route.query.revision;
    if (typeof id !== "string" || !id || (revision !== undefined && (typeof revision !== "string" || !revision))) {
      throw new Error("Choose an evidence type and revision from the list.");
    }
    const value = await getEvidenceType(id, revision, signal);
    if (signal.aborted) return;
    if (cloning.value && !value.permissions.can_clone) throw new Error("This evidence type cannot be cloned.");
    adopt(value);
  } catch (e) {
    if (!signal.aborted) loadError.value = message(e);
  } finally {
    if (!signal.aborted) loading.value = false;
  }
}

function testParsing() {
  error.value = notice.value = "";
  if (!draft.value.file_format) {
    error.value = "Choose a file format to test parsing.";
    focusInput("format");
  } else if (draft.value.file_format === "pos" && !positions.value?.valid) {
    error.value = "Complete the fixed-width fields before testing.";
    focusInput("positions");
  } else {
    testing.value = true;
  }
}

async function submit(action: "validate" | "save") {
  if (busy.value || !canSave.value || !baseline.value) return;
  error.value = notice.value = "";
  const { file_format, positions, ...text } = draft.value;
  if (!file_format || unfinished.value.length) {
    error.value = "Check " + unfinished.value.map(item => item.label.toLowerCase()).join(", ") + " before continuing.";
    focusInput(unfinished.value[0].id);
    return;
  }
  const definition: EvidenceTypeDefinition = { ...text, file_format, positions: file_format === "pos" ? positions : [] };
  const saved = current.value;
  busy.value = action;
  try {
    if (action === "validate") {
      await validateEvidenceType(definition);
      validated.value = true;
      notice.value = "Definition validated. Validation does not save changes.";
    } else if (creating.value) {
      const created = cloning.value && saved
        ? await cloneEvidenceType(saved.id, definition.name, saved.revision.id)
        : await createEvidenceType(definition);
      openingCreatedId = created.id;
      await router.replace({ name: "evidence-type-detail", params: { id: created.id } });
    } else if (saved && dirty.value) {
      const result = await saveEvidenceTypeRevision(saved.id, saved.revision.id, definition);
      adopt(result);
      notice.value = "Revision " + result.revision.number + " saved.";
    }
  } catch (e) {
    error.value = message(e);
    if (e instanceof ApiError && e.status === 409 && !creating.value) conflict.value = true;
  } finally {
    openingCreatedId = "";
    busy.value = "";
  }
}

function mayLeave() {
  return !busy.value && (!dirty.value || window.confirm("Discard your unsaved evidence type changes?"));
}
function warnBeforeUnload(event: BeforeUnloadEvent) {
  if (dirty.value || busy.value === "save") {
    event.preventDefault();
    event.returnValue = true;
  }
}
// Only the new record's own redirect may leave while its save is in flight.
const allowNavigation = (to: import("vue-router").RouteLocationNormalized) => (openingCreatedId !== "" && to.name === "evidence-type-detail"
  && to.params.id === openingCreatedId) || mayLeave();
onBeforeRouteLeave(allowNavigation);
onBeforeRouteUpdate(allowNavigation);
window.addEventListener("beforeunload", warnBeforeUnload);
onBeforeUnmount(() => {
  request?.abort();
  comparisonRequest?.abort();
  window.removeEventListener("beforeunload", warnBeforeUnload);
});
watch(snapshot, () => { validated.value = false; error.value = notice.value = ""; }, { flush: "sync" });
watch(() => route.fullPath, () => void load(), { immediate: true });
</script>

<template>
  <section class="view builder">
    <header class="view-header">
      <div>
        <RouterLink to="/rca/evidence-types" class="back">← Evidence Types</RouterLink>
        <h1>{{ cloning ? 'Clone Evidence Type' : 'Evidence Type Builder' }}</h1>
        <p v-if="creating && !cloning">Define one file format and how to interpret it during an investigation.</p>
        <p v-else-if="current">{{ current.name }} · Revision {{ current.revision.number }}</p>
      </div>
      <div v-if="!loading && !loadError" class="actions">
        <RouterLink v-if="current?.permissions.can_clone && !creating && !busy" class="btn"
          :to="{ name: 'evidence-type-create', query: { source: current.id, revision: current.revision.id } }">
          Clone<span v-if="dirty"> saved revision</span>
        </RouterLink>
        <button class="btn test" type="button" :disabled="!!busy" @click="testParsing">Test Parsing</button>
        <template v-if="canSave">
          <button class="btn" :disabled="!!busy" @click="submit('validate')">
            {{ busy === 'validate' ? 'Validating…' : 'Validate' }}
          </button>
          <button type="submit" form="evidence-form" class="btn primary" :disabled="!!busy || (!creating && !dirty)">
            {{ busy === 'save' ? 'Saving…' : cloning ? 'Create clone' : creating ? 'Save' : 'Save revision' }}
          </button>
        </template>
      </div>
    </header>
    <p v-if="loading" role="status">Loading definition…</p>
    <div v-else-if="loadError" class="card">
      <p class="error" role="alert">{{ loadError }}</p>
      <button class="btn" @click="load">Try again</button>
    </div>
    <template v-else>
      <EvidenceParsingPreview v-if="testing && draft.file_format" :name="draft.name" :format="draft.file_format"
        :positions="draft.positions" :builtin-id="current?.builtin && !cloning ? current.id : undefined"
        @close="testing = false" />
      <div v-if="cloning || !editable" class="banner">
        <template v-if="cloning">Choose a name for your copy. You can edit the format and instructions after creating it.</template>
        <template v-else-if="current?.deleted_at">This evidence type was deleted. You are viewing a retained revision.</template>
        <template v-else-if="pinned">This saved revision is read-only.
          <RouterLink :to="{ name: 'evidence-type-detail', params: { id: current?.id } }">Open latest revision</RouterLink>
        </template>
        <template v-else-if="current?.builtin">Built-in definitions are read-only. The format shown is the default for a new clone.</template>
        <template v-else>Only the owner or an Administrator can edit this definition. Clone it to make your own copy.</template>
      </div>
      <div v-if="error || notice || conflict" class="feedback" aria-live="polite">
        <p v-if="error" class="error" role="alert">{{ error }}</p>
        <p v-if="notice" class="success">{{ notice }}</p>
        <div v-if="conflict" class="actions">
          <span>Your draft is still here.</span>
          <button class="btn" :disabled="!!busy" @click="openPanel('Compare changes')">Compare with latest</button>
          <button class="btn" :disabled="!!busy" @click="mayLeave() && load()">Reload latest</button>
        </div>
      </div>
      <div class="layout">
        <form id="evidence-form" novalidate @submit.prevent="submit('save')">
          <fieldset class="card" :disabled="!!busy">
            <h2>Definition</h2>
            <div class="form-grid">
              <label class="field">Name
                <input id="type-name" v-model="draft.name" required maxlength="120" :readonly="!canSave"
                  placeholder="e.g. Payment gateway requests" />
              </label>
              <label class="field">File format
                <select id="format" v-model="draft.file_format" required :disabled="!editable">
                  <option disabled value="">Choose a format</option>
                  <option v-for="(label, key) in formats" :key="key" :value="key">{{ label }}</option>
                </select>
              </label>
            </div>
            <label class="field">
              <span>Description <small>{{ draft.description.length }} / 2000</small></span>
              <textarea id="description" v-model="draft.description" rows="3" required maxlength="2000" :readonly="!editable"
                placeholder="What does this file contain and where does it come from?" />
            </label>
            <EvidencePositionEditor v-if="draft.file_format === 'pos'" id="positions" ref="positions" tabindex="-1"
              v-model="draft.positions" :readonly="!editable" />
            <p v-else-if="draft.positions.length" class="banner">
              Saving this format will remove the fixed-width layout from the new revision. Choose POS again to keep it.
            </p>
          </fieldset>
          <fieldset class="card" :disabled="!!busy">
            <h2>Investigation guidance</h2>
            <label v-for="item in instructions" :key="item.key" class="field">
              <span>{{ item.label }} <small>{{ draft[item.key].length }} / 4000</small></span>
              <span v-if="editable" class="muted">{{ item.hint }}</span>
              <textarea :id="item.key" v-model="draft[item.key]" rows="5" required maxlength="4000"
                :placeholder="item.example" :readonly="!editable" />
            </label>
          </fieldset>
        </form>
        <aside class="card summary">
          <h2>Definition summary</h2>
          <dl>
            <div><dt>Format</dt><dd>{{ draft.file_format ? formats[draft.file_format] : 'Choose a format' }}</dd></div>
            <div><dt>Owner</dt><dd>{{ owner }}</dd></div>
            <div><dt>Revision</dt><dd>{{ creating ? 'New' : current?.revision.number }}</dd></div>
          </dl>
          <RouterLink v-if="current?.cloned_from_type_id && !creating"
            :to="{ name: 'evidence-type-detail', params: { id: current.cloned_from_type_id }, query: { revision: current.cloned_from_revision_id } }">
            View original revision
          </RouterLink>
          <div v-if="canSave" class="progress">
            <div class="progress-label">
              <strong>{{ progressLabel }}</strong>
              <span>{{ checks.length - unfinished.length }} / {{ checks.length }}</span>
            </div>
            <progress :value="checks.length - unfinished.length" :max="checks.length" aria-label="Fields complete" />
            <ul>
              <li v-for="check in checks" :key="check.id">
                <button type="button" :class="{ done: check.done }" :disabled="!!busy"
                  @click="focusInput(check.id)">
                  <span aria-hidden="true">{{ check.done ? '✓' : '○' }}</span>
                  {{ check.label }}<span class="sr-only">{{ check.done ? ' complete' : ' incomplete' }}</span>
                </button>
              </li>
            </ul>
            <span v-if="dirty" class="unsaved">Unsaved changes</span>
          </div>
          <div v-if="current" class="history">
            <button class="btn" :disabled="!!busy" @click="openPanel('Compare changes')">Compare changes</button>
            <button v-if="!cloning" class="btn" :disabled="!!busy" @click="openPanel('Revision history')">
              Revision history <span class="pill">{{ current.revision_count }}</span>
            </button>
            <button v-if="!cloning" class="btn" :disabled="!!busy" @click="openPanel('Audit history')">
              Audit history <span class="pill">{{ current.event_count }}</span>
            </button>
          </div>
        </aside>
      </div>
      <dialog v-if="current" ref="dialog" aria-labelledby="history-heading" @close="comparisonRequest?.abort()">
        <header class="dialog-header">
          <h2 id="history-heading">{{ panel }}</h2>
          <button class="btn" @click="dialog?.close()">Close</button>
        </header>
        <template v-if="panel === 'Compare changes'">
          <label class="field">Compare against
            <select v-model="compareId" @change="compare">
              <option v-if="!current.deleted_at" value="">Latest saved revision</option>
              <option v-for="revision in current.revisions" :key="revision.id" :value="revision.id">
                Revision {{ revision.number }} · {{ revision.created_by }} · {{ dateLabel(revision.created_at) }}
              </option>
            </select>
          </label>
          <p v-if="comparing" role="status">Loading comparison…</p>
          <p v-else-if="compareError" class="error" role="alert">{{ compareError }}</p>
          <template v-else-if="comparison">
            <p v-if="!differences.length" class="muted">No differences from revision {{ comparison.revision.number }}.</p>
            <section v-for="change in differences" :key="change.label" class="change">
              <h3>{{ change.label }}</h3>
              <div class="form-grid">
                <div><small>Revision {{ comparison.revision.number }}</small><p>{{ change.before || 'Empty' }}</p></div>
                <div><small>{{ dirty || cloning ? 'Working copy' : 'Revision ' + current.revision.number }}</small><p>{{ change.after || 'Empty' }}</p></div>
              </div>
            </section>
          </template>
        </template>
        <template v-else-if="panel === 'Revision history'">
          <p v-if="current.revision_count > current.revisions.length" class="muted">Showing the latest {{ current.revisions.length }} revisions.</p>
          <div v-for="revision in current.revisions" :key="revision.id" class="entry">
            <div>
              <strong>Revision {{ revision.number }}</strong>
              <span v-if="revision.id === current.head_revision_id" class="pill">Latest</span>
              <p>{{ revision.created_by }} · {{ dateLabel(revision.created_at) }}</p>
            </div>
            <span v-if="revision.id === current.revision.id" class="success">Viewing</span>
            <RouterLink v-else :to="{ path: route.path, query: { revision: revision.id } }">View revision</RouterLink>
          </div>
        </template>
        <template v-else>
          <p v-if="!current.events.length" class="muted">No authoring activity recorded.</p>
          <p v-else-if="current.event_count > current.events.length" class="muted">Showing the latest {{ current.events.length }} events.</p>
          <div v-for="event in current.events" :key="event.id" class="entry">
            <div>
              <strong>{{ event.actor_userid }} {{ actions[event.action] || event.action }} {{ event.details.name }}</strong>
              <p>{{ dateLabel(event.created_at) }}</p>
            </div>
            <RouterLink v-if="event.revision_id !== current.revision.id" :to="{ path: route.path, query: { revision: event.revision_id } }">
              {{ revisionLabel(event.revision_id) }}
            </RouterLink>
            <span v-else class="success">Revision {{ current.revision.number }}</span>
          </div>
        </template>
      </dialog>
    </template>
  </section>
</template>

<style scoped>
.builder { overflow-wrap: anywhere; grid-template-columns: minmax(0, 1fr); }
.view-header, .dialog-header, .entry, .progress-label, dl div { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .6rem; }
.btn.test { background: #19496a; border-color: #5599cc; color: #e5f5ff; font-weight: 600; }
.back { display: inline-block; font-size: .86rem; margin-bottom: .5rem; }
.builder p { line-height: 1.5; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 18rem; gap: 1rem; align-items: start; }
form, fieldset, .history, .feedback { display: grid; gap: 1rem; margin: 0; min-width: 0; }
fieldset { grid-template-columns: minmax(0, 1fr); }
fieldset h2, dialog h2, .feedback p { margin: 0; }
fieldset .form-grid { grid-template-columns: 1.3fr 1fr; }
.field > span:first-child { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .25rem; }
.field, .field > span:first-child { color: #e4edf4; font-weight: 600; }
.field small, .field .muted { font-weight: 400; color: #a9becc; }
.field .muted { font-size: .83rem; line-height: 1.5; }
.field input, .field select, textarea { font-weight: 400; font-size: .95rem; }
textarea { display: block; resize: vertical; min-height: 5rem; width: 100%; font-family: inherit; color: #e8edf2; line-height: 1.5; padding: .7rem .75rem; border-radius: .45rem; background: #17232d; border: 1px solid #344553; }
.field :is(input, select, textarea):focus { outline: 2px solid #6bd7bb; outline-offset: 2px; }
.field :is(input, textarea):read-only, .field select:disabled { background: #111a22; opacity: 1; }
.banner, .feedback { background: #162d3c; color: #c7e3f6; border-left: 3px solid #6cbaec; padding: .85rem 1rem; font-size: .92rem; line-height: 1.5; }
.feedback { white-space: pre-line; }
.summary { position: sticky; top: 1rem; border-top: 3px solid #6bd7bb; font-size: .87rem; }
dl { display: grid; gap: .6rem; }
dt { color: #aebbc7; }
dd { margin: 0; }
.progress, .history { border-top: 1px solid #364b5a; padding-top: 1rem; margin-top: 1rem; }
progress { width: 100%; accent-color: #6bd7bb; height: .6rem; margin-top: .6rem; }
ul { list-style: none; margin: .6rem 0 0; padding: 0; }
li button { text-align: left; padding: .35rem 0; background: transparent; border: 0; color: #c4d3de; cursor: pointer; }
li button:hover { text-decoration: underline; }
li button span:first-child { display: inline-block; width: 1.25rem; font-weight: 700; }
.done span:first-child { color: #6bd7bb; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
.unsaved { display: block; color: #ffc77b; margin-top: .6rem; }
.history { gap: .55rem; }
.history button { display: flex; align-items: center; justify-content: space-between; text-align: left; }
.btn:hover:not(:disabled) { border-color: currentColor; }
dialog { color: inherit; background: #131f28; border: 1px solid #557186; border-radius: .7rem; width: min(52rem, 94vw); max-height: 85vh; padding: 0 1.25rem 1.25rem; }
dialog::backdrop { background: #070f17bf; }
.dialog-header { position: sticky; top: 0; background: #131f28; padding: 1rem 0; }
.dialog-header h2 { font-size: 1.25rem; }
.entry { padding: .8rem 0; border-top: 1px solid #344553; font-size: .9rem; }
.entry p { color: #aebbc7; margin: .25rem 0 0; }
.entry .pill { margin-left: .5rem; }
.change h3 { font-size: .95rem; margin-bottom: .5rem; }
.change .form-grid > div { padding: .85rem; background: #152c39; border-radius: .4rem; }
.change .form-grid > div + div { background: #14302d; }
.change p { margin: .4rem 0 0; font-size: .9rem; white-space: pre-wrap; }
.change small { color: #b6cddb; }
@media (max-width: 1230px) {
  .layout { grid-template-columns: minmax(0, 1fr); }
  .summary { position: static; }
}
@media (max-width: 940px) {
  fieldset .form-grid { grid-template-columns: minmax(0, 1fr); }
}
</style>
