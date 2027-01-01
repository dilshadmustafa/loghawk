<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue";
import { previewEvidenceType } from "../services/api";
import type { EvidenceFormat, EvidenceParsingResult, EvidencePosition, EvidencePreviewRecord } from "../types/api";

const props = defineProps<{
  name: string;
  format: EvidenceFormat;
  positions: EvidencePosition[];
  builtinId?: string;
}>();
defineEmits<{ close: [] }>();

const dialog = ref<HTMLDialogElement>();
const picker = ref<HTMLInputElement>();
const file = shallowRef<File>();
const text = ref("");
const path = ref("");
const pasting = ref(false);
const dragging = ref(false);
const busy = ref(false);
const error = ref("");
const result = shallowRef<EvidenceParsingResult>();
const panels = ["Structured Data", "Record Details", "Warnings"] as const;
const panel = ref<typeof panels[number]>(panels[0]);
let request: AbortController | undefined;

const flexible = ["stage-a", "stage-b", "stage-c", "raw-logs", "other"].includes(props.builtinId ?? "");
const textFormats: EvidenceFormat[] = ["json", "jsonl", "csv", "log", "txt"];
const importFormats: EvidenceFormat[] = [...textFormats, "parquet"];
const canPaste = flexible || !["parquet", "pdf", "docx"].includes(props.format);
const pasteFormat = ref<EvidenceFormat>(textFormats.includes(props.format) ? props.format : "json");
const format = computed(() => {
  if (!flexible) return props.format;
  if (pasting.value) return pasteFormat.value;
  return importFormats.find(fmt => file.value?.name.toLowerCase().endsWith("." + fmt)) ?? props.format;
});
const accept = flexible ? importFormats.map(fmt => "." + fmt).join(",")
  : props.builtinId === "source-code" ? undefined
  : props.format === "pos" ? ".pos,.dat,.txt" : props.format === "yaml" ? ".yaml,.yml" : "." + props.format;
const jsonRecords = computed(() => format.value === "json" && props.builtinId !== "config-json");
const ready = computed(() => pasting.value ? text.value.length > 0 : !!file.value);
const columns = computed(() => {
  const rows = result.value?.records ?? [];
  if (!rows.every(row => !row.excerpt && ["record", "fixed_width", "configuration"].includes(row.record_kind))) return [];
  const names = new Set(rows.flatMap(row => Object.keys(row.fields)));
  // Wide records are easier to inspect one at a time.
  return names.size <= 12 ? [...names] : [];
});

function resetResults() {
  error.value = "";
  result.value = undefined;
  panel.value = panels[0];
}
watch([pasting, pasteFormat, path, text, file], resetResults, { flush: "sync" });
watch(jsonRecords, enabled => { if (!enabled) path.value = ""; });
function choose(files?: FileList | null) {
  dragging.value = false;
  if (busy.value || !files?.length) return;
  resetResults();
  file.value = undefined;
  const chosen = files[0];
  if (files.length !== 1) error.value = "Choose one sample file at a time.";
  else if (accept && !accept.split(",").some(ext => chosen.name.toLowerCase().endsWith(ext))) {
    error.value = "Choose a file ending in " + accept.split(",").join(", ") + ".";
  } else {
    file.value = chosen;
  }
  if (picker.value) picker.value.value = "";
}
async function run() {
  if (busy.value || !ready.value) return;
  const sample = pasting.value ? new File([text.value], "sample." + format.value) : file.value;
  if (!sample) return;
  resetResults();
  busy.value = true;
  request = new AbortController();
  const { signal } = request;
  try {
    const data = await previewEvidenceType(sample, {
      file_format: format.value, builtin_id: props.builtinId,
      positions: format.value === "pos" ? props.positions : [],
      record_path: jsonRecords.value && path.value ? path.value : undefined,
    }, signal);
    if (signal.aborted) return;
    result.value = data;
    if (!data.records.length && data.warning_count) panel.value = "Warnings";
  } catch (e) {
    if (!signal.aborted) error.value = e instanceof Error ? e.message : String(e);
  } finally {
    busy.value = false;
  }
}
function locationOf({ location: loc }: EvidencePreviewRecord) {
  return [
    Array.isArray(loc.section) && loc.section.join(" / "),
    loc.page_number && "Page " + loc.page_number,
    loc.table_number && "Table " + loc.table_number,
    loc.row_number && "Row " + loc.row_number,
    loc.paragraph_number && "Paragraph " + loc.paragraph_number,
    loc.document_number && "Document " + loc.document_number,
    loc.line_number && "Line " + loc.line_number,
    loc.path,
  ].filter(Boolean).join(" · ") || "—";
}
function display(value: unknown): string {
  if (value === undefined) return "—";
  if (typeof value === "string") return value === "" ? '""' : value;
  return JSON.stringify(value);
}
function summary(row: EvidencePreviewRecord) {
  const { fields, record_kind: kind } = row;
  if (row.excerpt) return row.excerpt + "…";
  if (kind === "table_row" && Array.isArray(fields.cells)) return fields.cells.map(display).join("  |  ");
  if (["line", "source_code", "heading", "paragraph", "page_text"].includes(kind)) return display(fields.text);
  return display(fields);
}

onMounted(() => dialog.value?.showModal());
onBeforeUnmount(() => request?.abort());
</script>

<template>
  <dialog ref="dialog" aria-labelledby="preview-title" @close="$emit('close')">
    <header>
      <div>
        <h2 id="preview-title">Test Parsing</h2>
        <span class="muted">{{ name.trim() || 'Unsaved draft' }} · {{ format.toUpperCase() }}</span>
      </div>
      <button type="button" class="btn" @click="dialog?.close()">Close</button>
    </header>
    <form @submit.prevent="run">
      <fieldset :disabled="busy">
        <div v-if="canPaste" class="actions" role="group" aria-label="Sample source">
          <button type="button" class="toggle" :aria-pressed="!pasting" @click="pasting = false">Choose file</button>
          <button type="button" class="toggle" :aria-pressed="pasting" @click="pasting = true">Paste sample text</button>
          <label v-if="flexible && pasting" class="field">Format
            <select v-model="pasteFormat"><option v-for="fmt in textFormats" :key="fmt" :value="fmt">{{ fmt.toUpperCase() }}</option></select>
          </label>
        </div>
        <label v-if="pasting" class="field">Sample text
          <textarea v-model="text" rows="5" spellcheck="false" placeholder="Paste a sample here. Spaces and blank lines are preserved." />
        </label>
        <template v-else>
          <input ref="picker" type="file" hidden :accept="accept" @change="choose(picker?.files)" />
          <button type="button" class="drop" :class="{ dragging }" @click="picker?.click()"
            @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="choose($event.dataTransfer?.files)">
            <strong v-if="file">{{ file.name }} · {{ (file.size / 1024).toFixed(1) }} KB</strong>
            <strong v-else>Drop a sample file here</strong>
            <span>{{ file ? 'Choose a different file' : 'Browse files' }}</span>
            <small v-if="!file">{{ accept?.replaceAll(',', ' · ') || 'Source code or plain text' }}</small>
          </button>
        </template>
        <label v-if="jsonRecords" class="field">Nested JSON record path (optional)
          <input v-model="path" placeholder="/incidents" maxlength="1024" />
          <span>Use a JSON Pointer if the records are inside another object.</span>
        </label>
      </fieldset>
      <div class="run">
        <span class="muted">LogHawk checks the full sample on the server without saving it or sending it to AI.</span>
        <button type="submit" class="btn primary" :disabled="busy || !ready">{{ busy ? 'Parsing…' : 'Run Preview' }}</button>
      </div>
    </form>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <section v-if="result" aria-label="Preview results">
      <div class="stats" role="status">
        <strong :class="result.warning_count ? 'warning' : 'success'">
          {{ result.warning_count ? 'Parsed with warnings' : 'Parsing successful' }}
        </strong>
        <span v-if="result.page_count">Pages <b>{{ result.page_count }}</b></span>
        <span v-if="['pdf', 'docx'].includes(format)">Tables <b>{{ result.table_count }}</b></span>
        <span>Records <b>{{ result.total_records }}</b></span>
        <span>Warnings <b>{{ result.warning_count }}</b></span>
      </div>
      <div class="actions" role="group" aria-label="Preview view">
        <button v-for="tab in panels" :key="tab" type="button" class="toggle" :aria-pressed="panel === tab"
          @click="panel = tab">{{ tab }}</button>
      </div>
      <template v-if="panel === 'Warnings'">
        <p v-if="!result.warning_count">No extraction warnings.</p>
        <p v-for="row in result.warnings" :key="row.record_number" class="warning">
          {{ locationOf(row) }} · {{ row.excerpt || row.fields.warning }}
        </p>
        <p v-if="result.warning_count > result.warnings.length" class="muted">
          {{ result.warning_count - result.warnings.length }} additional warnings fall outside the preview.
        </p>
      </template>
      <template v-else>
        <p class="muted">Showing {{ result.records.length }} of {{ result.total_records }} records.
          <span v-if="result.response_limited">The preview reached its response size limit.</span>
        </p>
        <div v-if="panel === 'Structured Data' && result.records.length" class="table-wrap" tabindex="0" aria-label="Extracted records">
          <table>
            <thead><tr>
              <th>Record</th><th>Location</th>
              <th v-for="col in columns" :key="col" class="column">{{ col }}</th>
              <th v-if="!columns.length">Extracted data</th>
            </tr></thead>
            <tbody>
              <tr v-for="row in result.records" :key="row.record_number">
                <td>{{ row.record_number }}</td>
                <td>{{ locationOf(row) }}</td>
                <td v-for="col in columns" :key="col"><code>{{ display(Object.hasOwn(row.fields, col) ? row.fields[col] : undefined) }}</code></td>
                <td v-if="!columns.length">
                  <small v-if="row.excerpt" class="warning">Excerpt only</small>
                  <code>{{ summary(row) }}</code>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <template v-else>
          <details v-for="row in result.records" :key="row.record_number">
            <summary>Record {{ row.record_number }} · {{ locationOf(row) }}<span v-if="row.excerpt"> · Excerpt only</span></summary>
            <pre>{{ JSON.stringify(row, null, 2) }}</pre>
          </details>
        </template>
      </template>
    </section>
  </dialog>
</template>

<style scoped>
dialog { width: min(62rem, 95vw); max-height: 90dvh; padding: 0 1.35rem 1.35rem; border-radius: .8rem; border: 1px solid #557186; color: #e4edf4; background: #131f28; font-size: .9rem; line-height: 1.5; overflow-wrap: anywhere; }
dialog::backdrop { background: #070f17c9; }
header, .run, .stats { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .8rem; }
header { position: sticky; top: 0; padding: 1.1rem 0; background: #131f28; border-bottom: 1px solid #344553; z-index: 1; }
header div { flex: 1; min-width: 0; }
h2 { font-size: 1.3rem; margin: 0; }
form, fieldset, .drop { display: grid; grid-template-columns: minmax(0, 1fr); gap: .85rem; }
form, section { margin-top: 1rem; }
fieldset { min-width: 0; margin: 0; padding: 0; border: 0; }
.actions .field { display: flex; align-items: center; }
.actions select { padding: .4rem .65rem; }
.toggle { border: 1px solid transparent; background: transparent; color: #c0cfdb; border-radius: .4rem; padding: .45rem .7rem; cursor: pointer; }
.toggle[aria-pressed=true] { border-color: #488ab4; color: #def1ff; background: #1a415e; }
.drop { padding: 1rem; gap: .25rem; justify-items: center; color: inherit; background: #162b3b; border: 1px dashed #659abc; border-radius: .5rem; cursor: pointer; }
.drop strong { overflow-wrap: anywhere; max-width: 100%; }
.drop span { color: #95d7ff; text-decoration: underline; text-underline-offset: .15rem; }
.drop small { color: #b6cddb; }
.drop.dragging, .drop:hover, .toggle:hover { background: #214762; }
textarea, pre { margin: 0; padding: .8rem; font: .88rem/1.55 ui-monospace, monospace; color: #deedf5; background: #101b23; border: 1px solid #344553; border-radius: .4rem; white-space: pre-wrap; overflow-wrap: anywhere; }
textarea { width: 100%; resize: vertical; }
.run span { flex: 1 1 17rem; font-size: .84rem; }
.stats { background: #172c39; border-radius: .4rem; padding: .85rem 1rem; margin-bottom: .9rem; }
.stats b { margin-left: .25rem; }
.warning { color: #ffca7e; }
.error { padding: .75rem; border-left: 3px solid #ff9999; background: #361f26; }
.table-wrap { max-height: 41dvh; overflow: auto; }
th { background: #1d3444; position: sticky; top: 0; }
th.column { text-transform: none; letter-spacing: normal; }
td, th { min-width: 8rem; max-width: 34rem; }
td:first-child, th:first-child { min-width: auto; width: 4rem; }
td:nth-child(2) { width: 11rem; color: #afc9d8; }
code { display: block; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 12rem; overflow: auto; }
details { padding: .7rem 0; border-top: 1px solid #344553; }
summary { cursor: pointer; color: #9bd6ff; }
pre { margin-top: .6rem; }
:focus-visible { outline: 2px solid #6bd7bb; outline-offset: 2px; }
@media (max-width: 600px) {
  dialog { padding: 0 .85rem .85rem; }
  .actions { gap: .2rem; }
  .toggle { padding: .45rem; }
  .run .btn { width: 100%; }
}
</style>
