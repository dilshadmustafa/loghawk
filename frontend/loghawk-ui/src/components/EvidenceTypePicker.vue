<script lang="ts">
export function useEvidenceFiles() {
  const evidenceType = ref<EvidenceTypeSummary>();
  const candidates = ref<File[]>([]);
  const extensions = computed(() => evidenceType.value?.extensions ?? defaultEvidenceExtensions);
  const accept = computed(() => extensions.value.map(extension => "." + extension).join(","));
  const acceptsPointer = computed(() => extensions.value.includes("json") && evidenceType.value?.id !== "config-json");
  const files = computed(() => candidates.value.filter(file =>
    extensions.value.some(extension => file.name.toLowerCase().endsWith("." + extension))));
  const ignoredFiles = computed(() => candidates.value.length - files.value.length);
  function chooseFiles(event: Event) {
    candidates.value = Array.from((event.target as HTMLInputElement).files ?? []);
  }
  return { evidenceType, candidates, files, ignoredFiles, chooseFiles, accept, acceptsPointer };
}
</script>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useRoute } from "vue-router";
import { defaultEvidenceExtensions, evidenceLabels, listEvidenceTypes } from "../services/api";
import type { EvidenceTypeSummary, InvestigationSource } from "../types/api";

const props = defineProps<{ disabled?: boolean; source?: InvestigationSource }>();
const choice = defineModel<EvidenceTypeSummary>();
const route = useRoute();
const trigger = ref<HTMLButtonElement>();
const menu = ref<HTMLDialogElement>();
const search = ref<HTMLInputElement>();
const query = ref("");
const items = ref<EvidenceTypeSummary[]>([]);
const loading = ref(false);
const error = ref("");
let controller: AbortController | undefined;

const selectedId = computed(() => choice.value?.id ?? props.source?.evidence_type ?? "other");
const label = computed(() => choice.value?.name || props.source?.evidence_type_name ||
  evidenceLabels[selectedId.value] || selectedId.value);
const searchName = computed(() => query.value.trim());
const groups = computed(() => {
  const result: { label: string; types: EvidenceTypeSummary[] }[] = [
    { label: "Built-in", types: [] }, { label: "My evidence types", types: [] },
    { label: "Shared evidence types", types: [] },
  ];
  const term = searchName.value.toLowerCase().replace(/^\./, "");
  for (const type of items.value) {
    const keys = [type.name, type.file_format, ...type.extensions, type.userid];
    if (type.id === "source-code") keys.push("terraform");
    if (keys.some(key => key.toLowerCase().includes(term))) {
      const index = type.builtin ? 0 : type.userid === route.meta.sessionUser?.userid ? 1 : 2;
      result[index].types.push(type);
    }
  }
  return result.filter(group => group.types.length);
});

function compatible(type: EvidenceTypeSummary) {
  if (!props.source) return true;
  if (props.source.format === "collector") return Object.hasOwn(evidenceLabels, type.id);
  return type.extensions.some(ext => props.source!.name.toLowerCase().endsWith("." + ext));
}
function choose(type: EvidenceTypeSummary) {
  if (props.disabled || !compatible(type)) return;
  choice.value = type;
  menu.value?.close();
}
async function refresh() {
  if (!menu.value?.open || document.hidden) return;
  controller?.abort();
  controller = new AbortController();
  const { signal } = controller;
  loading.value = true;
  error.value = "";
  try {
    const catalog = new Map<string, EvidenceTypeSummary>();
    let offset = 0;
    while (!signal.aborted) {
      const page = await listEvidenceTypes("", "all", offset, signal);
      if (signal.aborted) return;
      for (const type of page.items) catalog.set(type.id, type);
      offset += page.items.length;
      if (!page.items.length || offset >= page.total) break;
    }
    items.value = [...catalog.values()];
  } catch (e) {
    if (!signal.aborted) error.value = String(e);
  } finally {
    if (!signal.aborted) loading.value = false;
  }
}

function position() {
  const dialog = menu.value;
  const rect = trigger.value?.getBoundingClientRect();
  if (!dialog || !rect) return;
  const below = window.innerHeight - rect.bottom - 12;
  const above = rect.top - 12;
  const compact = Math.max(above, below) < 300;
  const upward = above > below && below < 350;
  const start = upward ? window.innerHeight - rect.top : rect.bottom;
  dialog.style.left = Math.max(8, Math.min(rect.left, window.innerWidth - dialog.offsetWidth - 8)) + "px";
  dialog.style.top = compact ? "8px" : upward ? "auto" : start + 4 + "px";
  dialog.style.bottom = !compact && upward ? start + 4 + "px" : "auto";
  dialog.style.maxHeight = (compact ? window.innerHeight - 16 : upward ? above : below) + "px";
}
function open() {
  if (props.disabled || !menu.value) return;
  query.value = "";
  menu.value.showModal();
  position();
  search.value?.focus({ preventScroll: true });
  window.addEventListener("resize", position);
  window.addEventListener("focus", refresh);
  document.addEventListener("visibilitychange", refresh);
  void refresh();
}
function close() {
  controller?.abort();
  window.removeEventListener("resize", position);
  window.removeEventListener("focus", refresh);
  document.removeEventListener("visibilitychange", refresh);
}
watch(() => props.disabled, disabled => { if (disabled) menu.value?.close(); });
onBeforeUnmount(close);
</script>

<template>
  <div class="picker">
    <span>Evidence type</span>
    <button ref="trigger" type="button" class="trigger" :disabled="disabled" aria-haspopup="dialog"
      :aria-label="'Evidence type, ' + label" @click="open">
      <span>{{ label }} <small v-if="choice && !choice.builtin">· {{ choice.userid }} · v{{ choice.revision.number }}</small></span>
      <span aria-hidden="true">▾</span>
    </button>
    <small v-if="!source" class="muted">Accepts {{ (choice?.extensions || defaultEvidenceExtensions).map(ext => "." + ext).join(", ") }}</small>
    <dialog ref="menu" class="type-menu" aria-label="Choose evidence type" @close="close" @click.self="menu?.close()">
      <div class="panel">
        <div class="search-row">
          <input ref="search" v-model="query" type="search" maxlength="120" aria-label="Search evidence types"
            placeholder="Search by name, format or owner" />
          <button type="button" aria-label="Close" @click="menu?.close()">×</button>
        </div>
        <RouterLink class="create" :to="{ name: 'evidence-type-create' }" target="_blank" rel="noopener">
          <span>＋ Create New Evidence Type</span><span aria-hidden="true">↗</span>
        </RouterLink>
        <div class="results">
          <p v-if="loading" role="status">Loading evidence types…</p>
          <p v-else-if="error" role="alert">{{ error }} <button type="button" @click="refresh">Retry</button></p>
          <template v-else-if="!groups.length">
            <p role="status">No matching evidence types.</p>
            <RouterLink v-if="searchName" class="create" :to="{ name: 'evidence-type-create', query: { name: searchName } }"
              target="_blank" rel="noopener">Create “{{ searchName }}” ↗</RouterLink>
          </template>
          <section v-for="group in groups" v-else :key="group.label">
            <h4>{{ group.label }}</h4>
            <button v-for="type in group.types" :key="type.id" type="button" class="option"
              :aria-pressed="selectedId === type.id" :disabled="!compatible(type)" @click="choose(type)">
              <span>{{ type.name }} <span v-if="selectedId === type.id" aria-hidden="true">✓</span></span>
              <small v-if="!compatible(type)">Incompatible source</small>
              <small v-else-if="!type.builtin">{{ type.userid }} · {{ type.file_format.toUpperCase() }} · v{{ type.revision.number }}</small>
              <small v-else>{{ Object.hasOwn(evidenceLabels, type.id) ? "Multiple formats" : type.extensions.length > 3 ? "Code files" : type.extensions.join(", ").toUpperCase() }}</small>
            </button>
          </section>
        </div>
      </div>
    </dialog>
  </div>
</template>

<style scoped>
.picker { display: grid; gap: .4rem; min-width: 0; overflow-wrap: anywhere; font-weight: 600; }
.picker small { font-weight: 400; }
.trigger, .option, .create, .search-row { display: flex; align-items: center; justify-content: space-between; gap: .6rem; text-align: left; }
.trigger, .type-menu { background: #182630; color: #eef5fb; border: 1px solid #507880; border-radius: .55rem; }
.trigger { width: 100%; padding: .8rem; white-space: normal; }
.type-menu { position: fixed; margin: 0; padding: 0; overflow: hidden; color-scheme: dark; width: min(26rem, 100vw - 16px); box-shadow: 0 12px 35px #0008; }
.type-menu::backdrop { background: #050b1240; }
.type-menu[open] { display: flex; flex-direction: column; }
.panel { display: flex; flex-direction: column; min-height: 0; gap: .5rem; padding: .65rem; }
.search-row, .create { flex-shrink: 0; }
.search-row input, .search-row button {
  background: #131f28;
  color: #eef5fb;
  border: 1px solid #507880;
  border-radius: .4rem;
}
.search-row input { min-width: 0; flex: 1; padding: .5rem .65rem; }
.search-row input::placeholder { color: #a4baca; opacity: 1; }
.search-row button { padding: .5rem .75rem; cursor: pointer; }
.search-row button:hover { background: #245475; }
.create { color: #bde3ff; background: #143b60; border: 1px solid #488ac9; border-radius: .4rem; padding: .65rem; text-decoration: none; }
.create:hover, .option:hover:enabled { background: #245475; }
.results { min-height: 0; overflow-y: auto; overscroll-behavior: contain; }
.results h4 { margin: .6rem .5rem .25rem; color: #a4baca; font-size: .8rem; text-transform: uppercase; }
.option { width: 100%; color: #eef5fb; cursor: pointer; background: transparent; border: 1px solid transparent; border-radius: .35rem; padding: .6rem .5rem; white-space: normal; }
.option[aria-pressed=true] { background: #163936; color: #99f3dd; border-color: #4bbda6; }
.option small { color: #bad0de; text-align: right; }
.option:disabled, .option:disabled small { color: #9bafbd; cursor: not-allowed; opacity: 1; }
.type-menu :focus-visible { outline: 2px solid #90d4ff; outline-offset: -2px; }
</style>
