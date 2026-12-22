<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref } from "vue";
import { inspectRemediationPreparationTask, listRemediationPreparationTasks } from "../services/api";
import type { RemediationTaskContract, RemediationTaskOption } from "../types/api";
const props = defineProps<{ planId: string; revisionId: string; kind: "remediation" | "rollback" | "verification"; number?: number; modelValue: string | null; selectedName?: string; noneSelected: boolean; disabled?: boolean }>();
const emit = defineEmits<{ select: [value: RemediationTaskContract | null]; busy: [value: boolean] }>();
const root = ref<HTMLElement | null>(null), input = ref<HTMLInputElement | null>(null);
const open = ref(false), search = ref(""), items = ref<RemediationTaskOption[]>([]);
const loading = ref(false), inspecting = ref(false), error = ref(""), next = ref<number | null>(null);
const title = computed(() => props.kind === "remediation" ? "Remediation" : props.kind === "rollback" ? "Rollback" : "Verification" + (props.number ? " " + props.number : ""));
const selected = computed(() => props.noneSelected ? "None" : props.selectedName || props.modelValue || "Choose a task…");
let generation = 0, disposed = false, debounce: number | undefined, searchTimeout: number | undefined, inspectTimeout: number | undefined;
let searchController: AbortController | undefined, inspectController: AbortController | undefined;
const message = (e: unknown) => e instanceof Error ? e.message : String(e);
async function load(offset = 0) {
  searchController?.abort(); window.clearTimeout(searchTimeout);
  const current = ++generation, controller = new AbortController(); searchController = controller;
  searchTimeout = window.setTimeout(() => controller.abort(), 20000);
  loading.value = true; error.value = "";
  if (!offset) { items.value = []; next.value = null; }
  try {
    const result = await listRemediationPreparationTasks(props.planId, props.revisionId, props.kind, search.value, offset, controller.signal);
    if (disposed || current !== generation) return;
    items.value = offset ? [...items.value, ...result.tasks] : result.tasks; next.value = result.next_offset;
  } catch (e) { if (!disposed && current === generation) error.value = message(e); }
  finally { if (current === generation) { window.clearTimeout(searchTimeout); loading.value = false; } }
}
async function toggle() {
  open.value = !open.value;
  if (open.value) { void load(); await nextTick(); input.value?.focus(); }
}
function searchLater() {
  ++generation; searchController?.abort(); window.clearTimeout(searchTimeout); window.clearTimeout(debounce);
  loading.value = true; items.value = []; next.value = null;
  debounce = window.setTimeout(() => void load(), 250);
}
async function select(item: RemediationTaskOption | null) {
  if (props.disabled || inspecting.value) return;
  if (!item && props.kind === "remediation") return;
  if (!item) { emit("select", null); open.value = false; return; }
  inspecting.value = true; emit("busy", true); error.value = "";
  const controller = new AbortController(); inspectController = controller;
  inspectTimeout = window.setTimeout(() => controller.abort(), 20000);
  try {
    const result = await inspectRemediationPreparationTask(props.planId, props.revisionId, item.task_ref, controller.signal);
    if (disposed) return;
    if (result.binding.task_kind !== (props.kind === "verification" ? "collector" : props.kind)) throw new Error("The task kind does not match this selection.");
    emit("select", result); open.value = false;
  } catch (e) { if (!disposed) error.value = message(e); }
  finally { window.clearTimeout(inspectTimeout); inspecting.value = false; emit("busy", false); }
}
function outside(event: PointerEvent) { if (!root.value?.contains(event.target as Node)) open.value = false; }
document.addEventListener("pointerdown", outside);
onBeforeUnmount(() => {
  disposed = true; ++generation; searchController?.abort(); inspectController?.abort();
  window.clearTimeout(debounce); window.clearTimeout(searchTimeout); window.clearTimeout(inspectTimeout);
  document.removeEventListener("pointerdown", outside); if (inspecting.value) emit("busy", false);
});
</script>

<template>
  <div ref="root" class="task-picker" @keydown.esc.prevent="open = false">
    <span class="label">{{ title }} <small>{{ kind === 'remediation' ? 'Required' : 'Optional' }}</small></span>
    <button class="trigger" type="button" :aria-label="title + ' task: ' + selected" :aria-expanded="open" :disabled="disabled || inspecting" @click="toggle"><span>{{ selected }}</span><span aria-hidden="true">▾</span></button>
    <div v-if="open" class="menu">
      <label class="search">Search {{ title.toLowerCase() }} tasks<input ref="input" v-model="search" type="search" maxlength="300" :disabled="disabled || inspecting" @input="searchLater" /></label>
      <button v-if="kind !== 'remediation'" class="option none" type="button" :aria-pressed="noneSelected" :disabled="disabled || inspecting" @click="select(null)"><strong>None</strong><small>{{ kind === 'rollback' ? 'Do not include a rollback task.' : 'Remove this verification check.' }}</small></button>
      <ul><li v-for="item in items" :key="item.task_ref"><button class="option" type="button" :aria-pressed="!noneSelected && modelValue === item.task_ref" :disabled="disabled || inspecting" @click="select(item)"><strong>{{ item.name }}</strong><small>{{ item.task_ref.startsWith('builtin:') ? 'Built-in' : 'Custom' }} · Version {{ item.version }} · {{ item.policy }}</small><small class="description">{{ item.description }}</small></button></li></ul>
      <p v-if="loading" role="status">Searching tasks…</p><p v-if="inspecting" role="status">Loading the selected task's input schema…</p>
      <p v-if="error" class="error" role="alert">{{ error }} <button type="button" :disabled="inspecting || loading" @click="load()">Retry search</button></p>
      <p v-else-if="!loading && !items.length" class="muted">No matching available tasks. Try another search.</p>
      <button v-if="next !== null" type="button" :disabled="loading || inspecting || disabled" @click="load(next!)">Load more tasks</button>
    </div>
  </div>
</template>

<style scoped>
.task-picker{position:relative;min-width:0}.label{display:block;font-weight:600;margin-bottom:.5rem}.label small{font-size:.75rem;font-weight:400;color:#aebbc7;margin-left:.4rem}.trigger{width:100%;display:flex;justify-content:space-between;gap:1rem;background:#172936;border:1px solid #51716f;color:#e8edf2;padding:.75rem;border-radius:.45rem;text-align:left;font:inherit}.trigger span{overflow-wrap:anywhere}.menu{position:absolute;z-index:6;top:100%;left:0;width:100%;min-width:260px;max-height:430px;overflow:auto;background:#112330;border:1px solid #468db2;border-radius:.5rem;padding:.7rem;box-sizing:border-box;box-shadow:0 12px 32px #0008}.search{display:block;font-size:.8rem}.search input{display:block;box-sizing:border-box;width:100%;margin:.4rem 0 .7rem;padding:.6rem;background:#172936;color:#e8edf2;border:1px solid #51716f;border-radius:.35rem;font:inherit}.menu ul{list-style:none;padding:0;margin:0}.option{display:grid;gap:.3rem;width:100%;text-align:left;background:transparent;color:#e8edf2;border:1px solid transparent;border-radius:.4rem;padding:.7rem;font:inherit;overflow-wrap:anywhere;cursor:pointer}.option small,.muted{font-size:.75rem;color:#aebbc7;line-height:1.5}.option:hover,.option[aria-pressed=true]{background:#193d53;border-color:#468db2}.none{border-bottom:1px solid #365267;margin-bottom:.3rem}.description{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}.error{color:#ffb5b5}button:disabled{opacity:.55;cursor:not-allowed}button:focus-visible,input:focus-visible{outline:2px solid #8fe5ce;outline-offset:2px}@media(max-width:600px){.menu{min-width:0}}
</style>
