<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { ArgumentPath, EvidenceCandidate } from "../types/api";
import { listRemediationArgumentValues } from "../services/api";
import RemediationSuggestedValues from "./RemediationSuggestedValues.vue";

const props = defineProps<{
  planId: string; revisionId: string; taskRef: string; path: ArgumentPath;
  values: Record<string, unknown>; bound: string[]; disabled?: boolean;
}>();
const emit = defineEmits<{ close: []; apply: [items: EvidenceCandidate[]] }>();
const dialog = ref<HTMLDialogElement>(), scope = ref<"suggested" | "rca" | "plan">("suggested");
const tabs = { suggested: "Suggested", rca: "RCA Result", plan: "Remediation Plan" } as const;
const items = ref<EvidenceCandidate[]>([]), search = ref(""), error = ref("");
const busy = ref(false), limited = ref(false), next = ref<number | null>(null);
const bulk = computed(() => !props.path.length);
const current = computed(() => props.path.reduce<unknown>((node, key) =>
  node && typeof node === "object" ? (node as Record<string, unknown>)[key] : undefined, props.values));
let controller: AbortController | undefined, timer: number | undefined;
function stop() { controller?.abort(); window.clearTimeout(timer); }
async function read(offset = 0) {
  stop();
  const call = new AbortController();
  controller = call;
  const timeout = window.setTimeout(() => call.abort(), 20000);
  busy.value = true; error.value = "";
  try {
    const page = await listRemediationArgumentValues(props.planId, props.revisionId, {
      task_ref: props.taskRef, path: props.path, scope: scope.value, search: search.value, offset
    }, call.signal);
    if (controller !== call || call.signal.aborted) return;
    const available = page.items.filter(item => !props.bound.includes(String(item.path[0])));
    items.value = offset ? items.value.concat(available) : available;
    limited.value = page.limited; next.value = page.next_offset;
  } catch (e) {
    if (controller === call) error.value = call.signal.aborted ? "Search timed out. Try again." : String(e);
  } finally {
    window.clearTimeout(timeout);
    if (controller === call) busy.value = false;
  }
}
function reset() {
  stop(); controller = undefined; items.value = []; next.value = null; busy.value = true;
  error.value = ""; limited.value = false;
  timer = window.setTimeout(() => void read(), 200);
}
function copy(item: EvidenceCandidate) {
  if (item.problem || props.disabled) return;
  if (current.value !== undefined && current.value !== item.value &&
    !window.confirm("Replace the current field value in your draft?")) return;
  emit("apply", [item]);
}
watch([search, scope], reset);
onMounted(() => { dialog.value?.showModal(); void read(); });
onBeforeUnmount(() => { stop(); controller = undefined; dialog.value?.close(); });
</script>

<template>
  <dialog ref="dialog" class="drawer" aria-labelledby="evidence-heading" @cancel.prevent="emit('close')" @keydown.enter.prevent="($event.target as HTMLElement).tagName === 'BUTTON' && ($event.target as HTMLButtonElement).click()">
    <header>
      <button type="button" class="btn" @click="emit('close')">Close</button>
      <h2 id="evidence-heading">{{ bulk ? 'Review & Fill All' : 'Populate ' + path.join(' › ').replaceAll('_', ' ') }}</h2>
      <p>{{ bulk ? 'Select related fields from one saved observation.' : 'Choose a saved value that fits this input.' }} Check the target and observation time. Nothing runs here.</p>
      <div class="tabs">
        <button v-for="(label, name) in tabs" :key="name" type="button" class="btn" :aria-pressed="name === scope" @click="scope = name">{{ label }}</button>
      </div>
      <input type="search" v-model="search" maxlength="200" aria-label="Search saved values" placeholder="Search by collector, resource, field or value" />
    </header>
    <p v-if="busy" role="status">Looking through saved evidence…</p>
    <p v-if="error" class="warn" role="alert">{{ error }} <button type="button" class="btn" @click="read()">Retry</button></p>
    <p v-if="limited" class="warn">Only part of the saved evidence could be searched. Check each value.</p>
    <p v-if="!busy && !error && !items.length" class="empty">No matching {{ bulk ? 'field names' : 'values' }} found. {{ bulk ? 'Try Populate on an individual field or enter values manually.' : 'Try another source or enter the value manually.' }}</p>
    <RemediationSuggestedValues v-if="bulk" :items="items" :values="values" :disabled="disabled || busy" :limited="limited" @apply="emit('apply', $event)" />
    <template v-else>
      <p v-if="items.some(item => item.conflict)" class="warn">Matching values differ. Compare the observations before copying.</p>
      <article v-for="item in items" :key="item.candidate_id">
        <strong>{{ item.scope === 'rca' ? 'RCA result' : 'Plan revision ' + item.revision }} · {{ item.label }}</strong>
        <small>{{ item.observed_at || 'Observation time unavailable' }}</small>
        <p v-if="item.target">{{ item.target }}</p>
        <code>{{ typeof item.value === 'string' ? item.value : JSON.stringify(item.value) }}</code>
        <small>{{ item.source_path.join(' › ') }}</small>
        <details><summary>View source details</summary><small>Run {{ item.run_id || 'unavailable' }} · {{ item.source_id }}</small></details>
        <p v-if="item.problem" class="warn">{{ item.problem }}</p>
        <button class="btn primary" type="button" :disabled="disabled || !!item.problem || busy" @click="copy(item)">Copy to Field</button>
      </article>
    </template>
    <button v-if="next !== null" type="button" class="btn" :disabled="busy" @click="read(next!)">Load more matches</button>
  </dialog>
</template>

<style scoped>
.drawer{background:#101f2a;color:#e8f2fa;border:0;border-left:2px solid #2987b8;margin:0 0 0 auto;padding:0 1.3rem 2rem;box-sizing:border-box;width:min(580px,100vw);max-width:100vw;max-height:100dvh;height:100dvh;overflow:auto;overflow-wrap:anywhere}
.drawer::backdrop{background:#040d17ba}header{position:sticky;top:0;background:#101f2a;padding:1rem 0;border-bottom:1px solid #365267}
header>.btn{float:right}h2{margin:.4rem 0;font-size:1.25rem}p,small{line-height:1.5;color:#b4c7d6}
.tabs{display:flex;gap:.4rem;flex-wrap:wrap;margin:1rem 0}.tabs button[aria-pressed=true]{background:#194766;border-color:#56c4ff}
input{background:#182e3d;color:inherit;font:inherit;border:1px solid #4b7491;padding:.8rem;border-radius:.45rem;width:100%;box-sizing:border-box}
article,.empty{border-radius:.6rem;background:#172d3d;border:1px solid #365267;padding:1rem;margin:1rem 0}
code{display:block;white-space:pre-wrap;font-size:.95rem;background:#0e1b26;padding:.75rem;margin-top:.6rem;color:#abecdb}
small{display:block;margin:.3rem 0}summary{cursor:pointer;color:#9bdcff}details{margin:.8rem 0}.warn{color:#f3c982}
@media(max-height:620px){header{position:static}}
</style>
