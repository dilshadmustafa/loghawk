<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import { ApiError, collectRemediationInputs, getRemediationInputCollection } from "../services/api";
import type { RemediationAction, RemediationInputCollection, RemediationInputGuide, RemediationInputSource } from "../types/api";

const props = defineProps<{
  guide: RemediationInputGuide; planId: string; revisionId: string; action: RemediationAction;
  disabled?: boolean; appliedSourceId?: string;
}>();
const emit = defineEmits<{ apply: [value: RemediationInputSource]; busy: [value: boolean] }>();
const selectedId = ref(props.guide.selected_source?.id || props.guide.saved_sources[0]?.id || "");
const fresh = ref<RemediationInputSource | null>(props.guide.selected_source?.kind === "collection" ? props.guide.selected_source : null);
const busy = ref(false), error = ref(""), pendingId = ref(""), status = ref("");
let controller: AbortController | undefined, disposed = false;
const sources = computed(() => {
  const values = [...props.guide.saved_sources];
  if (props.guide.selected_source && !values.some(x => x.id === props.guide.selected_source!.id)) values.unshift(props.guide.selected_source);
  if (fresh.value) { const i = values.findIndex(x => x.id === fresh.value!.id); if (i >= 0) values.splice(i, 1); values.unshift(fresh.value); }
  return values;
});
const source = computed(() => sources.value.find(x => x.id === selectedId.value) || null);
const applied = computed(() => !!source.value && props.appliedSourceId === source.value.id &&
  Object.entries(source.value.arguments).every(([key, value]) => props.action.arguments[key] === value));
const replaces = computed(() => !!source.value && Object.entries(source.value.arguments).some(([key, value]) =>
  props.action.arguments[key] !== undefined && props.action.arguments[key] !== value));
function date(value: string | null) { return value ? new Date(value).toLocaleString() + " · " + value : "Time not recorded"; }
function accept(result: RemediationInputCollection) {
  status.value = result.status;
  if (result.source) { fresh.value = result.source; selectedId.value = result.source.id; }
  error.value = result.error || "";
  if (result.status !== "RUNNING") pendingId.value = "";
}
async function read(refresh: boolean) {
  if (busy.value || props.disabled) return;
  if (refresh) pendingId.value = crypto.randomUUID().replaceAll("-", "");
  if (!pendingId.value) return;
  const collectionId = pendingId.value;
  controller = new AbortController(); const requestController = controller;
  const timeout = window.setTimeout(() => requestController.abort(), 65000);
  busy.value = true; emit("busy", true); error.value = "";
  try {
    const result = refresh
      ? await collectRemediationInputs(props.planId, props.revisionId, props.guide.step_id, collectionId, requestController.signal)
      : await getRemediationInputCollection(props.planId, props.revisionId, collectionId, requestController.signal);
    if (!disposed) accept(result);
  } catch (e) {
    if (!disposed) {
      const rejected = refresh && e instanceof ApiError && e.status >= 400 && e.status < 500 && ![408, 429].includes(e.status);
      if (rejected) { pendingId.value = ""; status.value = "REJECTED"; }
      error.value = (e instanceof Error ? e.message : String(e)) +
        (rejected ? " The request was rejected. Review the reason before trying again." :
          " The read's outcome is unconfirmed. Check its saved result before requesting another collection.");
    }
  } finally {
    window.clearTimeout(timeout);
    if (!disposed) { busy.value = false; emit("busy", false); }
  }
}
function apply() {
  if (!source.value?.can_apply || props.disabled || busy.value) return;
  const expiry = Date.parse(source.value.arguments.expected_fault_until_utc || "");
  if (!Number.isFinite(expiry) || expiry <= Date.now()) { error.value = "The fault deadline has expired. Refresh deployment details."; return; }
  if (replaces.value && !window.confirm("Replace the existing deployment inputs with this observation and use the captured rollback and verification values?")) return;
  emit("apply", source.value);
}
onBeforeUnmount(() => { disposed = true; controller?.abort(); emit("busy", false); });
</script>

<template>
  <section class="guide" aria-label="Guided input preparation">
    <header class="guide-header"><div><span class="eyebrow">Review target details</span><h3>Deployment details</h3><p class="target">{{ guide.target.context }} → {{ guide.target.namespace }} → {{ guide.target.deployment }}<small>Container: {{ guide.target.container }}</small></p></div><span class="badge">Read-only collection</span></header>
    <p>Use Review &amp; Fill All below to compare observations. Refresh deployment details only if you need a new read from Kubernetes.</p>
    <div class="read-actions">
      <button class="btn refresh-deployment" type="button" :disabled="disabled || busy || !!pendingId" @click="read(true)">{{ busy ? 'Reading deployment details…' : 'Refresh deployment details' }}</button>
      <button v-if="pendingId && !busy" class="btn" type="button" :disabled="disabled" @click="read(false)">Check saved collection result</button>
      <span v-if="busy" class="muted" role="status">Waiting for the deployment collector. No remediation is running.</span>
    </div>
    <p v-if="error" class="warning" role="alert">{{ error }}</p>
    <p v-if="status === 'RUNNING' && !busy" class="muted">The collection is still recorded as running. Check its saved result; no read will be automatically repeated.</p>
    <label v-if="sources.length > 1" class="field">Evidence to review<select v-model="selectedId" :disabled="disabled || busy"><option v-for="item in sources" :key="item.id" :value="item.id">{{ item.kind === 'saved' ? 'Saved RCA evidence' : 'Refreshed details' }} · {{ item.observed_at || 'time unavailable' }}</option></select></label>
    <template v-if="source">
      <div class="source-meta"><strong>{{ source.kind === 'saved' ? 'Saved RCA observation' : 'Refreshed deployment observation' }}</strong><span>{{ date(source.observed_at) }}</span><span>{{ source.label }}</span></div>
      <dl class="values"><div v-for="(field, key) in guide.fields" :key="key"><dt>{{ field.label }}</dt><dd>{{ source.arguments[key] || 'Not available' }}<small v-if="source.field_errors[key]" class="warning">{{ source.field_errors[key] }}</small></dd></div></dl>
      <ul v-if="source.issues.length" class="warning"><li v-for="issue in source.issues" :key="issue">{{ issue }}</li></ul>
      <p v-if="replaces && !applied" class="warning">These values differ from inputs in your draft. Review them before replacing the draft values.</p>
      <p v-if="applied" class="applied" role="status">✓ These values are in your draft. Save a prepared revision to retain their provenance.</p>
      <button v-else class="btn primary" type="button" :disabled="disabled || busy || !source.can_apply" @click="apply">{{ source.kind === 'saved' ? 'Use saved values' : 'Use collected values' }}</button>
      <p v-if="!source.can_apply" class="muted">Refresh is needed before these values can be used. Missing or expired values are never guessed.</p>
      <details><summary>Collection details</summary><p>Cluster context: {{ source.context || 'Not recorded' }}</p><p>Task Run ID: <code>{{ source.run_id || 'Not recorded' }}</code></p><p>Values support target preparation; they do not establish application recovery or approve execution.</p></details>
    </template>
    <p v-else class="muted">No matching deployment observation was saved with this plan. Use Refresh deployment details to collect the required values.</p>
    <p class="muted">The execution task will check the deployment identity, image and original fault settings again before changing anything.</p>
  </section>
</template>

<style scoped>
.guide{border:1px solid #347da1;border-radius:.65rem;padding:1.1rem;background:#122b3c;margin:1rem 0}.guide-header{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap}.guide h3{margin:.4rem 0}.eyebrow{color:#91d6fa;font-size:.8rem;font-weight:600}.badge{font-size:.75rem;color:#a9e3d2;border:1px solid #477969;border-radius:1rem;padding:.3rem .6rem;align-self:start}.target{font-weight:600;overflow-wrap:anywhere}.target small{display:block;font-weight:400;color:#b6c7d3;margin-top:.4rem}.guide p,.guide li{line-height:1.6}.read-actions{display:flex;gap:.7rem;flex-wrap:wrap;align-items:center}.source-meta{display:grid;gap:.3rem;color:#b5c5d2;font-size:.8rem;margin:1.1rem 0}.source-meta strong{color:#e8edf2}.values{margin:0;border:1px solid #34566e;border-radius:.4rem;overflow:hidden}.values>div{display:grid;grid-template-columns:minmax(135px,1fr) minmax(0,2fr);padding:.75rem;gap:1rem;border-bottom:1px solid #34566e}.values>div:last-child{border-bottom:0}.values dt{color:#b5c5d2}.values dd{margin:0;overflow-wrap:anywhere}.values small{display:block;margin-top:.4rem;font-size:.8rem}.muted{font-size:.85rem;color:#b5c5d2}.warning{color:#f1ca84}.applied{color:#91e0c3}.guide details{margin-top:1rem;font-size:.85rem}.guide summary{cursor:pointer;color:#9bdcff}.field select{width:100%}code{overflow-wrap:anywhere}@media(max-width:600px){.values>div{grid-template-columns:1fr;gap:.35rem}}
</style>
