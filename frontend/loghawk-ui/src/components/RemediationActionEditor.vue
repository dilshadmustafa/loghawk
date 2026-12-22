<script setup lang="ts">
import { computed, ref, onMounted } from "vue";
import RemediationEvidenceDrawer from "./RemediationEvidenceDrawer.vue";
import RemediationArgumentField from "./RemediationArgumentField.vue";
import type { ArgumentSource, ArgumentPath, EvidenceCandidate, RemediationTaskKind, RemediationAction, RemediationReceiptInput } from "../types/api";
const props = defineProps<{ modelValue: RemediationAction; schema: Record<string, any> | null; kind: RemediationTaskKind;
  openFill?: boolean; planId: string; revisionId: string; stepId: string; index?: number; sources: ArgumentSource[]; disabled?: boolean; savedBinding?: Record<string, unknown> | null; guided?: boolean }>();
const emit = defineEmits<{ "update:modelValue": [value: RemediationAction]; sources: [values: ArgumentSource[]]; opened: [] }>();
const advanced = ref(false);
const fields = computed<Record<string, Record<string, any>>>(() => props.schema?.properties || {});
const requiredKeys = computed<string[]>(() => props.schema?.required || []);
const drawer = ref<ArgumentPath | null>(null);
onMounted(() => {
  if (props.openFill) { drawer.value = []; emit("opened"); }
});
const undo = ref<{ before: RemediationAction; sources: ArgumentSource[]; after: string }>();
const groups = computed(() => [true, false].map(required =>
  Object.keys(fields.value).filter(key => key !== "dry_run" && requiredKeys.value.includes(key) === required)));
const mine = computed(() => props.sources.filter(s => s.kind === props.kind && s.check_index === (props.index ?? null)));
const remaining = computed(() => requiredKeys.value.filter(key => key !== "dry_run" &&
  !props.modelValue.input_bindings?.[key] && (props.modelValue.arguments[key] === undefined || props.modelValue.arguments[key] === "")));
const nextField = ref("");
function apply(items: EvidenceCandidate[]) {
  if (props.disabled || !props.modelValue.task_ref || !items.length) return;
  const action = copy(props.modelValue);
  let sources = [...mine.value];
  for (const item of items) {
    const path = item.path;
    if (item.problem || !path.length || action.input_bindings?.[path[0]!]) return;
    let node: any = action.arguments;
    for (let i = 0; i < path.length - 1; i++) {
      const part = path[i]!;
      if (!Object.hasOwn(node, part)) node[part] = typeof path[i + 1] === "number" ? [] : {};
      node = node[part];
    }
    Object.defineProperty(node, path[path.length - 1]!, { value: item.value, configurable: true, enumerable: true, writable: true });
    action.unresolved_inputs = action.unresolved_inputs.filter(note => note.replace(/^arguments\./, "") !== path.join("."));
    sources = sources.filter(s => JSON.stringify(s.path) !== JSON.stringify(path));
    sources.push({ ...item, task_ref: props.modelValue.task_ref, step_id: props.stepId, kind: props.kind, check_index: props.index ?? null });
  }
  undo.value = { before: copy(props.modelValue), sources: copy(mine.value), after: JSON.stringify(action) };
  drawer.value = null;
  nextField.value = remaining.value.find(key => !Object.hasOwn(action.arguments, key) && scalar(fields.value[key]!)) || "";
  emit("update:modelValue", action);
  emit("sources", sources);
}
function revert() {
  if (!undo.value) return;
  emit("update:modelValue", undo.value.before);
  emit("sources", undo.value.sources);
  undo.value = undefined;
}
const friendly = (key: string) => String(fields.value[key]?.title || key.replace(/^expected_/, "").replaceAll("_", " ")).replace(/\buid\b/gi, "UID").replace(/\butc\b/gi, "UTC").replace(/^./, x => x.toUpperCase());
const remainingNotes = computed(() => [...new Set(props.modelValue.unresolved_inputs.map(x => x.replace(/^arguments\./, "")))].filter(key =>
  props.modelValue.arguments[key] === undefined && !props.modelValue.input_bindings?.[key]));
function update(key: string, value: unknown) {
  const action = copy(props.modelValue);
  if (value === undefined) delete action.arguments[key];
  else {
    action.arguments[key] = value;
    action.unresolved_inputs = action.unresolved_inputs.filter(note => note !== key && note !== "arguments." + key);
  }
  emit("update:modelValue", action);
}
function binding(key: string, source: string) {
  const action = copy(props.modelValue); action.input_bindings ||= {};
  if (source === "literal") delete action.input_bindings[key];
  else {
    delete action.arguments[key];
    action.input_bindings[key] = { source: source as RemediationReceiptInput["source"], path: source === "remediation_previous_state" ? [key] : [] };
  }
  action.unresolved_inputs = action.unresolved_inputs.filter(value => value !== key && value !== "arguments." + key);
  emit("update:modelValue", action);
}
function path(key: string, event: Event) {
  const action = copy(props.modelValue);
  action.input_bindings![key]!.path = (event.target as HTMLInputElement).value.split("/").filter(Boolean);
  emit("update:modelValue", action);
}
const scalar = (schema: Record<string, any>) => ["string", "integer", "number", "boolean", "null"].includes(schema.type);
function copy<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
</script>

<template>
  <section class="action-editor">
    <p v-if="!schema" class="warning">This task has no inspected contract in the saved plan. Return to planning and inspect the task before preparing execution.</p>
    <template v-else>
      <p v-if="Object.hasOwn(fields, 'dry_run')" class="mode-note">Preview or Apply follows the execution mode selected above.</p>
      <div class="fill-row">
        <strong>{{ remaining.length ? remaining.length + ' required inputs left' : 'Required inputs supplied' }}</strong>
        <button v-if="groups.flat().some(key => !modelValue.input_bindings?.[key] && scalar(fields[key]!))" type="button" class="btn review-fill" :disabled="disabled" @click="drawer = []">Review &amp; Fill All</button>
      </div>
      <div v-if="undo && undo.after === JSON.stringify(modelValue)" class="binding-note" role="status">
        <span>Copied to this draft. <button type="button" class="btn" :disabled="disabled" @click="revert">Undo</button>
          <button type="button" v-if="nextField" class="btn" :disabled="disabled" @click="drawer = [nextField]">Next · {{ friendly(nextField) }}</button>
        </span>
      </div>
      <template v-for="(keys, index) in groups" :key="index">
        <details v-if="keys.length" :open="index === 0" class="fields">
          <summary>{{ index === 0 ? 'Required inputs' : 'Optional inputs' }} · {{ keys.length }}</summary>
          <section v-for="key in keys" :key="key" class="input-row">
            <label v-if="kind !== 'remediation' && scalar(fields[key]!)" class="field source-choice">{{ friendly(key) }} · Input source
              <select :disabled="disabled" :value="modelValue.input_bindings?.[key]?.source || 'literal'" @change="binding(key, ($event.target as HTMLSelectElement).value)">
                <option value="literal">Enter or populate a value</option>
                <option value="remediation_previous_state">Capture before the change</option>
                <option v-if="kind === 'verification' && fields[key]!.type === 'string'" value="remediation_completed_at">Use successful completion time</option>
              </select>
            </label>
            <div v-if="modelValue.input_bindings?.[key]" class="binding-note">
              <span v-if="modelValue.input_bindings[key]!.source === 'remediation_completed_at'">Filled when the change completes successfully.</span>
              <template v-else>
                <span>Filled from the original state captured during execution.</span>
                <details :open="!guided"><summary>Captured field · {{ modelValue.input_bindings[key]!.path.join(' / ') }}</summary>
                  <label class="field">Previous state keys, separated by /<input :value="modelValue.input_bindings[key]!.path.join('/')" :disabled="disabled" required @input="path(key, $event)" /></label>
                </details>
              </template>
            </div>
            <RemediationArgumentField v-else :path="[key]" :model-value="modelValue.arguments[key]" :schema="fields[key]!" :label="key" :required="index === 0" :disabled="disabled"
              @populate="drawer = $event" @update:model-value="update(key, $event)" />
            <p class="origin" v-for="source in mine.filter(s => s.path[0] === key)" :key="JSON.stringify(source.path)">
              {{ source.path.join('.') }} · {{ source.label }} · {{ source.observed_at || 'Observation time unavailable' }}
            </p>
          </section>
        </details>
      </template>
      <p v-if="remainingNotes.length" class="warning">Needs attention: {{ remainingNotes.map(friendly).join('; ') }}.</p>
      <RemediationEvidenceDrawer v-if="drawer && modelValue.task_ref" :plan-id="planId" :revision-id="revisionId" :task-ref="modelValue.task_ref"
        :path="drawer" :values="modelValue.arguments" :bound="Object.keys(modelValue.input_bindings || {})" :disabled="disabled"
        @close="drawer = null" @apply="apply" />
    </template>
    <details class="advanced" @toggle="advanced = ($event.target as HTMLDetailsElement).open">
      <summary>Task contract and unresolved notes</summary>
      <p><strong>{{ modelValue.task_ref || 'No task selected' }}</strong></p>
      <details v-if="savedBinding"><summary>Saved version, schema and execution policy</summary><pre>{{ JSON.stringify(savedBinding, null, 2) }}</pre></details>
      <details v-if="Object.keys(modelValue.arguments).some(key => !Object.hasOwn(fields, key))"><summary>Additional saved inputs (preserved)</summary><pre>{{ JSON.stringify(Object.fromEntries(Object.entries(modelValue.arguments).filter(([key]) => !Object.hasOwn(fields, key))), null, 2) }}</pre></details>
      <label class="field">Unresolved input notes<textarea :disabled="disabled || !advanced" :value="modelValue.unresolved_inputs.join('\n')" @input="emit('update:modelValue', { ...modelValue, unresolved_inputs: ($event.target as HTMLTextAreaElement).value.split('\n').filter(value => value.trim()) })"></textarea></label>
      <p class="muted">Keep unresolved notes until the input or evidence gap is addressed. Required fields are checked again by the server.</p>
    </details>
  </section>
</template>

<style scoped>
.fill-row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.6rem;margin:1rem 0}.fields summary{cursor:pointer;color:#9bdcff;padding:.6rem 0}.origin{padding:.6rem;color:#89ddcd;background:#123636;border-radius:.4rem;font-size:.8rem;overflow-wrap:anywhere}

.action-editor{min-width:0}.input-row{border-top:1px solid #304550;padding-top:.5rem}.source-choice{max-width:420px}.warning{color:#f1ca84;line-height:1.6}.mode-note,.binding-note{background:#183446;padding:.65rem;border-radius:.4rem}.binding-note{display:grid;gap:.3rem;margin:.5rem 0}.binding-note span{font-size:.85rem;color:#b6c7d3}.input-summary>div{padding:.6rem 0;border-bottom:1px solid #304550}.input-summary dt{font-size:.8rem;color:#aebbc7}.input-summary dd{margin:.3rem 0 0;overflow-wrap:anywhere;line-height:1.5}.advanced{margin:1rem 0;padding:.8rem;border:1px solid #304550;border-radius:.4rem}.advanced>summary{cursor:pointer;color:#9bdcff}.muted,small{color:#aebbc7;font-size:.8rem;line-height:1.5}textarea{min-height:65px;width:100%;box-sizing:border-box;background:#17232d;color:#e8edf2;border:1px solid #51716f;border-radius:.4rem;padding:.6rem;font:inherit}.field input,.field select{width:100%;box-sizing:border-box}pre{white-space:pre-wrap;overflow-wrap:anywhere}.action-editor p strong{overflow-wrap:anywhere}
</style>
