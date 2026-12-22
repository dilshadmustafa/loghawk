<script setup lang="ts">
import { computed, ref, watch } from "vue";
defineOptions({ name: "RemediationArgumentField" });
const props = withDefaults(defineProps<{
  modelValue: unknown; schema: Record<string, any>; label: string; required?: boolean; disabled?: boolean; path?: (string | number)[];
}>(), { required: false, disabled: false });
const emit = defineEmits<{ "update:modelValue": [value: unknown]; populate: [path: (string | number)[]] }>();
const displayLabel = computed(() => String(props.schema.title || props.label.replace(/^expected_/, "").replaceAll("_", " "))
  .replace(/\buid\b/gi, "UID").replace(/\butc\b/gi, "UTC").replace(/^./, x => x.toUpperCase()));
const choice = ref(""), supplied = ref(props.modelValue !== undefined), newKey = ref(""), keyError = ref("");
const types = computed<string[]>(() => Array.isArray(props.schema.type) ? props.schema.type : [props.schema.type || infer(props.modelValue)]);
function infer(value: unknown) { return value === null ? "null" : Array.isArray(value) ? "array" : typeof value === "object" ? "object" : typeof value === "number" ? "number" : typeof value === "boolean" ? "boolean" : "string"; }
const kind = computed(() => types.value.includes(choice.value) ? choice.value : types.value.includes(infer(props.modelValue)) ? infer(props.modelValue) : types.value[0] || "string");
watch(() => props.modelValue, value => {
  if (value !== undefined) supplied.value = true;
});
const present = computed(() => supplied.value || props.modelValue !== undefined);
const objectValue = computed<Record<string, unknown>>(() => props.modelValue && typeof props.modelValue === "object" && !Array.isArray(props.modelValue) ? props.modelValue as Record<string, unknown> : {});
const arrayValue = computed<unknown[]>(() => Array.isArray(props.modelValue) ? props.modelValue : []);
const fields = computed<Record<string, Record<string, any>>>(() => props.schema.properties || {});
const extraFields = computed(() => Object.fromEntries(Object.entries(objectValue.value).filter(([key]) => !Object.hasOwn(fields.value, key))));
const extraSchema = (value: unknown) => props.schema.additionalProperties && typeof props.schema.additionalProperties === "object" ? props.schema.additionalProperties : { type: infer(value) };
function addField() {
  const key = newKey.value;
  if (!key.trim() || key.length > 300 || Object.hasOwn(objectValue.value, key) || Object.hasOwn(fields.value, key)) { keyError.value = "Enter a unique field name (1–300 characters)."; return; }
  if (Object.keys(objectValue.value).length >= (props.schema.maxProperties ?? 50)) { keyError.value = "This object has reached its field limit."; return; }
  field(key, ""); newKey.value = ""; keyError.value = "";
}
function initial(type = kind.value): unknown {
  if (Object.hasOwn(props.schema, "default")) return copy(props.schema.default);
  if (Array.isArray(props.schema.enum) && props.schema.enum.length) return copy(props.schema.enum[0]);
  return type === "object" ? {} : type === "array" ? [] : type === "boolean" ? false : type === "null" ? null : type === "integer" || type === "number" ? undefined : "";
}
function provided(event: Event) { supplied.value = (event.target as HTMLInputElement).checked; emit("update:modelValue", supplied.value ? initial() : undefined); }
function selectType(event: Event) { choice.value = (event.target as HTMLSelectElement).value; emit("update:modelValue", initial(choice.value)); }
function text(event: Event) { emit("update:modelValue", (event.target as HTMLInputElement).value); }
function number(event: Event) {
  const input = event.target as HTMLInputElement; supplied.value = true;
  emit("update:modelValue", input.value !== "" && Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : undefined);
}
function field(key: string, value: unknown) {
  const next = { ...objectValue.value }; if (value === undefined) delete next[key]; else Object.defineProperty(next, key, { value, enumerable: true, writable: true, configurable: true });
  emit("update:modelValue", next);
}
function item(index: number, value: unknown) { const next = [...arrayValue.value]; next[index] = value; emit("update:modelValue", next); }
function add() {
  const schema = props.schema.items || {}; const type = schema.type || "string";
  const value = Object.hasOwn(schema, "default") ? copy(schema.default) : type === "object" ? {} : type === "array" ? [] : type === "boolean" ? false : type === "null" ? null : type === "number" || type === "integer" ? 0 : "";
  emit("update:modelValue", [...arrayValue.value, value]);
}
function remove(index: number) { emit("update:modelValue", arrayValue.value.filter((_, i) => i !== index)); }
const enumIndex = computed(() => (props.schema.enum || []).findIndex((value: unknown) => JSON.stringify(value) === JSON.stringify(props.modelValue)));
function copy<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
</script>

<template>
  <div class="argument-field">
    <div class="field-title"><strong>{{ displayLabel }}</strong><span v-if="required" class="required">Required</span>
      <label v-else class="provide"><input type="checkbox" :checked="present" :disabled="disabled" @change="provided" /> Provide value</label>
      <button type="button" v-if="path && !['array','object'].includes(kind) && !path.some(key => /password|passwd|secret|token|authorization|credential|private.?key|api.?key|cookie/i.test(String(key)))"
        class="btn populate" :disabled="disabled" :aria-label="'Populate ' + displayLabel" @click="emit('populate', path)">Populate</button>
    </div>
    <small v-if="displayLabel !== label" class="help technical"><code>{{ label }}</code></small>
    <p v-if="schema.description" class="help">{{ schema.description }}</p>
    <p v-if="Object.hasOwn(schema, 'default')" class="help">Default <code>{{ JSON.stringify(schema.default) }}</code>
      <button v-if="path && JSON.stringify(modelValue) !== JSON.stringify(schema.default)" type="button" class="default-btn" :disabled="disabled"
        @click="emit('update:modelValue', copy(schema.default))">Use default</button></p>
    <template v-if="present || required">
      <label v-if="types.length > 1" class="field">Value type<select :value="kind" :disabled="disabled" @change="selectType"><option v-for="type in types" :key="type" :value="type">{{ type }}</option></select></label>
      <label v-if="Array.isArray(schema.enum)" class="field"><span class="sr-only">{{ label }}</span><select :value="enumIndex < 0 ? '' : enumIndex" :required="required || present" :disabled="disabled" @change="emit('update:modelValue', schema.enum[Number(($event.target as HTMLSelectElement).value)])"><option disabled value="">Choose value…</option><option v-for="(value, index) in schema.enum" :key="index" :value="index">{{ typeof value === 'string' ? value : JSON.stringify(value) }}</option></select></label>
      <template v-else-if="kind === 'object'">
        <div class="nested"><RemediationArgumentField :path="path && [...path, String(key)]" @populate="emit('populate', $event)" v-for="(child, key) in fields" :key="key" :model-value="objectValue[key]" :schema="child" :label="String(key)" :required="(schema.required || []).includes(key)" :disabled="disabled" @update:model-value="field(String(key), $event)" />
          <p v-if="!Object.keys(fields).length" class="help">No named fields declared. Existing values are preserved.</p>
          <template v-if="schema.additionalProperties">
            <div v-for="(value, key) in extraFields" :key="key"><RemediationArgumentField :model-value="value" :schema="extraSchema(value)" :label="String(key)" required :disabled="disabled" @update:model-value="field(String(key), $event)" /><button class="btn" type="button" :disabled="disabled" @click="field(String(key), undefined)">Remove field</button></div>
            <label class="field">New field name<input v-model="newKey" :disabled="disabled" maxlength="300" /></label><button class="btn" type="button" :disabled="disabled" @click="addField">Add field</button><p v-if="keyError" class="error">{{ keyError }}</p>
          </template>
          <details v-else-if="Object.keys(extraFields).length"><summary>Additional saved fields (preserved)</summary><pre>{{ JSON.stringify(extraFields, null, 2) }}</pre></details>
        </div>
      </template>
      <template v-else-if="kind === 'array'">
        <div class="nested"><div v-for="(value, index) in arrayValue" :key="index" class="array-item"><RemediationArgumentField :path="path && [...path, index]" @populate="emit('populate', $event)" :model-value="value" :schema="schema.items || {}" :label="'Item ' + (index + 1)" required :disabled="disabled" @update:model-value="item(index, $event)" /><button class="btn" type="button" :disabled="disabled || arrayValue.length <= (schema.minItems || 0)" @click="remove(index)">Remove item</button></div>
          <button class="btn" type="button" :disabled="disabled || arrayValue.length >= (schema.maxItems ?? 100)" @click="add">Add item</button>
          <p v-if="arrayValue.length < (schema.minItems || 0)" class="error">At least {{ schema.minItems }} items required.</p>
        </div>
      </template>
      <label v-else-if="kind === 'boolean'" class="field"><span class="sr-only">{{ label }}</span><select :disabled="disabled" :value="modelValue === true ? 'true' : modelValue === false ? 'false' : ''" :required="required || present" @change="emit('update:modelValue', ($event.target as HTMLSelectElement).value === 'true')"><option disabled value="">Choose…</option><option value="true">True</option><option value="false">False</option></select></label>
      <p v-else-if="kind === 'null'">Explicit null <button v-if="modelValue !== null" class="btn" type="button" :disabled="disabled" @click="emit('update:modelValue', null)">Set null</button></p>
      <label v-else-if="kind === 'integer' || kind === 'number'" class="field"><span class="sr-only">{{ label }}</span><input type="number" :value="modelValue" :disabled="disabled" :required="required || present" :step="kind === 'integer' ? 1 : 'any'" :min="schema.minimum" :max="schema.maximum" @input="number" /></label>
      <label v-else class="field"><span class="sr-only">{{ label }}</span><input type="text" :value="modelValue ?? ''" :disabled="disabled" :required="(required || present) && (schema.minLength || 0) > 0" :minlength="schema.minLength" :maxlength="schema.maxLength" @input="text" /></label>
    </template>
    <p v-else class="help">Not supplied. A declared task default may apply.</p>
  </div>
</template>

<style scoped>
.populate{margin-left:auto;font-size:.85rem;color:#a5e0ff}.default-btn{border:0;background:none;text-decoration:underline;color:#9ddaff;cursor:pointer}

.argument-field{min-width:0;padding:.65rem 0;border-bottom:1px solid #2d404e}.field-title{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;overflow-wrap:anywhere}.required{font-size:.7rem;color:#f1ca84}.provide{font-size:.8rem;margin-left:auto;display:flex;gap:.4rem;align-items:center}.help{color:#aebbc7;font-size:.8rem;line-height:1.5;margin:.4rem 0}.nested{border-left:2px solid #36566a;padding-left:1rem;margin:.6rem 0}.array-item{margin-bottom:.8rem}.field{margin:.5rem 0}.field input,.field select{width:100%;box-sizing:border-box}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}pre{white-space:pre-wrap;overflow-wrap:anywhere}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}
</style>
