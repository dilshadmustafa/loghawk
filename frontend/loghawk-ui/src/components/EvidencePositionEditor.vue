<script setup lang="ts">
import { computed, nextTick, ref } from "vue";
import type { EvidencePosition } from "../types/api";

defineProps<{ readonly: boolean }>();
const fields = defineModel<EvidencePosition[]>({ required: true });
const editor = ref<HTMLElement>();

function positive(value: number) {
  return Number.isSafeInteger(value) && value >= 1;
}
function lengthOf({ start, end }: EvidencePosition) {
  return positive(start) && positive(end) && end >= start ? end - start + 1 : 0;
}
const width = computed(() => Math.max(1, ...fields.value.map(field => lengthOf(field) ? field.end : 0)));
const problems = computed(() => {
  const names = fields.value.map(field => field.name.trim().toLowerCase());
  return fields.value.map((field, i) => {
    const name = !names[i] ? "Enter a name." :
      names.indexOf(names[i]) !== names.lastIndexOf(names[i]) ? "Use a unique name." : "";
    let range = "";
    if (!positive(field.start) || !positive(field.end)) range = "Use whole numbers starting at 1.";
    else if (field.end < field.start) range = "End must be at least Start.";
    else {
      const other = fields.value.findIndex((candidate, j) => i !== j && lengthOf(candidate)
        && field.start <= candidate.end && candidate.start <= field.end);
      if (other !== -1) range = "Overlaps field " + (other + 1) + ".";
      else if (i && field.start < fields.value[i - 1].start) range = "Move this field above the previous one.";
    }
    return { name, range };
  });
});
const valid = computed(() => fields.value.length > 0 && fields.value.length <= 256
  && problems.value.every(issue => !issue.name && !issue.range));
defineExpose({ valid });

async function focusField(index: number) {
  await nextTick();
  editor.value?.querySelectorAll<HTMLInputElement>(".position-name")[index]?.focus();
}
function add() {
  if (fields.value.length >= 256) return;
  const next = fields.value.length ? width.value + 1 : 1;
  const index = fields.value.length;
  fields.value = [...fields.value, { name: "", start: next, end: next }];
  void focusField(index);
}
function move(index: number, delta: number) {
  const ordered = fields.value.slice();
  const [field] = ordered.splice(index, 1);
  ordered.splice(index + delta, 0, field);
  fields.value = ordered;
  void focusField(index + delta);
}
function remove(index: number) {
  fields.value = fields.value.filter((_, i) => i !== index);
}
</script>

<template>
  <section ref="editor" class="position-editor" aria-label="Fixed-width fields">
    <div class="actions">
      <h3>Fixed-width fields</h3>
      <span class="muted">{{ fields.length }} / 256</span>
    </div>
    <p>Count from 1 and include both ends. For example, 21–40 covers 20 characters.
      List fields from left to right. Gaps are allowed.</p>
    <div v-if="fields.length" class="map" aria-hidden="true">
      <div class="ribbon">
        <template v-for="(field, index) in fields" :key="index">
          <span v-if="lengthOf(field)" :class="{ invalid: problems[index].range }"
            :title="field.name + ' · ' + field.start + '–' + field.end"
            :style="{ left: (field.start - 1) / width * 100 + '%', width: lengthOf(field) / width * 100 + '%' }">
            {{ field.name || 'Field ' + (index + 1) }}
          </span>
        </template>
      </div>
      <div class="axis"><span>1</span><span>Column {{ width }}</span></div>
    </div>
    <p v-else class="empty">Add at least one field to define the layout of each line.</p>
    <div v-if="fields.length" class="row headings" aria-hidden="true">
      <span>Name</span><span>Start</span><span>End</span><span>Length</span>
    </div>
    <div v-for="(field, index) in fields" :key="index" class="row field-row" role="group" :aria-label="'Field ' + (index + 1)">
      <label class="name">
        <span>Name</span>
        <input v-model="field.name" class="position-name" :aria-label="'Field ' + (index + 1) + ' name'"
          :readonly="readonly" maxlength="120" placeholder="Field name" :aria-invalid="!!problems[index].name" />
      </label>
      <label v-for="edge in (['start', 'end'] as const)" :key="edge">
        <span>{{ edge }}</span>
        <input v-model.number="field[edge]" type="number" min="1" step="1" :readonly="readonly"
          :aria-label="'Field ' + (index + 1) + ' ' + edge" :aria-invalid="!!problems[index].range" />
      </label>
      <div class="length"><span>Length</span>{{ lengthOf(field) || '—' }}</div>
      <div v-if="!readonly" class="controls">
        <button type="button" class="btn" :disabled="index === 0" :aria-label="'Move field ' + (index + 1) + ' up'"
          title="Move up" @click="move(index, -1)">↑</button>
        <button type="button" class="btn" :disabled="index === fields.length - 1" :aria-label="'Move field ' + (index + 1) + ' down'"
          title="Move down" @click="move(index, 1)">↓</button>
        <button type="button" class="btn remove" :aria-label="'Remove field ' + (index + 1)" @click="remove(index)">Remove</button>
      </div>
      <small v-if="problems[index].name || problems[index].range" class="error">
        {{ problems[index].name }} {{ problems[index].range }}
      </small>
    </div>
    <button v-if="!readonly" type="button" class="btn add" :disabled="fields.length >= 256" @click="add">+ Add field</button>
  </section>
</template>

<style scoped>
.position-editor { container-type: inline-size; border-top: 1px solid #344553; padding-top: 1rem; font-size: .88rem; }
h3 { margin: 0; font-size: 1rem; }
p { color: #b9cbd7; line-height: 1.5; margin: .5rem 0 1rem; }
.empty { padding: .8rem; border: 1px dashed #476376; border-radius: .5rem; }
.map { margin-bottom: 1rem; }
.ribbon { position: relative; height: 2rem; border-radius: .35rem; overflow: hidden; background: repeating-linear-gradient(120deg,#22313c 0 3px,#18232c 3px 6px); }
.ribbon span { position: absolute; line-height: 2rem; background: #236457; box-shadow: inset -1px 0 #131f28; text-align: center; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; color: #fff; }
.ribbon span:nth-child(3n+2) { background: #25567c; }
.ribbon span:nth-child(3n) { background: #57487f; }
.ribbon span.invalid { background: #923f48; }
.axis { display: flex; justify-content: space-between; margin-top: .3rem; color: #aebbc7; font-size: .78rem; }
.row { display: grid; grid-template-columns: minmax(6rem, 2fr) repeat(2, minmax(4rem, 1fr)) 3.2rem 9rem; gap: .4rem; align-items: center; }
.field-row { margin: .5rem 0; }
.headings, .field-row span { font-size: .8rem; color: #b7cad7; }
.field-row span { display: none; text-transform: capitalize; }
input { width: 100%; border: 1px solid #405665; border-radius: .35rem; background: #17232d; padding: .55rem .4rem; color: inherit; }
input[aria-invalid="true"] { border-color: #ff9595; }
.length { text-align: center; font-variant-numeric: tabular-nums; }
.controls { display: flex; gap: .25rem; justify-content: end; }
.controls .btn { padding: .43rem; min-width: 1.85rem; }
.remove { color: #ffb4b4; font-size: .82rem; }
.error { grid-column: 1 / -1; font-size: .82rem; }
.add { color: #a9dfff; border-color: #3979a7; background: #16334b; margin-top: .35rem; }
@container (max-width: 32rem) {
  .headings { display: none; }
  .field-row { grid-template-columns: 1fr 1fr 4rem; padding-bottom: .7rem; border-bottom: 1px solid #314453; }
  .field-row span { display: block; margin-bottom: .25rem; }
  .name, .controls { grid-column: 1 / -1; }
}
</style>
