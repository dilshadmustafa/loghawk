<script setup lang="ts">
import { computed, ref, watch } from "vue";
import type { EvidenceCandidate } from "../types/api";

const props = defineProps<{ items: EvidenceCandidate[]; values: Record<string, unknown>; disabled?: boolean; limited: boolean }>();
const emit = defineEmits<{ apply: [items: EvidenceCandidate[]] }>();
const selected = ref(""), checked = ref<string[]>([]);
const groups = computed(() => {
  const byRecord = new Map<string, EvidenceCandidate[]>();
  for (const item of props.items) {
    if (!byRecord.has(item.group)) byRecord.set(item.group, []);
    byRecord.get(item.group)!.push(item);
  }
  return Array.from(byRecord.values()).sort((a, b) =>
    Number(!!a[0]!.problem) - Number(!!b[0]!.problem) ||
    (b[0]!.observed_at || "").localeCompare(a[0]!.observed_at || ""));
});
const rows = computed(() => groups.value.find(g => g[0]!.group === selected.value) || groups.value[0] || []);
const source = computed(() => rows.value[0]);
const key = (row: EvidenceCandidate) => String(row.path[0]);
const changing = (row: EvidenceCandidate) => Object.hasOwn(props.values, key(row))
  && props.values[key(row)] !== row.value;
const duplicate = (row: EvidenceCandidate) => rows.value.some(other => other !== row && key(row) === key(other));
const picked = computed(() => rows.value.filter(row => checked.value.includes(row.candidate_id + key(row))));
watch(rows, list => {
  checked.value = list.filter(row => !props.limited && !row.problem && !row.conflict && !duplicate(row)
    && !Object.hasOwn(props.values, key(row))).map(row => row.candidate_id + key(row));
}, { immediate: true });
function toggle(row: EvidenceCandidate) {
  const id = row.candidate_id + key(row), remove = checked.value.includes(id);
  checked.value = picked.value.filter(item => key(item) !== key(row)).map(item => item.candidate_id + key(item));
  if (!remove) checked.value.push(id);
}
</script>

<template>
  <section v-if="source">
    <label class="field">Choose one observation
      <select :value="source.group" @change="selected = ($event.target as HTMLSelectElement).value">
        <option v-for="(group, index) in groups" :key="group[0]!.group" :value="group[0]!.group">
          {{ index + 1 }} · {{ group[0]!.label }} · {{ group[0]!.target }} · {{ group[0]!.observed_at || 'Time unavailable' }}
        </option>
      </select>
    </label>
    <p>{{ source.scope === 'rca' ? 'RCA result' : 'Remediation plan · Revision ' + source.revision }} · {{ source.target || source.label }}</p>
    <small>{{ source.observed_at || 'Time unavailable' }} · {{ source.run_id || 'Run ID unavailable' }}</small>
    <p v-if="source.problem" class="warn">{{ source.problem }}</p>
    <p v-if="rows.some(row => row.conflict || changing(row))" class="warn">Check each difference before replacing a value. You can switch observations above.</p>
    <label v-for="row in rows" :key="row.candidate_id + key(row)" class="suggestion">
      <input type="checkbox" :checked="checked.includes(row.candidate_id + key(row))" :disabled="disabled || !!row.problem" @change="toggle(row)" />
      <span><strong>{{ key(row).replace(/^expected_/, '').replaceAll('_', ' ') }}</strong>
        <small v-if="changing(row)" class="warn">Replaces {{ values[key(row)] }}</small>
        <code>{{ JSON.stringify(row.value) }}</code>
        <small>{{ row.source_path.join('.') }}</small>
        <small v-if="row.conflict" class="warn">Values differ across observations</small>
      </span>
    </label>
    <button type="button" class="btn primary" :disabled="disabled || !picked.length" @click="emit('apply', picked)">Apply {{ picked.length }} selected to draft</button>
  </section>
</template>

<style scoped>
.suggestion{display:flex;align-items:flex-start;gap:.8rem;padding:1rem;margin:.8rem 0;background:#162c3c;border-radius:.5rem;border:1px solid #365267}
.suggestion:has(input:checked){background:#123738;border-color:#42b3aa}
input{accent-color:#46c2ac;width:1.1rem;height:1.1rem;flex-shrink:0}
strong{display:block;text-transform:capitalize}code,small{display:block;margin-top:.4rem;overflow-wrap:anywhere}
small{color:#b4c7d6}.warn{color:#f8d190}select{width:100%;min-width:0}p{overflow-wrap:anywhere}
</style>
