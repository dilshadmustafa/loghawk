<script setup lang="ts">
import { computed, ref } from "vue";
import type { RcaSkill } from "../types/api";

const props = defineProps<{
  modelValue: string[];
  skills: RcaSkill[];
  maximum: number;
  disabled?: boolean;
}>();
const emit = defineEmits<{ "update:modelValue": [value: string[]] }>();
const search = ref("");
const label = (name: string) => name.split("-").map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
const matches = computed(() => {
  const query = search.value.trim().toLowerCase();
  return props.skills.filter(skill =>
    `${label(skill.name)} ${skill.description}`.toLowerCase().includes(query));
});
function toggle(name: string) {
  if (props.disabled) return;
  const selected = props.modelValue.includes(name);
  if (!selected && (props.modelValue.length >= props.maximum || !props.skills.some(skill => skill.name === name))) return;
  emit("update:modelValue", selected
    ? props.modelValue.filter(value => value !== name)
    : [...props.modelValue, name]);
}
</script>

<template>
  <section class="remediation-skill-picker" aria-label="Remediation skills">
    <header><h3>Remediation skills <small>Optional</small></h3><span aria-live="polite">{{ modelValue.length }} / {{ maximum }} selected</span></header>
    <div v-if="modelValue.length" class="skill-chips" aria-label="Selected remediation skills">
      <span v-for="name in modelValue" :key="name" class="skill-chip">
        <span>{{ label(name) }}<small v-if="!skills.some(skill => skill.name === name)">Saved selection · not in current catalog</small></span>
        <button type="button" :disabled="disabled" :aria-label="'Remove ' + label(name)" @click="toggle(name)">×</button>
      </span>
    </div>
    <p v-else class="muted">No additional skills selected.</p>
    <details>
      <summary>Choose skills…</summary>
      <fieldset :disabled="disabled">
        <legend>Select up to {{ maximum }} skills</legend>
        <label class="search-field">Search skills<input v-model="search" type="search" placeholder="Search by name or description…" /></label>
        <div class="skill-options">
          <label v-for="skill in matches" :key="skill.name" class="skill-option">
            <input type="checkbox" :checked="modelValue.includes(skill.name)"
              :disabled="modelValue.length >= maximum && !modelValue.includes(skill.name)" @change="toggle(skill.name)" />
            <span><strong>{{ label(skill.name) }}</strong> · v{{ skill.version }}<small>{{ skill.description }}</small></span>
          </label>
        </div>
        <p v-if="!matches.length" class="muted">No matching skills.</p>
        <p v-if="modelValue.length >= maximum" class="muted">Remove a skill to choose another.</p>
      </fieldset>
    </details>
    <p class="muted skill-help">Selected instructions share the model’s context budget.</p>
  </section>
</template>

<style scoped>
.remediation-skill-picker{min-width:0;border:1px solid #344f54;border-radius:.55rem;padding:.85rem;background:#101c24}
header{display:flex;justify-content:space-between;gap:.7rem;flex-wrap:wrap;align-items:center}h3{font-size:.9rem;margin:0}h3 small,header>span{font-size:.75rem;color:#aebbc7}h3 small{font-weight:400;margin-left:.4rem}
.skill-chips{display:flex;flex-wrap:wrap;gap:.4rem;margin:.7rem 0}.skill-chip{display:inline-flex;align-items:center;gap:.4rem;max-width:100%;border:1px solid #538b7d;border-radius:1rem;background:#203e3a;color:#b5ecdf;padding:.25rem .6rem;font-size:.8rem}.skill-chip>span{min-width:0;overflow-wrap:anywhere}.skill-chip small{display:block;font-size:.7rem;color:#aebbc7}.skill-chip button{color:inherit;background:transparent;border:0;font-size:1.1rem;cursor:pointer;padding:0 .15rem;flex-shrink:0}
details{margin-top:.6rem}summary{cursor:pointer;color:#a9dacc;padding:.55rem .65rem;background:#17232d;border:1px solid #51716f;border-radius:.4rem}fieldset{border:0;min-width:0;margin:.7rem 0 0;padding:0}legend,.muted{font-size:.8rem;color:#aebbc7;line-height:1.5}.muted{margin:.5rem 0}.skill-help{margin-bottom:0}.search-field{display:grid;gap:.35rem;font-size:.8rem;margin:.5rem 0}.search-field input{width:100%;box-sizing:border-box;min-width:0;color:#e8edf2;background:#17232d;border:1px solid #344553;border-radius:.4rem;padding:.6rem;font:inherit}
.skill-options{display:grid;gap:.4rem;max-height:260px;overflow:auto}.skill-option{display:flex;align-items:flex-start;gap:.55rem;padding:.65rem;background:#17232d;border:1px solid #344553;border-radius:.4rem;font-size:.8rem;cursor:pointer}.skill-option input{width:auto;flex-shrink:0;margin-top:.2rem;accent-color:#6bd7bb}.skill-option>span{min-width:0;overflow-wrap:anywhere}.skill-option small{display:block;color:#aebbc7;line-height:1.5;margin-top:.25rem}
button:focus-visible,input:focus-visible,summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}button:disabled,.skill-option:has(input:disabled){cursor:not-allowed;opacity:.7}
</style>
