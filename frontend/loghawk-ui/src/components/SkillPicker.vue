<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { getSkill, listSkills } from "../services/api";
import { selectedSkillFromDetail, skillRevisionLink } from "../services/skillWorkspace";
import type { SelectedSkill, SkillCategory, SkillListing, SkillOrigin, SkillSummary } from "../types/api";

const props = defineProps<{
  modelValue: SelectedSkill[] | null; category: SkillCategory; title: string;
  maximum: number; disabled?: boolean; legacyNames?: string[]; lockedMessage?: string;
}>();
const emit = defineEmits<{ "update:modelValue": [value: SelectedSkill[]]; busy: [value: boolean] }>();
const search = ref(""), origin = ref<SkillOrigin>("all"), offset = ref(0);
const results = ref<SkillListing | null>(null), loading = ref(false), choosing = ref(false), error = ref("");
const count = computed(() => props.modelValue?.length ?? props.legacyNames?.length ?? 0);
const selected = (id: string) => props.modelValue?.some(skill => skill.skill_id === id) ?? false;
let disposed = false, listGeneration = 0, choiceGeneration = 0, open = false;
let listController: AbortController | undefined, choiceController: AbortController | undefined;
let searchTimer: number | undefined;
function cancelChoice() {
  ++choiceGeneration; choiceController?.abort(); choosing.value = false; emit("busy", false);
}
function cancelList() { ++listGeneration; listController?.abort(); loading.value = false; }
async function load() {
  if (disposed || props.disabled || props.modelValue === null || !open) return;
  cancelList(); const current = listGeneration;
  const controller = new AbortController(); listController = controller;
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  loading.value = true; error.value = "";
  try {
    const value = await listSkills(props.category, search.value.trim(), offset.value, origin.value, "", controller.signal, true);
    if (disposed || current !== listGeneration || props.disabled) return;
    results.value = value;
  } catch (e) {
    if (!disposed && current === listGeneration && !props.disabled) {
      results.value = null;
      error.value = controller.signal.aborted ? "Skill search timed out. Retry the search." : e instanceof Error ? e.message : String(e);
    }
  } finally { window.clearTimeout(timeout); if (current === listGeneration) loading.value = false; }
}
function scheduleSearch() {
  cancelList(); results.value = null; offset.value = 0;
  if (searchTimer !== undefined) window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(() => void load(), 250);
}
watch([search, origin], scheduleSearch);
watch(() => props.modelValue, () => { if (choosing.value) cancelChoice(); });
watch(() => props.disabled, disabled => {
  if (disabled) { cancelList(); cancelChoice(); open = false; }
});
function toggleMenu(event: Event) {
  open = (event.target as HTMLDetailsElement).open;
  if (open) void load(); else cancelList();
}
function page(delta: number) {
  if (loading.value || choosing.value) return;
  offset.value = Math.max(0, offset.value + delta * 24); void load();
}
async function toggle(item: SkillSummary) {
  if (props.disabled || choosing.value || props.modelValue === null) return;
  if (selected(item.id)) { remove(item.id); return; }
  if (!item.ready_revision_id || props.modelValue.length >= props.maximum) return;
  cancelChoice(); const current = choiceGeneration, previousSelection = props.modelValue;
  const controller = new AbortController(); choiceController = controller;
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  choosing.value = true; emit("busy", true); error.value = "";
  try {
    const detail = await getSkill(item.id, item.ready_revision_id, controller.signal);
    if (disposed || current !== choiceGeneration || props.disabled || props.modelValue === null || props.modelValue !== previousSelection) return;
    if (detail.category !== props.category || detail.id !== item.id || detail.revision.id !== item.ready_revision_id)
      throw new Error("The returned skill revision does not match this selection. Refresh and try again.");
    const choice = selectedSkillFromDetail(detail);
    if (!selected(item.id) && props.modelValue.length < props.maximum) emit("update:modelValue", [...props.modelValue, choice]);
  } catch (e) {
    if (!disposed && current === choiceGeneration && !props.disabled)
      error.value = controller.signal.aborted ? "Selecting this skill timed out. Try again." : e instanceof Error ? e.message : String(e);
  } finally {
    window.clearTimeout(timeout);
    if (current === choiceGeneration) { choosing.value = false; emit("busy", false); }
  }
}
function remove(id: string) {
  if (!props.disabled && !choosing.value && props.modelValue !== null)
    emit("update:modelValue", props.modelValue.filter(skill => skill.skill_id !== id));
}
function clear() {
  if (!props.disabled && !choosing.value) { error.value = ""; emit("update:modelValue", []); }
}
onBeforeUnmount(() => {
  disposed = true; cancelList(); cancelChoice();
  if (searchTimer !== undefined) window.clearTimeout(searchTimer);
});
</script>

<template>
  <section class="skill-picker" :aria-label="title">
    <header><h2>{{ title }}</h2><span aria-live="polite">{{ count }} / {{ maximum }} selected</span></header>
    <template v-if="modelValue === null">
      <div class="chips"><span v-for="name in legacyNames || []" :key="name" class="chip">{{ name }}<small>Saved selection · revision not recorded</small></span></div>
      <p class="muted">This older selection is retained as saved. No current revision has been substituted.</p>
      <button v-if="!disabled" type="button" class="btn" @click="clear">Replace saved selection</button>
    </template>
    <template v-else>
      <div v-if="modelValue.length" class="chips" aria-label="Selected skills">
        <span v-for="skill in modelValue" :key="skill.skill_id" class="chip">
          <span><strong>{{ skill.name }}</strong><small>{{ skill.builtin ? 'SkillsBuiltin' : skill.userid }} · {{ skill.revision_number ? 'Revision ' + skill.revision_number : 'Saved revision' }}</small>
            <RouterLink :to="skillRevisionLink(category, skill)" target="_blank" rel="noopener">View revision ↗</RouterLink></span>
          <button v-if="!disabled" type="button" :disabled="choosing" :aria-label="'Remove ' + skill.name + ' by ' + skill.userid" @click="remove(skill.skill_id)">×</button>
        </span>
      </div>
      <p v-else class="muted">None · No additional skills selected.</p>
      <details v-if="!disabled" @toggle="toggleMenu">
        <summary>Choose skills…</summary>
        <fieldset :disabled="choosing">
          <legend>Choose Ready skills · up to {{ maximum }}</legend>
          <label class="search">Search skills<input v-model="search" type="search" maxlength="200" placeholder="Name, owner or instructions…" /></label>
          <label class="collection">Collection<select v-model="origin"><option value="all">All skills</option><option value="mine">My skills</option><option value="builtin">SkillsBuiltin</option></select></label>
          <p v-if="loading" class="muted" role="status">Searching skills…</p>
          <div v-else class="options">
            <article v-for="item in results?.items || []" :key="item.id" class="option" :class="{ selected: selected(item.id) }">
              <label><input type="checkbox" :checked="selected(item.id)" :disabled="!selected(item.id) && count >= maximum" @change="toggle(item)" />
                <span><strong>{{ item.name }}</strong><small>{{ item.builtin ? 'SkillsBuiltin' : item.userid + ' · Custom' }} · {{ item.revision.status === 'READY' ? 'Ready revision ' + item.revision.number : 'Earlier Ready revision available' }}</small>
                  <small v-if="selected(item.id) && modelValue?.find(skill => skill.skill_id === item.id)?.revision_id !== item.ready_revision_id">Your selected revision is retained. Remove and reselect to use the latest Ready revision.</small>
                  <small v-if="item.revision.status === 'READY'">{{ item.description }}</small>
                  <small v-else>Latest revision is Draft. Selection uses the earlier Ready revision.</small></span></label>
              <RouterLink v-if="item.ready_revision_id" :to="skillRevisionLink(category, { skill_id: item.id, revision_id: item.ready_revision_id })" target="_blank" rel="noopener">View revision ↗</RouterLink>
            </article>
          </div>
          <p v-if="!loading && results && !results.items.length" class="muted">No Ready skills match this search.</p>
          <div class="pagination"><button type="button" class="btn" :disabled="loading || !offset" @click="page(-1)">Previous</button>
            <span v-if="results" class="muted">{{ results.total ? offset + 1 : 0 }}–{{ Math.min(offset + 24, results.total) }} of {{ results.total }}</span>
            <button type="button" class="btn" :disabled="loading || !results || offset + 24 >= results.total" @click="page(1)">Next</button>
          </div>
          <p v-if="count >= maximum" class="muted">Selection limit reached. Remove a skill to choose another.</p>
          <button type="button" class="btn" :disabled="!count" @click="clear">Clear — None</button>
        </fieldset>
      </details>
    </template>
    <p v-if="choosing" class="muted" role="status">Loading the selected Ready revision…</p>
    <p v-if="error" class="error" role="alert">{{ error }} <button v-if="!disabled && !choosing" type="button" class="btn" @click="load">Refresh choices</button></p>
    <p class="muted help">Selected revisions remain fixed. Instructions share the model’s context budget.</p>
    <p v-if="disabled && lockedMessage" class="muted">{{ lockedMessage }}</p>
    <slot />
  </section>
</template>

<style scoped>
.skill-picker{min-width:0;padding:.85rem;border:1px solid #344f54;border-radius:.65rem;background:#101c24;color:#e8edf2}header{display:flex;align-items:center;justify-content:space-between;gap:.6rem;flex-wrap:wrap}h2{font-size:.95rem;margin:0}header>span,.muted{font-size:.78rem;color:#aebbc7;line-height:1.5}.muted{margin:.6rem 0}.help{margin-bottom:0}.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin:.7rem 0}.chip{display:inline-flex;align-items:center;gap:.5rem;max-width:100%;border:1px solid #538b7d;border-radius:.6rem;background:#203e3a;padding:.35rem .6rem;color:#b5ecdf;font-size:.8rem}.chip>span{min-width:0;overflow-wrap:anywhere}.chip small,.chip a{display:block;font-size:.7rem;line-height:1.6}.chip button{border:0;background:transparent;color:inherit;font-size:1.2rem;cursor:pointer}a{color:#a9dacc;font-size:.75rem;overflow-wrap:anywhere}details{margin-top:.7rem}summary{padding:.6rem;border:1px solid #51716f;border-radius:.4rem;background:#17232d;color:#a9dacc;cursor:pointer}fieldset{border:0;min-width:0;padding:0;margin:.7rem 0 0}legend{font-size:.75rem;color:#aebbc7}.search,.collection{display:grid;gap:.3rem;margin:.6rem 0;font-size:.8rem}input[type=search],select{box-sizing:border-box;width:100%;min-width:0;padding:.6rem;background:#17232d;color:#e8edf2;border:1px solid #344553;border-radius:.4rem;font:inherit}.options{display:grid;gap:.45rem;max-height:21rem;overflow:auto}.option{padding:.65rem;border:1px solid #344553;border-radius:.4rem;background:#17232d}.option.selected{border-color:#6bd7bb}.option label{display:flex;gap:.6rem;cursor:pointer;font-size:.8rem}.option label>span{min-width:0;overflow-wrap:anywhere}.option input{width:auto;flex-shrink:0;accent-color:#6bd7bb;margin-top:.2rem}.option small{display:block;margin-top:.25rem;color:#aebbc7;line-height:1.5}.option>a{display:inline-block;margin:.35rem 0 0 1.6rem}.pagination{display:flex;align-items:center;justify-content:space-between;gap:.5rem;margin:.7rem 0;flex-wrap:wrap}.btn{padding:.4rem .6rem;background:#223541;color:#e8edf2;border:1px solid #48616c;border-radius:.4rem;cursor:pointer;font:inherit;font-size:.78rem}.error{color:#ffc4c4;font-size:.8rem}button:disabled{opacity:.6;cursor:not-allowed}:is(button,input,select,summary,a):focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}
</style>
