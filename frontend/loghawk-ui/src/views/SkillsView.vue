<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useRoute } from "vue-router";
import { deleteSkill, getSkillCatalog, listSkills } from "../services/api";
import { skillCategory, skillDate, skillUrl } from "../services/skillWorkspace";
import type { SkillListing, SkillOrigin, SkillSummary } from "../types/api";
import ConfirmDialog from "../components/ConfirmDialog.vue";
const route = useRoute(), category = computed(() => skillCategory(String(route.params.category)));
const results = ref<SkillListing | null>(null), query = ref(""), origin = ref<SkillOrigin>("all"), status = ref("");
const offset = ref(0), loading = ref(false), error = ref(""), canCreate = ref(false), deleting = ref(false), target = ref<SkillSummary | null>(null);
let controller: AbortController | undefined, generation = 0;
async function load() {
  controller?.abort(); controller = new AbortController(); const current = ++generation;
  loading.value = true; error.value = "";
  try {
    const [value, catalog] = await Promise.all([listSkills(category.value.id, query.value, offset.value, origin.value, status.value, controller.signal), getSkillCatalog(controller.signal)]);
    if (current !== generation) return;
    results.value = value; canCreate.value = catalog.permissions.can_create;
  } catch (e) { if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === generation) loading.value = false; }
}
function search() { offset.value = 0; void load(); }
function page(delta: number) { offset.value = Math.max(0, offset.value + delta * 24); void load(); }
async function remove() {
  if (!target.value || deleting.value) return;
  deleting.value = true;
  try { await deleteSkill(target.value.id); target.value = null; if (results.value?.items.length === 1 && offset.value) offset.value -= 24; await load(); }
  catch (e) { error.value = e instanceof Error ? e.message : String(e); target.value = null; }
  finally { deleting.value = false; }
}
watch(() => category.value.id, () => { query.value = ""; origin.value = "all"; status.value = ""; offset.value = 0; results.value = null; void load(); });
onMounted(() => void load()); onBeforeUnmount(() => { ++generation; controller?.abort(); });
</script>
<template>
  <section class="view skill-library">
    <header class="view-header"><div><p class="eyebrow">AI Skills &amp; Prompt Sets</p><h1>{{ category.plural }}</h1><p>{{ category.purpose }}</p></div><RouterLink v-if="canCreate" class="btn primary" :to="skillUrl(category.id) + '/new'">Create {{ category.label }} Skill</RouterLink></header>
    <form class="card filters" @submit.prevent="search"><label class="field search">Search skills<input v-model="query" maxlength="200" placeholder="Name, owner or package text…" /></label><label class="field">Collection<select v-model="origin" @change="search"><option value="all">All skills</option><option value="mine">My Skills</option><option value="builtin">SkillsBuiltin</option></select></label><label class="field">Latest revision<select v-model="status" @change="search"><option value="">Any status</option><option value="READY">Ready</option><option value="DRAFT">Draft</option></select></label><div class="actions"><button class="btn" :disabled="loading">Search</button><button type="button" class="btn" :disabled="loading" @click="load">Refresh</button></div></form>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="loading" role="status">Loading skills…</p>
    <template v-if="results && !loading"><p class="muted">{{ results.total }} matching skills · Built-in skills are read-only. Clone one to make it your own.</p>
      <div class="skill-grid"><article v-for="skill in results.items" :key="skill.id" class="card skill-card" :class="{ builtin: skill.builtin }"><div class="actions"><span class="pill">{{ skill.builtin ? 'SkillsBuiltin · Read-only' : 'Custom' }}</span><span class="pill" :class="{ ready: skill.revision.status === 'READY' }">{{ skill.revision.status }}</span></div><h2>{{ skill.name }}</h2><p class="description">{{ skill.description || 'Draft package: open the builder to complete its description and instructions.' }}</p><p class="muted">{{ skill.userid }} · Revision {{ skill.revision.number }}<br />{{ skillDate(skill.updated_at) }}</p><p v-if="skill.version && !skill.version.startsWith('sha256:')" class="muted">Version {{ skill.version }}</p><p v-if="skill.revision.status === 'DRAFT' && skill.ready_revision_id" class="retained">An earlier Ready revision is retained.</p><div class="actions card-actions"><RouterLink class="btn" :to="skillUrl(category.id, skill.id)">{{ skill.permissions.can_edit ? 'View / Edit' : 'View' }}</RouterLink><RouterLink v-if="skill.permissions.can_clone" class="btn" :to="{ path: skillUrl(category.id) + '/new', query: { source: skill.id, revision: skill.head_revision_id } }">Clone</RouterLink><button v-if="skill.permissions.can_delete" type="button" class="btn delete" :disabled="deleting" @click="target = skill">Delete</button></div></article></div>
      <section v-if="!results.items.length" class="card"><h2>No matching skills</h2><p class="muted">Try another filter or create a skill for this category.</p></section>
      <nav class="actions" aria-label="Skill pages"><button class="btn" :disabled="offset === 0" @click="page(-1)">Previous</button><span>{{ results.total ? offset + 1 : 0 }}–{{ Math.min(offset + results.items.length, results.total) }} of {{ results.total }}</span><button class="btn" :disabled="offset + results.items.length >= results.total" @click="page(1)">Next</button></nav>
    </template>
    <ConfirmDialog v-if="target" title="Delete this skill?" :message="'Delete ' + target.name + '? Saved revisions, audit history and captured clone baselines will be retained.'" :confirm-label="deleting ? 'Deleting…' : 'Delete Skill'" cancel-label="Keep Skill" @confirm="remove" @cancel="!deleting && (target = null)" />
  </section>
</template>
<style scoped>
.eyebrow{font-size:.75rem;color:#6bd7bb;text-transform:uppercase;letter-spacing:.1em;margin:0 0 .6rem!important}.view-header{flex-wrap:wrap}.filters{display:flex;flex-wrap:wrap;align-items:end;gap:.8rem}.search{flex:1;min-width:min(100%,15rem)}.skill-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr));gap:1rem}.skill-card{display:flex;flex-direction:column;gap:.7rem;min-width:0}.skill-card h2{margin:0;font-size:1.1rem;overflow-wrap:anywhere}.skill-card p{margin:0;line-height:1.6}.description{white-space:pre-wrap;overflow-wrap:anywhere}.builtin{border-top:3px solid #6bd7bb}.ready{background:#1d3a36;color:#8fe5ce}.retained{color:#f3cb80;font-size:.8rem}.card-actions{margin-top:auto;padding-top:.5rem}.delete{color:#ffb4b4}
</style>
