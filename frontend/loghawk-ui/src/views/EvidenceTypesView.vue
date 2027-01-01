<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import ConfirmDialog from "../components/ConfirmDialog.vue";
import { deleteEvidenceType, listEvidenceTypes } from "../services/api";
import type { EvidenceTypeListing, EvidenceTypeOrigin, EvidenceTypeSummary } from "../types/api";

const filters = [
  { value: "all", label: "All Evidence Types" },
  { value: "mine", label: "My Evidence Types" },
  { value: "builtin", label: "Built-in" },
] as const;
const query = ref("");
const origin = ref<EvidenceTypeOrigin>("all");
const results = ref<EvidenceTypeListing>();
const loading = ref(false);
const error = ref("");
const notice = ref("");
const target = ref<EvidenceTypeSummary>();
const deleting = ref(false);
let controller: AbortController | undefined;
let timer: ReturnType<typeof setTimeout> | undefined;

async function load(offset = 0): Promise<void> {
  clearTimeout(timer);
  controller?.abort();
  controller = new AbortController();
  const { signal } = controller;
  loading.value = true;
  error.value = "";
  try {
    const page = await listEvidenceTypes(query.value.trim(), origin.value, Math.max(0, offset), signal);
    if (signal.aborted) return;
    if (page.offset && !page.items.length) {
      return await load(Math.floor(Math.max(0, page.total - 1) / page.limit) * page.limit);
    }
    results.value = page;
  } catch (e) {
    if (!signal.aborted) {
      results.value = undefined;
      error.value = e instanceof Error ? e.message : String(e);
    }
  } finally {
    if (!signal.aborted) loading.value = false;
  }
}

async function remove() {
  const item = target.value;
  if (!item?.permissions.can_delete || item.builtin || deleting.value) return;
  deleting.value = true;
  error.value = notice.value = "";
  try {
    await deleteEvidenceType(item.id, item.head_revision_id);
    notice.value = "Deleted “" + item.name + "”. Saved revisions are retained.";
    await load(results.value?.offset);
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e);
  } finally {
    target.value = undefined;
    deleting.value = false;
  }
}

watch(query, () => {
  controller?.abort();
  clearTimeout(timer);
  loading.value = true;
  notice.value = "";
  timer = setTimeout(() => void load(), 250);
});
watch(origin, () => { notice.value = ""; void load(); });
onMounted(() => void load());
onBeforeUnmount(() => { clearTimeout(timer); controller?.abort(); });
</script>

<template>
  <section class="view library">
    <header class="view-header">
      <div>
        <h1>Evidence Types</h1>
        <p>Find a definition or clone one to adapt its instructions.</p>
      </div>
      <RouterLink class="btn primary" to="/rca/evidence-types/new">Create Evidence Type</RouterLink>
    </header>
    <form class="filters" role="search" @submit.prevent="load()">
      <label class="field search">
        Search by name or owner
        <input v-model="query" type="search" maxlength="200" placeholder="Try Raw logs or an owner’s name" />
      </label>
      <button class="btn" type="button" :disabled="loading" @click="load(results?.offset)">Refresh</button>
    </form>
    <div class="switcher">
      <div class="actions" role="group" aria-label="Filter evidence types">
        <button v-for="filter in filters" :key="filter.value" class="btn" :aria-pressed="origin === filter.value"
          @click="origin = filter.value">{{ filter.label }}</button>
      </div>
      <span class="muted" role="status">
        <template v-if="loading">Loading…</template>
        <template v-else-if="results">{{ results.total }} {{ results.total === 1 ? 'type' : 'types' }}</template>
      </span>
    </div>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-if="notice" class="success" role="status">{{ notice }}</p>
    <template v-if="results && !loading">
      <div v-if="results.items.length" class="catalog">
        <article v-for="item in results.items" :key="item.id" class="card type">
          <div class="meta">
            <span class="format" :title="item.builtin ? 'Default format for a clone' : 'File format'">
              {{ item.file_format.toUpperCase() }}
            </span>
            <span class="pill">{{ item.builtin ? 'Built-in · Read-only' : 'Custom' }}</span>
          </div>
          <h2>{{ item.name }}</h2>
          <p class="description">{{ item.description }}</p>
          <p class="muted byline">{{ item.userid }} · Revision {{ item.revision.number }}</p>
          <div class="actions">
            <RouterLink class="btn open" :to="{ name: 'evidence-type-detail', params: { id: item.id } }">
              {{ !item.builtin && item.permissions.can_edit ? 'View / Edit' : 'View' }}
            </RouterLink>
            <RouterLink v-if="item.permissions.can_clone" class="btn"
              :to="{ name: 'evidence-type-create', query: { source: item.id, revision: item.revision.id } }">
              Clone
            </RouterLink>
            <button v-if="!item.builtin && item.permissions.can_delete" class="btn remove"
              :disabled="deleting" @click="target = item">Delete</button>
          </div>
        </article>
      </div>
      <div v-else class="card">
        <h2>No matching evidence types</h2>
        <p class="muted">Try a different name or owner, or browse all types to find a starting point.</p>
        <button class="btn" @click="query = ''; origin = 'all'">Show all evidence types</button>
      </div>
      <nav v-if="results.total > results.limit" class="actions" aria-label="Evidence type pages">
        <button class="btn" :disabled="!results.offset" @click="load(results.offset - results.limit)">Previous</button>
        <span>{{ results.offset + 1 }}–{{ results.offset + results.items.length }} of {{ results.total }}</span>
        <button class="btn" :disabled="results.offset + results.items.length >= results.total"
          @click="load(results.offset + results.limit)">Next</button>
      </nav>
    </template>
    <ConfirmDialog v-if="target" title="Delete evidence type?"
      :message="'Remove “' + target.name + '” by ' + target.userid + ' from the list? Saved revisions and audit history will be retained.'"
      :confirm-label="deleting ? 'Deleting…' : 'Delete Evidence Type'" cancel-label="Cancel"
      @confirm="remove" @cancel="!deleting && (target = undefined)" />
  </section>
</template>

<style scoped>
.library { overflow-wrap: anywhere; }
.view-header, .filters, .switcher, .meta { display: flex; gap: .8rem; flex-wrap: wrap; justify-content: space-between; align-items: center; }
.filters { align-items: end; }
.search { flex: 1; min-width: min(15rem, 100%); }
.switcher .btn { font-size: .88rem; padding: .5rem .8rem; background: transparent; }
.switcher [aria-pressed="true"] { background: #173834; color: #90eed7; border-color: #5fcdb4; }
.catalog { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 19.5rem), 1fr)); gap: 1rem; }
.type { display: flex; flex-direction: column; gap: .85rem; min-width: 0; }
.type:hover, .type:focus-within { border-color: #587c93; }
.type h2, .type p, .library > p { margin: 0; }
.format { font: 700 .8rem ui-monospace, monospace; letter-spacing: .04em; color: #91d0ff; }
.description { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 4; overflow: hidden; color: #c8d5de; line-height: 1.55; font-size: .92rem; }
.type .byline { margin-top: auto; padding-top: .4rem; font-size: .84rem; }
.type .actions { border-top: 1px solid #2d404e; padding-top: .85rem; gap: .5rem; }
.type .btn { padding: .5rem .75rem; font-size: .87rem; }
.open { color: #b3ddff; background: #193953; border-color: #34688d; }
.remove { background: transparent; border-color: transparent; color: #ffadad; margin-left: auto; }
.btn:hover:not(:disabled) { border-color: currentColor; }
</style>
