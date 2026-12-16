<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { inspectSkill } from "../services/api";
import { changedFiles, lineDiff } from "../services/skillWorkspace";
import type { SkillCategory, SkillMetadata } from "../types/api";
const props = defineProps<{ category: SkillCategory; beforeName: string; afterName: string; before: Record<string, string>; after: Record<string, string>; beforeLabel: string; afterLabel: string }>();
const mode = ref<"split" | "unified">("split"), selected = ref("");
const files = computed(() => changedFiles(props.before, props.after));
const changed = computed(() => files.value.filter(item => item.kind !== "unchanged"));
const counts = computed(() => ({ added: changed.value.filter(i => i.kind === "added").length, removed: changed.value.filter(i => i.kind === "removed").length, modified: changed.value.filter(i => i.kind === "modified").length }));
const diff = computed(() => lineDiff(props.before[selected.value] ?? "", props.after[selected.value] ?? ""));
const metadataChanges = ref<string[]>([]), metadataNote = ref("");
let controller: AbortController | undefined, timer: ReturnType<typeof setTimeout> | undefined, generation = 0;
function flatten(metadata: SkillMetadata) {
  const result: Record<string, string> = {};
  for (const [key, value] of Object.entries(metadata)) {
    if (typeof value === "string") result[key] = value;
    else for (const [nested, text] of Object.entries(value)) result[key + "." + nested] = text;
  }
  return result;
}
watch(() => [props.before, props.after, props.beforeName, props.afterName], () => {
  if (!files.value.some(item => item.path === selected.value)) selected.value = changed.value[0]?.path ?? files.value[0]?.path ?? "";
  controller?.abort(); clearTimeout(timer); const current = ++generation; metadataChanges.value = []; metadataNote.value = "Inspecting metadata…";
  timer = setTimeout(async () => {
    controller = new AbortController();
    try {
      const [before, after] = await Promise.all([
        inspectSkill({ category: props.category, name: props.beforeName, resources: props.before }, controller.signal),
        inspectSkill({ category: props.category, name: props.afterName, resources: props.after }, controller.signal),
      ]);
      if (current !== generation) return;
      if (!before.form || !after.form) { metadataNote.value = "Metadata cannot be inspected as form fields; compare the exact SKILL.md text below."; return; }
      const left = flatten(before.form.metadata), right = flatten(after.form.metadata);
      metadataChanges.value = [...new Set([...Object.keys(left), ...Object.keys(right)])].filter(key => left[key] !== right[key]).sort();
      metadataNote.value = metadataChanges.value.length ? "Metadata changed: " + metadataChanges.value.join(", ") : "Metadata unchanged.";
    } catch (e) { if (current === generation && !(e instanceof DOMException && e.name === "AbortError")) metadataNote.value = "Metadata inspection unavailable; the exact file comparison remains below."; }
  }, 350);
}, { deep: true, immediate: true });
onBeforeUnmount(() => { ++generation; controller?.abort(); clearTimeout(timer); });
</script>
<template>
  <section class="comparison" aria-label="Compare skill changes">
    <div class="actions"><span>{{ counts.added }} added · {{ counts.modified }} modified · {{ counts.removed }} removed</span><button type="button" class="btn" :aria-pressed="mode === 'split'" @click="mode = 'split'">Side by side</button><button type="button" class="btn" :aria-pressed="mode === 'unified'" @click="mode = 'unified'">Unified</button></div>
    <p class="muted" role="status">{{ metadataNote }}</p>
    <p v-if="!changed.length" class="success">No file changes.</p>
    <div class="compare-layout"><nav class="file-list" aria-label="Files in comparison"><button v-for="file in files" :key="file.path" type="button" :aria-pressed="selected === file.path" @click="selected = file.path"><span class="pill" :class="file.kind">{{ file.kind }}</span><span>{{ file.path }}</span></button></nav>
      <section v-if="selected" class="file-diff"><h3>{{ selected }}</h3><div class="diff-headings"><strong>{{ beforeLabel }}</strong><strong>{{ afterLabel }}</strong></div>
        <p v-if="diff.coarse" class="muted">Large changed section shown as a complete replacement. All text is retained.</p>
        <div v-if="mode === 'split'" class="split"><pre :aria-label="beforeLabel"><template v-for="(row, i) in diff.lines" :key="i"><span v-if="row.kind !== 'add'" :class="row.kind"><small>{{ row.before }}</small>{{ row.text }}<em v-if="!row.text.endsWith('\n')"> ⏎ no final newline</em></span></template></pre><pre :aria-label="afterLabel"><template v-for="(row, i) in diff.lines" :key="i"><span v-if="row.kind !== 'remove'" :class="row.kind"><small>{{ row.after }}</small>{{ row.text }}<em v-if="!row.text.endsWith('\n')"> ⏎ no final newline</em></span></template></pre></div>
        <pre v-else class="unified" aria-label="Unified file differences"><span v-for="(row, i) in diff.lines" :key="i" :class="row.kind"><small>{{ row.before ?? '' }} {{ row.after ?? '' }}</small><b>{{ row.kind === 'add' ? '+' : row.kind === 'remove' ? '−' : ' ' }}</b>{{ row.text }}<em v-if="!row.text.endsWith('\n')"> ⏎ no final newline</em></span></pre>
      </section>
    </div>
  </section>
</template>
<style scoped>
.comparison{min-width:0}.compare-layout{display:grid;grid-template-columns:minmax(150px,210px) minmax(0,1fr);gap:1rem}.file-list{display:grid;align-content:start;gap:.5rem}.file-list button{display:grid;gap:.4rem;text-align:left;padding:.65rem;background:#17232d;border:1px solid #405665;border-radius:.4rem;color:inherit;overflow-wrap:anywhere;cursor:pointer}.file-list [aria-pressed=true]{border-color:#6bd7bb}.file-diff{min-width:0}.file-diff h3{overflow-wrap:anywhere}.diff-headings,.split{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem}.diff-headings{font-size:.8rem;color:#aebbc7}.split pre,.unified{background:#0d171e;overflow:auto;max-height:65vh;margin:.5rem 0;font:12px/1.65 ui-monospace,Consolas,monospace;tab-size:2}.split pre>span,.unified>span{display:block;min-height:1.65em;white-space:pre-wrap;overflow-wrap:anywhere;padding:0 .35rem}.split small,.unified small{display:inline-block;min-width:3rem;color:#93a7b6;user-select:none}.unified small{min-width:5rem}.unified b{margin-right:.5rem}.add,.added{background:#173e32;color:#9de8c1}.remove,.removed{background:#492b32;color:#ffc1c8}.modified{color:#f3cb80}.file-diff em{font-size:.7rem;color:#aebbc7}button:focus-visible{outline:2px solid #6bd7bb;outline-offset:2px}@media(max-width:1000px){.compare-layout{grid-template-columns:1fr}.file-list{grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}}@media(max-width:650px){.split{grid-template-columns:1fr}.diff-headings{grid-template-columns:1fr}}
</style>
