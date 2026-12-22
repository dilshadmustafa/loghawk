<script setup lang="ts">
import { computed } from "vue";
import type { ArgumentSource, RemediationAction, RemediationStep } from "../types/api";

const props = defineProps<{ step: RemediationStep; references: Record<string, string>; editable: boolean; sources?: ArgumentSource[] }>();
defineEmits<{ edit: []; exclude: [] }>();
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
const readable = (value: string) => value.replaceAll("_", " ").toLowerCase();
const taskName = (action: RemediationAction) => String(action.binding?.name || action.binding?.task_name || action.task_ref || "Task required");
const taskVersion = (action: RemediationAction) => action.binding?.version;
const citations = computed(() => props.step.evidence_references.map((reference, index) =>
  props.references[reference] || props.step.evidence_labels?.[index] || "Saved evidence citation"));
const sides = computed(() => [
  { label: "Remediation", action: props.step.remediation, kind: "remediation",
    readiness: props.step.remediation.readiness },
  { label: "Rollback", action: props.step.rollback, kind: "rollback",
    readiness: props.step.rollback_requested === false ? "NOT_SELECTED" : props.step.rollback?.task_ref ? props.step.rollback.readiness : "NEEDS_INPUT" },
]);
</script>

<template>
  <article class="card step-card">
    <header class="step-heading">
      <div><span class="step-number">{{ step.step_id }}</span><h3>{{ step.title }}</h3></div>
      <span v-if="step.readiness" class="pill">{{ readable(step.readiness) }}</span>
    </header>
    <p class="rationale">{{ step.rationale }}</p>
    <p><strong>Target:</strong> {{ step.target_description || "Target needs review" }}</p>
    <p v-if="step.depends_on.length" class="muted">After {{ step.depends_on.join(", ") }}</p>
    <div v-if="citations.length" class="citations"><strong>Evidence</strong><ul><li v-for="(citation, i) in citations" :key="i">{{ citation }}</li></ul></div>
    <details v-if="sources?.length" class="citations">
      <summary>Populated inputs · {{ sources.length }}</summary>
      <ul><li v-for="source in sources" :key="JSON.stringify(source)">
        <strong>{{ source.kind }} {{ source.check_index === null ? '' : source.check_index + 1 }} · {{ source.path.join('.') }}</strong>
        — {{ source.label }} · {{ source.scope === 'rca' ? 'RCA result' : 'Plan revision ' + source.revision }}
        · {{ source.source_path.join('.') }} · {{ source.observed_at || 'Observation time unavailable' }}
        <small v-if="source.run_id"> · Run {{ source.run_id }}</small>
      </li></ul>
    </details>
    <div class="action-pair">
      <section v-for="side in sides" :key="side.kind" class="action-panel" :class="side.kind">
        <h4>{{ side.label }}</h4>
        <span v-if="side.readiness" class="pill readiness">{{ readable(side.readiness) }}</span>
        <template v-if="side.action">
          <p class="task-name">{{ taskName(side.action) }} <span v-if="taskVersion(side.action)" class="pill">Version {{ taskVersion(side.action) }}</span></p>
          <p v-if="side.action.missing_task_description">{{ side.action.missing_task_description }}</p>
          <RouterLink v-if="!side.action.task_ref" :to="`/tasks/new?kind=${side.kind}`" target="_blank" rel="noopener">Create {{ side.kind }} task ↗</RouterLink>
          <details><summary>Proposed arguments</summary><pre>{{ pretty(side.action.arguments) }}</pre></details>
          <ul v-if="Object.keys(side.action.input_bindings || {}).length" class="muted"><li v-for="(input, key) in side.action.input_bindings" :key="key"><strong>{{ key }}</strong>: {{ input.source === 'remediation_completed_at' ? 'Filled after this step completes' : 'From captured before-state: ' + input.path.join(' → ') }}</li></ul>
          <div v-if="side.action.unresolved_inputs.length" class="needs-input"><strong>Inputs needed</strong><ul><li v-for="input in side.action.unresolved_inputs" :key="input">{{ input }}</li></ul></div>
          <ul v-if="side.action.blockers?.length" class="needs-input"><li v-for="blocker in side.action.blockers" :key="blocker">{{ blocker }}</li></ul>
          <details v-if="side.action.binding"><summary>Saved task version and policy</summary><pre>{{ pretty(side.action.binding) }}</pre></details>
        </template>
        <p v-else-if="step.rollback_requested === false" class="muted">Rollback not selected.</p>
        <p v-else class="needs-input">{{ step.rollback_unavailable_reason || "Rollback not supplied. Add a rollback action or explain why unavailable." }}</p>
      </section>
    </div>
    <div class="checks">
      <section v-if="step.required_previous_state.length"><h4>Capture before changing</h4><ul><li v-for="state in step.required_previous_state" :key="state">{{ state }}</li></ul></section>
      <section v-if="step.preconditions.length"><h4>Before execution</h4><ul><li v-for="condition in step.preconditions" :key="condition">{{ condition }}</li></ul></section>
    </div>
    <section><h4>Recovery verification</h4>
      <p v-if="step.verification_requested === false" class="muted">Verification not requested. Task completion will not establish recovery.</p>
      <p v-else-if="!step.verification.length" class="needs-input">Select verification checks or explicitly choose None in Prepare.</p>
      <div v-for="(check, index) in step.verification" :key="index" class="verification">
        <p>{{ check.description }}</p>
        <p v-if="check.collector" class="muted">Collector: {{ taskName(check.collector) }}</p>
        <details><summary>Verification conditions and arguments</summary><pre>{{ pretty(check) }}</pre></details>
      </div>
    </section>
    <ul v-if="step.blockers?.length" class="needs-input"><li v-for="blocker in step.blockers" :key="blocker">{{ blocker }}</li></ul>
    <footer v-if="editable" class="actions"><button type="button" class="btn" @click="$emit('edit')">Review / edit step</button><button type="button" class="btn" @click="$emit('exclude')">Exclude from draft</button></footer>
  </article>
</template>

<style scoped>
.step-card{border-left:3px solid #6bd7bb}.step-heading{display:flex;justify-content:space-between;align-items:start;gap:1rem}.step-heading h3{display:inline;margin:0;font-size:1.1rem}.step-number{display:inline-block;color:#8fe5ce;margin-right:.65rem;font-size:.8rem}.rationale{line-height:1.6}.action-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:1rem 0}.action-panel{background:#101b23;border:1px solid #354b57;border-radius:.6rem;padding:1rem;min-width:0}.action-panel.rollback{border-color:#546078}h4{margin:0 0 .65rem;font-size:.85rem;color:#afc7d4}.task-name{font-weight:700;overflow-wrap:anywhere}.readiness{margin-bottom:.5rem}.citations{padding:.6rem .8rem;background:#182932;border-radius:.4rem;font-size:.85rem;overflow-wrap:anywhere}.citations ul{margin:.35rem 0;padding-left:1.1rem}.checks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.checks ul,.needs-input ul{padding-left:1.25rem;line-height:1.55}.needs-input{color:#f1ca84}details{margin:.8rem 0}summary{cursor:pointer;color:#a9dacc}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.8rem;max-height:350px;overflow:auto;padding:.7rem;background:#0b151c;border-radius:.4rem}.verification{border-top:1px solid #2d404e;padding:.35rem 0}.verification p{margin:.5rem 0}.actions{margin-top:1rem}button:focus-visible,summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@media(max-width:1000px){.action-pair,.checks{grid-template-columns:1fr}}
</style>
