<script setup lang="ts">
import { computed, ref } from "vue";
import RemediationActionEditor from "./RemediationActionEditor.vue";
import RemediationTaskPicker from "./RemediationTaskPicker.vue";
import RemediationArgumentField from "./RemediationArgumentField.vue";
import RemediationPreparationGuide from "./RemediationPreparationGuide.vue";
import type { ArgumentSource, RemediationTaskKind, RemediationStep, RemediationPreparation, RemediationAction, RemediationInputGuide, RemediationInputSource, RemediationVerificationGuide, RemediationLabVerificationCriteria, RemediationVerificationCondition, RemediationVerificationPredicate, RemediationTaskContract } from "../types/api";
const props = defineProps<{
  openFill?: boolean; steps: RemediationStep[]; sources: ArgumentSource[]; evidence: Record<string, string>;
  modelValue: RemediationStep; contracts: RemediationPreparation["actions"]; references: Record<string, string>;
  taskContracts: Record<string, RemediationTaskContract>;
  disabled?: boolean; savedStep?: RemediationStep; guide?: RemediationInputGuide;
  planId: string; revisionId: string; appliedSourceId?: string; verificationGuide?: RemediationVerificationGuide;
}>();
const emit = defineEmits<{
  "update:modelValue": [value: RemediationStep]; "apply-inputs": [source: RemediationInputSource];
  sources: [kind: RemediationTaskKind, index: number | null, values: ArgumentSource[]];
  "remove-check": [index: number];
  "inspect-task": [value: RemediationTaskContract];
  "collection-busy": [value: boolean]; "use-verification": [criteria: RemediationLabVerificationCriteria];
}>();
const showFill = ref(!!props.openFill);
const tab = ref("remediation"), conditionEditing = ref(false), verificationEditing = ref(false);
function task(kind: string, index = 0) {
  return kind === "remediation" ? props.modelValue.remediation : kind === "rollback" ? props.modelValue.rollback : props.modelValue.verification[index]?.collector;
}
const schema = (kind: string, index: number | null = null) => {
  const ref = task(kind, index ?? 0)?.task_ref;
  return (ref ? props.taskContracts[ref]?.binding.schema : null)
    || props.contracts.find(item => item.step_id === props.modelValue.step_id && item.kind === kind && item.task_ref === ref)?.schema || null;
};
function bindingFor(kind: string, index = 0) {
  const ref = task(kind, index)?.task_ref;
  if (ref && props.taskContracts[ref]) return props.taskContracts[ref]!.binding;
  const original = kind === "remediation" ? props.savedStep?.remediation : kind === "rollback" ? props.savedStep?.rollback : props.savedStep?.verification.find(check => check.collector?.task_ref === ref)?.collector;
  return original?.task_ref === ref ? original?.binding : null;
}
function selectedName(kind: string, index = 0) {
  const action = task(kind, index);
  return String((action?.task_ref && props.taskContracts[action.task_ref]?.binding.name) || bindingFor(kind, index)?.name || action?.task_ref || "");
}
const addCheck = ref(false), search = ref("");
const results = computed(() => Object.entries(props.evidence)
  .filter(([key, label]) => !props.modelValue.evidence_references.includes(key) &&
    (key + " " + label).toLowerCase().includes(search.value.trim().toLowerCase())).slice(0, 50));
function cite(key: string) {
  const labels = props.modelValue.evidence_references;
  change({ evidence_references: labels.includes(key) ? labels.filter(k => k !== key) : [...labels, key] });
}
function wouldCycle(candidate: RemediationStep) {
  const seen = new Set<string>();
  function reaches(key: string): boolean {
    if (key === props.modelValue.step_id) return true;
    if (seen.has(key)) return false;
    seen.add(key);
    return !!props.steps.find(step => step.step_id === key)?.depends_on.some(reaches);
  }
  return reaches(candidate.step_id);
}
function dependency(key: string) {
  const ids = props.modelValue.depends_on;
  change({ depends_on: ids.includes(key) ? ids.filter(id => id !== key) : [...ids, key] });
}
function progress(kind: string) {
  const actions = kind === "verification" ? props.modelValue.verification.map(c => c.collector) : [task(kind)];
  let needs = 0, bound = 0;
  actions.forEach((action, index) => {
    if (!action?.task_ref) return;
    const keys = (schema(kind, index)?.required || []) as string[];
    for (const key of keys) {
      if (key === "dry_run") continue;
      if (action.input_bindings?.[key]) bound++;
      else if (action.arguments[key] === undefined || action.arguments[key] === "") needs++;
    }
  });
  return needs ? " · " + needs + " needed" : bound ? " · " + bound + " at run time" : "";
}
function selectTask(kind: RemediationTaskKind, value: RemediationTaskContract | null, index = 0) {
  const current = props.modelValue, previous = task(kind, index);
  if (previous?.task_ref && previous.task_ref === value?.binding.task_ref) return;
  if ((previous?.task_ref || previous?.missing_task_description) && !window.confirm(kind === "remediation"
    ? "Replace this task? Its inputs, target, safety checks, rollback and verification will be cleared. Review the title, rationale and evidence again."
    : "Clear this selection and its inputs" + (kind === "verification" ? " and conditions" : "") + "?")) return;
  addCheck.value = false;
  if (!value) {
    if (kind === "rollback") change({ rollback_requested: false, rollback: null, rollback_unavailable_reason: null });
    if (kind === "verification") {
      const verification = current.verification.filter((_, i) => i !== index);
      emit("remove-check", index);
      change({ verification_requested: !!verification.length, verification,
        verification_wait_seconds: verification.length ? current.verification_wait_seconds : 0 });
    }
    return;
  }
  emit("inspect-task", value);
  const ref = value.binding.task_ref;
  const action: RemediationAction = {
    task_ref: ref, arguments: {}, unresolved_inputs: [], missing_task_description: null, input_bindings: {}
  };
  tab.value = kind;
  if (kind === "remediation") {
    const guide = value.input_guide;
    const name = value.binding.name.replaceAll("-", " ").replaceAll("_", " ");
    change({ remediation: action, title: name.charAt(0).toUpperCase() + name.slice(1),
      target_description: guide ? Object.values(guide.target).join(" / ") : "",
      preconditions: [...(guide?.review_requirements?.preconditions || [])],
      required_previous_state: [...(guide?.review_requirements?.required_previous_state || [])],
      rollback_requested: false, rollback: null, rollback_unavailable_reason: null,
      verification_requested: false, verification: [], verification_wait_seconds: 0 });
  } else if (kind === "rollback") {
    if (props.guide?.rollback_ref === ref) {
      for (const [key, field] of Object.entries(props.guide.fields))
        action.input_bindings![key] = { source: "remediation_previous_state", path: field.path };
    }
    change({ rollback_requested: true, rollback: action, rollback_unavailable_reason: null });
  } else {
    const checks = copy(current.verification);
    const recommended = value.verification_preset?.remediation_ref === current.remediation.task_ref;
    if (props.guide?.verification_ref === ref) {
      action.input_bindings = {
        expected_deployment_uid: { source: "remediation_previous_state", path: ["uid"] },
        not_before_utc: { source: "remediation_completed_at", path: [] }
      };
    }
    checks[index] = { description: "Verify the result of this remediation step.", collector: action,
      predicate: { path: "", operator: "is_true", value: null }, unresolved_inputs: [] };
    change({ verification_requested: true, verification: checks });
    verificationEditing.value = !recommended;
  }
}
function change(patch: Partial<RemediationStep>) { emit("update:modelValue", { ...props.modelValue, ...patch }); }
function lines(key: "preconditions" | "required_previous_state", event: Event) { change({ [key]: (event.target as HTMLTextAreaElement).value.split("\n").filter(value => value.trim()) }); }
function collector(index: number, action: RemediationAction) {
  const checks = copy(props.modelValue.verification); checks[index]!.collector = action; change({ verification: checks });
}
function check(index: number, patch: Record<string, unknown>) {
  const checks = copy(props.modelValue.verification); Object.assign(checks[index]!, patch); change({ verification: checks });
}
const criteria = ref<RemediationLabVerificationCriteria>({ ...(props.verificationGuide?.defaults || {
  min_successful_requests: 20, max_failure_percentage: 5, max_sample_age_seconds: 60, window_seconds: 300
}) });
const criteriaValid = computed(() => Number.isInteger(criteria.value.min_successful_requests) && criteria.value.min_successful_requests >= 1
  && Number.isFinite(criteria.value.max_failure_percentage) && criteria.value.max_failure_percentage >= 0 && criteria.value.max_failure_percentage <= 100
  && Number.isInteger(criteria.value.max_sample_age_seconds) && criteria.value.max_sample_age_seconds >= 1 && criteria.value.max_sample_age_seconds <= 3600);
function atoms(condition: RemediationVerificationCondition | null | undefined): RemediationVerificationPredicate[] {
  return !condition ? [] : "all" in condition ? condition.all : [condition];
}
function conditionText(atom: RemediationVerificationPredicate): string {
  const labels: Record<string, string> = {
    collection_complete: "Collection completed", window_after_change: "Full observation window follows the change",
    "deployment.fault_mode_disabled": "Fault explicitly disabled", "deployment.rollout_complete": "Deployment rollout complete",
    all_service_measurements_available: "Measurements available for all services",
    all_service_freshness_available: "Sample timestamps available for all services"
  };
  const path = atom.path.replace(/^\$\./, "");
  const field = labels[path] || path.replace(/^services\./, "").replaceAll(".", " · ").replaceAll("_", " ");
  const comparisons: Record<string, string> = { eq: "equals", ne: "does not equal", gt: "more than", gte: "at least", lt: "less than", lte: "at most", nonempty: "must be present", is_true: "must be true", is_false: "must be false" };
  const value = path.endsWith(".failure_fraction") && typeof atom.value === "number"
    ? (Math.round(atom.value * 10000) / 100) + "%"
    : path.endsWith(".sample_age_seconds") ? String(atom.value) + " seconds" : String(atom.value);
  return field + " — " + (comparisons[atom.operator] || atom.operator) +
    (["nonempty", "is_true", "is_false"].includes(atom.operator) ? "" : " " + value);
}
function predicate(index: number, clause: number, key: string, value: unknown) {
  const root = copy(props.modelValue.verification[index]?.predicate || { path: "", operator: "eq", value: null });
  const previous = atoms(root)[clause] || { path: "", operator: "eq", value: null };
  const next = { ...previous, [key]: value };
  if (["nonempty", "is_true", "is_false"].includes(next.operator)) next.value = null;
  if ("all" in root) { root.all[clause] = next; check(index, { predicate: root }); }
  else check(index, { predicate: next });
}
function copy<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
</script>

<template>
  <article class="step-editor">
    <header><span class="pill">{{ modelValue.step_id }}</span><h2>{{ modelValue.title || 'New remediation step' }}</h2></header>
    <h3>1 · Choose tasks</h3>
    <RemediationTaskPicker :plan-id="planId" :revision-id="revisionId" kind="remediation" :model-value="modelValue.remediation.task_ref" :selected-name="selectedName('remediation')" :none-selected="false" :disabled="disabled" @select="selectTask('remediation', $event)" @busy="emit('collection-busy', $event)" />
    <div class="optional-tasks">
      <RemediationTaskPicker :plan-id="planId" :revision-id="revisionId" kind="rollback" :model-value="modelValue.rollback?.task_ref || null" :selected-name="selectedName('rollback')" :none-selected="modelValue.rollback_requested === false" :disabled="disabled || !modelValue.remediation.task_ref" @select="selectTask('rollback', $event)" @busy="emit('collection-busy', $event)" />
      <div>
        <RemediationTaskPicker v-for="n in Math.max(1, modelValue.verification.length + Number(addCheck))" :key="n" :plan-id="planId" :revision-id="revisionId" kind="verification" :number="modelValue.verification.length > 1 || addCheck ? n : undefined"
          :model-value="task('verification', n-1)?.task_ref || null" :selected-name="selectedName('verification', n-1)" :none-selected="modelValue.verification_requested === false"
          :disabled="disabled || !modelValue.remediation.task_ref" @select="selectTask('verification', $event, n-1)" @busy="emit('collection-busy', $event)" />
        <button type="button" class="btn add-check" v-if="modelValue.verification.length && modelValue.verification.length < 10" :disabled="disabled" @click="addCheck = !addCheck">{{ addCheck ? 'Cancel extra check' : '+ Add verification check' }}</button>
      </div>
    </div>
    <h3>2 · Fill in the required values</h3>
    <div class="tabs" role="group" aria-label="Step preparation panels"><button v-for="panel in ['remediation', 'rollback', 'verification']" :key="panel" class="btn" type="button" :aria-pressed="tab === panel" @click="tab = panel">{{ panel === 'remediation' ? 'Change' : panel === 'rollback' ? 'Rollback' : 'Verification' }}{{ progress(panel) }}</button></div>
    <section v-if="tab === 'remediation' && modelValue.remediation.task_ref">
      <RemediationPreparationGuide v-if="guide && savedStep?.remediation.task_ref === modelValue.remediation.task_ref" :guide="guide" :plan-id="planId" :revision-id="revisionId" :action="modelValue.remediation" :disabled="disabled" :applied-source-id="appliedSourceId" @apply="emit('apply-inputs', $event)" @busy="emit('collection-busy', $event)" />
      <RemediationActionEditor :open-fill="showFill" @opened="showFill = false" :model-value="modelValue.remediation" :schema="schema('remediation')" :saved-binding="bindingFor('remediation')" kind="remediation" :key="modelValue.remediation.task_ref || 0" :plan-id="planId" :revision-id="revisionId" :step-id="modelValue.step_id" :sources="sources" @sources="emit('sources', 'remediation', null, $event)" :guided="!!guide" :disabled="disabled" @update:model-value="change({ remediation: $event })" />
      <section class="checklist"><h3>Before execution, LogHawk will check</h3><ul v-if="modelValue.preconditions.length"><li v-for="(item, index) in modelValue.preconditions" :key="index">{{ item }}</li></ul><p v-else class="warning">Preconditions are missing. Add them below before execution.</p><p class="muted">These are planned checks, not completed observations. Review them before saving; execution will still require your confirmation.</p></section>
      <section v-if="modelValue.required_previous_state.length" class="checklist"><h3>Before changing, LogHawk will capture</h3><ul><li v-for="(item, index) in modelValue.required_previous_state" :key="index">{{ item }}</li></ul></section>
      <details class="advanced" @toggle="conditionEditing = ($event.target as HTMLDetailsElement).open"><summary>Advanced settings · edit preconditions and capture requirements</summary>
        <label class="field">Before execution: preconditions<textarea :value="modelValue.preconditions.join('\n')" :disabled="disabled || !conditionEditing" @input="lines('preconditions', $event)"></textarea></label>
        <label class="field">State to capture before changing<textarea :value="modelValue.required_previous_state.join('\n')" :disabled="disabled || !conditionEditing" @input="lines('required_previous_state', $event)"></textarea></label>
      </details>
    </section>
    <p v-else-if="tab === 'remediation'" class="muted">Choose a remediation task to see its inputs.</p>
    <section v-else-if="tab === 'rollback'">
      <p class="muted">Review how this step can be reversed. A rollback runs only after explicit authorization.</p>
      <RemediationActionEditor v-if="modelValue.rollback" :model-value="modelValue.rollback" :schema="schema('rollback')" :saved-binding="bindingFor('rollback')" kind="rollback" :key="modelValue.rollback.task_ref || 0" :plan-id="planId" :revision-id="revisionId" :step-id="modelValue.step_id" :sources="sources" @sources="emit('sources', 'rollback', null, $event)" :guided="guide?.rollback_ref === modelValue.rollback.task_ref" :disabled="disabled" @update:model-value="change({ rollback: $event })" />
      <p v-else-if="modelValue.rollback_requested === false" class="muted">Rollback not selected.</p>
      <p v-else class="warning">{{ modelValue.rollback_unavailable_reason || 'Select a rollback task above, or choose None.' }}</p>
    </section>
    <section v-else>
      <p v-if="modelValue.verification_requested === false" class="muted">Verification not requested. Task completion will not establish recovery.</p>
      <template v-else>
      <p class="muted">Verification runs the saved collectors and checks their results against the reviewed conditions.</p>
      <section v-if="verificationGuide" class="verification-preset">
        <h3>{{ verificationGuide.title }}</h3><p>{{ verificationGuide.notice }}</p>
        <p>The fault must be disabled, rollout complete, and a full five-minute window after the change must have measurements and timestamps for all three services.</p>
        <div class="preset-grid">
          <label class="field">Minimum estimated successful requests per service<input v-model.number="criteria.min_successful_requests" type="number" min="1" step="1" :disabled="disabled" /></label>
          <label class="field">Maximum failed requests (%) per service<input v-model.number="criteria.max_failure_percentage" type="number" min="0" max="100" step="0.1" :disabled="disabled" /></label>
          <label class="field">Maximum sample age (seconds)<input v-model.number="criteria.max_sample_age_seconds" type="number" min="1" max="3600" step="1" :disabled="disabled" /></label>
        </div>
        <p class="muted">The lab intentionally produces occasional background errors. Review these tolerances for this exercise; zero traffic or missing data cannot pass. Application happens only to your draft.</p>
        <button class="btn primary" type="button" :disabled="disabled || !criteriaValid" @click="emit('use-verification', { ...criteria })">Use recommended verification</button>
        <p v-if="!criteriaValid" class="warning">Use a positive whole-number traffic target, a percentage from 0 to 100, and a sample age from 1 to 3600 seconds.</p>
      </section>
      <p><strong>Observation wait:</strong> {{ modelValue.verification_wait_seconds || 0 }} seconds after the change.</p>
      <p v-if="!modelValue.verification.length" class="warning">Select a verification task above, or choose None.</p>
      <section v-for="(item, index) in modelValue.verification" :key="index" class="verification-check">
        <h3>Check {{ index + 1 }}</h3><p>{{ item.description }}</p>
        <details v-if="atoms(item.predicate).length > 1"><summary>Review all {{ atoms(item.predicate).length }} conditions · one observation</summary><ul><li v-for="(atom, clause) in atoms(item.predicate)" :key="clause">{{ conditionText(atom) }}</li></ul></details>
        <p v-else-if="atoms(item.predicate)[0]" class="muted">{{ conditionText(atoms(item.predicate)[0]!) }}</p>
        <RemediationActionEditor v-if="item.collector" :model-value="item.collector" :schema="schema('verification', index)" :saved-binding="bindingFor('verification', index)" kind="verification" :key="item.collector.task_ref || index" :plan-id="planId" :revision-id="revisionId" :step-id="modelValue.step_id" :sources="sources" :index="index" @sources="emit('sources', 'verification', index, $event)" :guided="guide?.verification_ref === item.collector.task_ref" :disabled="disabled" @update:model-value="collector(index, $event)" />
      </section>
      <details class="advanced" :open="verificationEditing" @toggle="verificationEditing = ($event.target as HTMLDetailsElement).open"><summary>Advanced settings · verification timing and conditions</summary>
        <label class="field">Wait before verification (seconds)<input type="number" min="0" max="3600" step="1" required :value="modelValue.verification_wait_seconds ?? 0" :disabled="disabled || !verificationEditing" @input="change({ verification_wait_seconds: Number(($event.target as HTMLInputElement).value) })" /></label>
        <p class="muted">The required observation window must follow the change. Waiting alone does not prove recovery.</p>
        <section v-for="(item, index) in modelValue.verification" :key="index" class="verification-check">
          <h3>Check {{ index + 1 }} · condition</h3><label class="field">Purpose<textarea :disabled="disabled || !verificationEditing" :value="item.description" @input="check(index, { description: ($event.target as HTMLTextAreaElement).value })"></textarea></label>
          <fieldset v-for="(atom, clause) in atoms(item.predicate)" :key="clause" class="condition-edit">
            <legend>Condition {{ clause + 1 }}</legend>
            <div class="predicate">
              <label class="field">Result path<input :value="atom.path" required :disabled="disabled || !verificationEditing" @input="predicate(index, clause, 'path', ($event.target as HTMLInputElement).value)" /></label>
              <label class="field">Condition<select :value="atom.operator || 'eq'" :disabled="disabled || !verificationEditing" @change="predicate(index, clause, 'operator', ($event.target as HTMLSelectElement).value)"><option v-for="operator in ['eq','ne','gt','gte','lt','lte','nonempty','is_true','is_false']" :key="operator" :value="operator">{{ operator }}</option></select></label>
            </div>
            <RemediationArgumentField v-if="!['nonempty','is_true','is_false'].includes(atom.operator)" :model-value="atom.value" :schema="{ type: ['gt','gte','lt','lte'].includes(atom.operator) ? 'number' : ['string','number','boolean','null'] }" label="Expected value" required :disabled="disabled || !verificationEditing" @update:model-value="predicate(index, clause, 'value', $event)" />
          </fieldset>
          <label class="field">Unresolved verification notes<textarea :value="item.unresolved_inputs.join('\n')" :disabled="disabled || !verificationEditing" @input="check(index, { unresolved_inputs: ($event.target as HTMLTextAreaElement).value.split('\n').filter(value => value.trim()) })"></textarea></label>
        </section>
      </details>
      </template>
    </section>
    <h3>3 · Review step details</h3>
    <label class="field">Step title<input required maxlength="300" :value="modelValue.title" :disabled="disabled" @input="change({ title: ($event.target as HTMLInputElement).value })" /></label>
    <label class="field">What will change?<input required maxlength="1500" :value="modelValue.target_description" :disabled="disabled" @input="change({ target_description: ($event.target as HTMLInputElement).value })" /></label>
    <label class="field">Why is this needed?<textarea required maxlength="1500" :value="modelValue.rationale" :disabled="disabled" @input="change({ rationale: ($event.target as HTMLTextAreaElement).value })"></textarea></label>
    <strong>Supporting evidence · {{ modelValue.evidence_references.length }} of 20</strong>
    <p class="muted">Select at least one record that supports this change. Populating an input does not cite a record.</p>
    <button type="button" class="citation chosen" v-for="key in modelValue.evidence_references" :key="key" :disabled="disabled" @click="cite(key)">
      {{ evidence[key] || references[key] || key }} ×
    </button>
    <details :open="!modelValue.evidence_references.length"><summary>Find evidence</summary>
      <input class="find" type="search" placeholder="Search by evidence label, collector or file" v-model="search" aria-label="Search supporting evidence" />
      <section class="matches"><button v-for="[key, label] in results" :key="key" type="button" class="citation" :disabled="disabled || modelValue.evidence_references.length >= 20" @click="cite(key)">+ {{ label.startsWith(key + ' ') ? label : key + ' · ' + label }}</button></section>
      <p v-if="!results.length">No matching evidence.</p><small v-if="results.length === 50">Showing the first 50 matches. Refine your search for more.</small>
    </details>
    <details v-if="steps.length > 1"><summary>Run after · {{ modelValue.depends_on.length }} dependencies</summary>
      <label class="dependency" v-for="other in steps.filter(s => s.step_id !== modelValue.step_id)" :key="other.step_id">
        <input type="checkbox" :checked="modelValue.depends_on.includes(other.step_id)" :disabled="disabled || wouldCycle(other)" @change="dependency(other.step_id)" />
        {{ other.title }} {{ wouldCycle(other) ? '(already depends on this step)' : '' }}
      </label>
    </details>
  </article>
</template>

<style scoped>
.tabs{flex-wrap:wrap}.matches{max-height:230px;overflow:auto}.citation,.find{width:100%;padding:.6rem;background:#182e3d;border:1px solid #365267;color:inherit;font:inherit;border-radius:.4rem;margin:.2rem 0;text-align:left;overflow-wrap:anywhere;box-sizing:border-box}
.citation.chosen{background:#113e3e;border-color:#318979}.citation:hover{border-color:#66ceea}.dependency,.add-check{display:block;margin:.6rem 0}

.step-editor{min-width:0}.optional-tasks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:1rem 0}.step-editor header h2{margin:.7rem 0}.step-editor>details,.advanced{margin:.8rem 0}.step-editor summary{cursor:pointer;color:#9bdcff}.tabs{display:flex;gap:.5rem;margin:1rem 0}.tabs button[aria-pressed=true]{background:#214b60;border-color:#46b9f0}.checklist{padding:.5rem 0}.verification-check,.advanced{border:1px solid #365267;border-radius:.6rem;padding:1rem;margin:1rem 0}.predicate{display:grid;grid-template-columns:2fr 1fr;gap:.8rem}.verification-preset{border:1px solid #347da1;border-radius:.6rem;background:#122b3c;padding:1rem;margin:1rem 0}.preset-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}.condition-edit{border:1px solid #365267;border-radius:.4rem;margin:.8rem 0;min-width:0}.warning{color:#f1ca84}.muted{color:#aebbc7;font-size:.85rem;line-height:1.5}.field{margin:.8rem 0}.field input,.field select{width:100%;box-sizing:border-box}textarea{background:#17232d;color:#e8edf2;border:1px solid #51716f;border-radius:.4rem;padding:.65rem;min-height:65px;font:inherit;box-sizing:border-box;width:100%}li,p{overflow-wrap:anywhere;line-height:1.6}@media(max-width:700px){.optional-tasks,.predicate,.preset-grid{grid-template-columns:1fr}}
</style>
