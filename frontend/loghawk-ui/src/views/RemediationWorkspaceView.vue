<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import { ApiError, createRemediation, getRemediation, getRemediationProfiles, getRemediationProgress, getRemediationSources, listInvestigations, reviseRemediation, stopRemediationPlan } from "../services/api";
import RemediationStepCard from "../components/RemediationStepCard.vue";
import RemediationLiveProgress from "../components/RemediationLiveProgress.vue";
import RemediationSkillPicker from "../components/RemediationSkillPicker.vue";
import type { Investigation, RemediationDetail, RemediationPlan, RemediationProfiles, RemediationSource, SelectedSkill } from "../types/api";
import { restoreSkillSelection, savedSkillNames, selectionKey, selectionPairs, skillRevisionLink } from "../services/skillWorkspace";

const route = useRoute(), router = useRouter();
const planId = computed(() => typeof route.params.id === "string" ? route.params.id : "");
const revisionId = computed(() => typeof route.query.revision === "string" ? route.query.revision : "");
const detail = ref<RemediationDetail | null>(null), profiles = ref<RemediationProfiles | null>(null);
const loading = ref(false), saving = ref(false), error = ref(""), connectionMessage = ref("");
const checkedAt = ref<number | null>(null), tab = ref("plan");
const loadedRevisionId = ref("");
const stopping = ref(false);
const tabs = [{ id: "plan", label: "Plan" }, { id: "activity", label: "Activity" }, { id: "source", label: "Source & model usage" }, { id: "revisions", label: "Revisions" }];
const pickerOpen = ref(false), investigationSearch = ref("");
const investigationOptions = ref<Investigation[]>([]), selectedInvestigation = ref<Investigation | null>(null);
const investigationsBusy = ref(false), investigationError = ref(""), investigationOffset = ref(0), moreInvestigations = ref(false);
const sources = ref<RemediationSource[]>([]), sourcesBusy = ref(false), sourcesError = ref("");
const sourcesNext = ref<number | null>(null), sourceRequestId = ref(""), explanationAttemptId = ref("");
const title = ref(""), instructions = ref(""), model = ref(""), redactEvidence = ref(true);
const selectedSkills = ref<SelectedSkill[] | null>([]);
const skillSelectionBusy = ref(false);
const legacySkillNames = computed(() => savedSkillNames(detail.value?.revision.settings.skill_names));
const savedSkills = computed(() => restoreSkillSelection(detail.value?.revision.settings.skill_selections, detail.value?.revision.settings.skills, "remediation"));
const skillSelectionChanged = computed(() => selectionKey(selectedSkills.value) !== selectionKey(savedSkills.value));
const includeRollback = ref(false), includeVerification = ref(false);
const followup = ref(""), draftPlan = ref<RemediationPlan | null>(null), editingStep = ref(-1), stepJson = ref(""), editError = ref("");
type CreateBody = Parameters<typeof createRemediation>[0];
type RevisionBody = Parameters<typeof reviseRemediation>[1];
const pendingCreate = ref<CreateBody | null>(null), pendingRevision = ref<RevisionBody | null>(null);
const activeSource = computed(() => sources.value.find(source => source.request_id === sourceRequestId.value));
const active = computed(() => !!detail.value && ["QUEUED", "PLANNING"].includes(detail.value.revision.status));
const latestRevision = computed(() => {
  const value = detail.value;
  return value ? value.revisions.reduce((latest, revision) => revision.number > latest.number ? revision : latest, value.revision) : null;
});
const canEdit = computed(() => !!detail.value?.can_modify && !active.value && !saving.value && !pendingRevision.value && latestRevision.value?.id === detail.value.revision.id);
const references = computed(() => {
  const result: Record<string, string> = {};
  const values = detail.value?.revision.source_snapshot?.references;
  if (values && typeof values === "object") for (const [key, value] of Object.entries(values)) if (typeof value === "string") result[key] = value;
  for (const [key, value] of Object.entries(detail.value?.revision.plan?.citation_labels || {})) if (typeof value === "string") result[key] = value;
  return result;
});
const visiblePlan = computed(() => detail.value?.revision.plan);
const createLocked = computed(() => saving.value || !!pendingCreate.value);
const canStart = computed(() => !skillSelectionBusy.value && selectedSkills.value !== null && !!profiles.value && !!selectedInvestigation.value && !!sourceRequestId.value && !!model.value && (!!activeSource.value?.has_assessment || !!explanationAttemptId.value));
const statusLabel = (value: string) => ({ QUEUED: "Queued", PLANNING: "Planning", READY_FOR_REVIEW: "Ready for review", NEEDS_INPUT: "Needs input", FAILED: "Failed", INTERRUPTED: "Interrupted", CANCELLED: "Stopped by user" } as Record<string, string>)[value] || value;
const date = (value: string) => new Date(value).toLocaleString();
const skillLabel = (name: string) => name.split("-").map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
const message = (e: unknown) => e instanceof Error ? e.message : String(e);
const newSubmissionId = () => crypto.randomUUID().replaceAll("-", "");
let disposed = false, generation = 0, searchGeneration = 0, sourceGeneration = 0;
let loadController: AbortController | undefined, pollController: AbortController | undefined, sourceController: AbortController | undefined;
let pollTimer: number | undefined, searchTimer: number | undefined;
let pollFailures = 0;

function stopPolling() { if (pollTimer !== undefined) window.clearTimeout(pollTimer); pollTimer = undefined; pollController?.abort(); }
function isCurrent(current: number) { return !disposed && current === generation; }
function applyProgress(next: RemediationDetail, preserveSelection = false) {
  const previous = detail.value;
  const keepSelection = preserveSelection || (previous?.revision.id === next.revision.id && skillSelectionChanged.value);
  if (previous?.revision.id === next.revision.id && !next.revision.source_snapshot) next.revision.source_snapshot = previous.revision.source_snapshot;
  detail.value = next; loadedRevisionId.value = next.revision.id; checkedAt.value = Date.now();
  if (!keepSelection) selectedSkills.value = savedSkills.value === null ? null : [...savedSkills.value];
}
function schedulePoll(current: number, delay = 2500) {
  if (!isCurrent(current)) return;
  pollTimer = window.setTimeout(() => void poll(current), delay);
}
async function poll(current: number) {
  if (!isCurrent(current) || !planId.value) return;
  pollController?.abort(); const controller = new AbortController(); pollController = controller;
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  try {
    const next = await getRemediationProgress(planId.value, revisionId.value, controller.signal);
    if (!isCurrent(current)) return;
    applyProgress(next);
    if (!["QUEUED", "PLANNING"].includes(next.revision.status)) {
      connectionMessage.value = "Refreshing the saved plan…";
      const complete = await getRemediation(planId.value, next.revision.id, controller.signal);
      if (!isCurrent(current)) return;
      applyProgress(complete); connectionMessage.value = ""; pollFailures = 0;
      return;
    }
    connectionMessage.value = ""; pollFailures = 0; schedulePoll(current);
  } catch (e) {
    if (!isCurrent(current)) return;
    if (e instanceof ApiError && [401, 403, 404].includes(e.status)) {
      connectionMessage.value = `${message(e)}. Refresh after checking your session and access.`;
      return;
    }
    ++pollFailures;
    connectionMessage.value = "Activity refresh was interrupted. Reconnecting to the saved planning attempt…";
    schedulePoll(current, Math.min(15000, 2500 * 2 ** Math.min(pollFailures, 3)));
  } finally { window.clearTimeout(timeout); }
}
async function stopPlanning() {
  const selected = detail.value;
  if (!selected?.can_modify || !active.value || stopping.value) return;
  const current = ++generation;
  stopPolling();
  stopping.value = true; error.value = "";
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  try {
    const result = await stopRemediationPlan(selected.id, selected.revision.id, controller.signal);
    if (!isCurrent(current)) return;
    applyProgress(result); connectionMessage.value = ""; pollFailures = 0;
    if (active.value) schedulePoll(current);
  } catch (e) {
    if (!isCurrent(current)) return;
    error.value = "Could not confirm planning stopped. " + message(e) + " Refresh or retry Stop.";
    schedulePoll(current);
  } finally {
    window.clearTimeout(timeout);
    if (isCurrent(current)) stopping.value = false;
  }
}
async function loadPage(preserveEdits = false) {
  const preserveSkillSelection = preserveEdits && (skillSelectionChanged.value || !!pendingCreate.value || !!pendingRevision.value);
  const selectedRevision = preserveEdits && (draftPlan.value || followup.value || pendingRevision.value || skillSelectionChanged.value)
    ? pendingRevision.value?.base_revision_id || loadedRevisionId.value || revisionId.value : revisionId.value;
  const current = ++generation; stopPolling(); loadController?.abort();
  loadController = new AbortController(); const signal = loadController.signal;
  loading.value = true; connectionMessage.value = ""; stopping.value = false;
  if (!preserveEdits || (!pendingCreate.value && !pendingRevision.value)) error.value = "";
  detail.value = null;
  if (!preserveEdits) { selectedSkills.value = []; draftPlan.value = null; editingStep.value = -1; pendingCreate.value = null; pendingRevision.value = null; followup.value = ""; loadedRevisionId.value = ""; }
  try {
    const results = await Promise.allSettled([getRemediationProfiles(signal), planId.value ? getRemediation(planId.value, selectedRevision, signal) : Promise.resolve(null)]);
    if (!isCurrent(current)) return;
    const profileResult = results[0];
    if (profileResult.status === "fulfilled") {
      profiles.value = profileResult.value;
      if (!preserveEdits || !model.value || (!pendingCreate.value && !pendingRevision.value && !profileResult.value.models.includes(model.value))) model.value = profileResult.value.default_model;
    }
    else { profiles.value = null; error.value = `Model settings could not be loaded: ${message(profileResult.reason)}`; }
    const planResult = results[1];
    if (planResult.status === "rejected") throw planResult.reason;
    if (planResult.value) {
      applyProgress(planResult.value, preserveSkillSelection);
      if (active.value) schedulePoll(current);
    }
    else { void loadInvestigations(0); }
  } catch (e) { if (isCurrent(current)) error.value = message(e); }
  finally { if (isCurrent(current)) loading.value = false; }
}
function refreshPage() { void loadPage(true); }
async function loadInvestigations(offset = 0) {
  const current = ++searchGeneration; investigationsBusy.value = true; investigationError.value = "";
  try {
    const page = await listInvestigations(offset, { q: investigationSearch.value.trim() });
    if (disposed || current !== searchGeneration) return;
    investigationOptions.value = offset ? [...investigationOptions.value, ...page.filter(item => !investigationOptions.value.some(saved => saved.id === item.id))] : page;
    investigationOffset.value = offset; moreInvestigations.value = page.length === 50;
  } catch (e) { if (!disposed && current === searchGeneration) investigationError.value = message(e); }
  finally { if (current === searchGeneration) investigationsBusy.value = false; }
}
function searchInvestigations() { if (searchTimer !== undefined) window.clearTimeout(searchTimer); searchTimer = window.setTimeout(() => void loadInvestigations(0), 250); }
function chooseInvestigation(item: Investigation) {
  selectedInvestigation.value = item; pickerOpen.value = false; sourceRequestId.value = ""; explanationAttemptId.value = "";
  sources.value = []; sourcesNext.value = null; void loadSources(0);
}
async function loadSources(offset = 0) {
  if (!selectedInvestigation.value) return;
  const current = ++sourceGeneration; sourceController?.abort(); sourceController = new AbortController();
  sourcesBusy.value = true; sourcesError.value = "";
  try {
    const result = await getRemediationSources(selectedInvestigation.value.id, offset, sourceController.signal);
    if (disposed || current !== sourceGeneration) return;
    sources.value = offset ? [...sources.value, ...result.items] : result.items; sourcesNext.value = result.next_offset;
  } catch (e) { if (!disposed && current === sourceGeneration) sourcesError.value = message(e); }
  finally { if (current === sourceGeneration) sourcesBusy.value = false; }
}
function chooseSource() {
  explanationAttemptId.value = "";
  if (!activeSource.value?.has_assessment) explanationAttemptId.value = activeSource.value?.explanation_attempts.find(attempt => !attempt.status || attempt.status === "EXPLANATION_COMPLETED")?.attempt_id || "";
}
async function startPlanning() {
  if (saving.value || (!pendingCreate.value && !canStart.value)) return;
  pendingCreate.value ??= { submission_id: newSubmissionId(), investigation_id: selectedInvestigation.value!.id, source_request_id: sourceRequestId.value,
    explanation_attempt_id: explanationAttemptId.value || null, title: title.value.trim(), instructions: instructions.value.trim(), model: model.value, redact_evidence: redactEvidence.value, include_rollback: includeRollback.value, include_verification: includeVerification.value, skill_selections: selectionPairs(selectedSkills.value || []) };
  saving.value = true; error.value = ""; const current = generation;
  try {
    const result = await createRemediation(pendingCreate.value);
    if (!isCurrent(current)) return;
    pendingCreate.value = null; await router.push(`/remediations/${result.id}`);
  } catch (e) {
    if (!isCurrent(current)) return;
    if (e instanceof ApiError && e.status >= 400 && e.status < 500 && e.status !== 408) pendingCreate.value = null;
    error.value = pendingCreate.value ? `${message(e)}. The server may have saved this attempt. Retry submission to reconnect using the same request.` : message(e);
  } finally { if (!disposed) saving.value = false; }
}
function ensureDraft() {
  if (!draftPlan.value && detail.value?.revision.model_plan) {
    draftPlan.value = JSON.parse(JSON.stringify(detail.value.revision.model_plan)) as RemediationPlan;
    selectedSkills.value = savedSkills.value === null ? null : [...savedSkills.value];
  }
  return draftPlan.value;
}
function editStep(index: number) {
  if (!canEdit.value) return;
  const draft = ensureDraft(); if (!draft?.steps[index]) return;
  editingStep.value = index; stepJson.value = pretty(draft.steps[index]); editError.value = "";
  void nextTick(() => document.getElementById("remediation-step-editor")?.scrollIntoView({ block: "center" }));
}
function applyStepEdit() {
  try {
    const parsed: unknown = JSON.parse(stepJson.value);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Enter a JSON object for this step.");
    if (!draftPlan.value || editingStep.value < 0) return;
    draftPlan.value.steps[editingStep.value] = parsed as RemediationPlan["steps"][number];
    editingStep.value = -1; editError.value = "";
  } catch (e) { editError.value = message(e); }
}
function excludeStep(index: number) {
  if (!canEdit.value) return;
  const draft = ensureDraft(); if (!draft?.steps[index]) return;
  draft.steps.splice(index, 1); editingStep.value = -1;
}
function discardDraft() { draftPlan.value = null; editingStep.value = -1; editError.value = ""; }
async function saveRevision(edited = false) {
  if (!detail.value || saving.value || skillSelectionBusy.value || (!pendingRevision.value && !canEdit.value)) return;
  if (!pendingRevision.value && !edited && !followup.value.trim() && !skillSelectionChanged.value) return;
  pendingRevision.value ??= { submission_id: newSubmissionId(), base_revision_id: detail.value.revision.id,
    instructions: followup.value.trim() || (edited ? "Reviewed plan edits" : "Replan using the selected remediation skills."), model: model.value,
    ...(edited && draftPlan.value ? { edited_plan: draftPlan.value }
      : skillSelectionChanged.value && selectedSkills.value !== null ? { skill_selections: selectionPairs(selectedSkills.value) } : {}) };
  saving.value = true; error.value = ""; const current = generation;
  try {
    const result = await reviseRemediation(detail.value.id, pendingRevision.value);
    if (!isCurrent(current)) return;
    pendingRevision.value = null; discardDraft(); followup.value = "";
    if (revisionId.value) await router.replace({ path: `/remediations/${result.id}`, query: {} });
    else { applyProgress(result); tab.value = "plan"; if (active.value) schedulePoll(current, 1000); }
  } catch (e) {
    if (!isCurrent(current)) return;
    if (e instanceof ApiError && e.status >= 400 && e.status < 500 && e.status !== 408) pendingRevision.value = null;
    error.value = pendingRevision.value ? `${message(e)}. Retry submission to reconnect to the same revision.` : message(e);
  } finally { if (!disposed) saving.value = false; }
}
watch(() => [planId.value, revisionId.value], () => void loadPage(), { immediate: true });
onBeforeUnmount(() => { disposed = true; ++generation; ++searchGeneration; ++sourceGeneration; stopPolling(); loadController?.abort(); sourceController?.abort(); if (searchTimer !== undefined) window.clearTimeout(searchTimer); });
</script>

<template>
  <section class="view remediation-workspace">
    <header class="view-header"><div><h1>{{ planId ? detail?.title || "Remediation plan" : "Create Remediation" }}</h1><p>{{ planId ? "Review the proposed actions, rollback requirements and evidence behind each step." : "Turn a saved RCA result into a reviewable remediation plan." }}</p></div><div class="actions"><RouterLink class="btn" to="/remediations">List Remediation</RouterLink><RouterLink v-if="detail?.revision.plan" class="btn primary" :to="{ path: '/remediations/execute', query: { plan: detail.id, revision: detail.revision.id } }">Prepare / execute plan</RouterLink><RouterLink v-if="planId" class="btn" to="/remediations/new">Create Remediation</RouterLink></div></header>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <button v-if="pendingRevision && detail && !loading" class="btn retry-load" :disabled="saving" @click="saveRevision()">Retry saved revision submission</button>
    <p v-if="loading" class="muted" role="status">Loading remediation workspace…</p>
    <button v-if="!loading && (!profiles || (planId && !detail))" class="btn retry-load" @click="refreshPage">Retry loading workspace</button>

    <form v-if="!planId && !loading" class="card setup" @submit.prevent="startPlanning">
      <fieldset :disabled="createLocked">
        <legend class="section-label">Choose the RCA basis</legend>
        <div class="investigation-picker" @keydown.esc="pickerOpen = false">
          <label for="remediation-investigation">Investigation</label>
          <button id="remediation-investigation" class="picker-trigger" type="button" :aria-expanded="pickerOpen" aria-controls="remediation-investigation-options" @click="pickerOpen = !pickerOpen"><span>{{ selectedInvestigation?.problem || "Search and select investigation…" }}</span><span aria-hidden="true">{{ pickerOpen ? "▴" : "▾" }}</span></button>
          <div v-if="pickerOpen" id="remediation-investigation-options" class="picker-menu"><label class="field">Search by problem or owner<input v-model="investigationSearch" type="search" maxlength="200" placeholder="Search investigations…" @input="searchInvestigations" /></label><div class="picker-options"><button v-for="item in investigationOptions" :key="item.id" type="button" class="picker-option" :aria-pressed="selectedInvestigation?.id === item.id" @click="chooseInvestigation(item)"><span><strong>{{ item.problem }}</strong><small>{{ item.userid }} · Updated {{ date(item.updated_at) }}</small></span><span class="pill">{{ item.status }}</span></button></div><p v-if="investigationsBusy" class="muted" role="status">Searching investigations…</p><p v-else-if="investigationError" class="error" role="alert">{{ investigationError }}</p><p v-else-if="!investigationOptions.length" class="muted">No matching investigations. Try another search.</p><button v-if="moreInvestigations" class="btn" type="button" :disabled="investigationsBusy" @click="loadInvestigations(investigationOffset + 50)">Load more investigations</button></div>
        </div>
        <div v-if="selectedInvestigation" class="source-choice">
          <RouterLink :to="`/rca/investigations/${selectedInvestigation.id}`" target="_blank" rel="noopener">View investigation ↗</RouterLink>
          <p v-if="sourcesBusy" class="muted" role="status">Loading saved RCA results…</p><p v-if="sourcesError" class="error" role="alert">{{ sourcesError }} <button class="btn" type="button" @click="loadSources(0)">Retry</button></p>
          <label class="field">Saved RCA request<select v-model="sourceRequestId" @change="chooseSource"><option value="">Select a saved RCA request…</option><option v-for="source in sources" :key="source.request_id" :value="source.request_id">{{ date(source.created_at) }} · {{ source.status }} · {{ source.request_id }}</option></select></label>
          <button v-if="sourcesNext !== null" class="btn" type="button" :disabled="sourcesBusy" @click="loadSources(sourcesNext!)">Load older requests</button>
          <p v-if="!sourcesBusy && !sourcesError && !sources.length" class="muted">No usable saved RCA result is available. <RouterLink :to="`/rca/chat?investigation=${selectedInvestigation.id}`">Open RCA Chat</RouterLink> to investigate first.</p>
          <label v-if="activeSource" class="field">Assessment / explanation to use<select v-model="explanationAttemptId"><option value="" :disabled="!activeSource.has_assessment">Saved investigation assessment</option><option v-for="attempt in activeSource.explanation_attempts" :key="attempt.attempt_id" :value="attempt.attempt_id" :disabled="!!attempt.status && attempt.status !== 'EXPLANATION_COMPLETED'">{{ attempt.completed_at || attempt.created_at ? date(attempt.completed_at || attempt.created_at!) : attempt.attempt_id }} · {{ attempt.model || 'Explanation' }} · {{ attempt.status || 'Completed' }}</option></select></label>
          <p v-if="activeSource" class="muted source-help">The selected RCA result and its evidence are saved with this plan. <RouterLink :to="`/rca/history/${activeSource.request_id}`" target="_blank" rel="noopener">Review the RCA result ↗</RouterLink></p>
        </div>
        <label class="field">Plan title <span class="optional">Optional</span><input v-model="title" maxlength="200" placeholder="For example, restore reliable payment processing" /></label>
        <label class="field">Objective and operational constraints <span class="optional">Optional</span><textarea v-model="instructions" rows="4" maxlength="12000" placeholder="Describe the desired outcome, permitted targets, maintenance window or changes to avoid…"></textarea></label>
        <div class="planning-controls">
          <div class="model-control"><label class="field">Remediation model<select v-model="model"><option v-for="option in profiles?.models || []" :key="option" :value="option">{{ option }}</option></select></label><p class="muted">Finds suitable remediation tasks and includes the optional components you select.</p></div>
          <RemediationSkillPicker v-model="selectedSkills" :maximum="profiles?.max_selected_skills || 3" :disabled="createLocked || !profiles" @busy="skillSelectionBusy = $event" />
        </div>
        <div class="optional-components"><strong>Optional plan components</strong><label class="checkbox"><input v-model="includeRollback" type="checkbox" /> Include rollback</label><label class="checkbox"><input v-model="includeVerification" type="checkbox" /> Include verification</label><p class="muted">Choose independently. You can add or change tasks later in Prepare, then save and approve a new revision.</p></div>
        <label class="checkbox"><input v-model="redactEvidence" type="checkbox" /> Redact sensitive values in saved records and AI input</label><p class="muted source-help">When enabled, sensitive values in planning evidence, arguments and diagnostics are masked before saving or sharing with the model.</p>
      </fieldset>
      <div class="actions"><button class="btn primary" type="submit" :disabled="saving || (!pendingCreate && !canStart)">{{ saving ? "Starting planning…" : pendingCreate ? "Retry submission" : "Start planning" }}</button><span class="muted">Creates a plan for review.</span></div>
    </form>

    <template v-if="detail && !loading">
      <section class="card plan-context"><div><span class="pill" :class="{ ready: detail.revision.status === 'READY_FOR_REVIEW' }">{{ statusLabel(detail.revision.status) }}</span><strong>Revision {{ detail.revision.number }}</strong><span class="muted">{{ detail.userid }} · Updated {{ date(detail.updated_at) }}</span></div><RouterLink :to="`/rca/investigations/${detail.investigation_id}`">Open investigation</RouterLink><p class="muted">Planning recommendations require review before any operational change.</p></section>
      <RemediationLiveProgress v-if="active || connectionMessage" :detail="detail" :checked-at="checkedAt" :connection-message="connectionMessage">
        <template #actions><button v-if="detail.can_modify && active" class="btn" type="button" :disabled="stopping" @click="stopPlanning">{{ stopping ? "Stopping…" : "Stop Remediation Plan" }}</button></template>
      </RemediationLiveProgress>
      <nav class="tabs" aria-label="Remediation sections"><button v-for="item in tabs" :key="item.id" class="btn" :class="{ selected: tab === item.id }" :aria-pressed="tab === item.id" @click="tab = item.id">{{ item.label }}</button><button class="btn refresh" :disabled="saving" @click="refreshPage">Refresh</button></nav>
      <section v-if="tab === 'plan'" class="plan-content">
        <template v-if="visiblePlan">
          <section class="card"><h2>{{ visiblePlan.title }}</h2><p class="plan-summary">{{ visiblePlan.summary }}</p><ul v-if="visiblePlan.blockers?.length" class="needs-input"><li v-for="blocker in visiblePlan.blockers" :key="blocker">{{ blocker }}</li></ul><p v-if="!visiblePlan.steps.length" class="muted">No actionable steps were proposed. Review missing evidence and refine the plan below.</p></section>
          <div v-if="draftPlan" class="card draft-banner"><h2>Reviewed draft · {{ draftPlan.steps.length }} steps</h2><p>Edits are kept in this page until saved as a new revision. The saved plan below remains unchanged.</p><p class="muted">The server will validate task references, arguments, evidence and step dependencies. After excluding a step, review any steps or alternatives that refer to it.</p><ol class="draft-steps"><li v-for="(step, index) in draftPlan.steps" :key="index"><span>{{ typeof step.title === 'string' ? step.title : `Step ${index + 1}` }}</span><div class="actions"><button class="btn" :disabled="saving || !!pendingRevision" @click="editStep(index)">Edit</button><button class="btn" :disabled="saving || !!pendingRevision" @click="excludeStep(index)">Exclude</button></div></li></ol><div class="actions"><button class="btn primary" :disabled="saving || editingStep >= 0 || !!pendingRevision" @click="saveRevision(true)">Save reviewed revision</button><button class="btn" :disabled="saving || !!pendingRevision" @click="discardDraft">Discard draft</button></div><details><summary>Review draft JSON</summary><pre>{{ pretty(draftPlan) }}</pre></details></div>
          <RemediationStepCard v-for="(step, index) in visiblePlan.steps" :key="step.step_id" :step="step" :references="references" :editable="canEdit && !draftPlan" @edit="editStep(index)" @exclude="excludeStep(index)" />
          <section v-if="editingStep >= 0" id="remediation-step-editor" class="card step-editor"><h2>Review step {{ editingStep + 1 }}</h2><p class="muted">Edit the proposed step, including its arguments and rollback. Keep evidence labels and discovered task references intact.</p><label class="field">Step JSON<textarea v-model="stepJson" :disabled="saving || !!pendingRevision" rows="18" spellcheck="false"></textarea></label><p v-if="editError" class="error" role="alert">{{ editError }}</p><div class="actions"><button class="btn primary" :disabled="saving || !!pendingRevision" @click="applyStepEdit">Apply to draft</button><button class="btn" :disabled="saving || !!pendingRevision" @click="editingStep = -1">Close editor</button></div></section>
          <section v-if="visiblePlan.alternatives.length" class="card"><h2>Alternative remedies</h2><article v-for="(alternative, index) in visiblePlan.alternatives" :key="index" class="alternative"><h3>{{ alternative.title }}</h3><p>{{ alternative.rationale }}</p><p>{{ alternative.suggested_action }}</p><p class="muted">Alternative to {{ alternative.replaces_steps.join(', ') || 'the proposed approach' }}.</p></article></section>
          <section v-if="visiblePlan.missing_evidence.length" class="card"><h2>Missing evidence</h2><ul><li v-for="missing in visiblePlan.missing_evidence" :key="missing">{{ missing }}</li></ul></section>
        </template>
        <section v-else-if="!active" class="card"><h2>No validated plan saved</h2><p>{{ detail.revision.stop_reason || 'Review planning activity for details, then refine this plan.' }}</p><button class="btn" @click="tab = 'activity'">View activity</button></section>
        <section v-else class="card"><h2>Building your plan</h2><p class="muted">Proposed actions will appear here when the planning attempt finishes. You can leave this page and return through List Remediation.</p></section>
        <section v-if="detail.can_modify && !active && latestRevision?.id === detail.revision.id" class="card refine"><h2>Refine this plan</h2><label class="field">Instructions for the next revision<textarea v-model="followup" :disabled="saving || !!pendingRevision" rows="3" maxlength="12000" placeholder="Explain what should change, or provide missing information…"></textarea></label><div class="planning-controls">
          <label class="field model-control">Remediation model<select v-model="model" :disabled="saving || !!pendingRevision"><option v-for="option in profiles?.models || []" :key="option" :value="option">{{ option }}</option></select></label>
          <RemediationSkillPicker v-model="selectedSkills" :maximum="profiles?.max_selected_skills || 3" :legacy-names="legacySkillNames" :disabled="!canEdit || !!draftPlan || !profiles" @busy="skillSelectionBusy = $event" />
        </div><p v-if="draftPlan" class="muted source-help">Reviewed JSON edits retain the base revision’s captured skills. Create an AI revision to change skills.</p><div class="actions"><button class="btn primary" :disabled="saving || skillSelectionBusy || (!pendingRevision && ((!followup.trim() && !skillSelectionChanged) || !!draftPlan || !profiles))" @click="saveRevision()">{{ saving ? 'Saving revision…' : pendingRevision ? 'Retry submission' : 'Create revised plan' }}</button><span class="muted">Uses the same saved RCA basis.</span></div></section>
        <p v-if="latestRevision?.id !== detail.revision.id" class="muted">This is an earlier revision. <RouterLink :to="`/remediations/${detail.id}`">Open the latest revision</RouterLink> to make changes.</p>
      </section>
      <RemediationLiveProgress v-if="tab === 'activity' && !active && !connectionMessage" :detail="detail" :checked-at="checkedAt" :connection-message="connectionMessage" />
      <section v-if="tab === 'source'" class="card source-details"><h2>Saved RCA basis</h2><p class="muted">This snapshot preserves the selected RCA result and its evidence when planning started.</p><details><summary>Source snapshot and evidence references</summary><pre>{{ pretty(detail.revision.source_snapshot) }}</pre></details><h2>Remediation skills used by this revision</h2>
        <div v-if="detail.revision.settings.skills?.length" class="saved-skills"><table><thead><tr><th>Skill</th><th>Owner / collection</th><th>Revision</th><th>Version</th><th>Package SHA-256</th></tr></thead><tbody><tr v-for="skill in detail.revision.settings.skills" :key="skill.skill_id || skill.name"><td>{{ skillLabel(skill.name) }}</td><td>{{ skill.builtin ? 'SkillsBuiltin' : skill.userid || 'Not recorded' }}</td><td><RouterLink v-if="skill.skill_id && skill.revision_id" :to="skillRevisionLink('remediation', { skill_id: skill.skill_id, revision_id: skill.revision_id })" target="_blank" rel="noopener">{{ skill.revision_number ? 'Revision ' + skill.revision_number : 'Saved revision' }} ↗</RouterLink><span v-else>Not recorded</span></td><td>{{ skill.version }}</td><td><code>{{ skill.package_sha256 }}</code></td></tr></tbody></table></div>
        <p v-else class="muted">No additional remediation skills were selected for this revision.</p>
        <p class="muted source-help">Saved skill instructions are planning guidance. They do not establish incident facts or authorize task execution.</p>
        <h2>Model settings and usage</h2><p>Model: <strong>{{ detail.revision.settings.model }}</strong></p><details><summary>Settings recorded for this revision</summary><pre>{{ pretty(detail.revision.settings) }}</pre></details><article v-for="event in detail.events.filter(item => item.kind === 'model')" :key="event.id" class="model-event"><h3>{{ event.title }} · {{ event.status }}</h3><p class="muted">{{ date(event.created_at) }}</p><details><summary>Invocation settings, usage and diagnostics</summary><pre>{{ pretty(event.details) }}</pre></details></article></section>
      <section v-if="tab === 'revisions'" class="card"><h2>Saved revisions</h2><div class="revision-list"><RouterLink v-for="revision in detail.revisions" :key="revision.id" :to="{ path: `/remediations/${detail.id}`, query: { revision: revision.id } }" class="revision-link" :class="{ current: revision.id === detail.revision.id }"><strong>Revision {{ revision.number }}</strong><span class="pill">{{ statusLabel(revision.status) }}</span><span>{{ date(revision.created_at) }}</span></RouterLink></div></section>
    </template>
  </section>
</template>

<style scoped>
.remediation-workspace{max-width:1350px}.view-header{flex-wrap:wrap}.setup{display:grid;gap:1.2rem}.setup fieldset{border:0;margin:0;padding:0;display:grid;gap:1rem;min-width:0}.section-label{font-size:1.05rem;font-weight:700;margin-bottom:1rem}.field{margin:.25rem 0}.field textarea{width:100%;color:#e8edf2;background:#17232d;border:1px solid #344553;border-radius:.45rem;padding:.7rem;font:inherit;resize:vertical}.optional{color:#839aa7;font-size:.75rem}.investigation-picker{max-width:800px}.investigation-picker>label{display:block;font-size:.9rem;font-weight:700;margin-bottom:.4rem}.picker-trigger{width:100%;display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.8rem;color:#e8edf2;background:#17232d;border:1px solid #51716f;border-radius:.5rem;text-align:left;cursor:pointer}.picker-menu{padding:.8rem;margin-top:.5rem;border:1px solid #51716f;border-radius:.5rem;background:#101c24}.picker-options{display:grid;gap:.4rem;max-height:340px;overflow:auto;margin-top:.7rem}.picker-option{display:flex;align-items:center;justify-content:space-between;gap:.8rem;text-align:left;padding:.75rem;color:#e8edf2;background:#17232d;border:1px solid #344553;border-radius:.4rem;cursor:pointer}.picker-option[aria-pressed=true]{border-color:#8fe5ce;background:#203e3a}.picker-option small{display:block;color:#aebbc7;margin-top:.3rem}.source-choice{display:grid;gap:.6rem}.source-help{font-size:.85rem;line-height:1.6;margin:.2rem 0}.planning-controls{display:grid;grid-template-columns:minmax(220px,330px) minmax(0,1fr);align-items:start;gap:1rem}.model-control{min-width:0}.model-control p{font-size:.85rem;line-height:1.6}.saved-skills{overflow-x:auto}.saved-skills table{width:100%;border-collapse:collapse;text-align:left}.saved-skills th,.saved-skills td{padding:.65rem;border-bottom:1px solid #344553;vertical-align:top}.saved-skills code{overflow-wrap:anywhere;font-size:.75rem}.checkbox{display:flex;gap:.55rem;align-items:center}.checkbox input{accent-color:#6bd7bb}.plan-context>div{display:flex;flex-wrap:wrap;gap:.8rem;align-items:center;margin-bottom:.7rem}.plan-context p{font-size:.85rem;margin-bottom:0}.ready{background:#203e3a;color:#8fe5ce}.tabs{display:flex;gap:.4rem;flex-wrap:wrap;padding-bottom:.7rem;border-bottom:1px solid #344553}.tabs .selected{background:#203e3a;border-color:#538b7d;color:#8fe5ce}.refresh{margin-left:auto}.plan-content{display:grid;gap:1rem}.plan-summary{white-space:pre-wrap;line-height:1.6}.needs-input{color:#f1ca84}.draft-banner{border-color:#bb9856;background:#27271e}.draft-banner h2{color:#f1ca84}.step-editor textarea{font-family:ui-monospace,monospace;font-size:.8rem}.refine{display:grid;gap:.7rem}.alternative,.model-event{border-top:1px solid #304550;padding-top:.6rem;margin-top:.8rem}.alternative h3,.model-event h3{font-size:1rem}.revision-list{display:grid;gap:.6rem}.revision-link{display:flex;flex-wrap:wrap;gap:1rem;padding:.8rem;border:1px solid #344553;border-radius:.45rem;text-decoration:none}.revision-link.current{border-color:#6bd7bb;background:#203e3a}.retry-load{justify-self:start}details{margin:.8rem 0}summary{cursor:pointer;color:#a9dacc;line-height:1.6}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:600px;overflow:auto;font-size:.8rem;background:#0b151c;padding:.8rem;border-radius:.4rem}button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}button:disabled{cursor:not-allowed}fieldset:disabled{opacity:.7}@media(max-width:700px){.card{padding:.85rem}.picker-option{align-items:flex-start}.planning-controls{grid-template-columns:1fr;gap:.7rem}.tabs .refresh{margin-left:0}}
</style>
