<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from "vue-router";
import { ApiError, decideRemediationApproval, executeRemediation, getRemediation, getRemediationExecution, getRemediationPreparation, listPlanExecutions, listRemediations, reviseRemediation, stopRemediationExecution } from "../services/api";
import RemediationExecutionStepEditor from "../components/RemediationExecutionStepEditor.vue";
import RemediationExecutionProgress from "../components/RemediationExecutionProgress.vue";
import RemediationStepCard from "../components/RemediationStepCard.vue";
import type { ArgumentSource, RemediationTaskKind, RemediationApprovalWrite, RemediationDetail, RemediationExecutionDetail, RemediationExecutionMode, RemediationExecutionSummary, RemediationExecutionWrite, RemediationListItem, RemediationPlan, RemediationPreparation, RemediationStep, RemediationInputSource, RemediationLabVerificationCriteria, RemediationTaskContract, RemediationVerificationGuide } from "../types/api";

const route = useRoute(), router = useRouter();
const query = (key: string) => typeof route.query[key] === "string" ? route.query[key] as string : "";
const planId = computed(() => query("plan")), revisionId = computed(() => query("revision"));
const detail = ref<RemediationDetail | null>(null), preparation = ref<RemediationPreparation | null>(null), draft = ref<RemediationPlan | null>(null);
const plans = ref<RemediationListItem[]>([]), search = ref(""), searchError = ref(""), searchBusy = ref(false), morePlans = ref<number | null>(null);
const mode = ref<RemediationExecutionMode | "">(""), sourceAccepted = ref(false), sourceNote = ref(""), baseline = ref("");
const retainedSourceReview = ref(false);
const loading = ref(false), submitting = ref(false), error = ref(""), notice = ref(""), selectedStep = ref("");
const execution = ref<RemediationExecutionDetail | null>(null), recent = ref<RemediationExecutionSummary[]>([]), moreRuns = ref<number | null>(null);
const recoveredSubmission = ref("");
const collectingInputs = ref(false), inputSources = ref<Record<string, string>>({});
const appliedInputs = ref<Record<string, RemediationInputSource>>({});
const sources = ref<ArgumentSource[]>([]);
function inputGuide(stepId: string) {
  const taskRef = draft.value?.steps.find(s => s.step_id === stepId)?.remediation.task_ref;
  if (!taskRef) return;
  const original = savedPlan.value?.steps.find(s => s.step_id === stepId);
  const guide = preparation.value?.guides?.find(item => item.step_id === stepId);
  if (guide && original?.remediation.task_ref === taskRef) return guide;
  const selected = taskContracts.value[taskRef]?.input_guide;
  return selected ? { ...selected, step_id: stepId } : undefined;
}
const taskContracts = ref<Record<string, RemediationTaskContract>>({});
const verificationGuide = (stepId: string): RemediationVerificationGuide | undefined => {
  const current = draft.value?.steps.find(item => item.step_id === stepId);
  if (!current || current.verification_requested === false) return undefined;
  for (const [index, check] of current.verification.entries()) {
    const contract = taskContracts.value[check.collector?.task_ref || ""], preset = contract?.verification_preset;
    if (preset && preset.remediation_ref === current.remediation.task_ref) return {
      step_id: stepId, collector_ref: check.collector!.task_ref!, check_index: index,
      title: preset.title, notice: preset.notice, defaults: preset.defaults,
      predicate: preset.predicate, contract: contract.result_contract || {}
    };
  }
  if (current.remediation.task_ref !== savedPlan.value?.steps.find(s => s.step_id === stepId)?.remediation.task_ref) return;
  const saved = preparation.value?.verification_guides?.find(item => item.step_id === stepId
    && current.verification.some(check => check.collector?.task_ref === item.collector_ref));
  return saved && { ...saved, check_index: current.verification.findIndex(c => c.collector?.task_ref === saved.collector_ref) };
};
const selectedContracts = computed(() => {
  const refs = new Set((draft.value?.steps || []).flatMap(item =>
    [item.remediation.task_ref, item.rollback?.task_ref, ...item.verification.map(check => check.collector?.task_ref)]));
  return Object.entries(taskContracts.value).filter(([ref]) => refs.has(ref))
    .map(([task_ref, value]) => ({ task_ref, contract_sha256: value.contract_sha256 }));
});
function rememberTask(value: RemediationTaskContract) { taskContracts.value[value.binding.task_ref] = value; }
const dryRunUnavailable = computed(() => (draft.value?.steps || []).flatMap(item =>
  (["remediation", "rollback"] as const).flatMap(kind => {
    const action = item[kind]; if (!action) return [];
    const schema = taskContracts.value[action.task_ref || ""]?.binding.schema
      || preparation.value?.actions.find(x => x.step_id === item.step_id && x.kind === kind && x.task_ref === action.task_ref)?.schema;
    const field = (schema?.properties as Record<string, { type?: string; enum?: unknown[] }> | undefined)?.dry_run;
    return field?.type === "boolean" && (!field.enum || field.enum.includes(true)) ? [] : [item.step_id + " / " + kind];
  })));
const dryRunAvailable = computed(() => !!draft.value?.steps.length && !dryRunUnavailable.value.length);
const executionError = ref(""), checkedAt = ref(0), refreshing = ref(false), activityOffset = ref(0);
const form = ref<HTMLFormElement | null>(null), dialog = ref<HTMLDialogElement | null>(null), approvalComment = ref("");
const command = ref<{ operation: "execute" | "verify" | "rollback"; step: string | null } | null>(null);
const confirmations = ref<boolean[]>([]), operatorNote = ref("");
type Pending =
  | { kind: "save"; plan: string; revision: string; body: Parameters<typeof reviseRemediation>[1] }
  | { kind: "approval"; plan: string; revision: string; body: RemediationApprovalWrite; revoke: boolean }
  | { kind: "execute"; plan: string; revision: string; body: RemediationExecutionWrite };
const pending = ref<Pending | null>(null);
let generation = 0, searchGeneration = 0, pollGeneration = 0;
let controller: AbortController | undefined, searchController: AbortController | undefined, pollController: AbortController | undefined;
let pollTimer: number | undefined, searchTimer: number | undefined, failures = 0;
const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
const id = () => crypto.randomUUID().replaceAll("-", "");
const date = (value: string) => new Date(value).toLocaleString();
const message = (e: unknown) => e instanceof Error ? e.message : String(e);
const activeStatus = (value?: string) => !!value && ["QUEUED", "RUNNING"].includes(value);
const snapshot = () => clone({ draft: draft.value!, sources: sources.value, selected: selectedStep.value,
  inputSources: inputSources.value, appliedInputs: appliedInputs.value, taskContracts: taskContracts.value });
const editing = ref<ReturnType<typeof snapshot> | null>(null);
const editError = ref(""), openFill = ref(false);
const stamp = () => JSON.stringify({ sources: sources.value, draft: draft.value, mode: mode.value, accepted: sourceAccepted.value, note: sourceNote.value, inputSources: inputSources.value, taskSelections: selectedContracts.value });
const dirty = computed(() => !!baseline.value && (!!editing.value || baseline.value !== stamp() || !!preparation.value?.suggested_changes));
const owner = computed(() => !!detail.value?.can_modify);
const savedPlan = computed(() => detail.value?.revision.plan || null);
const editable = computed(() => owner.value && !!preparation.value && !loading.value && !submitting.value && !collectingInputs.value && !pending.value && !activeStatus(execution.value?.status)
  && detail.value?.revisions[0]?.id === detail.value?.revision.id && !recent.value.some(item => activeStatus(item.status)) && !["QUEUED", "PLANNING"].includes(detail.value?.revision.status || ""));
const prepared = computed(() => !!savedPlan.value?.prepared_at && !!savedPlan.value?.execution_mode);
const approved = computed(() => detail.value?.approval?.status === "APPROVED" && prepared.value);
const step = computed(() => (draft.value || savedPlan.value)?.steps.find(item => item.step_id === selectedStep.value));
const state = (key: string) => {
  const saved = execution.value;
  return saved && saved.revision_id === detail.value?.revision.id && saved.mode === savedPlan.value?.execution_mode
    ? saved.steps.find(item => item.step_id === key)?.status || "" : "";
};
const activeRun = computed(() => recent.value.find(item => activeStatus(item.status)) || (activeStatus(execution.value?.status) ? execution.value : null));
const uncertainRun = computed(() => recent.value.find(item => item.status === "UNKNOWN") || (execution.value?.status === "UNKNOWN" ? execution.value : null));
const executable = computed(() => owner.value && approved.value && !dirty.value && !loading.value && !submitting.value && !collectingInputs.value && !pending.value && !activeRun.value && !uncertainRun.value && !recoveredSubmission.value);
const references = computed(() => {
  const result = { ...preparation.value?.evidence_labels, ...(savedPlan.value?.citation_labels || {}) };
  for (const item of savedPlan.value?.steps || []) item.evidence_references.forEach((key, index) => {
    const label = item.evidence_labels?.[index]; const readable = savedPlan.value?.citation_labels?.[key]?.trim() || label?.trim() || key;
    result[key] = readable; if (label) result[label] = readable;
  });
  return result;
});
const requiredConfirmations = computed(() => {
  const selected = command.value?.step ? savedPlan.value?.steps.filter(item => item.step_id === command.value!.step) : savedPlan.value?.steps;
  return ["I have checked that the current target matches this reviewed revision.", ...(selected || []).flatMap(item => item.preconditions.map(value => item.step_id + ": " + value)),
    ...(command.value?.operation === "rollback" ? ["I explicitly authorize the reviewed rollback. This may reintroduce the simulated fault."] : [])];
});
function completedState(key: string) {
  const dependency = savedPlan.value?.steps.find(item => item.step_id === key);
  return savedPlan.value?.execution_mode === "dry_run" ? "PREVIEW_COMPLETED" : dependency?.verification_requested === false ? "APPLIED" : "VERIFIED";
}
function blocked(item: RemediationStep, all = false) {
  if (!executable.value) return true;
  if (["APPLYING", "ROLLING_BACK", "UNKNOWN", "REJECTED", "ROLLED_BACK", "PREVIEW_FAILED"].includes(state(item.step_id))) return true;
  if (!all && item.depends_on.some(key => state(key) !== completedState(key))) return true;
  return false;
}
const allBlocked = computed(() => !savedPlan.value?.steps.length || savedPlan.value.steps.some(item => blocked(item, true)));
const readinessPanel = ref<HTMLDetailsElement | null>(null);
const reviewBox = ref<HTMLInputElement | null>(null);
const evidenceGapPanel = ref<HTMLElement | null>(null);
const stepPanel = ref<HTMLElement | null>(null);
const limits = computed(() => preparation.value?.source_review.limitations || []);
const needsReview = computed(() => limits.value.length > 0 && !sourceAccepted.value);
const modeSelected = computed(() => !!mode.value && !(mode.value === "dry_run" && preparation.value && !dryRunAvailable.value));
const canSave = computed(() => editable.value && !editing.value && !!draft.value?.steps.length
  && modeSelected.value && (dirty.value || !prepared.value));
const canApprove = computed(() => !!detail.value?.can_approve && prepared.value && !dirty.value
  && !submitting.value && !collectingInputs.value && !pending.value && !loading.value);
const savedApproved = computed(() => approved.value && !dirty.value);
const stepsChanged = computed(() => !!editing.value || !!preparation.value?.suggested_changes ||
  (!!draft.value && JSON.stringify(draft.value.steps) !== JSON.stringify(preparation.value?.draft.steps)));
const verificationIssues = computed(() => detail.value?.verification_issues || []);
const stepIssues = computed(() => (savedPlan.value?.steps || []).filter(item =>
  item.readiness === "NEEDS_INPUT" || item.blockers?.length ||
  verificationIssues.value.some(issue => issue.startsWith(item.step_id + " · "))));
const stepsValidated = computed(() => {
  const plan = savedPlan.value;
  if (!plan?.steps.length || stepsChanged.value || stepIssues.value.length || verificationIssues.value.length) return false;
  return plan.steps.every(item => item.readiness === "READY_FOR_REVIEW" ||
    (!item.readiness && plan.status === "READY_FOR_REVIEW"));
});
const remainingEvidenceGaps = computed(() => (draft.value || savedPlan.value)?.missing_evidence || []);
const evidenceGaps = computed(() => [...new Set([
  ...(savedPlan.value?.missing_evidence || []), ...remainingEvidenceGaps.value
])]);
const evidenceInputs = computed(() => {
  const currentPlan = draft.value || savedPlan.value;
  return sources.value.flatMap(source => {
    const item = currentPlan?.steps.find(s => s.step_id === source.step_id);
    if (!item) return [];
    const action = source.kind === "verification" ? item.verification[source.check_index!]?.collector : item[source.kind];
    if (action?.task_ref !== source.task_ref) return [];
    const value = source.path.reduce<unknown>((node, key) =>
      node !== null && typeof node === "object" ? (node as Record<string, unknown>)[key] : undefined, action.arguments);
    if (value === undefined) return [];
    const field = source.kind === "remediation" && source.path.length === 1
      ? inputGuide(item.step_id)?.fields[String(source.path[0])] : undefined;
    return [{
      key: JSON.stringify([source.step_id, source.kind, source.check_index, source.path, source.candidate_id]),
      stepTitle: item.title, kind: source.kind,
      fieldNames: [String(source.path.at(-1) || ""), field?.label || "", String(field?.path.at(-1) || "")],
      field: field?.label || source.path.join(".").replaceAll("_", " "),
      value: typeof value === "string" ? value : JSON.stringify(value),
      label: source.label, target: source.target, observedAt: source.observed_at
    }];
  });
});
// Gap descriptions are free text. Match recognizable field names to suggest
// supporting inputs; only the operator can confirm that a gap is resolved.
const gapWords = (value: string) => value.toLowerCase().match(/[a-z0-9]+/g) || [];
const evidenceGapRows = computed(() => evidenceGaps.value.map(gap => {
  const words = new Set(gapWords(gap));
  const matches = evidenceInputs.value.filter(input => input.fieldNames.some(name => {
    const terms = gapWords(name.replace(/^expected_/i, ""));
    return terms.some(term => term.length >= 3) && terms.every(term => words.has(term));
  }));
  return { gap, resolved: !remainingEvidenceGaps.value.includes(gap), matches };
}));
function setGapResolved(gap: string, resolved: boolean) {
  if (!editable.value || editing.value || !draft.value) return;
  draft.value.missing_evidence = resolved
    ? draft.value.missing_evidence.filter(item => item !== gap)
    : [...new Set([...draft.value.missing_evidence, gap])];
}

const validationWarnings = computed(() => (savedPlan.value?.blockers || []).filter(reason =>
  !(evidenceGaps.value.length && reason === "The plan identifies missing evidence for review.") &&
  !limits.value.includes(reason) && !stepIssues.value.some(item =>
    item.blockers?.some(issue => reason === item.step_id + ": " + issue))));
const readinessChecks = computed(() => {
  const checks = [
    { done: modeSelected.value, label: modeSelected.value ? "Execution mode selected" : "Choose an execution mode" },
    { done: stepsValidated.value, label: stepsValidated.value ? "Steps validated" :
      stepsChanged.value ? "Steps awaiting validation" : "Steps need review" }
  ];
  if (limits.value.length) {
    checks.push({ done: sourceAccepted.value, label: needsReview.value ? "Review source limitations" :
      retainedSourceReview.value ? "Acknowledgement saved" : "Acknowledged in draft" });
  }
  if (evidenceGaps.value.length) {
    checks.push({ done: remainingEvidenceGaps.value.length === 0, label: remainingEvidenceGaps.value.length
      ? "Resolve " + remainingEvidenceGaps.value.length + " evidence gap(s)"
      : "Evidence gaps resolved in draft" });
  }
  const ready = prepared.value && !dirty.value && detail.value?.revision.status === "READY_FOR_REVIEW"
    && savedPlan.value?.status === "READY_FOR_REVIEW" && !savedPlan.value.blockers?.length && !verificationIssues.value.length;
  checks.push({ done: ready, label: ready ? "Revision ready for approval" :
    dirty.value || !prepared.value ? "Save prepared revision" : "Resolve saved blockers" });
  return checks;
});
const completedChecks = computed(() => readinessChecks.value.filter(item => item.done).length);

const approvalHint = computed(() => {
  if (loading.value) return "Loading the saved revision…";
  if (submitting.value) return "Saving your request…";
  if (pending.value) return "Confirm the pending submission above.";
  if (collectingInputs.value) return "Wait for the current task or evidence lookup to finish.";
  if (savedApproved.value) return "This revision is already approved.";
  if (canApprove.value) return "Ready for approval. Select Approve Plan.";
  if (editing.value) return "Finish editing the step and select Apply to draft.";
  if (owner.value && !preparation.value) return "Refresh the revision to load preparation details.";
  if (owner.value && !editable.value) {
    if (activeRun.value) return "Wait for the active execution to finish before preparing changes.";
    if (detail.value?.revisions[0]?.id !== detail.value?.revision.id) return "Open the latest revision to prepare changes.";
  }
  if (owner.value && !draft.value?.steps.length) return "Add a remediation step before saving.";
  if (owner.value && !modeSelected.value) return "Select an available execution mode.";
  if (needsReview.value) return "Review the limitations, check the box below, then select Save Prepared Revision.";
  if (remainingEvidenceGaps.value.length) return owner.value
    ? "Review the remaining evidence gaps below, confirm those resolved, then save the prepared revision."
    : "The plan owner must resolve the remaining evidence gaps before approval.";
  if (dirty.value) return "Select Save Prepared Revision to validate your changes before approval.";
  if (stepIssues.value.length || verificationIssues.value.length) {
    return owner.value ? "Review the flagged steps and save a corrected revision." :
      "The plan owner must resolve the flagged steps before approval.";
  }
  if (owner.value && !prepared.value) return "Select Save Prepared Revision to submit this plan for validation.";
  if (!prepared.value || detail.value?.revision.status !== "READY_FOR_REVIEW" || savedPlan.value?.blockers?.length) {
    return owner.value ? "Resolve the saved blockers below, then save a new revision." :
      "Waiting for " + detail.value?.userid + " to prepare a revision that passes validation.";
  }
  if (detail.value?.approval?.status === "STALE") return "The previous approval is stale. Review the saved revision.";
  return "Waiting for an Administrator or Power User to approve this revision.";
});

function focusReview() {
  if (readinessPanel.value) readinessPanel.value.open = true;
  reviewBox.value?.focus({ preventScroll: true });
  reviewBox.value?.scrollIntoView({ block: "center" });
}
function focusEvidenceGaps() {
  if (readinessPanel.value) readinessPanel.value.open = true;
  evidenceGapPanel.value?.focus({ preventScroll: true });
  evidenceGapPanel.value?.scrollIntoView({ block: "start" });
}
async function goToStep(key: string) {
  if (editing.value || collectingInputs.value) return;
  selectedStep.value = key;
  await nextTick();
  stepPanel.value?.focus({ preventScroll: true });
  stepPanel.value?.scrollIntoView({ block: "start" });
}

const receiptAvailable = computed(() => executable.value && savedPlan.value?.execution_mode === "execute" && ["APPLIED", "VERIFICATION_FAILED", "VERIFIED"].includes(state(selectedStep.value)));
const retryAllowed = computed(() => receiptAvailable.value && step.value?.verification_requested !== false && !!step.value?.verification.length);
const rollbackAllowed = computed(() => receiptAvailable.value && step.value?.rollback_requested !== false && !!step.value?.rollback && !(savedPlan.value?.steps || []).some(item => item.depends_on.includes(selectedStep.value) && state(item.step_id) && state(item.step_id) !== "ROLLED_BACK"));

function stopPolling() { ++pollGeneration; window.clearTimeout(pollTimer); pollController?.abort(); }
async function readExecution(executionId: string, offset = activityOffset.value) {
  stopPolling(); const version = pollGeneration, selectedPlan = planId.value;
  pollController = new AbortController(); const requestController = pollController;
  const timeout = window.setTimeout(() => requestController.abort(), 20000);
  refreshing.value = true;
  try {
    const result = await getRemediationExecution(executionId, offset, requestController.signal);
    if (version !== pollGeneration || selectedPlan !== planId.value) return;
    if (result.plan_id !== selectedPlan) throw new Error("This execution belongs to another plan.");
    execution.value = result; if (recoveredSubmission.value === result.id) recoveredSubmission.value = ""; activityOffset.value = offset; checkedAt.value = Date.now(); failures = 0; executionError.value = "";
    const index = recent.value.findIndex(item => item.id === result.id);
    if (index >= 0) recent.value[index] = result; else recent.value.unshift(result);
    if (pending.value?.kind === "execute" && pending.value.body.submission_id === result.id) { pending.value = null; notice.value = "The saved execution was found. No task was resubmitted."; }
    if (activeStatus(result.status)) pollTimer = window.setTimeout(() => void readExecution(executionId), 3000);
  } catch (e) {
    if (version !== pollGeneration || selectedPlan !== planId.value) return;
    executionError.value = message(e); failures += 1;
    if (execution.value?.id === executionId && activeStatus(execution.value.status)) pollTimer = window.setTimeout(() => void readExecution(executionId), Math.min(30000, 3000 * 2 ** Math.min(failures, 4)));
  } finally { window.clearTimeout(timeout); if (version === pollGeneration) refreshing.value = false; }
}
async function loadRuns(offset = 0, signal?: AbortSignal) {
  const selected = planId.value, version = generation;
  const result = await listPlanExecutions(selected, new URLSearchParams({ offset: String(offset), limit: "25" }), signal);
  if (selected !== planId.value || version !== generation) return;
  recent.value = offset ? [...recent.value, ...result.items.filter(item => !recent.value.some(previous => previous.id === item.id))] : result.items;
  moreRuns.value = result.next_offset;
}
async function openExecution(item: RemediationExecutionSummary) {
  if (dirty.value || pending.value) { error.value = "Save or discard draft changes and resolve the pending submission before changing execution."; return; }
  await router.push({ path: "/remediations/execute", query: { plan: item.plan_id, revision: item.revision_id, execution: item.id } });
}
function rememberedExecution(): string { try { return sessionStorage.getItem("loghawk.remediation.execution." + planId.value) || ""; } catch { return ""; } }
function rememberExecution(value: string) { try { sessionStorage.setItem("loghawk.remediation.execution." + planId.value, value); } catch { /* URL also retains accepted execution IDs. */ } }
function forgetExecution() { try { sessionStorage.removeItem("loghawk.remediation.execution." + planId.value); } catch { /* Storage may be disabled. */ } }
async function load() {
  editing.value = null; sources.value = []; editError.value = "";
  mode.value = ""; sourceAccepted.value = false; retainedSourceReview.value = false; sourceNote.value = "";
  const version = ++generation; controller?.abort(); stopPolling();
  controller = new AbortController(); const requestController = controller;
  const timeout = window.setTimeout(() => requestController.abort(), 20000);
  detail.value = null; preparation.value = null; draft.value = null; execution.value = null; recent.value = []; baseline.value = ""; error.value = ""; executionError.value = ""; activityOffset.value = 0; recoveredSubmission.value = "";
  if (!planId.value) { window.clearTimeout(timeout); loading.value = false; return; }
  inputSources.value = {}; appliedInputs.value = {}; taskContracts.value = {}; collectingInputs.value = false;
  loading.value = true;
  try {
    const result = await getRemediation(planId.value, revisionId.value, requestController.signal);
    if (version !== generation) return;
    detail.value = result;
    sources.value = clone(result.revision.plan?.argument_sources || []);
    if (result.can_modify && result.revision.plan) {
      const inputs = await getRemediationPreparation(result.id, result.revision.id, requestController.signal);
      if (version !== generation) return;
      preparation.value = inputs; draft.value = clone(inputs.draft);
      for (const guide of inputs.guides || []) {
        if (guide.selected_source) {
          inputSources.value[guide.step_id] = guide.selected_source.id;
          appliedInputs.value[guide.step_id] = guide.selected_source;
          if (!sources.value.some(s => s.step_id === guide.step_id && s.kind === "remediation"))
            sources.value.push(...guidedSources(guide.step_id, guide.selected_source));
        }
      }
      mode.value = result.revision.plan?.execution_mode || (inputs.dry_run_available ? "dry_run" : "");
    } else { mode.value = result.revision.plan?.execution_mode || ""; }
    const priorReview = result.revision.plan?.source_review;
    const sameSourceReview = !!preparation.value && priorReview?.basis_sha256 === preparation.value.source_review.basis_sha256
      && priorReview?.reviewed_by === result.userid && priorReview?.current_checks_completed === false
      && JSON.stringify(priorReview?.acknowledged_limitations) === JSON.stringify(preparation.value.source_review.limitations);
    retainedSourceReview.value = sameSourceReview; sourceAccepted.value = sameSourceReview;
    sourceNote.value = sameSourceReview && typeof priorReview?.note === "string" ? priorReview.note : "";
    baseline.value = stamp();
    if (preparation.value?.suggested_changes) notice.value = "LogHawk added the supported review checklists to your draft. Review them and save a prepared revision; no checks or tasks have run.";
    selectedStep.value = (draft.value || savedPlan.value)?.steps[0]?.step_id || "";
    await loadRuns(0, requestController.signal);
    if (version !== generation) return;
    const remembered = rememberedExecution();
    recoveredSubmission.value = remembered && !recent.value.some(item => item.id === remembered) ? remembered : "";
    const current = query("execution") || remembered || recent.value.find(item => activeStatus(item.status))?.id || recent.value.find(item => item.revision_id === result.revision.id)?.id;
    if (current) void readExecution(current, 0);
  } catch (e) { if (version === generation) error.value = message(e); }
  finally { window.clearTimeout(timeout); if (version === generation) loading.value = false; }
}
async function searchPlans(offset = 0) {
  searchController?.abort(); searchController = new AbortController(); const current = ++searchGeneration;
  const requestController = searchController, timeout = window.setTimeout(() => requestController.abort(), 20000);
  searchBusy.value = true; searchError.value = "";
  try {
    const result = await listRemediations(new URLSearchParams({ q: search.value.trim(), limit: "25", offset: String(offset) }), requestController.signal);
    if (current !== searchGeneration) return;
    plans.value = offset ? [...plans.value, ...result.items] : result.items; morePlans.value = result.next_offset;
  } catch (e) { if (current === searchGeneration) searchError.value = message(e); }
  finally { window.clearTimeout(timeout); if (current === searchGeneration) searchBusy.value = false; }
}
function searchLater() { window.clearTimeout(searchTimer); searchTimer = window.setTimeout(() => void searchPlans(), 300); }
async function choosePlan(value: string) { await router.push({ path: "/remediations/execute", query: { plan: value } }); }
async function chooseRevision(event: Event) { await router.push({ path: "/remediations/execute", query: { plan: planId.value, revision: (event.target as HTMLSelectElement).value } }); }
function guidedSources(stepId: string, source: RemediationInputSource): ArgumentSource[] {
  const step = draft.value?.steps.find(s => s.step_id === stepId), ref = step?.remediation.task_ref;
  if (!ref || !source.can_apply) return [];
  return Object.entries(source.candidate_ids || {}).filter(([key]) =>
    step?.remediation.arguments[key] === source.arguments[key]).map(([key, candidate_id]) => ({
      step_id: stepId, task_ref: ref, kind: "remediation", check_index: null, path: [key], candidate_id,
      scope: source.kind === "saved" ? "rca" : "plan", source_id: source.id, source_path: [key],
      label: source.label, revision: detail.value?.revisions.find(r => r.id === source.origin_revision_id)?.number ?? null,
      observed_at: source.observed_at, run_id: source.run_id, target: source.context || ""
    }));
}
const stepSummary = computed(() => {
  const current = step.value;
  if (!current) return { needed: 0, bound: 0, canFill: false };
  const ref = current.remediation.task_ref;
  const schema = taskContracts.value[ref || ""]?.binding.schema ||
    preparation.value?.actions.find(x => x.step_id === current.step_id && x.kind === "remediation" && x.task_ref === ref)?.schema;
  const fields = schema?.properties as Record<string, { type: string }> | undefined;
  const needed = ((schema?.required || []) as string[]).filter(key => key !== "dry_run" &&
    (current.remediation.arguments[key] === undefined || current.remediation.arguments[key] === "")).length;
  const bound = [current.rollback, ...current.verification.map(c => c.collector)]
    .reduce((count, action) => count + Object.keys(action?.input_bindings || {}).length, 0);
  return { needed, bound, canFill: !!ref && Object.entries(fields || {}).some(([key, field]) =>
    key !== "dry_run" && !["object", "array"].includes(field.type)) };
});
function beginEdit(add = false, fill = false) {
  if (!draft.value || !editable.value || editing.value) return;
  editError.value = ""; editing.value = snapshot(); openFill.value = fill;
  if (add) {
    const stepId = "step-" + id().slice(0, 10);
    draft.value.steps.push({
      step_id: stepId, title: "", rationale: "", target_description: "", evidence_references: [], depends_on: [],
      remediation: { task_ref: null, arguments: {}, unresolved_inputs: [], input_bindings: {}, missing_task_description: null },
      rollback_requested: false, rollback: null, rollback_unavailable_reason: null,
      verification_requested: false, verification: [], verification_wait_seconds: 0,
      preconditions: [], required_previous_state: []
    });
    selectedStep.value = stepId;
  }
}
function cancelEdit() {
  const before = editing.value;
  if (!before || collectingInputs.value) return;
  draft.value = before.draft; selectedStep.value = before.selected; taskContracts.value = before.taskContracts;
  sources.value = before.sources; appliedInputs.value = before.appliedInputs; inputSources.value = before.inputSources;
  editing.value = null; editError.value = ""; notice.value = "";
}
function finishEdit() {
  const item = step.value;
  if (!item || !editable.value) return;
  if (!item.remediation.task_ref) editError.value = "Choose a remediation task.";
  else if (!item.title.trim() || !item.rationale.trim() || !item.target_description.trim()) editError.value = "Complete the title, target and reason in section 3.";
  else if (!item.evidence_references.length) editError.value = "Select supporting evidence in section 3.";
  else if (item.verification.some(c => !c.predicate || ("path" in c.predicate && !c.predicate.path.trim())))
    editError.value = "Open Verification and choose a recommended check or enter a result path under Advanced settings.";
  else {
    editing.value = null; editError.value = "";
    notice.value = "Step reviewed. Save the draft as a new revision before approval.";
  }
}
function deleteStep(item: RemediationStep) {
  if (!editable.value || editing.value || !draft.value) return;
  const key = item.step_id;
  const links = [...draft.value.steps.filter(s => s.depends_on.includes(key)),
    ...draft.value.alternatives.filter(a => a.replaces_steps.includes(key))];
  if (links.length) {
    error.value = "Remove references to this step first. Referenced by " + links.map(s => s.title).join(", ");
    return;
  }
  if (!window.confirm("Delete “" + item.title + "” from this draft? Saved revisions and execution history will be kept.")) return;
  draft.value.steps = draft.value.steps.filter(s => s.step_id !== key);
  delete inputSources.value[key]; delete appliedInputs.value[key];
  sources.value = sources.value.filter(s => s.step_id !== key);
  selectedStep.value = draft.value.steps[0]?.step_id || "";
  error.value = ""; notice.value = "Step removed from draft. Discard draft changes to restore the saved revision.";
}
function removeCheck(index: number) {
  sources.value = sources.value.flatMap(s => {
    if (s.step_id !== selectedStep.value || s.check_index === null || s.check_index < index) return [s];
    return s.check_index === index ? [] : [{ ...s, check_index: s.check_index - 1 }];
  });
}
function setSources(kind: RemediationTaskKind, index: number | null, values: ArgumentSource[]) {
  const applied = appliedInputs.value[selectedStep.value];
  if (kind === "remediation" && applied && values.some(s => s.source_id !== applied.id && Object.hasOwn(applied.arguments, String(s.path[0])))) {
    delete inputSources.value[selectedStep.value]; delete appliedInputs.value[selectedStep.value];
  }
  sources.value = [...sources.value.filter(s => s.step_id !== selectedStep.value || s.kind !== kind || s.check_index !== index), ...values];
}
function updateStep(value: RemediationStep) {
  if (!draft.value) return;
  const applied = appliedInputs.value[value.step_id];
  const original = draft.value.steps.find(s => s.step_id === value.step_id);
  const changed = original?.remediation.task_ref !== value.remediation.task_ref;
  sources.value = sources.value.filter(s => {
    if (s.step_id !== value.step_id) return true;
    if (changed) return false;
    const action = s.kind === "verification" ? value.verification[s.check_index!]?.collector : value[s.kind];
    const old = s.kind === "verification" ? original?.verification[s.check_index!]?.collector : original?.[s.kind];
    if (action?.task_ref !== s.task_ref) return false;
    if (s.kind === "verification" && original?.verification.length !== value.verification.length) return true;
    const get = (args: unknown) => s.path.reduce<unknown>((node, key) =>
      node && typeof node === "object" ? (node as Record<string, unknown>)[key] : undefined, args);
    return get(action.arguments) !== undefined && get(action.arguments) === get(old?.arguments);
  });
  if (applied && (changed || Object.entries(applied.arguments).some(([key, item]) => value.remediation.arguments[key] !== item))) {
    delete inputSources.value[value.step_id]; delete appliedInputs.value[value.step_id];
    notice.value = "Deployment inputs changed. Review the sources shown on the remaining fields.";
  }
  const index = draft.value.steps.findIndex(item => item.step_id === value.step_id); if (index >= 0) draft.value.steps[index] = value;
}

function applyInputs(stepId: string, source: RemediationInputSource) {
  if (!editable.value || !draft.value || !source.can_apply) return;
  const guide = inputGuide(stepId), index = draft.value.steps.findIndex(item => item.step_id === stepId);
  if (!guide || index < 0) return;
  const next = clone(draft.value.steps[index]!);
  function resolved(action: typeof next.remediation, keys: string[]) {
    action.unresolved_inputs = action.unresolved_inputs.filter(note => !keys.includes(note.replace(/^arguments\./, "")));
  }
  next.remediation.arguments = { ...next.remediation.arguments, ...source.arguments };
  resolved(next.remediation, Object.keys(source.arguments));
  if (next.rollback?.task_ref === guide.rollback_ref) {
    next.rollback.input_bindings ||= {};
    for (const [key, field] of Object.entries(guide.fields)) {
      delete next.rollback.arguments[key];
      next.rollback.input_bindings[key] = { source: "remediation_previous_state", path: field.path };
    }
    resolved(next.rollback, Object.keys(guide.fields));
  }
  for (const check of next.verification) {
    const action = check.collector;
    if (action?.task_ref !== guide.verification_ref) continue;
    action.input_bindings ||= {};
    delete action.arguments.expected_deployment_uid; delete action.arguments.not_before_utc;
    action.input_bindings.expected_deployment_uid = { source: "remediation_previous_state", path: ["uid"] };
    action.input_bindings.not_before_utc = { source: "remediation_completed_at", path: [] };
    resolved(action, ["expected_deployment_uid", "not_before_utc"]);
    check.unresolved_inputs = check.unresolved_inputs.filter(note => !["expected_deployment_uid", "not_before_utc"].includes(note.replace(/^arguments\./, "")));
    const contract = preparation.value?.actions.find(x => x.step_id === stepId && x.kind === "verification" && x.task_ref === action.task_ref);
    const declared = contract?.schema?.properties as Record<string, { default?: unknown }> | undefined;
    const windowSeconds = Number(action.arguments.window_seconds ?? declared?.window_seconds?.default ?? 300);
    if (Number.isInteger(windowSeconds) && windowSeconds >= 60 && windowSeconds <= 900) {
      next.verification_wait_seconds = Math.max(next.verification_wait_seconds || 0, windowSeconds + 30);
    }
  }
  updateStep(next);
  setSources("remediation", null, guidedSources(stepId, source));
  inputSources.value[stepId] = source.id; appliedInputs.value[stepId] = source;
  notice.value = "Target values are in your draft. Supported rollback inputs use captured before-state; verification uses the completion time and a full observation wait. Review the tabs, choose a mode and save a prepared revision.";
}


function applyVerification(stepId: string, criteria: RemediationLabVerificationCriteria) {
  if (!editable.value || !draft.value) return;
  const guide = verificationGuide(stepId), index = draft.value.steps.findIndex(x => x.step_id === stepId);
  if (!guide || index < 0 || !Number.isInteger(criteria.min_successful_requests) || criteria.min_successful_requests < 1
      || !Number.isFinite(criteria.max_failure_percentage) || criteria.max_failure_percentage < 0 || criteria.max_failure_percentage > 100
      || !Number.isInteger(criteria.max_sample_age_seconds) || criteria.max_sample_age_seconds < 1 || criteria.max_sample_age_seconds > 3600) return;
  const next = clone(draft.value.steps[index]!);
  const original = next.verification[guide.check_index];
  if (!original?.collector) return;
  const collector = clone(original.collector);
  collector.input_bindings ||= {};
  collector.input_bindings.expected_deployment_uid = { source: "remediation_previous_state", path: ["uid"] };
  collector.input_bindings.not_before_utc = { source: "remediation_completed_at", path: [] };
  delete collector.input_bindings.window_seconds;
  delete collector.arguments.expected_deployment_uid; delete collector.arguments.not_before_utc;
  collector.arguments.window_seconds = guide.defaults.window_seconds;
  const resolvedKeys = ["expected_deployment_uid", "not_before_utc", "window_seconds"];
  collector.unresolved_inputs = collector.unresolved_inputs.filter(x => !resolvedKeys.includes(x.replace(/^arguments\./, "")));
  const predicate = clone(guide.predicate);
  for (const atom of predicate.all) {
    if (atom.path.endsWith(".estimated_successful_requests")) atom.value = criteria.min_successful_requests;
    if (atom.path.endsWith(".failure_fraction")) atom.value = criteria.max_failure_percentage / 100;
    if (atom.path.endsWith(".sample_age_seconds")) atom.value = criteria.max_sample_age_seconds;
  }
  const replacement = {
    description: "Verify disabled fault configuration, completed rollout and fresh successful traffic in a post-change window using the reviewed lab criteria.",
    collector, predicate,
    unresolved_inputs: [...new Set(original.unresolved_inputs)].filter(x => !resolvedKeys.includes(x.replace(/^arguments\./, "")))
  };
  next.verification[guide.check_index] = replacement;
  next.verification_wait_seconds = Math.max(next.verification_wait_seconds || 0, guide.defaults.window_seconds + 30);
  updateStep(next);
  notice.value = "The reviewed lab verification checks are in your draft. They use one collector observation. Save a new prepared revision and obtain its approval.";
}

async function submitPending() {
  const value = pending.value; if (!value || submitting.value) return;
  submitting.value = true; error.value = ""; notice.value = "";
  try {
    if (value.kind === "execute") {
      const result = await executeRemediation(value.plan, value.revision, value.body);
      pending.value = null; notice.value = "Execution accepted. Follow the saved task results below.";
      await router.replace({ path: "/remediations/execute", query: { plan: result.plan_id, revision: result.revision_id, execution: result.id } });
      if (detail.value?.revision.id === result.revision_id) await readExecution(result.id, 0);
    } else if (value.kind === "approval") {
      const result = await decideRemediationApproval(value.plan, value.revision, value.body, value.revoke);
      detail.value = result; pending.value = null; approvalComment.value = ""; notice.value = value.revoke ? "Approval revoked. Further task claims require approval." : "This exact prepared revision is approved.";
    } else {
      const result = await reviseRemediation(value.plan, value.body);
      pending.value = null; baseline.value = ""; notice.value = "Prepared revision saved. Review its validation result, then request approval.";
      await router.replace({ path: "/remediations/execute", query: { plan: result.id, revision: result.revision.id } });
      if (detail.value?.revision.id !== result.revision.id) await load();
    }
  } catch (e) {
    error.value = message(e);
    // An uncertain response keeps the exact ID and payload for an explicit retry.
    if (e instanceof ApiError && e.status >= 400 && e.status < 500 && ![408, 429].includes(e.status)) {
      if (value.kind === "execute") forgetExecution();
      pending.value = null;
      notice.value = "The server rejected the submission. Refresh the saved revision before trying again.";
    } else notice.value = "The response is unconfirmed. Retry the same submission below; no automatic submission will run.";
  } finally { submitting.value = false; }
}
function save() {
  if (!canSave.value || !draft.value || !detail.value || !preparation.value || !mode.value) return;
  if (!form.value?.reportValidity()) return;
  pending.value = { kind: "save", plan: detail.value.id, revision: detail.value.revision.id, body: {
    submission_id: id(), base_revision_id: detail.value.revision.id, instructions: "Reviewed execution inputs and mode.",
    edited_plan: clone(draft.value), preparation: { mode: mode.value,
      argument_sources: sources.value.map(({ step_id, task_ref, kind, check_index, path, candidate_id }) =>
        ({ step_id, task_ref, kind, check_index, path, candidate_id })),
      reviewed_evidence_labels: [...new Set(draft.value.steps.flatMap(s => s.evidence_references))],
      input_sources: clone(inputSources.value), task_selections: clone(selectedContracts.value), source_review: sourceAccepted.value ? {
      expected_basis_sha256: preparation.value.source_review.basis_sha256, note: sourceNote.value.trim() || undefined
    } : null }
  } };
  void submitPending();
}
function approval(revoke = false) {
  if (!detail.value?.revision.plan_sha256 || dirty.value || pending.value || submitting.value || !prepared.value) return;
  if (revoke ? !detail.value.can_revoke_approval : !canApprove.value) return;
  pending.value = { kind: "approval", plan: detail.value.id, revision: detail.value.revision.id, revoke, body: {
    submission_id: id(), expected_plan_sha256: detail.value.revision.plan_sha256,
    expected_decision_id: detail.value.approval?.decision?.id || null, comment: approvalComment.value
  } }; void submitPending();
}
async function askExecute(operation: "execute" | "verify" | "rollback", key: string | null) {
  if (!executable.value) return;
  command.value = { operation, step: key }; operatorNote.value = ""; confirmations.value = requiredConfirmations.value.map(() => false);
  await nextTick(); dialog.value?.showModal();
}
function confirmExecute() {
  if (!detail.value || !command.value || !executable.value || confirmations.value.some(value => !value)) return;
  const value = command.value;
  pending.value = { kind: "execute", plan: detail.value.id, revision: detail.value.revision.id, body: {
    submission_id: id(), approval_id: detail.value.approval!.decision!.id,
    expected_plan_sha256: detail.value.revision.plan_sha256!, operation: value.operation, step_id: value.step,
    preconditions_confirmed: true, precondition_note: operatorNote.value, confirm_rollback: value.operation === "rollback"
  } };
  rememberExecution(pending.value.body.submission_id);
  dialog.value?.close(); command.value = null; void submitPending();
}
async function stop() {
  if (!execution.value?.can_stop || submitting.value) return;
  if (!window.confirm("Stop after the current task? A running task may finish and its result will be saved.")) return;
  submitting.value = true;
  try { await stopRemediationExecution(execution.value.id); await readExecution(execution.value.id); }
  catch (e) { error.value = message(e); } finally { submitting.value = false; }
}
function discard() { if (dirty.value && window.confirm("Discard unsaved execution inputs?")) void load(); }
function leave() {
  if (collectingInputs.value) { error.value = "Wait for the deployment read to finish before changing revisions."; return false; }
  if (pending.value) { error.value = "Resolve the pending submission using Retry before changing pages. Its exact submission ID prevents duplicate work."; return false; }
  return !dirty.value || window.confirm("Discard unsaved execution inputs?");
}
function beforeUnload(event: BeforeUnloadEvent) { if (dirty.value || pending.value || collectingInputs.value) { event.preventDefault(); event.returnValue = ""; } }
onBeforeRouteLeave(() => leave());
onBeforeRouteUpdate((to, from) => to.query.plan !== from.query.plan || to.query.revision !== from.query.revision ? leave() : true);
watch(() => [planId.value, revisionId.value], () => void load(), { immediate: true });
watch(() => query("execution"), value => { if (value && detail.value && !loading.value) void readExecution(value, 0); });
onMounted(() => { void searchPlans(); window.addEventListener("beforeunload", beforeUnload); });
onBeforeUnmount(() => { ++generation; ++searchGeneration; controller?.abort(); searchController?.abort(); stopPolling(); window.clearTimeout(searchTimer); window.removeEventListener("beforeunload", beforeUnload); });
</script>

<template>
  <section class="view execution-view">
    <header class="view-header"><div><h1>Execute Remediation</h1><p>Prepare exact inputs, obtain approval and follow each deterministic task.</p></div><RouterLink class="btn" to="/remediations">List Remediation</RouterLink></header>
    <details class="card plan-picker" :open="!planId">
      <summary>{{ detail ? 'Change plan · ' + detail.title : 'Choose a remediation plan' }}</summary>
      <label class="field">Search title or owner<input v-model="search" type="search" maxlength="200" placeholder="Find a saved plan…" @input="searchLater" /></label>
      <p v-if="searchError" class="error" role="alert">{{ searchError }}</p><p v-if="searchBusy" class="muted" role="status">Searching plans…</p>
      <div class="plan-options"><button v-for="item in plans" :key="item.id" type="button" class="plan-option" :aria-pressed="planId === item.id" :disabled="!!pending || submitting" @click="choosePlan(item.id)"><strong>{{ item.title }}</strong><span>{{ item.userid }} · Revision {{ item.revision_number }} · {{ item.status.replaceAll('_', ' ') }}</span><small>Updated {{ date(item.updated_at) }}</small></button></div>
      <p v-if="!plans.length && !searchBusy" class="muted">No matching plans.</p><button v-if="morePlans !== null" class="btn" type="button" :disabled="searchBusy" @click="searchPlans(morePlans!)">Load more plans</button>
    </details>
    <p v-if="loading" role="status">Loading the saved revision and execution records…</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p><p v-if="notice" class="notice" role="status">{{ notice }}</p>
    <section v-if="pending" class="card warning"><h2>Submission {{ submitting ? 'in progress' : 'needs confirmation' }}</h2><p>{{ pending.kind }} · Submission ID <code>{{ pending.body.submission_id }}</code></p><p>Retry sends the exact same request. Task execution is never automatically resubmitted by this page.</p><button class="btn" :disabled="submitting" @click="submitPending">Retry same submission</button><button v-if="pending.kind === 'execute'" class="btn" :disabled="refreshing || submitting" @click="readExecution(pending.body.submission_id, 0)">Check saved execution</button></section>
    <section v-if="detail" class="execution-shell">
      <header class="revision-header"><div><h2>{{ detail.title }}</h2><p>Owner: {{ detail.userid }} · {{ detail.revision.status.replaceAll('_', ' ') }}</p><RouterLink :to="{ path: '/remediations/' + detail.id, query: { revision: detail.revision.id } }">Review planning and saved contracts</RouterLink></div><label class="field">Revision<select :value="detail.revision.id" :disabled="loading || submitting || !!pending" @change="chooseRevision"><option v-for="item in detail.revisions" :key="item.id" :value="item.id">Revision {{ item.number }} · {{ item.status.replaceAll('_', ' ') }}</option></select></label></header>
      <ol class="stepper" aria-label="Execution workflow"><li :class="{ current: !prepared || dirty || detail.revision.status !== 'READY_FOR_REVIEW' }">① Prepare</li><li :class="{ current: prepared && !approved && !dirty && detail.revision.status === 'READY_FOR_REVIEW' }">② Approve</li><li :class="{ current: approved && !dirty }">③ Execute</li></ol>
      <p v-if="!savedPlan" class="warning">No validated plan is saved for this revision. Return to planning to review its activity or create a corrected revision.</p>
      <template v-else>
        <p class="summary">{{ savedPlan.summary }}</p>
        <form ref="form" @submit.prevent="save">
          <div class="toolbar">
            <label class="field mode-picker">Execution mode<select v-model="mode" :disabled="!editable"><option disabled value="">Choose mode explicitly…</option><option value="dry_run" :disabled="preparation ? !dryRunAvailable : savedPlan.execution_mode !== 'dry_run'">Dry run — preview only</option><option value="execute">Execute — apply changes</option></select></label>
            <div class="approval-actions">
              <div class="actions">
                <button type="submit" class="btn" aria-describedby="approval-hint" :disabled="!canSave"
                  :class="{ primary: canSave && !needsReview, 'review-next': editable && needsReview && !editing && modeSelected }">
                  Save Prepared Revision
                </button>
                <button type="button" class="btn" :class="{ primary: canApprove }" :disabled="!canApprove"
                  aria-describedby="approval-hint" @click="approval()">Approve Plan</button>
                <button type="button" class="btn" :class="{ primary: !allBlocked }"
                  :disabled="allBlocked" @click="askExecute('execute', null)">Execute All Steps</button>
              </div>
              <div id="approval-hint" role="status" :class="{ ready: canApprove || savedApproved }">
                {{ approvalHint }}
                <button v-if="needsReview && editable && !editing" class="link" type="button" @click="focusReview">
                  Review now
                </button>
                <button v-else-if="remainingEvidenceGaps.length && !editing" class="link" type="button" @click="focusEvidenceGaps">
                  Review evidence gaps
                </button>
              </div>
            </div>
          </div>

          <details ref="readinessPanel" class="readiness" :open="!savedApproved">
            <summary>
              <span class="readiness-heading">Approval Readiness</span>
              <span v-if="savedApproved" class="ready">✓ Approved</span>
              <span v-else class="readiness-progress">
                <progress aria-label="Approval requirements completed" :value="completedChecks" :max="readinessChecks.length"></progress>
                {{ completedChecks }} of {{ readinessChecks.length }} complete
              </span>
            </summary>
            <ul class="readiness-checks">
              <li v-for="item in readinessChecks" :key="item.label" :class="{ ready: item.done }">
                <span aria-hidden="true">{{ item.done ? '✓' : '○' }}</span>
                <span class="sr-only">{{ item.done ? 'Complete' : 'Pending' }}</span>
                {{ item.label }}
              </li>
            </ul>

            <section v-if="limits.length" class="review-required" :class="{ acknowledged: sourceAccepted }">
              <h3>{{ needsReview ? 'Required before approval' : 'Source limitations' }}</h3>
              <ul id="source-limitations">
                <li v-for="limitation in limits" :key="limitation">{{ limitation }}</li>
              </ul>
              <label class="checkbox">
                <input ref="reviewBox" v-model="sourceAccepted" type="checkbox" :disabled="!editable"
                  aria-describedby="source-limitations review-instructions" />
                I have reviewed the source limitations listed above.
              </label>
              <p id="review-instructions">
                <template v-if="needsReview">Check this box and select <strong>Save Prepared Revision</strong> to record your review.</template>
                <template v-else-if="retainedSourceReview">Your saved acknowledgement applies to this RCA source and its current limitations.</template>
                <template v-else>Checked in this draft. Select <strong>Save Prepared Revision</strong> to record your review.</template>
              </p>
              <details v-if="sourceAccepted">
                <summary>Optional review note</summary>
                <label class="field">Additional review note
                  <textarea v-model="sourceNote" maxlength="1500" :disabled="!editable"></textarea>
                </label>
              </details>
            </section>

            <section v-if="evidenceGapRows.length" ref="evidenceGapPanel" tabindex="-1"
              class="evidence-gap-review" :class="{ acknowledged: !remainingEvidenceGaps.length }"
              aria-labelledby="evidence-gap-heading">
              <h3 id="evidence-gap-heading">Evidence gaps · {{ remainingEvidenceGaps.length }} remaining</h3>
              <p>Review the populated values and their sources. Confirm a gap only when you have verified that it is resolved.</p>
              <div class="gap-table-wrap">
                <table class="gap-table">
                  <thead><tr><th scope="col">Missing evidence</th><th scope="col">Related populated values</th><th scope="col">Review</th></tr></thead>
                  <tbody>
                    <tr v-for="row in evidenceGapRows" :key="row.gap" :class="{ 'gap-resolved': row.resolved }">
                      <th scope="row">{{ row.gap }}</th>
                      <td>
                        <div v-for="input in row.matches" :key="input.key" class="gap-input">
                          <strong>{{ input.field }}</strong>
                          <code>{{ input.value }}</code>
                          <small>{{ input.stepTitle }} · {{ input.kind }}</small>
                          <small>{{ input.label }}<template v-if="input.target"> · {{ input.target }}</template></small>
                          <small>{{ input.observedAt ? 'Observed ' + date(input.observedAt) : 'Observation time unavailable' }}</small>
                        </div>
                        <span v-if="!row.matches.length" class="muted">Review the saved evidence or collect the missing details.</span>
                      </td>
                      <td>
                        <label class="checkbox gap-confirm">
                          <input type="checkbox" :checked="row.resolved" :disabled="!editable || !!editing"
                            @change="setGapResolved(row.gap, ($event.target as HTMLInputElement).checked)" />
                          {{ row.resolved ? 'Resolved in draft' : 'Confirm resolved' }}
                        </label>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <details v-if="evidenceInputs.length">
                <summary>Review all evidence-backed arguments ({{ evidenceInputs.length }})</summary>
                <div class="gap-all-inputs">
                  <div v-for="input in evidenceInputs" :key="input.key" class="gap-input">
                    <strong>{{ input.field }}</strong>
                    <code>{{ input.value }}</code>
                    <small>{{ input.stepTitle }} · {{ input.kind }}</small>
                    <small>{{ input.label }}<template v-if="input.target"> · {{ input.target }}</template></small>
                    <small>{{ input.observedAt ? 'Observed ' + date(input.observedAt) : 'Observation time unavailable' }}</small>
                  </div>
                </div>
              </details>
              <p v-if="!remainingEvidenceGaps.length" class="ready" role="status">
                All evidence gaps are marked resolved in this draft. Select <strong>Save Prepared Revision</strong> to validate it.
              </p>
            </section>
            <details v-if="draft" class="gap-advanced">
              <summary>Advanced settings · edit evidence gaps</summary>
              <label class="field">Remaining evidence gaps
                <textarea :value="draft.missing_evidence.join('\n')" :disabled="!editable || !!editing"
                  @input="draft.missing_evidence = ($event.target as HTMLTextAreaElement).value.split('\n').filter(value => value.trim())"></textarea>
              </label>
              <p class="muted">Remove a gap only after reviewing and resolving it. Missing contracts must be fixed through planning.</p>
            </details>

            <section v-if="stepIssues.length || validationWarnings.length || verificationIssues.length" class="validation-issues">
              <h3>Saved revision {{ detail.revision.number }} · Validation issues</h3>
              <p v-if="dirty" class="muted">Saving the draft reruns validation.</p>
              <div v-for="item in stepIssues" :key="item.step_id" class="step-issue">
                <strong>{{ item.title }}</strong>
                <button v-if="(draft || savedPlan).steps.some(s => s.step_id === item.step_id)"
                  type="button" class="link" :disabled="!!editing || collectingInputs"
                  :aria-label="'Go to step ' + item.title" @click="goToStep(item.step_id)">Go to step →</button>
                <ul v-if="item.blockers?.length">
                  <li v-for="issue in item.blockers" :key="issue">{{ issue }}</li>
                </ul>
              </div>
              <ul v-if="verificationIssues.length">
                <li v-for="issue in verificationIssues" :key="issue">{{ issue }}</li>
              </ul>
              <p v-if="verificationIssues.length">Review the affected step under Edit Step → Verification and save a corrected revision.</p>
              <ul v-if="validationWarnings.length">
                <li v-for="issue in validationWarnings" :key="issue">{{ issue }}</li>
              </ul>
            </section>
          </details>
          <p v-if="mode === 'dry_run'" class="mode-hint">Preview only. This mode does not apply changes or establish recovery.</p>
          <p v-else-if="mode === 'execute'" class="warning">Execute applies the approved changes and runs verification only where it is selected.</p>
          <p v-if="preparation && !dryRunAvailable" class="warning">Dry run is unavailable for {{ dryRunUnavailable.join(', ') }}. Apply mode requires an explicit choice.</p>
          <p v-if="dirty" class="warning">Unsaved changes. Save a new prepared revision before approval or execution. The existing revision's approval, if any, still applies only to its saved inputs. <button class="link" type="button" :disabled="!!pending || submitting" @click="discard">Discard draft changes</button></p>
          <p v-if="owner && detail.revisions[0]?.id !== detail.revision.id" class="muted">This is an earlier revision. Open the latest revision to prepare changes. Saved approved revisions retain their own execution scope.</p>
          <p v-if="!owner" class="muted">Only {{ detail.userid }} can prepare inputs or execute this plan. Administrators and Power Users can approve this saved prepared revision.</p>
          <div class="approval-summary"><strong>Approval: {{ detail.approval?.status.replaceAll('_', ' ') || 'NOT APPROVED' }}</strong><span v-if="detail.approval?.decision"> · {{ detail.approval.decision.userid }} · {{ date(detail.approval.decision.created_at) }}</span><details v-if="detail.can_approve || detail.can_revoke_approval"><summary>Approval comment and decisions</summary><label class="field">Comment<input v-model="approvalComment" maxlength="2000" :disabled="submitting || !!pending" /></label><button v-if="detail.can_revoke_approval" class="btn" type="button" :disabled="dirty || submitting || !!pending || !prepared" @click="approval(true)">Revoke approval</button><ul><li v-for="decision in detail.approval?.history || []" :key="decision.id">{{ decision.decision }} · {{ decision.userid }} · {{ date(decision.created_at) }}<p>{{ decision.comment }}</p></li></ul><p v-if="detail.approval?.history_has_more" class="muted">Showing the latest 50 decisions.</p></details></div>
          <div v-if="draft && preparation" class="step-tools">
            <strong>Remediation steps · {{ draft.steps.length }} / {{ preparation.max_steps }}</strong>
            <button class="btn" type="button" :disabled="!editable || !!editing || draft.steps.length >= preparation.max_steps" @click="beginEdit(true)">+ Add Step</button>
          </div>
          <p v-if="draft && !draft.steps.length" class="warning">Add at least one remediation step to save this revision.</p>
          <div class="steps-layout">
            <nav class="steps-nav" aria-label="Plan steps"><button v-for="item in (draft || savedPlan).steps" :key="item.step_id" type="button" :aria-pressed="selectedStep === item.step_id" :disabled="!!editing || collectingInputs" @click="selectedStep = item.step_id"><span>{{ item.step_id }} · {{ item.title || 'New step' }}</span><small>{{ state(item.step_id).replaceAll('_', ' ') || item.readiness?.replaceAll('_', ' ') || 'Review inputs' }}</small></button></nav>
            <section v-if="step" ref="stepPanel" tabindex="-1" class="selected-step" :aria-label="step.title || 'New remediation step'">
              <div class="actions" v-if="draft && preparation && !editing">
                <button class="btn primary" type="button" :disabled="!editable" @click="beginEdit()">Edit Step</button>
                <button v-if="stepSummary.canFill" class="btn review-fill" type="button" :disabled="!editable" @click="beginEdit(false, true)">Review &amp; Fill All</button>
                <button class="btn delete" type="button" :disabled="!editable" @click="deleteStep(step)">Delete Step</button>
              </div>
              <p v-if="draft && !editing && (stepSummary.needed || stepSummary.bound)" class="muted">
                {{ stepSummary.needed }} change inputs needed · {{ stepSummary.bound }} inputs filled at execution
              </p>
              <RemediationExecutionStepEditor :open-fill="openFill" v-if="draft && preparation && editing" :steps="draft.steps" :sources="sources.filter(s => s.step_id === step!.step_id)" :evidence="preparation.evidence_labels"
                @sources="setSources" @remove-check="removeCheck" :key="detail.revision.id + ':' + step.step_id" :model-value="step" :contracts="preparation.actions" :task-contracts="taskContracts" :saved-step="savedPlan.steps.find(item => item.step_id === step!.step_id)" :references="references" :disabled="!editable" :guide="inputGuide(step.step_id)" :verification-guide="verificationGuide(step.step_id)" :plan-id="detail.id" :revision-id="detail.revision.id" :applied-source-id="inputSources[step.step_id]" @update:model-value="updateStep" @apply-inputs="applyInputs(step!.step_id, $event)" @use-verification="applyVerification(step!.step_id, $event)" @inspect-task="rememberTask" @collection-busy="collectingInputs = $event" />
              <RemediationStepCard v-else :step="dirty ? step : savedPlan.steps.find(s => s.step_id === step!.step_id) || step" :sources="sources.filter(s => s.step_id === step!.step_id)" :references="references" :editable="false" />
              <section v-if="editing" class="edit-footer">
                <p v-if="editError" class="warning" role="alert">{{ editError }}</p>
                <div class="actions">
                  <button class="btn" type="button" :disabled="collectingInputs" @click="cancelEdit">Cancel</button>
                  <button class="btn primary" type="button" :disabled="!editable" @click="finishEdit">Apply to draft</button>
                </div>
              </section>
              <div v-if="!editing" class="actions step-controls"><button class="btn primary" type="button" :disabled="blocked(step) || ['APPLIED','VERIFICATION_FAILED','VERIFIED','PREVIEW_COMPLETED'].includes(state(step.step_id))" @click="askExecute('execute', step.step_id)">Execute</button><button class="btn" type="button" :disabled="!retryAllowed" @click="askExecute('verify', step.step_id)">Retry Verification</button><button class="btn" type="button" :disabled="!rollbackAllowed" @click="askExecute('rollback', step.step_id)">Rollback</button></div>
              <p v-if="['APPLIED','VERIFICATION_FAILED','VERIFIED'].includes(state(step.step_id))" class="muted">A successful change receipt is saved. Selected verification can be retried without repeating the change; unselected verification does not establish recovery.</p>
              <p v-if="['UNKNOWN','REJECTED','ROLLED_BACK','PREVIEW_FAILED'].includes(state(step.step_id))" class="warning">This step cannot be replayed. Inspect the saved result and target, then review a new revision where appropriate.</p>
              <p v-if="step.depends_on.some(key => state(key) !== completedState(key))" class="muted">Individual execution waits for successful dependency steps. Execute All Steps follows the reviewed dependency order.</p>
            </section>
          </div>
          <section v-if="owner && preparation" class="source-review">
            <p class="muted">Saved RCA observations are dated. Review current preconditions before applying changes.</p>
          </section>
        </form>
      </template>
      <div v-if="activeRun" class="warning">An execution is already active for this plan. <button class="link" type="button" :disabled="!!pending || submitting || dirty" @click="openExecution(activeRun!)">Open active execution</button></div>
      <p v-if="recoveredSubmission" class="warning">An earlier submission has not been confirmed. Submission ID: <code>{{ recoveredSubmission }}</code>. New execution is blocked while its saved outcome is unconfirmed. <button class="link" type="button" :disabled="refreshing" @click="readExecution(recoveredSubmission, 0)">Check saved execution</button></p>
      <p v-if="uncertainRun" class="warning">An earlier execution has an UNKNOWN outcome. Inspect its saved Task Run IDs and target state. Further execution is blocked.</p>
      <section v-if="recent.length" class="recent"><h3>Saved executions for this plan</h3><div class="run-options"><button v-for="item in recent" :key="item.id" class="btn" type="button" :disabled="!!pending || submitting || dirty" :aria-pressed="execution?.id === item.id" @click="openExecution(item)">{{ item.mode === 'dry_run' ? 'Preview' : item.operation }} · {{ item.status.replaceAll('_', ' ') }} · {{ date(item.created_at) }}<small>Execution {{ item.id }}</small></button></div><button v-if="moreRuns !== null" class="btn" type="button" :disabled="loading || submitting" @click="loadRuns(moreRuns!).catch(e => error = String(e))">Load earlier executions</button></section>
      <RemediationExecutionProgress v-if="execution" :execution="execution" :checked-at="checkedAt" :error="executionError" :busy="refreshing || submitting" @refresh="readExecution(execution.id)" @stop="stop" @page="readExecution(execution.id, $event)" />
      <p v-else-if="executionError" class="warning" role="alert">{{ executionError }}</p>
      <button class="btn refresh-revision" type="button" :disabled="loading || dirty || submitting || !!pending" @click="load">Refresh saved revision</button>
    </section>
    <button v-else-if="planId && !loading" class="btn" type="button" @click="load">Retry loading revision</button>
    <dialog ref="dialog" class="execute-dialog" aria-labelledby="execute-dialog-title" @close="command = null">
      <form @submit.prevent="confirmExecute"><h2 id="execute-dialog-title">{{ command?.operation === 'rollback' ? 'Confirm rollback' : command?.operation === 'verify' ? 'Retry verification' : savedPlan?.execution_mode === 'dry_run' ? 'Confirm dry run' : 'Confirm execution' }}</h2><p>{{ detail?.title }} · Revision {{ detail?.revision.number }} · {{ command?.step || 'All steps in dependency order' }}</p><p class="warning">{{ command?.operation === 'verify' ? 'Only verification collectors will run. The change will not be repeated.' : savedPlan?.execution_mode === 'dry_run' ? 'Preview only — no changes applied.' : 'The reviewed task can change the target. Inspect the scope and preconditions.' }}</p><label v-for="(condition, index) in requiredConfirmations" :key="index" class="checkbox"><input v-model="confirmations[index]" type="checkbox" required /> {{ condition }}</label><label class="field">Operator note (optional)<textarea v-model="operatorNote" maxlength="2000"></textarea></label><p class="muted">Your confirmation is recorded as an acknowledgement, not a verified observation.</p><div class="actions"><button class="btn" type="button" @click="dialog?.close()">Cancel</button><button class="btn primary" type="submit" :disabled="confirmations.some(value => !value)">{{ command?.operation === 'rollback' ? 'Run rollback' : command?.operation === 'verify' ? 'Run verification' : savedPlan?.execution_mode === 'dry_run' ? 'Run preview' : 'Execute approved changes' }}</button></div></form>
    </dialog>
  </section>
</template>

<style scoped>
.execution-view :deep(.btn:is(.refresh-deployment, .review-fill)),
.execution-view :deep(.btn.populate:hover:not(:disabled)) {
  background: #0969da;
  border-color: #58a6ff;
  color: #fff;
}
.execution-view :deep(.btn:is(.refresh-deployment, .review-fill)) {
  font-weight: 700;
}
.execution-view :deep(.btn:is(.refresh-deployment, .review-fill):hover:not(:disabled)) {
  background: #075aba;
}
.execution-view :deep(.btn.populate) {
  background: transparent;
  border-color: #58a6ff;
}
.execution-view :deep(.btn:is(.refresh-deployment, .review-fill, .populate):focus-visible) {
  outline: 3px solid #8acbff;
  outline-offset: 3px;
}
.toolbar .approval-actions{flex:1 1 32rem;min-width:0}
.toolbar .actions{justify-content:flex-end}
.toolbar .mode-picker{align-self:flex-start}
.toolbar .review-next{outline:2px solid #efbf69;outline-offset:2px}
#approval-hint{margin-top:.6rem;color:#ffda97;font-size:.87rem;line-height:1.55;text-align:right}
#approval-hint .link,.step-issue .link{margin-left:.5rem}
.readiness{margin:1rem 0;padding:1rem;background:#142735;border:1px solid #3a566a;border-radius:.65rem}
.readiness>summary{color:#eef7ff;line-height:1.6}
.readiness-heading{font-size:1.05rem;font-weight:650;margin-right:1rem}
.readiness-progress{display:inline-flex;gap:.65rem;align-items:center;color:#c5d6e3;font-size:.88rem;flex-wrap:wrap}
.readiness-progress progress{width:8rem;max-width:100%;height:.65rem;accent-color:#6bd7bb}
.readiness-checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(14rem,100%),1fr));gap:.6rem;list-style:none;padding:0;margin:.95rem 0 .2rem;font-size:.9rem}
.readiness-checks li{display:flex;align-items:baseline;gap:.5rem;color:#ffda97}
.readiness .ready,#approval-hint.ready{color:#91e7d0}
.readiness .sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.review-required,.validation-issues{padding:.9rem 1rem;margin-top:1rem;border-radius:.4rem;line-height:1.5;overflow-wrap:anywhere}
.review-required{border-left:4px solid #efbf69;background:#352e24}
.review-required.acknowledged{border-color:#6bd7bb;background:#123637}
.readiness h3{font-size:1rem;margin:0}
.readiness section ul{margin:.55rem 0;padding-left:1.25rem}
.review-required .checkbox{font-weight:650;cursor:pointer}
.review-required .checkbox input{flex-shrink:0;width:1.1rem;height:1.1rem;margin:.15rem 0 0;accent-color:#6bd7bb}
.review-required p{margin:.35rem 0;font-size:.9rem}
.review-required details{margin-top:.65rem}
.validation-issues{background:#28303a;color:#ffda97}
.evidence-gap-review{margin-top:1rem;padding:.9rem 1rem;background:#26323d;border-left:4px solid #efbf69;border-radius:.4rem;line-height:1.5;overflow-wrap:anywhere;scroll-margin-top:10rem}
.evidence-gap-review.acknowledged{border-color:#6bd7bb;background:#123637}
.evidence-gap-review p{margin:.45rem 0;font-size:.9rem}
.gap-table-wrap{overflow-x:auto;margin:.75rem 0}
.gap-table{width:100%;border-collapse:collapse;text-align:left;font-size:.88rem;min-width:30rem}
.gap-table th,.gap-table td{padding:.65rem;vertical-align:top;border-bottom:1px solid #456072}
.gap-table thead th{color:#c5d6e3;font-weight:650}
.gap-table tbody th{width:31%;font-weight:500}
.gap-table td:last-child{width:13rem}
.gap-resolved th{color:#91e7d0}
.gap-confirm{margin:0;min-width:8rem}
.gap-input{display:grid;gap:.2rem;padding:.55rem 0;min-width:0}
.gap-input:first-child{padding-top:0}
.gap-input+.gap-input{border-top:1px solid #456072}
.gap-input strong{font-size:.88rem}
.gap-input code{white-space:pre-wrap;overflow-wrap:anywhere;color:#b8e8ff}
.gap-input small{display:block;color:#c5d6e3;font-size:.76rem}
.gap-all-inputs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(17rem,100%),1fr));gap:.65rem;margin:.65rem 0}
.gap-all-inputs .gap-input{padding:.65rem;background:#172936;border:1px solid #456072;border-radius:.35rem}
.gap-advanced{margin-top:.8rem}
.evidence-gap-review:focus-visible{outline:2px solid #8fe5ce;outline-offset:4px}
@media(max-width:950px){.evidence-gap-review{scroll-margin-top:1rem}}
@media(max-width:600px){.evidence-gap-review{padding:.7rem}}
.step-issue{margin-top:.65rem}
.selected-step{scroll-margin-top:10rem}
.selected-step:focus-visible{outline:2px solid #8fe5ce;outline-offset:4px}
@media(max-width:950px),(max-height:600px){
  .execution-shell .toolbar{position:static}
  .toolbar .actions{justify-content:flex-start}
  #approval-hint{text-align:left}
  .selected-step{scroll-margin-top:1rem}
}
@media(max-width:600px){
  .toolbar .approval-actions{width:100%}
  .readiness-progress{display:flex;margin-top:.45rem}
  .review-required,.validation-issues,.readiness{padding:.7rem}
}

.step-tools{display:flex;align-items:center;justify-content:space-between;gap:.6rem;flex-wrap:wrap;margin-top:1rem}
.delete{color:#ffc1b8}.edit-footer{position:sticky;bottom:0;padding:.8rem;background:#142c3a;border-top:1px solid #457493;z-index:2}.edit-footer .actions{justify-content:flex-end}

.execution-view{max-width:1450px}.execution-shell{border:2px solid #078ed0;border-radius:.8rem;background:#111e28;padding:1.4rem;display:grid;gap:1.2rem;min-width:0}.view-header,.revision-header{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap}.revision-header h2{margin:0}.revision-header>.field{min-width:240px}.stepper{display:flex;list-style:none;padding:0;gap:.5rem;margin:0}.stepper li{flex:1;padding:.8rem;background:#162c3b;border:1px solid #304b60;border-radius:.4rem;color:#aebbc7}.stepper .current{color:#b8e8ff;background:#164264;border-color:#078ed0}.summary{white-space:pre-wrap;line-height:1.6}.toolbar{position:sticky;top:0;z-index:2;background:#122736;border:1px solid #365267;border-radius:.5rem;padding:.8rem;display:flex;justify-content:space-between;align-items:end;gap:1rem;flex-wrap:wrap}.mode-picker{min-width:250px}.mode-hint,.notice{color:#a7dcff;background:#14324a;padding:.7rem;border-radius:.4rem}.warning{color:#f1ca84;line-height:1.6}.muted{color:#aebbc7;font-size:.85rem;line-height:1.6}.steps-layout{display:grid;grid-template-columns:240px minmax(0,1fr);gap:1.3rem;margin:1.2rem 0}.steps-nav{display:grid;align-content:start;gap:.5rem}.steps-nav button{text-align:left;padding:.8rem;background:#172936;border:1px solid #365267;border-radius:.5rem;color:#e8edf2;cursor:pointer}.steps-nav button[aria-pressed=true]{border-color:#078ed0;background:#173e58}.steps-nav small,.run-options small{display:block;color:#aebbc7;margin-top:.4rem;font-size:.75rem;overflow-wrap:anywhere}.selected-step{min-width:0}.step-controls{padding-top:1rem;border-top:1px solid #365267}.plan-options{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:.6rem;max-height:360px;overflow:auto;margin:.8rem 0}.plan-option{display:grid;gap:.4rem;text-align:left;padding:1rem;background:#162936;color:#e8edf2;border:1px solid #365267;border-radius:.5rem;cursor:pointer}.plan-option[aria-pressed=true]{border-color:#078ed0}.plan-option span,.plan-option small{font-size:.8rem;color:#aebbc7}.approval-summary,.source-review,.recent{border-top:1px solid #365267;padding:1rem 0}.approval-summary{font-size:.85rem;margin-top:.9rem}.run-options{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:.5rem;margin-bottom:.7rem}.run-options button{text-align:left;white-space:normal}.run-options button[aria-pressed=true]{border-color:#078ed0}.link{border:0;background:transparent;padding:0;color:#8bd4fb;font:inherit;text-decoration:underline;cursor:pointer}.checkbox{display:flex;align-items:start;gap:.6rem;margin:.8rem 0}.checkbox input{margin-top:.25rem;accent-color:#078ed0}.field textarea{min-height:80px;resize:vertical;width:100%;box-sizing:border-box;background:#17232d;color:#e8edf2;border:1px solid #51716f;border-radius:.4rem;padding:.65rem;font:inherit}.refresh-revision{justify-self:start}.execute-dialog{max-width:650px;max-height:85vh;overflow:auto;background:#132532;color:#e8edf2;border:2px solid #078ed0;border-radius:.8rem;padding:1.5rem}.execute-dialog::backdrop{background:#000b}.execute-dialog .actions{justify-content:end}code{overflow-wrap:anywhere}summary{cursor:pointer;color:#9bdcff}button:disabled{cursor:not-allowed;opacity:.55}button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,summary:focus-visible{outline:2px solid #8fe5ce;outline-offset:3px}@media(max-width:950px){.steps-layout{grid-template-columns:1fr}.steps-nav{grid-template-columns:repeat(auto-fit,minmax(180px,1fr))}.toolbar{position:static}.execution-shell{padding:.85rem}}@media(max-width:600px){.stepper li{font-size:.8rem;padding:.6rem}.toolbar .actions{width:100%;display:grid}.mode-picker{min-width:0;width:100%}}
</style>
