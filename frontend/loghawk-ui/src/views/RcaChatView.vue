<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useRoute, useRouter, onBeforeRouteUpdate } from "vue-router";
import { ApiError, sendRcaMessage, stopRcaRequest, confirmRcaCollector, retryRcaExplanation, regenerateRcaExplanation, reviewRcaExplanation, getRcaProfiles, getRcaSkills, getRcaProgress, getCurrentUser, listInvestigations, listPromptSets, getPromptSet } from "../services/api";
import RcaLiveProgress from "../components/RcaLiveProgress.vue";
import RcaRawCorrelationValidation from "../components/RcaRawCorrelationValidation.vue";
import type { Investigation, RcaMessage, RcaAnswer, RcaExecutionSummary, RcaRawCorrelationReport, RcaMode, RcaProfile, RcaSkill, PromptSetSummary, RcaPromptSetSelection, RcaLiveProgress as Progress } from "../types/api";
type ChatEntry = RcaMessage & { requestId?: string; execution?: RcaExecutionSummary; explanation?: RcaAnswer["explanation"] };
type SavedRequest = { promptSet?: RcaPromptSetSelection; promptSetSourceRequestId?: string; skillNames?: string[]; rawlogSkillNames?: string[]; id: string; mode: RcaMode; model?: string; reasoningModel?: string; rawlogCorrelationModel?: string; startedAt: string; baseline: string; operationLabel: string; reviewArguments: boolean; redactEvidence: boolean; confirmationId?: string; explanationAttempts?: number; investigationId?: string };
const route = useRoute(), router = useRouter();
const investigationId = computed(() => typeof route.query.investigation === "string" ? route.query.investigation : "");
const directEntry = ref(!investigationId.value);
const chatStarted = ref(false);
const promptSetOptions = ref<PromptSetSummary[]>([]);
const selectedPromptSet = ref<RcaPromptSetSelection | null>(null);
const builtinPromptSet = ref<RcaPromptSetSelection | null>(null);
const requestPromptSet = ref<RcaPromptSetSelection | null>(null);
const promptSetSourceRequestId = ref("");
const promptSetSearch = ref(""); const promptSetError = ref("");
const promptSetOffset = ref(0); const promptSetTotal = ref(0);
const promptSetListBusy = ref(false); const promptSelectionBusy = ref(false);
let promptSetListGeneration = 0; let promptSelectionGeneration = 0;
let promptSetListController: AbortController | undefined;
let promptSelectionController: AbortController | undefined;
const promptSetsLocked = computed(() => !ready.value || chatStarted.value || busy.value || !!pending.value || uncertain.value);
const shownPromptSet = computed(() => requestPromptSet.value ?? selectedPromptSet.value);
const promptChoiceLabel = (item: PromptSetSummary) => item.name + (item.revision?.status === "READY"
  ? ' · Ready · Revision ' + item.revision.number : ' · Earlier Ready revision');
function selectionFromSummary(item: PromptSetSummary | undefined): RcaPromptSetSelection | null {
  if (!item?.revision || item.revision.status !== "READY") return null;
  return { id: item.id, name: item.name, revision_id: item.revision.id,
    revision_number: item.revision.number, content_sha256: item.revision.content_sha256, builtin: item.builtin };
}
function savedPromptSet(value: unknown): RcaPromptSetSelection | null {
  if (!value || typeof value !== "object") return null;
  const item = value as Record<string, unknown>;
  if (typeof item.id !== "string" || typeof item.name !== "string" || typeof item.revision_id !== "string"
      || typeof item.revision_number !== "number" || typeof item.content_sha256 !== "string" || typeof item.builtin !== "boolean") return null;
  return item as unknown as RcaPromptSetSelection;
}
async function loadPromptSetOptions(reset = true) {
  if (promptSetsLocked.value) return;
  if (reset) promptSetOffset.value = 0;
  promptSetListController?.abort(); promptSetListController = new AbortController(); const current = ++promptSetListGeneration;
  promptSetListBusy.value = true; promptSetError.value = "";
  try {
    const value = await listPromptSets(promptSetSearch.value, promptSetOffset.value, promptSetListController.signal);
    if (disposed || current !== promptSetListGeneration) return;
    promptSetOptions.value = value.items.filter(item => !!item.ready_revision_id);
    promptSetTotal.value = value.total;
  } catch (e) { if (!disposed && current === promptSetListGeneration && !(e instanceof DOMException && e.name === "AbortError")) promptSetError.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === promptSetListGeneration) promptSetListBusy.value = false; }
}
function promptSetPage(delta: number) { promptSetOffset.value = Math.max(0, promptSetOffset.value + delta * 24); void loadPromptSetOptions(false); }
async function choosePromptSet(event: Event) {
  if (promptSetsLocked.value) return;
  const id = (event.target as HTMLSelectElement).value;
  const option = promptSetOptions.value.find(item => item.id === id);
  if (!option?.ready_revision_id) return;
  promptSelectionController?.abort(); promptSelectionController = new AbortController(); const current = ++promptSelectionGeneration;
  promptSelectionBusy.value = true; promptSetError.value = "";
  try {
    const value = await getPromptSet(id, option.ready_revision_id, promptSelectionController.signal);
    if (disposed || current !== promptSelectionGeneration || chatStarted.value) return;
    selectedPromptSet.value = selectionFromSummary(value);
  } catch (e) { if (!disposed && current === promptSelectionGeneration && !(e instanceof DOMException && e.name === "AbortError")) promptSetError.value = e instanceof Error ? e.message : String(e); }
  finally {
    if (current === promptSelectionGeneration) {
      promptSelectionBusy.value = false;
      (event.target as HTMLSelectElement).value = selectedPromptSet.value?.id ?? "";
    }
  }
}
function resetPromptSet() {
  promptSelectionController?.abort(); ++promptSelectionGeneration; promptSelectionBusy.value = false;
  requestPromptSet.value = null; promptSetSourceRequestId.value = ""; promptSetSearch.value = "";
  selectedPromptSet.value = builtinPromptSet.value;
}

const availableSkills = ref<RcaSkill[]>([]);
const selectedSkillNames = ref<string[]>([]);
const requestSkillNames = ref<string[]>([]);
const availableRawlogSkills = ref<RcaSkill[]>([]);
const selectedRawlogSkillNames = ref<string[]>([]);
const requestRawlogSkillNames = ref<string[]>([]);
const rawlogSkillSearch = ref("");
const maxRawlogSkills = computed(() => maxSelectedSkills.value);
const filteredRawlogSkills = computed(() => {
  const query = rawlogSkillSearch.value.trim().toLowerCase();
  return availableRawlogSkills.value.filter(skill => !query ||
    (skill.name.replaceAll("-", " ") + " " + skill.description).toLowerCase().includes(query));
});
function toggleRawlogSkill(name: string) {
  if (skillsLocked.value) return;
  if (selectedRawlogSkillNames.value.includes(name)) selectedRawlogSkillNames.value = selectedRawlogSkillNames.value.filter(item => item !== name);
  else if (selectedRawlogSkillNames.value.length < maxRawlogSkills.value && availableRawlogSkills.value.some(skill => skill.name === name)) selectedRawlogSkillNames.value = [...selectedRawlogSkillNames.value, name];
}
function clearRawlogSkills() { if (!skillsLocked.value) selectedRawlogSkillNames.value = []; }

const skillSearch = ref("");
const maxSelectedSkills = ref(3);
const skillsLocked = computed(() => !ready.value || chatStarted.value || busy.value || !!pending.value || uncertain.value);
const filteredSkills = computed(() => {
  const query = skillSearch.value.trim().toLowerCase();
  return availableSkills.value.filter(skill => !query ||
    (skill.name.replaceAll("-", " ") + " " + skill.description).toLowerCase().includes(query));
});
function toggleSkill(name: string) {
  if (skillsLocked.value) return;
  if (selectedSkillNames.value.includes(name)) {
    selectedSkillNames.value = selectedSkillNames.value.filter(item => item !== name);
  } else if (selectedSkillNames.value.length < maxSelectedSkills.value && availableSkills.value.some(skill => skill.name === name)) {
    selectedSkillNames.value = [...selectedSkillNames.value, name];
  }
}
function clearSkills() {
  if (!skillsLocked.value) selectedSkillNames.value = [];
}
const skillLabel = (name: string) => name.split("-").map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
const showInvestigationPicker = computed(() => directEntry.value && !chatStarted.value);
const pickerOpen = ref(false);
const investigationOptions = ref<Investigation[]>([]);
const selectedInvestigation = ref<Investigation | null>(null);
const investigationSearch = ref("");
const investigationListBusy = ref(false);
const investigationListError = ref("");
const investigationListOffset = ref(0);
const investigationListHasMore = ref(false);
let investigationSearchTimer: number | undefined;
let investigationListGeneration = 0;
const messages = ref<ChatEntry[]>([]);
const draft = ref("");
const busy = ref(false), ready = ref(false);
const error = ref("");
const pending = ref<RcaAnswer | null>(null);
const uncertain = ref(false);
const argumentDraft = ref("");
const reviewInputArgs = ref(false);
const redactEvidence = ref(true);
const newChatDialog = ref<HTMLDialogElement | null>(null);
const mode = ref<RcaMode>("balanced");
const defaultMode = ref<RcaMode>("balanced");
const profiles = ref<RcaProfile[]>([]);
const availableModels = ref<string[]>([]);
const defaultModel = ref("");
const selectedModel = ref("");
const requestModel = ref("");
const availableReasoningModels = ref<string[]>([]);
const defaultReasoningModel = ref("");
const selectedReasoningModel = ref("");
const requestReasoningModel = ref("");
const availableRawlogCorrelationModels = ref<string[]>([]);
const defaultRawlogCorrelationModel = ref("");
const selectedRawlogCorrelationModel = ref("");
const requestRawlogCorrelationModel = ref("");
const rawlogCorrelationModels = computed(() => {
  const configured = availableRawlogCorrelationModels.value.length
    ? availableRawlogCorrelationModels.value
    : defaultRawlogCorrelationModel.value ? [defaultRawlogCorrelationModel.value] : [];
  const selected = selectedRawlogCorrelationModel.value;
  return (busy.value || pending.value || uncertain.value) && selected && !configured.includes(selected)
    ? [selected, ...configured] : configured;
});
watch([busy, pending, uncertain, rawlogCorrelationModels], () => {
  if (busy.value || pending.value || uncertain.value) return;
  if (!rawlogCorrelationModels.value.includes(selectedRawlogCorrelationModel.value)) {
    selectedRawlogCorrelationModel.value = defaultRawlogCorrelationModel.value;
  }
});
const retryReasoningModel = ref("");
const retryReasoningModels = computed(() =>
  availableReasoningModels.value.length ? availableReasoningModels.value
    : defaultReasoningModel.value ? [defaultReasoningModel.value] : []);
const selectedProfile = computed(() => profiles.value.find(p => p.mode === mode.value));
const activeId = ref("");
const requestMode = ref<RcaMode>("balanced");
const requestInvestigationId = ref("");
const currentInvestigationId = computed(() => investigationId.value || requestInvestigationId.value);
const progress = ref<Progress | null>(null);
const progressAnchor = ref(-1);
const startedAt = ref("");
const checkedAt = ref<number | null>(null);
const connectionMessage = ref("");
const waitingForAction = ref(false);
const operationLabel = ref("Submitting request");
const finalResponse = ref<{ status: string; receivedAt: number } | null>(null);
const stopping = ref(false);
const canStopRca = computed(() => !!activeId.value && !finalResponse.value &&
  (busy.value || uncertain.value || !!pending.value ||
   ["PROCESSING", "EXPLAINING", "PENDING"].includes(progress.value?.status ?? "")));
const conversation = computed(() => {
  const entries: { message?: ChatEntry; showProgress?: boolean }[] = messages.value.map(message => ({ message }));
  if (activeId.value) entries.splice(progressAnchor.value + 1, 0, { showProgress: true });
  return entries;
});
const assessmentCitations = (references: string[], execution?: RcaExecutionSummary) =>
  references.map(reference => execution?.assessment_citations?.[reference] ?? "Evidence citation unavailable").join("; ");
const rawCoverage = (report: RcaRawCorrelationReport) => {
  const labels: Record<string, string> = {
    selected_records: "Selected records", eligible_records: "Eligible records", examined_records: "Examined records",
    included_records: "Included in model input", omitted_records: "Omitted records",
    invalid_timestamp_records: "Invalid timestamps", timezone_unresolved_records: "Unresolved time zones",
    outside_window_records: "Outside the time window", oversized_records: "Records exceeding the size limit",
  };
  return Object.entries(labels).flatMap(([key, label]) => typeof report.coverage?.[key] === "number"
    ? [{ label, value: report.coverage[key] as number }] : []);
};
let storageKey = "", baseline = "", operation = 0, resolved = false, disposed = false, postInFlight = false;
let confirmationId = "", explanationAttempts: number | undefined;
let timer: number | undefined;
let pollController: AbortController | undefined;
let finalSnapshotController: AbortController | undefined;

function saveActive() {
  if (!storageKey || !activeId.value) return;
  const value: SavedRequest = { id: activeId.value, mode: requestMode.value, model: requestModel.value, reasoningModel: requestReasoningModel.value, startedAt: startedAt.value,
    rawlogCorrelationModel: requestRawlogCorrelationModel.value, skillNames: [...requestSkillNames.value],
    rawlogSkillNames: [...requestRawlogSkillNames.value],
    promptSet: requestPromptSet.value ?? undefined, promptSetSourceRequestId: promptSetSourceRequestId.value || undefined,
    baseline, operationLabel: operationLabel.value, reviewArguments: reviewInputArgs.value, redactEvidence: redactEvidence.value,
    confirmationId, explanationAttempts, investigationId: requestInvestigationId.value };
  try { sessionStorage.setItem(storageKey, JSON.stringify(value)); } catch { /* Polling remains available in this page. */ }
}
function clearSaved() { try { if (storageKey) sessionStorage.removeItem(storageKey); } catch { /* Browser storage may be unavailable. */ } }
function stopPolling() {
  if (timer !== undefined) window.clearTimeout(timer);
  timer = undefined;
  pollController?.abort();
  pollController = undefined;
  finalSnapshotController?.abort();
  finalSnapshotController = undefined;
}
function isCurrent(current: number) { return !disposed && current === operation; }
function resetTracking() {
  stopPolling(); ++operation; resolved = true; clearSaved();
  activeId.value = ""; progress.value = null; checkedAt.value = null; connectionMessage.value = "";
  waitingForAction.value = false; finalResponse.value = null; busy.value = false; uncertain.value = false;
}
function requestNewChat() {
  if (busy.value || pending.value || uncertain.value) return;
  newChatDialog.value?.showModal();
}
function confirmNewChat() {
  if (busy.value || pending.value || uncertain.value) return;
  resetTracking(); messages.value = []; error.value = ""; argumentDraft.value = "";
  directEntry.value = true; chatStarted.value = false; pickerOpen.value = false;
  selectedInvestigation.value = null; investigationSearch.value = "";
  selectedSkillNames.value = []; requestSkillNames.value = []; skillSearch.value = "";
  selectedRawlogSkillNames.value = []; requestRawlogSkillNames.value = []; rawlogSkillSearch.value = "";
  resetPromptSet();
  newChatDialog.value?.close();
  void router.replace({ path: "/rca/chat", query: {} });
  void loadInvestigationOptions(0);
}
onBeforeRouteUpdate((to) => {
  if (busy.value || pending.value || uncertain.value) return false;
  if (chatStarted.value) resetPromptSet();
  resetTracking(); messages.value = []; error.value = ""; argumentDraft.value = "";
  const nextInvestigationId = typeof to.query.investigation === "string"
    ? to.query.investigation : "";
  directEntry.value = !nextInvestigationId;
  chatStarted.value = false;
  selectedInvestigation.value = null;
  investigationSearch.value = "";
  pickerOpen.value = false;
  if (!nextInvestigationId) void loadInvestigationOptions(0);
});

onBeforeUnmount(() => { disposed = true; ++operation; ++investigationListGeneration; if (investigationSearchTimer !== undefined) window.clearTimeout(investigationSearchTimer); stopPolling(); });
const blockedReason = computed(() => {
  if (!ready.value) return "Loading investigation modes and session…";
  if (promptSelectionBusy.value) return "Loading the selected Ready Prompt Set revision…";
  if (!selectedPromptSet.value) return "No Ready Prompt Set is available. Reload the page or choose a Ready set.";
  if (busy.value) return "An investigation is running. Its recorded activity appears above.";
  if (uncertain.value) return "Waiting to reconcile the request with the server. Check RCA History for its recorded state.";
  if (pending.value) return "Choose Confirm & Execute or Cancel before sending another message.";
  if (!draft.value.trim()) return "Type a message to enable Send.";
  return "";
});
function formatInvestigationDate(value: string): string {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}
async function loadInvestigationOptions(offset = 0) {
  const generation = ++investigationListGeneration;
  investigationListBusy.value = true;
  investigationListError.value = "";
  try {
    const page = await listInvestigations(offset, { q: investigationSearch.value.trim() });
    if (disposed || generation !== investigationListGeneration) return;
    if (offset === 0) investigationOptions.value = page;
    else {
      const knownIds = new Set(investigationOptions.value.map(item => item.id));
      investigationOptions.value = [...investigationOptions.value, ...page.filter(item => !knownIds.has(item.id))];
    }
    investigationListOffset.value = offset;
    investigationListHasMore.value = page.length === 50;
  } catch (e) {
    if (!disposed && generation === investigationListGeneration) {
      investigationListError.value = e instanceof Error ? e.message : String(e);
    }
  } finally {
    if (generation === investigationListGeneration) investigationListBusy.value = false;
  }
}
function scheduleInvestigationSearch() {
  if (investigationSearchTimer !== undefined) window.clearTimeout(investigationSearchTimer);
  investigationSearchTimer = window.setTimeout(() => { void loadInvestigationOptions(0); }, 250);
}
function chooseInvestigation(item: Investigation | null) {
  selectedInvestigation.value = item;
  investigationSearch.value = "";
  pickerOpen.value = false;
  void loadInvestigationOptions(0);
}
function loadMoreInvestigations() {
  void loadInvestigationOptions(investigationListOffset.value + 50);
}
function formatEvidence(evidence: string): string {
  try { return JSON.stringify(JSON.parse(evidence), null, 2); } catch { return evidence; }
}
function firstSavedErrorLine(evidence: string | null | undefined): string {
  if (!evidence) return "";
  try {
    const saved = JSON.parse(evidence) as Record<string, unknown>;
    const result = saved.result && typeof saved.result === "object"
      ? saved.result as Record<string, unknown> : saved;
    const diagnostic = [result.stderr, result.error, saved.error]
      .find(value => typeof value === "string" && value.trim());
    return typeof diagnostic === "string"
      ? diagnostic.split(/\r?\n/).find(line => line.trim())?.trim() ?? "" : "";
  } catch { return ""; }
}
function receive(answer: RcaAnswer) {
  pending.value = answer.pending ? answer : null;
  argumentDraft.value = answer.pending ? JSON.stringify(answer.pending.arguments, null, 2) : "";
  if (answer.explanation && answer.request_id) {
    for (const entry of messages.value) {
      if (entry.requestId === answer.request_id && entry.explanation) {
        entry.explanation.can_retry = false; entry.explanation.can_regenerate = false; entry.explanation.can_review = false;
      }
    }
  }
  if (answer.response || answer.execution) messages.value.push({
    role: "assistant", content: answer.response || "", requestId: answer.request_id,
    execution: answer.execution, explanation: answer.explanation,
  });
}
function applySnapshot(value: Progress) {
  progress.value = value; checkedAt.value = Date.now();
  const savedSelection = savedPromptSet(value.settings?.prompt_set);
  if (savedSelection) {
    requestPromptSet.value = savedSelection; selectedPromptSet.value = savedSelection;
    promptSetSourceRequestId.value = savedSelection.source_request_id || value.request_id;
  }
  const savedRawSkills = value.settings?.rawlog_correlation_skill_names;
  requestRawlogSkillNames.value = Array.isArray(savedRawSkills) ? savedRawSkills.filter((name): name is string => typeof name === "string") : [];
  selectedRawlogSkillNames.value = [...requestRawlogSkillNames.value];
  const savedSkills = value.settings?.skill_names;
  requestSkillNames.value = Array.isArray(savedSkills) ? savedSkills.filter((name): name is string => typeof name === "string") : [];
  selectedSkillNames.value = [...requestSkillNames.value];
  const savedMode = value.settings?.mode;
  const savedModel = value.settings?.model;
  if (typeof savedModel === "string" && savedModel) {
    requestModel.value = savedModel;
    if (busy.value || pending.value || uncertain.value) selectedModel.value = savedModel;
  }
  const savedReasoningModel = value.settings?.reasoning_model;
  if (typeof savedReasoningModel === "string" && savedReasoningModel) {
    requestReasoningModel.value = savedReasoningModel;
    if (busy.value || pending.value || uncertain.value) selectedReasoningModel.value = savedReasoningModel;
  }
  const savedRawlogCorrelationModel = value.settings?.rawlog_correlation_model
    ?? value.live_progress?.rawlog_correlation_model ?? value.settings?.reasoning_model;
  if (typeof savedRawlogCorrelationModel === "string" && savedRawlogCorrelationModel) {
    requestRawlogCorrelationModel.value = savedRawlogCorrelationModel;
    if (busy.value || pending.value || uncertain.value) selectedRawlogCorrelationModel.value = savedRawlogCorrelationModel;
  }
  if (savedMode === "quality" || savedMode === "balanced" || savedMode === "performance") {
    requestMode.value = savedMode;
    if (busy.value || pending.value || uncertain.value) mode.value = savedMode;
  }
  requestInvestigationId.value = value.investigation_id || requestInvestigationId.value;
}
async function finishSnapshot(current: number) {
  const requestId = activeId.value;
  const controller = new AbortController();
  finalSnapshotController = controller;
  const timeout = window.setTimeout(() => controller.abort(), 10000);
  try {
    const value = await getRcaProgress(requestId, controller.signal);
    if (!isCurrent(current) || activeId.value !== requestId) return;
    if (value.snapshot_stale || !value.answer) throw new Error("Saved status is still updating.");
    if (!!pending.value !== !!value.answer.pending) {
      pending.value = value.answer.pending ? value.answer : null;
      argumentDraft.value = value.answer.pending ? JSON.stringify(value.answer.pending.arguments, null, 2) : "";
    }
    applySnapshot(value); waitingForAction.value = false; connectionMessage.value = "";
    finalResponse.value = null;
    if (!value.answer.pending) clearSaved();
  } catch (e) {
    if (!isCurrent(current) || activeId.value !== requestId) return;
    if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
      connectionMessage.value = "Timeline refresh requires a valid session. Sign in again to reconnect to this request.";
      return;
    }
    connectionMessage.value = "The response is saved below. Timeline refresh was interrupted; retrying. RCA History has the recorded result.";
    timer = window.setTimeout(() => { void finishSnapshot(current); }, 2000);
  } finally {
    window.clearTimeout(timeout);
    if (finalSnapshotController === controller) finalSnapshotController = undefined;
  }
}
function settle(answer: RcaAnswer, current: number) {
  if (!isCurrent(current) || resolved) return;
  if (answer.duplicate || ["PROCESSING", "EXPLAINING"].includes(answer.status || "")) return;
  resolved = true; stopPolling(); busy.value = false; uncertain.value = false;
  waitingForAction.value = false; baseline = ""; confirmationId = ""; explanationAttempts = undefined;
  connectionMessage.value = ""; error.value = "";
  receive(answer);
  finalResponse.value = answer.pending ? null : { status: answer.status || "COMPLETED", receivedAt: Date.now() };
  if (!answer.request_id) { clearSaved(); activeId.value = ""; progress.value = null; return; }
  waitingForAction.value = true;
  operationLabel.value = answer.pending ? "Awaiting collector confirmation" : "Request finished; refreshing recorded activity";
  saveActive();
  void finishSnapshot(current);
}
async function poll(current: number) {
  if (!isCurrent(current) || resolved) return;
  pollController = new AbortController();
  try {
    const value = await getRcaProgress(activeId.value, pollController.signal);
    if (!isCurrent(current) || resolved) return;
    applySnapshot(value);
    connectionMessage.value = "";
    const oldConfirmation = !!confirmationId && value.answer?.pending?.confirmation_id === confirmationId;
    const oldExplanation = explanationAttempts !== undefined && !!value.answer &&
      ((value.answer.explanation?.attempts ?? 0) <= explanationAttempts || value.answer.explanation?.status === "RUNNING");
    const changed = !value.snapshot_stale && (!baseline || value.revision !== baseline) && !oldConfirmation && !oldExplanation;
    waitingForAction.value = !changed;
    if (changed) {
      busy.value = true; uncertain.value = false;
      if (value.answer) { settle(value.answer, current); return; }
    } else if (!postInFlight && Date.now() - Date.parse(startedAt.value) > 15000) {
      busy.value = false; uncertain.value = true;
      connectionMessage.value = "The server has not recorded this action yet. Continuing to check this request; review RCA History before taking another action.";
    }
  } catch (e) {
    if (!isCurrent(current) || resolved || (e instanceof Error && e.name === "AbortError")) return;
    if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
      busy.value = false; uncertain.value = true;
      connectionMessage.value = "Progress is unavailable for this session. Sign in again to reconnect to this request.";
      return;
    }
    if (e instanceof ApiError && e.status === 404) {
      const stillSubmitting = postInFlight || Date.now() - Date.parse(startedAt.value) < 15000;
      connectionMessage.value = stillSubmitting ? "Submitting request; waiting for the server to record it."
        : "This request is not recorded yet. Continuing to check; its submission outcome is uncertain.";
      if (!stillSubmitting) { busy.value = false; uncertain.value = true; }
    } else {
      connectionMessage.value = "The progress connection was interrupted. Reconnecting to the same request…";
    }
  }
  if (isCurrent(current) && !resolved) timer = window.setTimeout(() => { void poll(current); }, 2000);
}
function beginTracking(id: string, label: string, previousRevision = "", restoredAt?: string) {
  stopPolling(); const current = ++operation;
  if (activeId.value !== id) { progress.value = null; checkedAt.value = null; }
  activeId.value = id; requestMode.value = mode.value; startedAt.value = restoredAt || new Date().toISOString(); baseline = previousRevision;
  operationLabel.value = label; waitingForAction.value = !!previousRevision || !progress.value; finalResponse.value = null;
  resolved = false; busy.value = true; uncertain.value = false; error.value = ""; connectionMessage.value = "";
  saveActive();
  timer = window.setTimeout(() => { void poll(current); }, 0);
  return current;
}
async function stopRca() {
  if (!canStopRca.value || stopping.value) return;
  const id = activeId.value;
  confirmationId = ""; explanationAttempts = undefined;
  const current = beginTracking(id, "Stopping RCA…", progress.value?.revision ?? "");
  stopping.value = true;
  try {
    const answer = await stopRcaRequest(id);
    if (isCurrent(current)) settle(answer, current);
  } catch (e) {
    if (isCurrent(current)) {
      error.value = e instanceof Error ? e.message : "Stop could not be confirmed. Check RCA History; tracking continues.";
      connectionMessage.value = "Stop has not been confirmed. Continuing to check the same request.";
    }
  } finally {
    if (isCurrent(current)) stopping.value = false;
  }
}

async function initialize() {
  ready.value = false; error.value = "";
  try {
    const [available, user, skills, promptSets, rawlogSkills] = await Promise.all([getRcaProfiles(), getCurrentUser(), getRcaSkills(), listPromptSets(), getRcaSkills("raw_log_correlation")]);
    if (disposed) return;
    availableSkills.value = skills.skills;
    availableRawlogSkills.value = rawlogSkills.skills;
    promptSetOptions.value = promptSets.items.filter(item => !!item.ready_revision_id);
    promptSetTotal.value = promptSets.total;
    builtinPromptSet.value = selectionFromSummary(promptSets.items.find(item => item.id === "promptsetbuiltin"));
    selectedPromptSet.value = builtinPromptSet.value;
    profiles.value = available.profiles;
    maxSelectedSkills.value = available.max_selected_skills;
    availableModels.value = available.models || [];
    defaultModel.value = available.default_model || "";
    selectedModel.value = defaultModel.value;
    requestModel.value = defaultModel.value;
    availableReasoningModels.value = available.reasoning_models || [];
    defaultReasoningModel.value = available.default_reasoning_model || "";
    selectedReasoningModel.value = defaultReasoningModel.value;
    requestReasoningModel.value = defaultReasoningModel.value;
    retryReasoningModel.value = defaultReasoningModel.value;
    availableRawlogCorrelationModels.value = available.rawlog_correlation_models || [];
    defaultRawlogCorrelationModel.value = availableRawlogCorrelationModels.value[0]
      || available.default_rawlog_correlation_model || "";
    selectedRawlogCorrelationModel.value = defaultRawlogCorrelationModel.value;
    requestRawlogCorrelationModel.value = defaultRawlogCorrelationModel.value;
    defaultMode.value = available.default_mode;
    mode.value = available.default_mode;
    requestMode.value = available.default_mode;
    storageKey = `loghawk.rca.active.${encodeURIComponent(user.userid)}`;
    let saved: SavedRequest | null = null;
    try { saved = JSON.parse(sessionStorage.getItem(storageKey) || "null") as SavedRequest | null; } catch { clearSaved(); }
    if (saved && /^[a-f0-9]{32}$/i.test(saved.id) && ["quality", "balanced", "performance"].includes(saved.mode)) {
      chatStarted.value = true;
      requestPromptSet.value = savedPromptSet(saved.promptSet);
      if (requestPromptSet.value) selectedPromptSet.value = requestPromptSet.value;
      promptSetSourceRequestId.value = saved.promptSetSourceRequestId || requestPromptSet.value?.source_request_id || "";
      requestSkillNames.value = (saved.skillNames || []).filter(name => typeof name === "string");
      requestRawlogSkillNames.value = (saved.rawlogSkillNames || []).filter(name => typeof name === "string");
      selectedRawlogSkillNames.value = [...requestRawlogSkillNames.value];
      selectedSkillNames.value = [...requestSkillNames.value];
      mode.value = saved.mode;
      if (saved.model) { selectedModel.value = saved.model; requestModel.value = saved.model; }
      if (saved.reasoningModel) { selectedReasoningModel.value = saved.reasoningModel; requestReasoningModel.value = saved.reasoningModel; }
      if (saved.rawlogCorrelationModel) {
        selectedRawlogCorrelationModel.value = saved.rawlogCorrelationModel;
        requestRawlogCorrelationModel.value = saved.rawlogCorrelationModel;
      }
      reviewInputArgs.value = saved.reviewArguments; redactEvidence.value = saved.redactEvidence;
      confirmationId = saved.confirmationId || ""; explanationAttempts = saved.explanationAttempts;
      requestInvestigationId.value = saved.investigationId || "";
      beginTracking(saved.id, saved.operationLabel || "Reconnecting to investigation", saved.baseline || "", saved.startedAt);
    }
    ready.value = true;
  } catch (e) { if (!disposed) error.value = e instanceof Error ? e.message : String(e); }
}
onBeforeUnmount(() => { ++promptSetListGeneration; ++promptSelectionGeneration; promptSetListController?.abort(); promptSelectionController?.abort(); });
onMounted(() => { void initialize(); if (showInvestigationPicker.value) void loadInvestigationOptions(0); });

async function send() {
  if (!ready.value || busy.value || pending.value || uncertain.value || promptSelectionBusy.value || !selectedPromptSet.value || !draft.value.trim()) return;
  const startingChat = !chatStarted.value;
  if (showInvestigationPicker.value) {
    const selectedId = selectedInvestigation.value?.id || "";
    if (selectedId !== investigationId.value) {
      try {
        await router.replace({ path: "/rca/chat", query: selectedId ? { investigation: selectedId } : {} });
      } catch (e) {
        error.value = e instanceof Error ? e.message : String(e);
        return;
      }
      if (selectedId !== investigationId.value) {
        error.value = "Could not set the selected investigation context. Please try again.";
        return;
      }
    }
    chatStarted.value = true;
  }
  if (startingChat) {
    requestSkillNames.value = [...selectedSkillNames.value];
    requestRawlogSkillNames.value = [...selectedRawlogSkillNames.value];
  }
  chatStarted.value = true;
  const submitted = draft.value.trim();
  messages.value.push({ role: "user", content: submitted });
  progressAnchor.value = messages.value.length - 1;
  const history = messages.value.map(({ role, content }) => ({ role, content }));
  draft.value = "";
  const id = crypto.randomUUID().replaceAll("-", "");
  const effectiveInvestigationId = currentInvestigationId.value;
  const sourcePromptRequest = promptSetSourceRequestId.value || undefined;
  if (!sourcePromptRequest) {
    requestPromptSet.value = selectedPromptSet.value;
    promptSetSourceRequestId.value = id;
  }
  confirmationId = ""; explanationAttempts = undefined; requestInvestigationId.value = effectiveInvestigationId;
  requestModel.value = selectedModel.value || defaultModel.value;
  requestReasoningModel.value = selectedReasoningModel.value || defaultReasoningModel.value;
  requestRawlogCorrelationModel.value = selectedRawlogCorrelationModel.value || defaultRawlogCorrelationModel.value;
  const current = beginTracking(id, "Submitting request");
  postInFlight = true;
  try {
    settle(await sendRcaMessage(
      history, reviewInputArgs.value, redactEvidence.value, effectiveInvestigationId,
      mode.value, id, requestModel.value, requestReasoningModel.value,
      requestRawlogCorrelationModel.value || undefined, [...requestSkillNames.value],
      requestPromptSet.value ?? undefined, sourcePromptRequest,
      [...requestRawlogSkillNames.value],
    ), current);
  }
  catch (e) {
    if (!isCurrent(current) || resolved) return;
    if (e instanceof ApiError && e.executionNotStarted) {
      resetTracking(); messages.value.pop(); draft.value = submitted;
      if (!sourcePromptRequest) { chatStarted.value = false; requestPromptSet.value = null; promptSetSourceRequestId.value = ""; }
      error.value = e.message;
    } else {
      error.value = `The submission response could not be received: ${e instanceof Error ? e.message : String(e)}. Checking the saved request for its outcome.`;
    }
  } finally { if (isCurrent(current)) postInFlight = false; }
}
async function beginExisting(id: string, label: string, kind: "confirmation" | "explanation" | "review"): Promise<number | null> {
  busy.value = true; error.value = "";
  try {
    // Capture the previous revision before POST so a poll cannot consume an old completed answer.
    const value = await getRcaProgress(id);
    if (disposed) return null;
    if (value.snapshot_stale) {
      busy.value = false; error.value = "The request status is changing. Wait for its recorded activity to update before trying this action again.";
      return null;
    }
    requestInvestigationId.value = value.investigation_id || "";
    applySnapshot(value);
    if (!value.answer || (kind === "confirmation" &&
        value.answer.pending?.confirmation_id !== pending.value?.pending?.confirmation_id)) {
      confirmationId = ""; explanationAttempts = undefined;
      beginTracking(id, "Reconnecting to the current request state");
      return null;
    }
    confirmationId = kind === "confirmation" ? value.answer?.pending?.confirmation_id || "" : "";
    explanationAttempts = kind === "explanation" ? value.answer?.explanation?.attempts ?? 0 : undefined;
    const firstReply = messages.value.findIndex(message => message.requestId === id);
    progressAnchor.value = firstReply < 0 ? -1 : firstReply - 1;
    return beginTracking(id, label, value.revision);
  } catch (e) {
    if (!disposed) { busy.value = false; error.value = `Could not check the request before submitting: ${e instanceof Error ? e.message : String(e)}`; }
    return null;
  }
}
function rejectedAction(current: number, e: unknown) {
  if (!isCurrent(current) || resolved) return;
  error.value = e instanceof Error ? e.message : String(e);
  if (e instanceof ApiError && (e.status === 422 || e.executionNotStarted)) {
    resolved = true; stopPolling(); busy.value = false; uncertain.value = false; waitingForAction.value = false; baseline = ""; confirmationId = ""; explanationAttempts = undefined;
    if (pending.value) saveActive(); else clearSaved();
  } else {
    error.value += ". Checking the saved request for the action's outcome.";
  }
}
async function reviewExplanation(message: ChatEntry) {
  if (busy.value || pending.value || uncertain.value || !message.requestId || !message.explanation?.can_review) return;
  const current = await beginExisting(message.requestId, "Submitting conclusion review", "review");
  if (current === null) return;
  postInFlight = true;
  try {
    settle(await reviewRcaExplanation(message.requestId, retryReasoningModel.value || defaultReasoningModel.value), current);
  } catch (e) { rejectedAction(current, e); }
  finally { if (isCurrent(current)) postInFlight = false; }
}
async function retryExplanation(message: ChatEntry) {
  if (busy.value || pending.value || uncertain.value || !message.requestId) return;
  const explanation = message.explanation;
  if (!explanation?.can_retry && !explanation?.can_regenerate) return;
  const current = await beginExisting(message.requestId, "Submitting explanation request", "explanation");
  if (current === null) return;
  postInFlight = true;
  try {
    const currentExplanation = progress.value?.answer?.explanation ?? explanation;
    const action = currentExplanation.can_regenerate ? regenerateRcaExplanation : retryRcaExplanation;
    settle(await action(message.requestId, retryReasoningModel.value || defaultReasoningModel.value), current);
  } catch (e) { rejectedAction(current, e); }
  finally { if (isCurrent(current)) postInFlight = false; }
}
async function decide(approved: boolean) {
  const proposal = pending.value;
  if (busy.value || uncertain.value || !proposal?.pending || !proposal.request_id) return;
  error.value = "";
  let argumentsToRun: Record<string, unknown> | undefined;
  if (approved) {
    try {
      const parsed = JSON.parse(argumentDraft.value);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Arguments must be a JSON object.");
      argumentsToRun = parsed;
    } catch (e) { error.value = e instanceof Error ? e.message : String(e); return; }
  }
  const current = await beginExisting(proposal.request_id, approved ? "Submitting collector confirmation" : "Cancelling collector request", "confirmation");
  if (current === null) return;
  postInFlight = true;
  try { settle(await confirmRcaCollector(proposal.request_id, proposal.pending.confirmation_id, approved, argumentsToRun), current); }
  catch (e) { rejectedAction(current, e); }
  finally { if (isCurrent(current)) postInFlight = false; }
}
</script>

<template>
  <section class="rca-chat">
    <h1>AI-Assisted RCA</h1>
    <section v-if="showInvestigationPicker" class="investigation-context-picker" aria-label="Investigation context">
      <label for="investigation-context-trigger">Investigation context</label>
      <button id="investigation-context-trigger" class="context-trigger" type="button"
        :aria-expanded="pickerOpen" aria-controls="investigation-context-options" @click="pickerOpen = !pickerOpen">
        <span class="context-choice">{{ selectedInvestigation?.problem || "General RCA chat" }}</span>
        <span v-if="selectedInvestigation" class="context-status" :class="{ open: selectedInvestigation.status === 'OPEN' }">
          {{ selectedInvestigation.status }}
        </span>
        <span class="context-chevron" aria-hidden="true">{{ pickerOpen ? "▴" : "▾" }}</span>
      </button>
      <p class="context-help">Choose an investigation before your first message. Once the chat starts, its context stays fixed until you start a New Chat.</p>
      <div v-if="pickerOpen" id="investigation-context-options" class="context-menu">
        <label class="context-search">Search by problem or owner
          <input v-model="investigationSearch" type="search" placeholder="Search investigations…" @input="scheduleInvestigationSearch" />
        </label>
        <div class="context-option-list" role="list">
          <button class="context-option" type="button" :aria-pressed="!selectedInvestigation"
            @click="chooseInvestigation(null)">
            <span><strong>General RCA chat</strong><small>No investigation context</small></span>
            <span v-if="!selectedInvestigation" aria-hidden="true">Selected</span>
          </button>
          <button v-for="item in investigationOptions" :key="item.id" class="context-option" type="button"
            :aria-pressed="selectedInvestigation?.id === item.id" @click="chooseInvestigation(item)">
            <span><strong>{{ item.problem }}</strong><small>Updated {{ formatInvestigationDate(item.updated_at) }}</small></span>
            <span class="context-status" :class="{ open: item.status === 'OPEN' }">{{ item.status }}</span>
          </button>
        </div>
        <p v-if="investigationListBusy" role="status" class="context-message">Searching investigations…</p>
        <p v-else-if="investigationListError" role="alert" class="context-message">{{ investigationListError }}</p>
        <p v-else-if="!investigationOptions.length" class="context-message">No matching investigations. Try another search or choose General RCA chat.</p>
        <button v-if="investigationListHasMore" class="context-load-more" type="button"
          :disabled="investigationListBusy" @click="loadMoreInvestigations">Load more investigations</button>
      </div>
      <RouterLink v-if="selectedInvestigation" class="context-detail-link"
        :to="'/rca/investigations/' + selectedInvestigation.id" target="_blank" rel="noopener">
        View investigation details ↗
      </RouterLink>
    </section>
    <p v-else-if="currentInvestigationId">Investigation:
      <RouterLink :to="'/rca/investigations/' + currentInvestigationId">{{ currentInvestigationId }}</RouterLink>.
      Each request captures its current incident and evidence selection.
      <span v-if="directEntry && chatStarted"> This chat is fixed to this investigation; use New Chat to choose another context.</span>
    </p>
    <p v-else-if="directEntry && chatStarted">General RCA chat · This chat has no investigation context. Use New Chat to select one.</p>
    <button class="btn" :disabled="busy || !!pending || uncertain" @click="requestNewChat">
      New Chat
    </button>
    <dialog ref="newChatDialog" class="new-chat-dialog" aria-labelledby="new-chat-title">
      <h2 id="new-chat-title">Start a new chat?</h2>
      <p>Clear the current conversation and RCA output?
         Saved history, audit records, and execution evidence will remain available.</p>
      <div class="dialog-actions">
        <button class="btn primary" @click="confirmNewChat">Yes</button>
        <button class="btn" autofocus @click="newChatDialog?.close()">No</button>
      </div>
    </dialog>
    <fieldset class="investigation-modes" :disabled="!ready || busy || !!pending || uncertain">
      <legend>Investigation mode</legend>
      <div class="mode-options">
        <label v-for="profile in profiles" :key="profile.mode" :class="{ selected: mode === profile.mode }">
          <input type="radio" name="rca-mode" :value="profile.mode" v-model="mode" />
          {{ profile.label }}<span v-if="profile.mode === defaultMode"> · default</span>
        </label>
      </div>
      <template v-if="selectedProfile">
        <p>{{ selectedProfile.description }}</p>
        <p class="mode-limits">Effective maximums: {{ selectedProfile.limits.MAX_MODEL_TURNS }} model turns ·
          {{ selectedProfile.limits.MAX_DISCOVERY_CALLS }} discovery requests ·
          {{ selectedProfile.limits.MAX_EXECUTION_REQUESTS }} execution requests ·
          {{ selectedProfile.limits.MAX_RAG_SEARCHES }} RAG searches<template v-if="currentInvestigationId && selectedProfile.limits.MAX_RAW_CORRELATION_CALLS != null"> ·
          {{ selectedProfile.limits.MAX_RAW_CORRELATION_CALLS }} raw-log correlations</template></p>
        <p v-if="selectedProfile.limited_by_configuration">Administrator limits reduce this mode's preset.</p>
        <p v-if="!investigationId">RAG searches are available when this chat is linked to an investigation.</p>
      </template>
      <p v-else>Loading server limits…</p>
    </fieldset>
    <button v-if="!ready && error" @click="initialize">Reload investigation modes</button>
    <section class="prompt-set-selector" aria-labelledby="rca-prompt-set-title">
      <label id="rca-prompt-set-title" for="rca-prompt-set">Prompt Set</label>
      <div class="prompt-set-controls">
        <select id="rca-prompt-set" :value="selectedPromptSet?.id ?? ''" :disabled="promptSetsLocked || promptSelectionBusy" @change="choosePromptSet">
          <option v-if="selectedPromptSet && (promptSetsLocked || !promptSetOptions.some(item => item.id === selectedPromptSet?.id))" :value="selectedPromptSet.id">{{ selectedPromptSet.name }} · Ready · Revision {{ selectedPromptSet.revision_number }}</option>
          <template v-if="!promptSetsLocked"><option v-for="item in promptSetOptions" :key="item.id" :value="item.id">{{ promptChoiceLabel(item) }}</option></template>
        </select>
        <RouterLink v-if="shownPromptSet" :to="{ path: '/prompt-sets/' + shownPromptSet.id, query: { revision: shownPromptSet.revision_id } }">View Prompt Set</RouterLink>
      </div>
      <p v-if="shownPromptSet" class="prompt-set-revision">{{ shownPromptSet.name }} · Ready revision {{ shownPromptSet.revision_number }}</p>
      <p v-if="promptSelectionBusy" role="status">Loading Ready revision…</p>
      <p v-else-if="chatStarted && requestPromptSet">This chat uses saved revision {{ requestPromptSet.revision_number }}. Use New Chat to change the Prompt Set.</p>
      <p v-else-if="chatStarted">This older request has no complete Prompt Set snapshot. Its existing saved prompts remain in use; a new message captures the default set.</p>
      <p v-else>Instructions for investigation, evidence analysis and explanations. Selection stays fixed after your first message.</p>
      <p v-if="promptSetError" class="error" role="alert">{{ promptSetError }}</p>
      <details v-if="!chatStarted"><summary>Find more Prompt Sets</summary><form class="actions" @submit.prevent="loadPromptSetOptions()"><label class="field">Search by name, description or owner<input v-model="promptSetSearch" maxlength="200" :disabled="promptSetsLocked" placeholder="Search Prompt Sets…" /></label><button class="btn" :disabled="promptSetsLocked || promptSetListBusy">Search</button></form><p v-if="promptSetListBusy" role="status">Loading Prompt Sets…</p><p v-else-if="!promptSetOptions.length">No Ready revisions on this results page. Search again or browse another page.</p><div class="actions"><button class="btn" :disabled="promptSetsLocked || promptSetListBusy || !promptSetOffset" @click="promptSetPage(-1)">Previous</button><span>{{ promptSetTotal }} matching sets; only Ready revisions are selectable.</span><button class="btn" :disabled="promptSetsLocked || promptSetListBusy || promptSetOffset + 24 >= promptSetTotal" @click="promptSetPage(1)">Next</button></div></details>
    </section>
    <section
      v-if="availableModels.length || availableReasoningModels.length || rawlogCorrelationModels.length"
      class="model-routing"
      aria-labelledby="model-routing-title">
      <h2 id="model-routing-title">Model routing</h2>
      <div class="model-routing-grid" :class="{ 'with-rawlog-model': rawlogCorrelationModels.length }">
        <div v-if="availableModels.length" class="rca-model-picker">
          <label for="rca-investigation-model">Investigation model</label>
          <select id="rca-investigation-model" v-model="selectedModel" :disabled="!ready || busy || !!pending || uncertain">
            <option v-for="item in availableModels" :key="item" :value="item">{{ item }}</option>
          </select>
          <p>Coordinates tools and RAG searches.</p>
        </div>
        <div v-if="availableReasoningModels.length" class="rca-model-picker">
          <label for="rca-reasoning-model">Reasoning model</label>
          <select id="rca-reasoning-model" v-model="selectedReasoningModel" :disabled="!ready || busy || !!pending || uncertain">
            <option v-for="item in availableReasoningModels" :key="item" :value="item">{{ item }}</option>
          </select>
          <p>Reviews evidence and writes the assessment.</p>
        </div>
        <div v-if="rawlogCorrelationModels.length" class="rca-model-picker">
          <label for="rca-rawlog-correlation-model">Raw-log correlation model</label>
          <select id="rca-rawlog-correlation-model" v-model="selectedRawlogCorrelationModel"
            :disabled="!ready || busy || !!pending || uncertain">
            <option v-for="item in rawlogCorrelationModels" :key="item" :value="item">{{ item }}</option>
          </select>
          <p>Correlates saved raw logs for linked investigations.</p>
        </div>
      </div>
    </section>
    <div class="skill-selectors">
    <section class="skill-selector" aria-labelledby="investigation-skills-title">
      <div class="skill-heading">
        <h2 id="investigation-skills-title">Investigation skills</h2>
        <span aria-live="polite">{{ selectedSkillNames.length }} / {{ maxSelectedSkills }} selected</span>
      </div>
      <div v-if="selectedSkillNames.length" class="skill-chips" aria-label="Selected investigation skills">
        <span v-for="name in selectedSkillNames" :key="name" class="skill-chip">
          {{ skillLabel(name) }}
          <small v-if="!availableSkills.some(skill => skill.name === name)">saved selection</small>
          <button v-if="!chatStarted" type="button" :disabled="skillsLocked" :aria-label="'Remove ' + skillLabel(name)" @click="toggleSkill(name)">×</button>
        </span>
      </div>
      <p v-else class="skill-help">General RCA · No additional skills selected.</p>
      <details v-if="!chatStarted" class="skill-menu">
        <summary>Choose skills…</summary>
        <fieldset :disabled="skillsLocked">
          <legend class="skill-help">Select up to {{ maxSelectedSkills }} skills</legend>
          <label for="rca-skill-search">Search skills</label>
          <input id="rca-skill-search" v-model="skillSearch" type="search" placeholder="Search by skill name or description…" />
          <div class="skill-options">
            <label v-for="skill in filteredSkills" :key="skill.name" class="skill-option">
              <input type="checkbox" :checked="selectedSkillNames.includes(skill.name)"
                :disabled="selectedSkillNames.length >= maxSelectedSkills && !selectedSkillNames.includes(skill.name)"
                @change="toggleSkill(skill.name)" />
              <span><strong>{{ skillLabel(skill.name) }}</strong> · v{{ skill.version }}<small>{{ skill.description }}</small></span>
            </label>
          </div>
          <p v-if="!filteredSkills.length" class="skill-help">No skills match this search.</p>
          <p v-if="selectedSkillNames.length >= maxSelectedSkills" class="skill-help">Selection limit reached. Remove a skill to choose another.</p>
          <button type="button" class="btn" :disabled="!selectedSkillNames.length" @click="clearSkills">Clear selection — use General RCA</button>
        </fieldset>
      </details>
      <p class="skill-help">Selected instructions and evidence share the model's context budget.</p>
      <p v-if="chatStarted" class="skill-help">Use New Chat to change investigation skills.</p>
    </section>
    <section class="skill-selector rawlog-skill-selector" aria-labelledby="rawlog-skills-title">
      <div class="skill-heading">
        <h2 id="rawlog-skills-title">Raw-log correlation skills</h2>
        <span aria-live="polite">{{ selectedRawlogSkillNames.length }} / {{ maxRawlogSkills }} selected</span>
      </div>
      <div v-if="selectedRawlogSkillNames.length" class="skill-chips" aria-label="Selected raw-log correlation skills">
        <span v-for="name in selectedRawlogSkillNames" :key="name" class="skill-chip">
          {{ skillLabel(name) }}
          <small v-if="!availableRawlogSkills.some(skill => skill.name === name)">saved selection</small>
          <button v-if="!chatStarted" type="button" :disabled="skillsLocked" :aria-label="'Remove raw-log skill ' + skillLabel(name)" @click="toggleRawlogSkill(name)">×</button>
        </span>
      </div>
      <p v-else class="skill-help">Standard prompts · No additional skills selected.</p>
      <details v-if="!chatStarted" class="skill-menu">
        <summary>Choose raw-log skills…</summary>
        <fieldset :disabled="skillsLocked">
          <legend class="skill-help">Select up to {{ maxRawlogSkills }} raw-log skills</legend>
          <label for="rca-rawlog-skill-search">Search raw-log skills</label>
          <input id="rca-rawlog-skill-search" v-model="rawlogSkillSearch" type="search" placeholder="Search by skill name or description…" />
          <div class="skill-options">
            <label v-for="skill in filteredRawlogSkills" :key="skill.name" class="skill-option">
              <input type="checkbox" :checked="selectedRawlogSkillNames.includes(skill.name)"
                :disabled="selectedRawlogSkillNames.length >= maxRawlogSkills && !selectedRawlogSkillNames.includes(skill.name)"
                @change="toggleRawlogSkill(skill.name)" />
              <span><strong>{{ skillLabel(skill.name) }}</strong> · v{{ skill.version }}<small>{{ skill.description }}</small></span>
            </label>
          </div>
          <p v-if="!filteredRawlogSkills.length" class="skill-help">No raw-log skills match this search.</p>
          <p v-if="selectedRawlogSkillNames.length >= maxRawlogSkills" class="skill-help">Selection limit reached. Remove a skill to choose another.</p>
          <button type="button" class="btn" :disabled="!selectedRawlogSkillNames.length" @click="clearRawlogSkills">Clear selection — use standard prompts</button>
        </fieldset>
      </details>
      <p class="skill-help">Optional guidance for raw-log correlation and correction only. Used when eligible saved raw-log records are available; selected instructions share the raw-log model's context budget.</p>
      <p v-if="chatStarted" class="skill-help">Use New Chat to change raw-log correlation skills.</p>
    </section>
    </div>
    <label>
      <input type="checkbox" v-model="reviewInputArgs" :disabled="busy || !!pending || uncertain" />
      Review Input Args
    </label>
    <p>Unchecked by default. When checked, review and edit collector arguments before execution.
       When unchecked, auto-approved collectors proceed automatically; their arguments appear with the result.
       AI-assisted collectors still require execution confirmation.</p>
    <label>
      <input type="checkbox" v-model="redactEvidence" :disabled="busy || !!pending || uncertain" />
      Redact sensitive values in collector evidence
    </label>
    <p>Checked by default. Redaction applies to saved collector results, saved arguments, failure diagnostics, rejected tool arguments, and collector evidence sent to the model. If unchecked, these may be retained or sent unredacted. While a collector awaits confirmation, the API temporarily retains its exact arguments for up to 10 minutes so execution can resume; this pending state is not controlled by this checkbox.</p>
    <p>Collector tool calling must be enabled on the API server. Active requests reconnect when you return to this page in the same browser tab.</p>
    <div class="conversation">
      <template v-for="({ message, showProgress }, index) in conversation" :key="index">
      <article v-if="message" class="message">
        <strong>{{ message.role === 'user' ? 'You' : 'LogHawk' }}</strong>
        <section v-if="message.execution" class="execution-summary">
          <strong>Execution status · reported by LogHawk server</strong>
          <p>{{ message.execution.summary }}</p>
          <p>Discovery calls: {{ message.execution.discovery_calls }} · Request: {{ message.execution.request_id }}</p>
          <div v-if="message.execution.loop_progress">
            <strong>{{ message.execution.loop_progress.partial ? "Partial investigation" : "Investigation progress" }}</strong>
            <p>Model turns: {{ message.execution.loop_progress.model_turns }} / {{ message.execution.loop_progress.limits.MAX_MODEL_TURNS }}
              · Discovery requests: {{ message.execution.loop_progress.discovery_calls }} / {{ message.execution.loop_progress.limits.MAX_DISCOVERY_CALLS }}
              · Execution requests: {{ message.execution.loop_progress.execution_requests }} / {{ message.execution.loop_progress.limits.MAX_EXECUTION_REQUESTS }}
              · RAG searches: {{ message.execution.loop_progress.knowledge_searches }}<template v-if="message.execution.loop_progress.limits.MAX_RAG_SEARCHES != null"> / {{ message.execution.loop_progress.limits.MAX_RAG_SEARCHES }}</template>
              <template v-if="message.execution.loop_progress.raw_correlation_calls != null && (currentInvestigationId || message.execution.loop_progress.raw_correlation_calls > 0)"> · Raw-log correlations: {{ message.execution.loop_progress.raw_correlation_calls }}<template v-if="message.execution.loop_progress.limits.MAX_RAW_CORRELATION_CALLS != null"> / {{ message.execution.loop_progress.limits.MAX_RAW_CORRELATION_CALLS }}</template></template></p>
            <p v-if="currentInvestigationId && message.execution.loop_progress.raw_correlation_remaining_seconds != null">Raw-log correlation budget at last update: {{ Math.max(0, Math.floor(message.execution.loop_progress.raw_correlation_remaining_seconds)) }} seconds</p>
            <p v-if="message.execution.loop_progress.stop_reason">{{ message.execution.loop_progress.stop_reason }}</p>
          </div>
          <details v-if="message.execution.assessment">
            <summary>Saved investigation assessment · validated evidence references</summary>
            <p>References are checked against saved evidence. Interpretations still require human judgment.</p>
            <h4>Observations</h4><ul><li v-for="(claim, n) in message.execution.assessment.observations" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
            <h4>Hypotheses</h4><ul><li v-for="(claim, n) in message.execution.assessment.hypotheses" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
            <h4>Contradictions</h4><ul><li v-for="(claim, n) in message.execution.assessment.contradictions" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
            <h4>Missing evidence</h4><ul><li v-for="(item, n) in message.execution.assessment.missing_evidence" :key="n">{{ item }}</li></ul>
            <h4>Conclusion</h4><p>{{ message.execution.assessment.conclusion.text }} <code>{{ assessmentCitations(message.execution.assessment.conclusion.references, message.execution) }}</code></p>
            <h4>Next steps</h4><ul><li v-for="(item, n) in message.execution.assessment.next_steps" :key="n">{{ item }}</li></ul>
          </details>
          <ul v-if="message.execution.events.length">
            <li v-for="(event, eventIndex) in message.execution.events" :key="eventIndex">
              {{ event.tool_type === 'raw_correlation' || event.collector === 'analyze_raw_logs' ? 'Raw-log correlation'
                : event.tool_type === 'skill_activation' ? 'Investigation skill activated' : event.tool_type === 'knowledge_search' ? 'RAG search' : event.collector === 'unknown' ? 'Tool request' : event.collector }}
              <span v-if="event.version"> · Version {{ event.version }}</span> — {{ event.status }}
              <span v-if="event.run_id"> · Run {{ event.run_id }}</span>
              <p v-if="event.status === 'FAILED' && (event.tool_type === 'collector' || !event.tool_type) && firstSavedErrorLine(event.evidence)">Failure: {{ firstSavedErrorLine(event.evidence) }}</p>
              <div v-if="event.reason">{{ event.reason }}</div>
              <details v-if="event.arguments">
                <summary>Input arguments</summary>
                <pre>{{ JSON.stringify(event.arguments, null, 2) }}</pre>
              </details>
              <details v-if="event.raw_correlation" class="raw-correlation-report">
                <summary>Saved raw-log correlation report</summary>
                <p>Uses the saved, redacted request evidence. Findings apply to the recorded coverage below.</p>
                <p v-if="event.raw_correlation.status">Report status: {{ event.raw_correlation.status.replaceAll('_', ' ') }}</p>
                <p v-if="event.raw_correlation.error">{{ event.raw_correlation.error }}</p>
                <p v-if="event.raw_correlation.notice">{{ event.raw_correlation.notice }}</p>
                <RcaRawCorrelationValidation
                  :report="event.raw_correlation"
                  :citation-labels="message.execution.assessment_citations"
                />
                <dl class="raw-coverage"><div v-for="item in rawCoverage(event.raw_correlation)" :key="item.label"><dt>{{ item.label }}</dt><dd>{{ item.value }}</dd></div></dl>
                <p v-if="event.raw_correlation.next_cursor">More selected records remain available for a later correlation call.</p>
                <template v-if="event.raw_correlation.assessment">
                  <h4>Observations</h4><ul><li v-for="(claim, n) in event.raw_correlation.assessment.observations" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
                  <h4>Hypotheses</h4><ul><li v-for="(claim, n) in event.raw_correlation.assessment.hypotheses" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
                  <h4>Contradictions</h4><ul><li v-for="(claim, n) in event.raw_correlation.assessment.contradictions" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references, message.execution) }}</code></li></ul>
                  <h4>Missing evidence</h4><ul><li v-for="(item, n) in event.raw_correlation.assessment.missing_evidence" :key="n">{{ item }}</li></ul>
                  <h4>Conclusion</h4><p>{{ event.raw_correlation.assessment.conclusion.text }} <code>{{ assessmentCitations(event.raw_correlation.assessment.conclusion.references, message.execution) }}</code></p>
                  <h4>Next steps</h4><ul><li v-for="(item, n) in event.raw_correlation.assessment.next_steps" :key="n">{{ item }}</li></ul>
                </template>
                <details v-if="event.raw_correlation.supporting_records?.length"><summary>Supporting raw records · {{ event.raw_correlation.supporting_records.length }}</summary><pre>{{ JSON.stringify(event.raw_correlation.supporting_records, null, 2) }}</pre></details>
                <details v-if="event.raw_correlation.coverage"><summary>Coverage details</summary><pre>{{ JSON.stringify(event.raw_correlation.coverage, null, 2) }}</pre></details>
              </details>
              <details v-if="event.evidence">
                <summary>{{ event.tool_type === "skill_activation" ? "Skill activation · instructions and contracts" : event.tool_type === "knowledge_search" ? "RAG excerpts · background knowledge" : event.tool_type === "assessment" ? "Assessment" : event.tool_type === "raw_correlation" ? "Saved correlation data" : "Collector evidence" }}</summary>
                <p v-if="event.tool_type !== 'raw_correlation' && event.tool_type !== 'skill_activation'">
                  {{ event.tool_type === "knowledge_search" || message.execution.evidence_redaction_enabled
                    ? "Sensitive-value redaction was enabled for this request; output may also be truncated."
                    : "Sensitive-value redaction was disabled for this request; output may also be truncated." }}
                </p>
                <pre>{{ formatEvidence(event.evidence) }}</pre>
              </details>
            </li>
          </ul>
          <p>The assistant's narrative below is not execution confirmation.</p>
        </section>
        <section v-if="message.explanation?.citation_review" class="citation-warning" role="status">
          <strong>Explanation needs citation review</strong>
          <p>This draft is not a validated assessment or remediation basis. Find its saved evidence in RCA History, or regenerate the explanation.</p>
          <ul><li v-for="(warning, index) in message.explanation.citation_review.warnings" :key="index">
            {{ warning.section }} · claim {{ warning.claim_index + 1 }} · {{ warning.label }} — {{ warning.message }}
          </li></ul>
        </section>
        <div class="message-text">{{ message.content }}</div>
        <div v-if="message.explanation?.can_retry || message.explanation?.can_regenerate || message.explanation?.can_review">
          <div class="explanation-actions">
            <button v-if="message.explanation?.can_retry || message.explanation?.can_regenerate" :disabled="busy || !!pending || uncertain" @click="retryExplanation(message)">
              {{ message.explanation?.can_regenerate
                ? "Regenerate AI Explanation" : "Retry AI Explanation" }}
            </button>
            <button v-if="message.explanation?.can_review" :disabled="busy || !!pending || uncertain" @click="reviewExplanation(message)">
              Review conclusion &amp; evidence
            </button>
            <label v-if="retryReasoningModels.length" class="explanation-model-control" :for="'retry-reasoning-model-' + message.requestId">
              Reasoning model
              <select :id="'retry-reasoning-model-' + message.requestId" v-model="retryReasoningModel" :disabled="busy || !!pending || uncertain">
                <option v-for="item in retryReasoningModels" :key="item" :value="item">{{ item }}</option>
              </select>
            </label>
          </div>
          <p>Uses the selected reasoning model and saved evidence. Generation uses the reasoning timeout; optional review uses its separate review timeout.
            Collectors, RAG searches, and raw-log correlations will not run again; saved correlation reports are reused.</p>
          <p v-if="message.explanation?.review_unavailable_reason">{{ message.explanation.review_unavailable_reason }}</p>
        </div>
      </article>
      <RcaLiveProgress v-if="showProgress" :request-id="activeId" :mode="requestMode" :progress="progress" :investigation-id="requestInvestigationId"
        :started-at="startedAt" :checked-at="checkedAt" :connection-message="connectionMessage"
        :waiting-for-action="waitingForAction" :operation-label="operationLabel" :final-response="finalResponse">
        <template #actions>
          <button v-if="canStopRca || stopping" class="btn" :disabled="stopping" @click="stopRca">
            {{ stopping ? "Stopping RCA…" : "Stop RCA" }}
          </button>
        </template>
        <section v-if="pending?.pending" class="confirmation">
          <h2>{{ pending.pending.review_arguments === false
            ? "Confirm collector execution" : "Review input arguments" }}</h2>
          <p>{{ pending.pending.collector }} · Version {{ pending.pending.version }}</p>
          <p v-if="pending.pending.review_arguments !== false">This reviews input arguments only. Collector code approval and enabled status are unchanged.</p>
          <p v-else>The AI-assisted execution policy requires confirmation. Input arguments are read-only.</p>
          <label for="collector-argument-review">Arguments (JSON)</label>
          <textarea id="collector-argument-review" v-model="argumentDraft" rows="8" :disabled="busy || uncertain" :readonly="pending.pending.review_arguments === false" spellcheck="false" />
          <p v-if="pending.pending.review_arguments !== false">Leave masked values unchanged to retain them. Replace them with actual input if editing them.</p>
          <button :disabled="busy || uncertain" @click="decide(true)">Confirm &amp; Execute</button>
          <button :disabled="busy || uncertain" @click="decide(false)">Cancel</button>
        </section>
      </RcaLiveProgress>
      </template>
    </div>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-if="uncertain">The request outcome is uncertain. Progress checks continue for the same request.
      <RouterLink :to="`/rca/history/${activeId}`">Review its saved history</RouterLink>.</p>

    <form @submit.prevent="send">
      <label for="rca-message">Message</label>
      <textarea id="rca-message" v-model="draft" rows="4" :disabled="!ready || busy || !!pending || uncertain"
        placeholder="Help me investigate Kubernetes pod health…" />
      <button type="submit" :disabled="!ready || busy || !!pending || uncertain || promptSelectionBusy || !selectedPromptSet || !draft.trim()" aria-describedby="rca-send-status">Send</button>
      <p id="rca-send-status" role="status">{{ blockedReason }}</p>
    </form>
  </section>
</template>

<style scoped>
.citation-warning { border-left: 4px solid #d7a64b; padding: .75rem; margin: 1rem 0; background: #332c1b; }
.rca-chat { max-width: 1000px; }
.new-chat-dialog { width: min(32rem, calc(100vw - 2rem)); max-width: calc(100vw - 2rem); padding: 1.25rem; color: #e8edf2; background: #131f28; border: 1px solid #51716f; border-radius: .75rem; box-shadow: 0 18px 48px #000a; }
.new-chat-dialog::backdrop { background: rgb(3 9 14 / 72%); backdrop-filter: blur(2px); }
.new-chat-dialog h2 { margin: 0 0 .75rem; }
.new-chat-dialog p { margin: .4rem 0 1.2rem; color: #c5d1d9; line-height: 1.5; }
.dialog-actions { display: flex; justify-content: flex-end; gap: .6rem; }
.investigation-context-picker { position: relative; max-width: 680px; margin: .75rem 0; }
.investigation-context-picker > label, .context-search { display: block; font-weight: 700; margin-bottom: .35rem; }
.context-trigger { display: flex; align-items: center; gap: .65rem; width: 100%; text-align: left; padding: .7rem .85rem; border: 1px solid #51716f; border-radius: .5rem; color: #e8edf2; background: #17232d; }
.context-choice { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.context-chevron { color: #8fe5ce; }
.context-help, .context-option small, .context-message { color: #aebbc7; font-size: .9rem; }
.context-menu { position: relative; z-index: 2; margin-top: .35rem; padding: .75rem; border: 1px solid #51716f; border-radius: .5rem; background: #101a22; box-shadow: 0 8px 24px #0008; }
.context-search input { display: block; width: 100%; box-sizing: border-box; margin-top: .35rem; padding: .6rem; color: #e8edf2; background: #17232d; border: 1px solid #344553; border-radius: .4rem; font: inherit; }
.context-option-list { display: grid; gap: .35rem; max-height: 18rem; overflow-y: auto; margin-top: .65rem; }
.context-option { display: flex; align-items: center; justify-content: space-between; gap: .75rem; width: 100%; padding: .65rem; text-align: left; color: #e8edf2; background: #17232d; border: 1px solid #344553; border-radius: .4rem; }
.context-option:hover, .context-option[aria-pressed="true"] { border-color: #8fe5ce; background: #203d3b; }
.context-option strong, .context-option small { display: block; }
.context-status { flex: 0 0 auto; padding: .15rem .4rem; border-radius: 1rem; color: #d3dce5; background: #334451; font-size: .75rem; }
.context-status.open { color: #8fe5ce; background: #203d3b; }
.context-load-more { margin-top: .65rem; }
.context-detail-link { display: inline-block; margin-top: .45rem; }
.message, .confirmation { margin: 1rem 0; padding: 1rem; border: 1px solid #b8c3d1; border-radius: 8px; }
.model-routing { max-width: 900px; margin: 1rem 0; padding: .75rem; border: 1px solid #344553; border-radius: .65rem; background: #111c26; }
.model-routing > h2 { margin: 0 0 .75rem; font-size: 1rem; }
.model-routing-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; }
.model-routing-grid.with-rawlog-model { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.skill-selector { max-width: 42rem; margin: 1rem 0; }
.skill-heading { display: flex; align-items: center; justify-content: space-between; gap: .75rem; }
.skill-heading h2 { font-size: 1rem; margin: 0; }
.skill-heading > span, .skill-help { color: #aebbc7; font-size: .85rem; }
.skill-chips { display: flex; flex-wrap: wrap; gap: .5rem; margin: .6rem 0; }
.skill-chip { display: inline-flex; align-items: center; gap: .4rem; padding: .35rem .65rem; border: 1px solid #51716f; border-radius: 1rem; background: #203d3b; color: #e8edf2; font-size: .9rem; }
.skill-chip button { padding: 0 .25rem; margin: 0; border: 0; background: transparent; color: #8fe5ce; font: inherit; cursor: pointer; }
.skill-chip button:focus-visible { outline: 2px solid #8fe5ce; }
.skill-menu { padding: .65rem .8rem; border: 1px solid #51716f; border-radius: .5rem; background: #111c26; }
.skill-menu summary { cursor: pointer; font-size: .9rem; }
.skill-menu fieldset { min-width: 0; border: 0; padding: .75rem 0 0; margin: .5rem 0 0; }
.skill-menu label { font-size: .9rem; }
.skill-menu input[type="search"] { width: 100%; box-sizing: border-box; margin: .4rem 0; padding: .6rem; color: #e8edf2; background: #17232d; border: 1px solid #344553; border-radius: .4rem; font: inherit; }
.skill-options { display: grid; gap: .4rem; max-height: 18rem; overflow-y: auto; margin: .4rem 0 .75rem; }
.skill-options .skill-option { display: flex; align-items: flex-start; gap: .6rem; padding: .65rem; border: 1px solid #344553; border-radius: .4rem; background: #17232d; }
.skill-option input { margin-top: .2rem; accent-color: #6dd3bb; }
.skill-option small { display: block; margin-top: .3rem; color: #aebbc7; line-height: 1.4; }
.skill-chip button:disabled { cursor: default; opacity: .5; }
.rca-model-picker { min-width: 0; margin: 0; }
.rca-model-picker label { display: block; margin-bottom: .35rem; font-size: .9rem; font-weight: 700; }
.rca-model-picker select { width: 100%; min-width: 0; box-sizing: border-box; padding: .5rem .65rem; color: #e8edf2; background: #17232d; border: 1px solid #51716f; border-radius: .5rem; font: inherit; font-size: .9rem; }
.rca-model-picker p { margin: .4rem 0 0; color: #aebbc7; font-size: .85rem; }
@media (max-width: 640px) {
  .model-routing-grid, .model-routing-grid.with-rawlog-model { grid-template-columns: 1fr; }
}
.investigation-modes { margin: 1rem 0; border: 1px solid #a9c9c5; border-radius: .65rem; padding: 1rem; }
.investigation-modes legend { font-weight: 700; }
.mode-options { display: flex; gap: .6rem; flex-wrap: wrap; }
.mode-options label { border: 1px solid #a9c9c5; border-radius: .4rem; padding: .6rem .8rem; cursor: pointer; }
.mode-options label.selected { border-color: #0f766e; outline: 1px solid #0f766e; }
.mode-options input { accent-color: #0f766e; }
.mode-limits { font-size: .9rem; }
.execution-summary { padding: .75rem; margin: .5rem 0; border-left: 4px solid #3684bd; overflow-wrap: anywhere; }
.raw-correlation-report { margin: .75rem 0; }
.raw-coverage { display: flex; flex-wrap: wrap; gap: .6rem 1.25rem; }
.raw-coverage dt { font-size: .85rem; } .raw-coverage dd { margin: .25rem 0 0; font-weight: 700; }
.message-text { white-space: pre-wrap; overflow-wrap: anywhere; margin-top: .5rem; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
label, textarea { display: block; }
textarea { width: 100%; box-sizing: border-box; margin: .5rem 0; }
 .explanation-actions { display: flex; align-items: end; flex-wrap: wrap; gap: .75rem; margin-top: .75rem; }
.explanation-model-control { display: grid; gap: .3rem; min-width: min(16rem, 100%); font-weight: 700; }
.explanation-model-control select { min-width: 16rem; max-width: 100%; padding: .55rem .7rem; color: #e8edf2; background: #17232d; border: 1px solid #51716f; border-radius: .45rem; font: inherit; }
button { margin-right: .5rem; }
</style>

<style scoped>
.prompt-set-selector{max-width:100%;padding:1rem;border:1px solid #405e68;border-radius:.65rem;background:#131f28}.prompt-set-selector>label{display:block;font-weight:700;margin-bottom:.5rem}.prompt-set-controls{display:flex;align-items:center;flex-wrap:wrap;gap:.8rem}.prompt-set-controls select{width:min(100%,34rem);min-width:0;padding:.65rem;color:#e8edf2;background:#17232d;border:1px solid #577d86;border-radius:.4rem}.prompt-set-selector p{font-size:.85rem;color:#aebbc7;line-height:1.5}.prompt-set-selector p.error{color:#ff9f9f}.prompt-set-selector summary{cursor:pointer;font-size:.85rem;color:#8fe5ce}.prompt-set-selector form,.prompt-set-selector details .actions{margin-top:.75rem}.prompt-set-selector select:focus-visible{outline:2px solid #6bd7bb;outline-offset:2px}
</style>

<style scoped>
.skill-selectors{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;max-width:900px;margin:1rem 0;align-items:start}.skill-selectors>.skill-selector{min-width:0;max-width:100%;margin:0}.skill-selectors .skill-heading{flex-wrap:wrap;gap:.4rem}.skill-selectors .skill-menu input[type=search]{min-width:0;max-width:100%}.skill-selectors .skill-chip{max-width:100%;overflow-wrap:anywhere}.skill-selectors .skill-option span{min-width:0;overflow-wrap:anywhere}@media(max-width:1100px){.skill-selectors{grid-template-columns:1fr}}
</style>
