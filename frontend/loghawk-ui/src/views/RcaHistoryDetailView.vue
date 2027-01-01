<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { useRoute } from "vue-router";
import RcaRawCorrelationValidation from "../components/RcaRawCorrelationValidation.vue";
import { getRcaHistoryDetail, getRcaProfiles, retryRcaExplanation, regenerateRcaExplanation, reviewRcaExplanation } from "../services/api";
import { evidenceReadSummary, evidenceToolLabel, groupRawCorrelationInvocations, isRawCorrelationEvent, currentCheckPresentation } from "../utils/rcaTimeline";
import type { RcaInvocation, RcaHistoryEvent, RcaHistoryDetail, RcaLimits, RcaRawCorrelationReport } from "../types/api";
const route = useRoute();
const record = ref<RcaHistoryDetail | null>(null);
const busy = ref(false), error = ref(""), notice = ref("");
const explaining = ref(false);
const reviewing = ref(false);
const reasoningModels = ref<string[]>([]);
const defaultReasoningModel = ref("");
const retryReasoningModel = ref("");
const retryReasoningChoices = computed(() =>
  reasoningModels.value.length ? reasoningModels.value
    : defaultReasoningModel.value ? [defaultReasoningModel.value] : []);
const tabs = ["Overview", "Evidence & Inputs", "AI Explanations", "Timeline", "LLM Usage"];
const tab = ref("Overview");
const evidenceSearch = ref("");
const selectedEvidenceReference = ref("");
const objectValue = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
const objectRows = (value: unknown): Record<string, unknown>[] =>
  Array.isArray(value) ? value.map(objectValue) : [];
const savedEvidenceEntries = computed(() =>
  Object.entries(record.value?.execution.assessment_citations || {}).flatMap(([reference, title]) => {
    const label = title.match(/^E[1-9][0-9]*\b/)?.[0];
    return label ? [{ reference, title, label }] : [];
  }).sort((a, b) => Number(a.label.slice(1)) - Number(b.label.slice(1))));
const matchingEvidence = computed(() => {
  const query = evidenceSearch.value.trim().toLowerCase();
  const exact = savedEvidenceEntries.value.find(item => item.label.toLowerCase() === query);
  return exact ? [exact] : savedEvidenceEntries.value.filter(item => !query || item.title.toLowerCase().includes(query));
});
const selectedEvidence = computed(() => matchingEvidence.value.find(item =>
  item.reference === selectedEvidenceReference.value) || matchingEvidence.value[0]);
const selectedEvidenceContent = computed(() => {
  const entry = selectedEvidence.value;
  if (!entry || !record.value) return null;
  const snapshot = record.value.investigation?.snapshot || {};
  const imported = entry.reference.match(/^source:([^:]+):record:([0-9]+)$/);
  if (imported) {
    const source = objectRows(snapshot.evidence).find(item => item.source_id === imported[1]);
    const row = objectRows(source?.records).find(item => Number(item.record_number) === Number(imported[2]));
    return row ? { source: source?.name, evidence_type: source?.evidence_type_name || source?.evidence_type,
      original_uri: source?.original_uri, record_number: row.record_number,
      record_kind: row.record_kind, location: row.location,
      original_record: row.original_record ?? row } : null;
  }
  const incident = entry.reference.match(/^incident:(.+)$/);
  if (incident) return objectRows(snapshot.incidents).find(item => item.id === incident[1]) || null;
  const finding = entry.reference.match(/^finding:(.+)$/);
  if (finding) return objectRows(snapshot.findings).find(item => item.id === finding[1]) || null;
  const collector = entry.reference.match(/^collector:(.+)$/);
  const rag = entry.reference.match(/^rag:([^:]+):([0-9]+)$/);
  const eventId = collector?.[1] || rag?.[1];
  const event = record.value.events.find(item => item.id === eventId);
  if (!event?.result_text) return null;
  let saved: unknown;
  try { saved = JSON.parse(event.result_text); } catch { return collector ? event.result_text : null; }
  if (collector) return saved;
  if (rag) return objectRows(objectValue(saved).chunks).find(item => item.evidence_ref === entry.reference) || null;
  return null;
});
const stageLabel = (stage: string) =>
  ({
    narration_correction: "Narration correction",
    no_progress_recovery: "No-progress recovery",
    finish_recovery: "Focused finish recovery",
    time_budget_finish: "Time-budget finalization",
    empty_response_recovery: "Empty-response recovery",
    investigation_evaluation: "Investigation evaluation / next action",
    raw_log_correlation: "Raw-log correlation",
    conclusion_review: "Conclusion review",
    initial_explanation: "Initial explanation",
    explanation_retry: "Explanation retry",
    explanation_regeneration: "Explanation regeneration",
  } as Record<string, string>)[stage] ?? stage;
const conclusionReviews = (event: RcaHistoryEvent) => event.arguments?.attempt_id
  ? record.value?.invocations.filter(i => i.stage === "conclusion_review" &&
      i.explanation_attempt_id === event.arguments?.attempt_id) ?? [] : [];
const currentStatusValidations = (event: RcaHistoryEvent) => event.arguments?.attempt_id
  ? record.value?.events.filter(item => item.tool_type === "current_status_validation" &&
      item.arguments?.attempt_id === event.arguments?.attempt_id) ?? [] : [];
const statusValidationDetails = (event: RcaHistoryEvent): unknown => {
  try { return JSON.parse(event.result_text ?? "null"); }
  catch { return event.result_text; }
};
const pretty = (value: unknown) => value == null ? "Not recorded" : JSON.stringify(value, null, 2);
const assessmentCitations = (references: string[]) =>
  references.map(reference => record.value?.execution.assessment_citations?.[reference] ?? "Evidence citation unavailable").join("; ");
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
const evidence = (value: string | null) => { if (value == null) return "Not recorded"; try { return pretty(JSON.parse(value)); } catch { return value; } };
const firstSavedErrorLine = (value: string | null): string => {
  if (!value) return "";
  try {
    const saved = JSON.parse(value) as Record<string, unknown>;
    const result = saved.result && typeof saved.result === "object"
      ? saved.result as Record<string, unknown> : saved;
    const diagnostic = [result.stderr, result.error, saved.error]
      .find(item => typeof item === "string" && item.trim());
    return typeof diagnostic === "string"
      ? diagnostic.split(/\r?\n/).find(line => line.trim())?.trim() ?? "" : "";
  } catch { return ""; }
};
const time = (value: string | null) => value ? new Date(value).toLocaleString() : "Not recorded";
const savedMode = computed(() => record.value?.settings?.mode);
const effectiveLimits = computed(() => record.value?.settings?.effective_limits as Partial<RcaLimits> | undefined);
const hasRawCorrelation = computed(() => !!(record.value?.investigation ||
  record.value?.events.some(e => e.tool_type === "raw_correlation" || e.collector_name === "analyze_raw_logs") ||
  (record.value?.execution.loop_progress?.raw_correlation_calls ?? 0) > 0));
const explanations = computed(() => record.value?.events.filter(e => e.status.startsWith("EXPLANATION_")) ?? []);
const collectors = computed(() => record.value?.events.filter(e =>
  !e.status.startsWith("EXPLANATION_") && (e.tool_type ? ["collector", "knowledge_search", "evidence_read", "evidence_replay", "raw_correlation", "current_check", "skill_activation", "tool_batch"].includes(e.tool_type) : !["list_collectors", "request_settings", "stop_without_execution"].includes(e.collector_name))) ?? []);
const timeline = computed(() => {
  const r = record.value;
  if (!r) return [];
  const grouped = groupRawCorrelationInvocations(r.events, r.invocations);
  return [
    { id: r.id, at: r.created_at, label: "Request created", detail: `${r.userid} · ${r.origin_software}`, models: [] as RcaInvocation[] },
    ...r.events.map(e => ({
      id: e.id, at: e.started_at,
      label: `${evidenceToolLabel(e.tool_type, e.collector_name) ?? (e.tool_type === "tool_batch" ? "Model tool-call batch" : e.tool_type === "discovery_replay" ? "Saved collector contracts reused" : e.tool_type === "skill_activation" ? "Investigation skill activated" : isRawCorrelationEvent(e) ? "Raw-log correlation" : e.tool_type === "knowledge_search" ? "RAG search" : e.collector_name === "record_current_check" ? "Current application check" : e.collector_name)} · ${currentCheckPresentation(e, r.events)?.status ?? e.status}`,
      detail: e.tool_type === "tool_batch"
        ? "Batch validation audit. Inspect Evidence & Inputs for requested tools, offered tools and the validation result; this is not execution confirmation."
        : e.tool_type === "discovery_replay"
        ? "Saved collector contracts reused. No catalogue lookup or collector execution occurred."
        : evidenceToolLabel(e.tool_type, e.collector_name)
        ? (e.status === "REJECTED" ? e.result_text ?? "Evidence request rejected" : evidenceReadSummary(e.result_text))
        : currentCheckPresentation(e, r.events)
        ? `${currentCheckPresentation(e, r.events)!.summary} ${currentCheckPresentation(e, r.events)!.auditNote}`
        : e.status === "REJECTED" && e.tool_type === "collector" &&
        e.result_text === "Duplicate collector/version/arguments request; no collector ran again. Use saved evidence or finish."
        ? e.result_text : e.run_id ? `Run: ${e.run_id}` : isRawCorrelationEvent(e) ? "Saved request evidence" : e.id,
      models: grouped.byEvent.get(e.id) ?? [],
    })),
    ...grouped.standalone.map(i => ({ id: i.id, at: i.started_at, label: `${stageLabel(i.stage)} · ${i.status}`, detail: `${i.configured_model ?? 'Not recorded'} · Invocation ${i.invocation_number}${["time_budget_finish", "finish_recovery"].includes(i.stage) && i.settings?.context_preparation ? " · " + String((i.settings.context_preparation as Record<string, unknown>).finalization_summary ?? "") : ""}`, models: [] as RcaInvocation[] }))
  ].sort((a, b) => a.at.localeCompare(b.at) || a.id.localeCompare(b.id));
});
let generation = 0;
async function load() {
  const current = ++generation;
  busy.value = true; error.value = ""; record.value = null;
  try {
    const value = await getRcaHistoryDetail(String(route.params.id));
    if (current === generation) record.value = value;
    try {
      const profiles = await getRcaProfiles();
      if (current === generation) {
        reasoningModels.value = profiles.reasoning_models || [];
        defaultReasoningModel.value = profiles.default_reasoning_model || "";
        retryReasoningModel.value = defaultReasoningModel.value || reasoningModels.value[0] || "";
      }
    } catch {
      if (current === generation) {
        reasoningModels.value = []; defaultReasoningModel.value = ""; retryReasoningModel.value = "";
      }
    }
  } catch (e) { if (current === generation) error.value = e instanceof Error ? e.message : String(e); }
  finally { if (current === generation) busy.value = false; }
}
watch(() => route.params.id, () => { tab.value = "Overview"; notice.value = ""; void load(); }, { immediate: true });
async function explainAgain(review = false) {
  const current = record.value;
  const explanation = current?.explanation;
  if (!current || !explanation || busy.value || explaining.value ||
      (review ? !explanation?.can_review : !explanation?.can_retry && !explanation?.can_regenerate)) return;

  const requestId = current.id;
  const pageGeneration = generation;
  explaining.value = true;
  reviewing.value = review;
  error.value = "";
  notice.value = "";
  try {
    const action = review ? reviewRcaExplanation : explanation.can_regenerate
      ? regenerateRcaExplanation : retryRcaExplanation;
    await action(requestId, retryReasoningModel.value || defaultReasoningModel.value);
    if (pageGeneration !== generation) return;
    const refreshed = await getRcaHistoryDetail(requestId);
    if (pageGeneration === generation) {
      record.value = refreshed;
      notice.value = (review ? "Conclusion review saved. " : "Explanation attempt saved. ") + " Saved evidence and correlation reports were reused; collectors, RAG searches, and raw-log correlations were not rerun.";
    }
  } catch (e) {
    if (pageGeneration === generation) {
      error.value = `Could not receive the explanation: ${
        e instanceof Error ? e.message : String(e)
      }. Refresh history to check the attempt before trying again.`;
      if (record.value?.explanation) {
        record.value.explanation.can_retry = false;
        record.value.explanation.can_regenerate = false;
        record.value.explanation.can_review = false;
      }
    }
  } finally {
    explaining.value = false;
    reviewing.value = false;
  }
}
async function copy(text: string) {
  try { await navigator.clipboard.writeText(text); notice.value = "Copied to clipboard."; }
  catch { notice.value = "Clipboard unavailable. Select the displayed text and copy it manually."; }
}
function download() {
  if (!record.value) return;
  const url = URL.createObjectURL(new Blob([pretty(record.value)], { type: "application/json" }));
  const link = document.createElement("a"); link.href = url; link.download = `rca-${record.value.id}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
</script>
<template>
  <section class="view rca-history-detail">
    <header class="view-header">
      <div><p class="eyebrow">AI INVESTIGATION</p><h1>RCA Request History</h1></div>
      <div class="actions">
        <RouterLink class="btn" to="/rca/history">← Back to History</RouterLink>
        <button class="btn" :disabled="busy || explaining" @click="load">Refresh</button>
        <button v-if="record" class="btn" @click="copy(pretty(record))">Copy JSON</button>
        <button v-if="record" class="btn" @click="download">Download JSON</button>
      </div>
    </header>
    <p v-if="busy" class="muted" role="status">Loading request…</p><p v-if="error" class="alert failure" role="alert">{{ error }}</p>
    <p v-if="notice" class="alert" role="status">{{ notice }}</p>
    <template v-if="record">
      <p class="card request-meta">Request ID: <code>{{ record.id }}</code> · {{ record.userid }} · {{ record.origin_software }}</p>
      <section v-if="record.investigation" class="card snapshot-card">
        <RouterLink :to="`/rca/investigations/${record.investigation.investigation_id}`">Open Investigation</RouterLink>
        <details><summary>Saved request context snapshot</summary><pre>{{ pretty(record.investigation.snapshot) }}</pre></details>
        <p>This snapshot preserves the inputs selected for this request. Regeneration does not add later attachments.</p>
      </section>
      <details class="card evidence-finder">
        <summary>Find cited evidence</summary>
        <p>Search by E-label, filename, evidence type, page, table, paragraph, line, configuration path, collector or incident. A saved record may have been omitted from a particular model call.</p>
        <label for="history-evidence-search">Search saved evidence</label>
        <input id="history-evidence-search" v-model="evidenceSearch" type="search" placeholder="E9, page 4, line 85, /database/timeout…" />
        <p>{{ matchingEvidence.length }} matching citations<span v-if="matchingEvidence.length > 40"> · showing the first 40; narrow your search</span>.</p>
        <div class="evidence-finder-results" aria-label="Matching evidence">
          <button v-for="item in matchingEvidence.slice(0, 40)" :key="item.reference" class="btn evidence-choice"
            :aria-pressed="selectedEvidence?.reference === item.reference" @click="selectedEvidenceReference = item.reference">
            {{ item.title }}
          </button>
        </div>
        <section v-if="selectedEvidence" class="evidence-finder-selection" aria-label="Selected saved evidence">
          <h3>{{ selectedEvidence.title }}</h3>
          <pre v-if="selectedEvidenceContent !== null">{{ pretty(selectedEvidenceContent) }}</pre>
          <p v-else>Referenced content unavailable in the saved request. No current source file was fetched.</p>
        </section>
        <p v-if="!matchingEvidence.length">No saved citation matches this search. The label may be unresolved or its evidence may no longer be available.</p>
      </details>
      <nav class="tabs history-tabs" aria-label="History sections">
        <button v-for="name in tabs" :key="name" :aria-pressed="tab === name"
          :class="{ active: tab === name }" @click="tab = name">{{ name }}</button>
      </nav>
      <section v-if="tab === 'Overview'" class="card history-panel">
        <h2>Question</h2><p class="text">{{ record.question_text ?? 'Not recorded' }}</p>
        <p>Started: {{ time(record.created_at) }} · Updated: {{ time(record.updated_at) }} · Request status: {{ record.status }}</p>
        <section v-if="savedMode" class="saved-mode">
          <h2>Investigation mode: <span class="mode-name">{{ savedMode }}</span></h2>
          <p v-if="effectiveLimits">Saved effective maximums: {{ effectiveLimits.MAX_MODEL_TURNS ?? 'Not recorded' }} model turns ·
            {{ effectiveLimits.MAX_DISCOVERY_CALLS ?? 'Not recorded' }} discovery requests ·
            {{ effectiveLimits.MAX_EXECUTION_REQUESTS ?? 'Not recorded' }} execution requests ·
            {{ effectiveLimits.MAX_RAG_SEARCHES ?? 'Not recorded' }} RAG searches<template v-if="effectiveLimits.MAX_EVIDENCE_READS != null"> · {{ effectiveLimits.MAX_EVIDENCE_READS }} evidence reads</template><template v-if="hasRawCorrelation && effectiveLimits.MAX_RAW_CORRELATION_CALLS != null"> ·
            {{ effectiveLimits.MAX_RAW_CORRELATION_CALLS }} raw-log correlations</template></p>
        </section>
        <h2>Execution status reported by server</h2><p>{{ record.execution.summary }}</p>
        <section v-if="record.execution.loop_progress">
          <h2>{{ record.execution.loop_progress.partial ? "Partial investigation" : "Investigation progress" }}</h2>
          <p>Model turns: {{ record.execution.loop_progress.model_turns }} / {{ record.execution.loop_progress.limits.MAX_MODEL_TURNS }}
            · Discovery requests: {{ record.execution.loop_progress.discovery_calls }} / {{ record.execution.loop_progress.limits.MAX_DISCOVERY_CALLS }}
            · Execution requests: {{ record.execution.loop_progress.execution_requests }} / {{ record.execution.loop_progress.limits.MAX_EXECUTION_REQUESTS }}
            · RAG searches: {{ record.execution.loop_progress.knowledge_searches }}<template v-if="record.execution.loop_progress.limits.MAX_RAG_SEARCHES != null"> / {{ record.execution.loop_progress.limits.MAX_RAG_SEARCHES }}</template>
            <template v-if="record.execution.loop_progress.evidence_reads != null"> · Evidence reads: {{ record.execution.loop_progress.evidence_reads }} / {{ record.execution.loop_progress.limits.MAX_EVIDENCE_READS }}</template>
            <template v-if="hasRawCorrelation && record.execution.loop_progress.raw_correlation_calls != null"> · Raw-log correlations: {{ record.execution.loop_progress.raw_correlation_calls }}<template v-if="record.execution.loop_progress.limits.MAX_RAW_CORRELATION_CALLS != null"> / {{ record.execution.loop_progress.limits.MAX_RAW_CORRELATION_CALLS }}</template></template></p>
          <p v-if="hasRawCorrelation && record.execution.loop_progress.raw_correlation_remaining_seconds != null">Raw-log correlation budget at last update: {{ Math.max(0, Math.floor(record.execution.loop_progress.raw_correlation_remaining_seconds)) }} seconds</p>
          <p>{{ record.execution.loop_progress.stop_reason }}</p>
        </section>
        <h2>{{ record.explanation?.status === 'COMPLETED' ? 'Latest AI explanation'
          : record.explanation?.status === 'FAILED' ? 'Latest explanation error'
          : 'Latest saved response' }}</h2>
        <p v-if="record.explanation?.status === 'COMPLETED'">This is the latest reasoning model explanation. It may revise the earlier assessment.</p>
        <p class="text">{{ record.response_text ?? 'Not recorded; inspect saved explanation events below.' }}</p>
        <details v-if="record.execution.assessment" :open="!record.response_text">
          <summary>Earlier investigation assessment · before explanation</summary>
          <p>Evidence references were validated against saved records. The later explanation may revise these interpretations.</p>
          <h3>Observations</h3><ul><li v-for="(claim, n) in record.execution.assessment.observations" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
          <h3>Hypotheses</h3><ul><li v-for="(claim, n) in record.execution.assessment.hypotheses" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
          <h3>Contradictions</h3><ul><li v-for="(claim, n) in record.execution.assessment.contradictions" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
          <h3>Missing evidence</h3><ul><li v-for="(item, n) in record.execution.assessment.missing_evidence" :key="n">{{ item }}</li></ul>
          <h3>Conclusion</h3><p>{{ record.execution.assessment.conclusion.text }} <code>{{ assessmentCitations(record.execution.assessment.conclusion.references) }}</code></p>
          <h3>Next steps</h3><ul><li v-for="(item, n) in record.execution.assessment.next_steps" :key="n">{{ item }}</li></ul>
        </details>
        <p>Hypotheses and conclusions are shown within the original explanation. They are AI interpretations, not independently verified findings.</p>
        <details><summary>Settings at request creation</summary><pre>{{ pretty(record.settings) }}</pre></details>
        <p>Older requests may lack questions, settings or model-usage metadata. Not recorded means unavailable, not zero.</p>
      </section>
      <section v-if="tab === 'Evidence & Inputs'" class="card history-panel">
        <p v-if="record.settings?.redact_evidence !== false">Sensitive-value redaction was enabled. Saved collector results, arguments, failure diagnostics, and rejected tool arguments are redacted; redacted collector evidence is sent to the model. Evidence may also be compacted for model input or limited by its source/runner. While awaiting confirmation, the API temporarily retains exact arguments for up to 10 minutes so execution can resume; that pending state is not controlled by this setting. Character counts are not token counts.</p>
        <p v-else>Sensitive-value redaction was disabled. Collector results, arguments, failure diagnostics, and rejected tool arguments may contain sensitive values in RCA History; collector evidence is also sent to the configured model unredacted. Evidence may still be compacted for model input or limited by its source/runner. While awaiting confirmation, the API temporarily retains exact arguments for up to 10 minutes so execution can resume. Character counts are not token counts.</p>
        <article v-for="event in collectors" :key="event.id">
          <h2>{{ evidenceToolLabel(event.tool_type, event.collector_name) ?? (event.tool_type === "tool_batch" ? "Model tool-call batch" : event.tool_type === "skill_activation" ? "Investigation skill activated" : event.tool_type === "raw_correlation" || event.collector_name === "analyze_raw_logs" ? "Raw-log correlation" : event.tool_type === "knowledge_search" ? "RAG search" : event.collector_name === "record_current_check" ? "Current application check" : event.collector_name) }}<template v-if="event.tool_type !== 'tool_batch' && !currentCheckPresentation(event, record?.events ?? [])"> · Version {{ event.collector_version }}</template> · {{ currentCheckPresentation(event, record?.events ?? [])?.status ?? event.status }}</h2>
          <p v-if="event.status === 'FAILED' && (event.tool_type === 'collector' || !event.tool_type) && firstSavedErrorLine(event.result_text)" class="alert failure">Failure: {{ firstSavedErrorLine(event.result_text) }}</p>
          <p v-if="event.tool_type === 'tool_batch'">Batch validation audit only. COMPLETED means accepted for processing; individual tool events establish execution outcomes. REJECTED means none of the batch executed. Requested arguments follow the request's redaction setting; capture limits and omissions are recorded.</p>
          <p v-if="event.tool_type === 'skill_activation'">Instructions and eligible contracts were captured for this request. This is not incident evidence; no collector executed during activation. Skill versions, package hashes and missing capabilities are recorded below.</p>
          <p v-if="event.tool_type === 'knowledge_search'">Saved document excerpts are background guidance, not live observations. Source, content hash and excerpt truncation are recorded below.</p>
          <template v-if="currentCheckPresentation(event, record?.events ?? [])">
            <p>{{ currentCheckPresentation(event, record?.events ?? [])!.summary }}</p>
            <p>{{ currentCheckPresentation(event, record?.events ?? [])!.auditNote }}</p>
          </template>
          <template v-if="evidenceToolLabel(event.tool_type, event.collector_name)">
            <p>Read from the selected records in this request. No collector ran.</p>
            <p v-if="event.status === 'COMPLETED'">{{ evidenceReadSummary(event.result_text) }}</p>
            <p v-if="event.status === 'REJECTED'" class="alert failure">{{ event.result_text }}</p>
            <p>Event: {{ event.id }}</p>
          </template>
          <p v-else-if="event.tool_type !== 'raw_correlation'">Event: {{ event.id }} · Run: {{ event.run_id ?? 'No run recorded' }}</p>
          <p>{{ time(event.started_at) }} — {{ time(event.completed_at) }}</p>
          <h3>{{ event.status === 'AWAITING_CONFIRMATION' ? 'Proposed arguments' : event.status === 'CONFIRMED' ? 'Confirmed arguments' : 'Recorded arguments' }}</h3>
          <pre>{{ pretty(event.arguments) }}</pre><button @click="copy(pretty(event.arguments))">Copy arguments</button>
          <details v-if="event.raw_correlation" class="raw-correlation-report" open>
            <summary>Saved raw-log correlation report</summary>
            <p>Uses the saved, redacted request evidence. Findings apply to the recorded coverage below.</p>
            <p v-if="event.raw_correlation.status">Report status: {{ event.raw_correlation.status.replaceAll('_', ' ') }}</p>
            <p v-if="event.raw_correlation.error">{{ event.raw_correlation.error }}</p>
            <p v-if="event.raw_correlation.notice">{{ event.raw_correlation.notice }}</p>
            <RcaRawCorrelationValidation
              :report="event.raw_correlation"
              :citation-labels="record.execution.assessment_citations"
            />
            <dl class="raw-coverage"><div v-for="item in rawCoverage(event.raw_correlation)" :key="item.label"><dt>{{ item.label }}</dt><dd>{{ item.value }}</dd></div></dl>
            <p v-if="event.raw_correlation.next_cursor">More selected records remain available for a later correlation call.</p>
            <template v-if="event.raw_correlation.assessment">
              <h3>Observations</h3><ul><li v-for="(claim, n) in event.raw_correlation.assessment.observations" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
              <h3>Hypotheses</h3><ul><li v-for="(claim, n) in event.raw_correlation.assessment.hypotheses" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
              <h3>Contradictions</h3><ul><li v-for="(claim, n) in event.raw_correlation.assessment.contradictions" :key="n">{{ claim.text }} <code>{{ assessmentCitations(claim.references) }}</code></li></ul>
              <h3>Missing evidence</h3><ul><li v-for="(item, n) in event.raw_correlation.assessment.missing_evidence" :key="n">{{ item }}</li></ul>
              <h3>Conclusion</h3><p>{{ event.raw_correlation.assessment.conclusion.text }} <code>{{ assessmentCitations(event.raw_correlation.assessment.conclusion.references) }}</code></p>
              <h3>Next steps</h3><ul><li v-for="(item, n) in event.raw_correlation.assessment.next_steps" :key="n">{{ item }}</li></ul>
            </template>
            <details v-if="event.raw_correlation.supporting_records?.length"><summary>Supporting raw records · {{ event.raw_correlation.supporting_records.length }}</summary><pre>{{ pretty(event.raw_correlation.supporting_records) }}</pre></details>
            <details v-if="event.raw_correlation.coverage"><summary>Coverage details</summary><pre>{{ pretty(event.raw_correlation.coverage) }}</pre></details>
          </details>
          <details><summary>Saved evidence or event information</summary><pre>{{ evidence(event.result_text) }}</pre><button @click="copy(event.result_text ?? '')">Copy evidence</button></details>
          <p v-if="!record.evidence_views.some(v => v.tool_call_id === event.id)">Truncation metadata: Not recorded for this event.</p>
          <div v-for="view in record.evidence_views.filter(v => v.tool_call_id === event.id)" :key="view.id">
            <h3>{{ view.stage }}</h3><p>Invocation: {{ view.invocation_id ?? 'Prepared after collection; no model invocation yet' }}</p>
            <dl><dt>Saved evidence characters</dt><dd>{{ view.saved_evidence_chars ?? 'Not recorded' }}</dd>
              <dt>Input / output characters</dt><dd>{{ view.input_chars ?? 'Not recorded' }} / {{ view.output_chars }}</dd>
              <dt>Effective character limit</dt><dd>{{ view.effective_limit_chars ?? 'Not recorded' }}</dd></dl>
            <pre>{{ pretty(view.transformation) }}</pre>
            <details><summary>Prepared model evidence</summary><pre>{{ evidence(view.model_evidence_text) }}</pre><button @click="copy(view.model_evidence_text)">Copy model evidence</button></details>
          </div>
        </article>
        <p v-if="!collectors.length">No collector execution, RAG search, raw-log correlation or input review events recorded.</p>
      </section>
      <section v-if="tab === 'AI Explanations'" class="card history-panel">
        <p>Every recorded explanation attempt is retained. A failed explanation does not mean collection failed.</p>
        <div v-if="record.explanation?.can_retry || record.explanation?.can_regenerate || record.explanation?.can_review" class="explanation-actions">
          <button v-if="record.explanation?.can_retry || record.explanation?.can_regenerate" class="btn primary" :disabled="busy || explaining" @click="explainAgain(false)">
            {{ record.explanation?.can_regenerate
              ? "Regenerate AI Explanation" : "Retry AI Explanation" }}
          </button>
          <button v-if="record.explanation?.can_review" class="btn" :disabled="busy || explaining" @click="explainAgain(true)">
            Review conclusion &amp; evidence
          </button>
          <label v-if="retryReasoningChoices.length" class="explanation-model-control" for="history-retry-reasoning-model">
            Reasoning model
            <select id="history-retry-reasoning-model" v-model="retryReasoningModel" :disabled="busy || explaining">
              <option v-for="item in retryReasoningChoices" :key="item" :value="item">{{ item }}</option>
            </select>
          </label>
        </div>
        <p v-if="explaining" role="status">{{ reviewing ? "Reviewing the saved conclusion and exact evidence input…" : "Generating explanation from saved evidence…" }}</p>
        <p v-if="record.explanation?.review_unavailable_reason">{{ record.explanation.review_unavailable_reason }}</p>
        <p v-if="record.explanation?.review_status">Latest on-demand review: {{ record.explanation.review_status }}</p>
        <p>Uses the selected reasoning model. Generation uses LH_LLM_REASONING_TIMEOUT_SECONDS; optional review uses LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS.
          After changing server settings in .env, restart the API server. Retries reuse saved evidence and correlation reports. Collectors, RAG searches, and raw-log correlations do not run again.</p>
        <section v-if="record.explanation?.citation_review" class="citation-warning" role="status">
          <h3>Explanation needs citation review</h3>
          <p>This is a readable draft, not a validated assessment or remediation basis. Regenerate to try resolving the citations.</p>
          <ul><li v-for="(warning, index) in record.explanation.citation_review.warnings" :key="index">
            {{ warning.section }} · claim {{ warning.claim_index + 1 }} · {{ warning.label }} — {{ warning.message }}
          </li></ul>
        </section>
        <article v-for="event in explanations" :key="event.id">
          <h2>{{ event.status }}</h2><p>{{ time(event.started_at) }} — {{ time(event.completed_at) }}</p>
          <h3>Attempt and model metadata</h3><pre>{{ pretty(event.arguments) }}</pre>
          <h3>Saved explanation or error</h3><p class="text">{{ event.result_text ?? 'Not recorded' }}</p>
          <details v-for="validation in currentStatusValidations(event)" :key="validation.id">
            <summary>Current-status validation · {{ validation.status === 'STATUS_FALLBACK' ? 'UNKNOWN applied by server' : 'Model status validated' }}</summary>
            <p>These are validation diagnostics, not incident evidence. Collection success and application-status interpretation are separate.</p>
            <pre>{{ pretty(statusValidationDetails(validation)) }}</pre>
          </details>
          <details v-for="review in conclusionReviews(event)" :key="review.id">
            <summary>Conclusion review · {{ review.status }}</summary>
            <p>AI review is provisional and does not approve remediation execution.</p>
            <pre>{{ pretty(review.settings?.conclusion_review) }}</pre>
            <p v-if="review.error_text">{{ review.error_text }}</p>
          </details>
          <button @click="copy(event.result_text ?? '')">Copy explanation</button>
        </article><p v-if="!explanations.length">No explanation attempts recorded.</p>
      </section>
      <section v-if="tab === 'Timeline'" class="card history-panel">
        <ol class="history-timeline">
          <li v-for="entry in timeline" :key="entry.id">
            <details v-if="entry.models.length">
              <summary><strong>{{ time(entry.at) }} · {{ entry.label }}</strong></summary>
              <p>{{ entry.detail }}</p>
              <section v-for="model in entry.models" :key="model.id" class="model-call-details">
                <h3>Model call {{ model.invocation_number }} · {{ model.status }}</h3>
                <p>Model: {{ model.configured_model ?? 'Not recorded' }}</p>
                <p>{{ time(model.started_at) }} — {{ time(model.completed_at) }}
                  <template v-if="model.duration_ms != null"> · Duration: {{ (model.duration_ms / 1000).toFixed(1) }} seconds</template></p>
                <p v-if="typeof model.settings?.effective_timeout_seconds === 'number'">Model call timeout: {{ Number(model.settings?.effective_timeout_seconds).toFixed(1) }} seconds</p>
                <p v-if="model.error_text" class="text">{{ model.error_text }}</p>
                <details v-if="model.settings?.context_preparation">
                  <summary>Prepared input and coverage</summary><pre>{{ pretty(model.settings.context_preparation) }}</pre>
                </details>
                <details v-for="view in record.evidence_views.filter(v => v.invocation_id === model.id)" :key="view.id">
                  <summary>Saved model input · {{ view.output_chars }} characters</summary>
                  <pre>{{ evidence(view.model_evidence_text) }}</pre>
                </details>
              </section>
            </details>
            <template v-else><strong>{{ time(entry.at) }} · {{ entry.label }}</strong><p>{{ entry.detail }}</p></template>
          </li>
        </ol>
        <p>Events are ordered by recorded timestamp. View the other tabs for evidence and full attempt details.</p>
      </section>
      <section v-if="tab === 'LLM Usage'" class="card history-panel">
        <p>Historical settings captured for each invocation. Dispatch calls include discovery; invocation counts include correction turns and explanation retries. PREPARING means the API call may not have started. Token usage is shown only when reported by the provider.</p>
        <article v-for="invocation in record.invocations" :key="invocation.id">
          <h2>{{ invocation.invocation_number }} · {{ stageLabel(invocation.stage) }} · {{ invocation.status }}</h2>
          <p v-if="invocation.stage === 'no_progress_recovery'">
            Three model turns made no accepted progress. LogHawk offered one
            tool-selection turn within existing budgets, retaining a finalization
            turn and the time reserve. The model was asked to choose the next action or finish;
            this invocation's completion does not establish collector execution.
          </p>
          <p v-if="invocation.stage === 'narration_correction'">
            The previous model response contained narration instead of a required tool call.
            LogHawk requested a correction, reusing the existing conversation and discovery results.
          </p>
          <p v-if="invocation.stage === 'finish_recovery' && objectValue(objectValue(invocation.settings?.context_preparation).finalization).response_mode === 'assessment_json'">
            Collection planning stopped after repeated narration or no progress.
            LogHawk requested one assessment JSON response using focused saved
            evidence and no tools. Inspect context preparation for the exact trigger.
          </p>
          <p v-else-if="invocation.stage === 'finish_recovery'">
            The model returned narration twice. LogHawk offered only
            finish_investigation for one remaining model turn, using saved evidence.
            No collector was run during this recovery.
          </p>
          <p v-if="invocation.stage === 'time_budget_finish'">
            The active investigation time was running low. LogHawk asked the model
            for a structured assessment of saved evidence without running tools.
          </p>
          <p v-if="invocation.stage === 'empty_response_recovery'">
            The previous model response contained neither text nor tool calls. LogHawk made one bounded recovery attempt using saved evidence. Previously completed collectors were not rerun.
          </p>
          <p v-if="invocation.stage === 'investigation_evaluation'">The model evaluates saved context and available evidence, then chooses discovery, collection, RAG retrieval, raw-log correlation or a finish assessment. A completed invocation does not mean a collector executed.</p>
          <p v-if="invocation.stage === 'raw_log_correlation'">The raw-log correlation model correlates a bounded selection of saved raw records. The report retains coverage and references to supporting records.</p>
          <p>Invocation: {{ invocation.id }} · Explanation attempt: {{ invocation.explanation_attempt_id ?? 'Not applicable' }}</p>
          <p>Provider: {{ invocation.provider ?? 'Not recorded' }} · Configured model: {{ invocation.configured_model ?? 'Not recorded' }} · Returned model: {{ invocation.returned_model ?? 'Not reported' }}</p>
          <p>{{ time(invocation.started_at) }} — {{ time(invocation.completed_at) }} · Duration including preparation: {{ invocation.duration_ms == null ? 'Not recorded' : (invocation.duration_ms / 1000).toFixed(2) + ' seconds' }}</p>
          <div class="settings-table-wrap">
            <table class="settings-table"><thead><tr><th>Setting</th><th>Recorded value</th></tr></thead><tbody><tr v-for="(value, key) in invocation.settings ?? {}" :key="key"><td>{{ key }}</td><td>{{ typeof value === "object" ? pretty(value) : value }}</td></tr></tbody></table>
          </div>
          <h3>Provider token usage</h3><pre>{{ invocation.usage == null ? 'Not reported' : pretty(invocation.usage) }}</pre>
          <p v-if="invocation.error_text" class="text">{{ invocation.error_text }}</p>
          <details v-for="view in record.evidence_views.filter(v => v.invocation_id === invocation.id)" :key="view.id">
            <summary>{{ view.stage }} · {{ view.output_chars }} characters · Evidence {{ view.id }}</summary>
            <pre>{{ pretty(view.transformation) }}</pre><pre>{{ evidence(view.model_evidence_text) }}</pre>
          </details>
        </article><p v-if="!record.invocations.length">Per-invocation usage was not recorded for this request. Older explanation events may still identify their model/provider.</p>
      </section>
    </template>
  </section>
</template>
<style scoped>
.evidence-finder { margin: 1rem 0; }
.evidence-finder summary { cursor: pointer; font-weight: 700; }
.evidence-finder label { display: block; margin-bottom: .4rem; }
.evidence-finder input { width: min(100%, 36rem); box-sizing: border-box; padding: .65rem; color: #e8edf2; background: #17232d; border: 1px solid #51716f; border-radius: .4rem; font: inherit; }
.evidence-finder-results { display: grid; gap: .4rem; max-height: 18rem; overflow-y: auto; }
.evidence-choice { text-align: left; overflow-wrap: anywhere; }
.evidence-choice[aria-pressed="true"] { border-color: #8fe5ce; background: #203d3b; }
.evidence-finder-selection pre { max-height: 28rem; overflow: auto; }
.citation-warning { border-left: 4px solid #d7a64b; padding: .75rem; margin: 1rem 0; background: #332c1b; }
.rca-history-detail { width: min(1400px, 100%); }
.rca-history-detail .view-header { flex-wrap: wrap; }
.rca-history-detail .view-header > div:first-child { flex: 1; min-width: 200px; }
.eyebrow { margin: .2rem 0 .5rem; color: #aebbc7; font-size: .8rem; letter-spacing: .07em; text-transform: uppercase; }
.request-meta { margin: 0; overflow-wrap: anywhere; }
.alert { padding: .85rem 1rem; border: 1px solid #355c59; border-radius: .5rem; background: #172d30; overflow-wrap: anywhere; }
.alert.failure { border-color: #89515c; background: #34242a; color: #ffc4cc; }
.snapshot-card { display: grid; gap: .5rem; }
.history-tabs { display: flex; gap: .3rem; overflow-x: auto; border-bottom: 1px solid #344553; padding-bottom: .5rem; }
.history-tabs button { white-space: nowrap; border-color: transparent; background: transparent; }
.history-tabs button.active { color: #8fe5ce; background: #203d3b; border-color: #47766b; }
.history-timeline > li { margin: .75rem 0; }
.history-timeline summary { cursor: pointer; }
.model-call-details { margin: .75rem 0; padding-left: .75rem; border-left: 2px solid #51716f; }
.model-call-details h3 { font-size: .95rem; }
.history-panel { display: grid; gap: .85rem; min-width: 0; }
.history-panel > .btn.primary { justify-self: start; width: fit-content; }
.explanation-actions { display: flex; align-items: end; flex-wrap: wrap; gap: .75rem; }
.explanation-model-control { display: grid; gap: .3rem; min-width: min(16rem, 100%); font-weight: 700; }
.explanation-model-control select { min-width: 16rem; max-width: 100%; padding: .55rem .7rem; color: #e8edf2; background: #17232d; border: 1px solid #405665; border-radius: .45rem; font: inherit; }
.history-panel > h2:first-child { margin-top: 0; }
.saved-mode { border-left: 3px solid #6bd7bb; padding: .25rem 1rem; margin: .5rem 0; }
.mode-name { text-transform: capitalize; }
.rca-history-detail button { padding: .55rem .75rem; color: #e8edf2; background: #243442; border: 1px solid #405665; border-radius: .45rem; cursor: pointer; font: inherit; }
.rca-history-detail button:hover:not(:disabled) { border-color: #6bd7bb; background: #2b414c; }
.rca-history-detail button:disabled { opacity: .45; cursor: not-allowed; }
.rca-history-detail .btn.primary { color: #08131b; background: #6bd7bb; border-color: #6bd7bb; font-weight: 700; }
.rca-history-detail button:focus-visible, .rca-history-detail a:focus-visible { outline: 2px solid #8fe5ce; outline-offset: 3px; }
article { margin: 0; padding: 1rem; border: 1px solid #2d404e; border-radius: .65rem; background: #111c26; }
pre, .text { white-space: pre-wrap; overflow-wrap: anywhere; }
pre { max-height: 36rem; overflow-y: auto; padding: .8rem; border-radius: .4rem; background: #0d151c; }
code, td, dd, li p { overflow-wrap: anywhere; }
table { width: 100%; border-collapse: collapse; }
.settings-table-wrap { max-width: 100%; overflow-x: auto; }
.settings-table th:first-child, .settings-table td:first-child { white-space: nowrap; overflow-wrap: normal; }
th { color: #93a7b6; font-size: .75rem; letter-spacing: .04em; text-align: left; text-transform: uppercase; }
th, td { padding: .65rem; border-bottom: 1px solid #293a46; vertical-align: top; }
.raw-correlation-report { margin: .75rem 0; }
.raw-coverage { display: flex; flex-wrap: wrap; gap: .6rem 1.25rem; }
.raw-coverage dt { font-size: .85rem; } .raw-coverage dd { margin: .25rem 0 0; font-weight: 700; }
dt { font-weight: bold; } dd { margin-bottom: .5rem; }
@media (max-width: 700px) {
  .rca-history-detail .actions { align-items: stretch; }
  .history-tabs button { padding: .5rem .6rem; }
  .history-panel { padding: .9rem; }
}
</style>
