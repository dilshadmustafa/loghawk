import type {
  BatchInfo,
  ConfigSet,
  ConfigSetDefaults,
  ConfigSetInput,
  EvidenceParsingResult,
  EvidencePreviewOptions,
  EvidenceTypeDefinition,
  EvidenceTypeDetail,
  EvidenceTypeListing,
  EvidenceTypeOrigin,
  EvidenceTypeSummary,
  InvestigationRecord,
  ExternalS3Source,
  Pipeline,
  PipelineInput,
  PipelineRunRecord,
  PipelineRunStarted,
  PipelineRunStatus,
  RunMode,
  RagAnswer,
  RagIngestionJob,
  TaskInput,
  TaskArtifact,
  TaskExecutionPolicyInput,
  TaskMessageInput,
  TaskRecord,
} from "../types/api";

const API_ROOT = "/api/v1";
const AUTH_TOKEN_KEY = "loghawk.auth.token";

export const getAuthToken = () => sessionStorage.getItem(AUTH_TOKEN_KEY) || "";
export const setAuthToken = (token: string) => sessionStorage.setItem(AUTH_TOKEN_KEY, token);
export const clearAuthToken = () => sessionStorage.removeItem(AUTH_TOKEN_KEY);

export class ApiError extends Error {
  constructor(message: string, public status: number, public executionNotStarted = false) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const token = getAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_ROOT}${path}`, {
    ...init,
    headers,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    let detail = body.detail;
    if (response.status === 422 && path.startsWith(evidenceTypesPath) && Array.isArray(detail)) {
      // FastAPI includes the submitted input in each error. Show only field paths and messages.
      detail = detail.map(issue => {
        const field = issue.loc?.slice(1).join(".");
        return [field, issue.msg].filter(Boolean).join(" — ");
      }).join("\n");
    }
    throw new ApiError(
      typeof detail === "string" ? detail : `Request failed (${response.status})`,
      response.status, response.headers.get("X-LogHawk-Execution") === "not-started",
    );
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

async function requestMultipart<T>(path: string, body: FormData, signal?: AbortSignal): Promise<T> {
  const headers = new Headers();
  const token = getAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_ROOT}${path}`, { method: "POST", body, headers, signal });
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const getAuthStatus = () => request<{ webui_login: boolean; console_login: boolean }>("/auth/status");
export const login = (userid: string, password: string, client: "webui" | "console" = "webui") =>
  request<{ access_token: string; user: { userid: string; role: string } }>("/auth/login", {
    method: "POST", body: JSON.stringify({ userid, password, client }),
  });
export const getCurrentUser = () => request<{ userid: string; role: string }>("/auth/me");
export const logout = () => request<void>("/auth/logout", { method: "POST" });
export const changePassword = (current_password: string, new_password: string) =>
  request<{ status: string }>("/auth/change-password", {
    method: "POST", body: JSON.stringify({ current_password, new_password }),
  });
export type AuthUser = { userid: string; role: string; active: boolean; created_at: string; updated_at: string };
export const getUsers = () => request<AuthUser[]>("/auth/users");
export const createUser = (userid: string, password: string, role: "User" | "Power User" | "Administrator") =>
  request<AuthUser>("/auth/users", { method: "POST", body: JSON.stringify({ userid, password, role }) });
export const deleteUser = (userid: string) =>
  request<void>(`/auth/users/${encodeURIComponent(userid)}`, { method: "DELETE" });

export const uploadRagDocuments = (files: File[]) => {
  const body = new FormData();
  for (const file of files) {
    const relativePath = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
    body.append("files", file, relativePath || file.name);
  }
  return requestMultipart<RagIngestionJob>("/rag/ingestions/upload", body);
};

export const startRagWebCrawl = (url: string) =>
  request<RagIngestionJob>("/rag/ingestions/web", {
    method: "POST",
    body: JSON.stringify({ url }),
  });

export const getRagIngestion = (jobId: string) =>
  request<RagIngestionJob>(`/rag/ingestions/${encodeURIComponent(jobId)}`);

export const askRagQuestion = (question: string) =>
  request<RagAnswer>("/rag/chat", {
    method: "POST",
    body: JSON.stringify({ question }),
  });

export const getBuckets = () => request<string[]>("/storage/buckets");

export const getBatches = (bucket: string) =>
  request<BatchInfo[]>(`/storage/batches?bucket=${encodeURIComponent(bucket)}`);

export const startRun = (bucket: string, batch: string, mode: RunMode) =>
  request<PipelineRunStarted>("/pipeline-runs", {
    method: "POST",
    body: JSON.stringify({ bucket, batch, mode }),
  });

export const getRunStatus = (workflowId: string) =>
  request<PipelineRunStatus>(
    `/pipeline-runs/${encodeURIComponent(workflowId)}`,
  );

export const getConfigSetDefaults = () =>
  request<ConfigSetDefaults>("/config-sets/defaults");
export const getConfigSets = () => request<ConfigSet[]>("/config-sets");
export const getConfigSet = (id: string) =>
  request<ConfigSet>(`/config-sets/${encodeURIComponent(id)}`);
export const saveConfigSet = (data: ConfigSetInput, id?: string) =>
  request<ConfigSet>(id ? `/config-sets/${encodeURIComponent(id)}` : "/config-sets", {
    method: id ? "PUT" : "POST",
    body: JSON.stringify(data),
  });
export const deleteConfigSet = (id: string) =>
  request<void>(`/config-sets/${encodeURIComponent(id)}`, { method: "DELETE" });
export const getPipelines = () => request<Pipeline[]>("/pipelines");
export const getPipeline = (id: string) =>
  request<Pipeline>(`/pipelines/${encodeURIComponent(id)}`);
export const savePipeline = (data: PipelineInput, id?: string) =>
  request<Pipeline>(id ? `/pipelines/${encodeURIComponent(id)}` : "/pipelines", {
    method: id ? "PUT" : "POST",
    body: JSON.stringify(data),
  });
export const runPipeline = (id: string) =>
  request<PipelineRunRecord>(`/pipelines/${encodeURIComponent(id)}/runs`, { method: "POST" });
export const deletePipeline = (id: string) =>
  request<void>(`/pipelines/${encodeURIComponent(id)}`, { method: "DELETE" });
export const getPipelineRun = (workflowId: string) =>
  request<PipelineRunRecord>(`/pipelines/runs/${encodeURIComponent(workflowId)}`);
export const getExternalBuckets = (region: string) =>
  request<string[]>(`/storage/external/buckets?region=${encodeURIComponent(region)}`);
export const getExternalRegions = () =>
  request<string[]>("/storage/external/regions");
export const getExternalFolders = (bucket: string, region: string, prefix = "") =>
  request<string[]>(`/storage/external/folders?bucket=${encodeURIComponent(bucket)}&region=${encodeURIComponent(region)}&prefix=${encodeURIComponent(prefix)}`);

export const getTasks = (query = "") => request<TaskRecord[]>(
  `/tasks${query ? `?q=${encodeURIComponent(query)}` : ""}`,
);
export const createTask = (data: TaskInput) =>
  request<TaskRecord>("/tasks", {
    method: "POST",
    body: JSON.stringify(data),
  });
export const getTask = (id: string) =>
  request<TaskRecord>(`/tasks/${encodeURIComponent(id)}`);
export const setTaskExecutionPolicy = (id: string, data: TaskExecutionPolicyInput) =>
  request<TaskRecord>(`/tasks/${encodeURIComponent(id)}/execution-policy`, {
    method: "PUT",
    body: JSON.stringify(data),
  });
export const setTaskDescription = (id: string, description: string) =>
  request<TaskRecord>(`/tasks/${encodeURIComponent(id)}/description`, {
    method: "PUT",
    body: JSON.stringify({ description }),
  });
export const deleteTask = (id: string) =>
  request<void>(`/tasks/${encodeURIComponent(id)}`, { method: "DELETE" });
export const saveTaskArtifact = (id: string, content: string, arguments_schema: Record<string, unknown> | null = null) =>
  request<TaskRecord>(`/tasks/${encodeURIComponent(id)}/artifacts`, {
    method: "POST",
    body: JSON.stringify({ content, arguments_schema }),
  });
export const approveTaskArtifact = (taskId: string, artifactId: string) =>
  request<TaskArtifact>(`/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(artifactId)}/approve`, { method: "POST" });
export const setTaskArtifactEnabled = (taskId: string, artifactId: string, enabled: boolean) =>
  request<TaskArtifact>(`/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(artifactId)}/enabled`, {
    method: "PUT", body: JSON.stringify({ enabled }),
  });
export const deleteTaskArtifact = (taskId: string, artifactId: string) =>
  request<TaskRecord>(
    `/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(artifactId)}`,
    { method: "DELETE" },
  );
export const sendTaskMessage = (id: string, data: TaskMessageInput) =>
  request<TaskRecord>(`/tasks/${encodeURIComponent(id)}/messages`, {
    method: "POST",
    body: JSON.stringify(data),
  });

export const importTaskToN8n = (id: string, artifactId: string) =>
  request<{ workflow_id: string; name: string; url: string }>(
    `/tasks/${encodeURIComponent(id)}/import-to-n8n`,
    {
      method: "POST",
      body: JSON.stringify({ artifact_id: artifactId }),
    },
  );

export const externalSourceUrl = (source: ExternalS3Source) =>
  `s3://${source.bucket}/${source.folder ? `${source.folder.replace(/^\/+|\/+$/g, "")}/` : ""}`;

export const sendRcaMessage = (
  messages: import("../types/api").RcaMessage[],
  reviewArguments = false,
  redactEvidence = true,
  investigationId?: string,
  mode?: import("../types/api").RcaMode,
  requestId?: string,
  model?: string,
  reasoningModel?: string,
  rawlogCorrelationModel?: string,
  skillNames: string[] = [],
  promptSet?: { id: string; revision_id: string },
  promptSetSourceRequestId?: string,
  rawlogCorrelationSkillNames: string[] = [],
  skillSelections?: import("../types/api").SkillSelection[],
  rawlogCorrelationSkillSelections?: import("../types/api").SkillSelection[],
) => request<import("../types/api").RcaAnswer>("/rca/chat", {
  method: "POST", body: JSON.stringify({
    messages, review_arguments: reviewArguments, redact_evidence: redactEvidence,
    investigation_id: investigationId || null, mode, model, reasoning_model: reasoningModel,
    rawlog_correlation_model: rawlogCorrelationModel,
    ...(skillSelections === undefined ? { skill_names: skillNames } : { skill_selections: skillSelections }),
    ...(rawlogCorrelationSkillSelections === undefined
      ? { rawlog_correlation_skill_names: rawlogCorrelationSkillNames }
      : { rawlog_correlation_skill_selections: rawlogCorrelationSkillSelections }),
    prompt_set_id: promptSet?.id, prompt_set_revision_id: promptSet?.revision_id,
    prompt_set_source_request_id: promptSetSourceRequestId,
    request_id: requestId,
  }),
});
export const getRcaSkills = (category: import("../types/api").RcaSkillCategory = "investigation") =>
  request<import("../types/api").RcaSkills>(`/rca/skills?category=${encodeURIComponent(category)}`);
export const getRcaProfiles = () => request<import("../types/api").RcaProfiles>("/rca/profiles");
export const getRcaProgress = (requestId: string, signal?: AbortSignal) =>
  request<import("../types/api").RcaLiveProgress>(`/rca/chat/${encodeURIComponent(requestId)}/progress`, { signal });
export const stopRcaRequest = (requestId: string) =>
  request<import("../types/api").RcaStopAnswer>(`/rca/chat/${encodeURIComponent(requestId)}/stop`, { method: "POST" });
export const confirmRcaCollector = (requestId: string, confirmationId: string, approved: boolean, reviewedArguments?: Record<string, unknown>) =>
  request<import("../types/api").RcaAnswer>(`/rca/chat/${encodeURIComponent(requestId)}/confirm`, {
    method: "POST", body: JSON.stringify({ confirmation_id: confirmationId, approved, arguments: reviewedArguments }),
  });

export const regenerateRcaExplanation = (requestId: string, reasoningModel?: string) =>
  request<import("../types/api").RcaAnswer>(
    `/rca/chat/${encodeURIComponent(requestId)}/explanation/regenerate`,
    { method: "POST", body: JSON.stringify({ reasoning_model: reasoningModel }) },
  );

export const reviewRcaExplanation = (requestId: string, reasoningModel?: string) =>
  request<import("../types/api").RcaAnswer>(`/rca/chat/${encodeURIComponent(requestId)}/explanation/review`, {
    method: "POST", body: JSON.stringify({ reasoning_model: reasoningModel }),
  });

export const retryRcaExplanation = (requestId: string, reasoningModel?: string) =>
  request<import("../types/api").RcaAnswer>(`/rca/chat/${encodeURIComponent(requestId)}/explanation/retry`, {
    method: "POST", body: JSON.stringify({ reasoning_model: reasoningModel }),
  });

export const getBuiltinTasks = () =>
  request<import("../types/api").BuiltinTask[]>("/builtin-tasks");
export const setBuiltinTaskEnabled = (name: string, enabled: boolean) =>
  request<{ name: string; enabled: boolean }>(`/builtin-tasks/${encodeURIComponent(name)}/enabled`, {
    method: "PUT", body: JSON.stringify({ enabled }),
  });
export const setBuiltinTaskPolicy = (name: string, execution_policy: import("../types/api").TaskExecutionPolicy) =>
  request<{ name: string; execution_policy: import("../types/api").TaskExecutionPolicy }>(`/builtin-tasks/${encodeURIComponent(name)}/execution-policy`, {
    method: "PUT", body: JSON.stringify({ execution_policy }),
  });

export const setBuiltinTaskApproved = (name: string, approved: boolean) =>
  request<{ name: string; approved: boolean }>(`/builtin-tasks/${encodeURIComponent(name)}/approved`, {
    method: "PUT", body: JSON.stringify({ approved }),
  });

export const getBuiltinTaskSource = (name: string) =>
  request<import("../types/api").BuiltinTaskSource>(`/builtin-tasks/${encodeURIComponent(name)}/source`);


export const getRcaHistory = (query: URLSearchParams) =>
  request<import("../types/api").RcaHistoryPage>(`/rca/history?${query.toString()}`);
export const getRcaHistoryDetail = (id: string) =>
  request<import("../types/api").RcaHistoryDetail>(`/rca/history/${encodeURIComponent(id)}`);

export const getRemediationProfiles = (signal?: AbortSignal) =>
  request<import("../types/api").RemediationProfiles>("/remediations/profiles", { signal });
export const getRemediationSources = (investigationId: string, offset = 0, signal?: AbortSignal) =>
  request<{ items: import("../types/api").RemediationSource[]; next_offset: number | null }>(
    `/remediations/sources?investigation_id=${encodeURIComponent(investigationId)}&offset=${offset}`, { signal });
export const createRemediation = (body: {
  submission_id: string; investigation_id: string; source_request_id: string; explanation_attempt_id: string | null;
  title: string; instructions: string; model: string | null; redact_evidence: boolean; skill_names?: string[];
  include_rollback?: boolean; include_verification?: boolean;
  skill_selections?: import("../types/api").SkillSelection[];
}) => request<import("../types/api").RemediationDetail>("/remediations", { method: "POST", body: JSON.stringify(body) });
export const listRemediations = (query: URLSearchParams, signal?: AbortSignal) =>
  request<{ items: import("../types/api").RemediationListItem[]; next_offset: number | null }>(
    `/remediations?${query.toString()}`, { signal });
export const getRemediation = (id: string, revisionId = "", signal?: AbortSignal) =>
  request<import("../types/api").RemediationDetail>(`/remediations/${encodeURIComponent(id)}${revisionId ? `?revision_id=${encodeURIComponent(revisionId)}` : ""}`, { signal });
export const getRemediationProgress = (id: string, revisionId = "", signal?: AbortSignal) =>
  request<import("../types/api").RemediationDetail>(`/remediations/${encodeURIComponent(id)}/progress${revisionId ? `?revision_id=${encodeURIComponent(revisionId)}` : ""}`, { signal });
export const stopRemediationPlan = (id: string, revisionId: string, signal?: AbortSignal) =>
  request<import("../types/api").RemediationDetail>(
    "/remediations/" + encodeURIComponent(id) + "/revisions/" + encodeURIComponent(revisionId) + "/stop",
    { method: "POST", signal });
export const reviseRemediation = (id: string, body: {
  submission_id: string; base_revision_id: string; instructions: string; model?: string; skill_names?: string[];
  skill_selections?: import("../types/api").SkillSelection[];
  edited_plan?: import("../types/api").RemediationPlan;
  preparation?: import("../types/api").RemediationPreparationOptions;
}) => request<import("../types/api").RemediationDetail>(`/remediations/${encodeURIComponent(id)}/revisions`, { method: "POST", body: JSON.stringify(body) });

export const getRemediationPreparation = (id: string, revision: string, signal?: AbortSignal) =>
  request<import("../types/api").RemediationPreparation>(`/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/preparation`, { signal });
export const listRemediationPreparationTasks = (id: string, revision: string, kind: import("../types/api").RemediationTaskKind, q = "", offset = 0, signal?: AbortSignal) =>
  request<{ tasks: import("../types/api").RemediationTaskOption[]; next_offset: number | null }>(
    `/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/preparation/tasks?${new URLSearchParams({ kind, q, offset: String(offset) })}`, { signal });
export const listRemediationArgumentValues = (id: string, revision: string, query: {
  task_ref: string; path: import("../types/api").ArgumentPath; scope: "suggested" | "rca" | "plan"; search: string; offset: number
}, signal?: AbortSignal) =>
  request<{ items: import("../types/api").EvidenceCandidate[]; limited: boolean; next_offset: number | null }>(
    `/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/preparation/argument-values`,
    { method: "POST", signal, body: JSON.stringify(query) });
export const inspectRemediationPreparationTask = (id: string, revision: string, taskRef: string, signal?: AbortSignal) =>
  request<import("../types/api").RemediationTaskContract>(
    `/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/preparation/inspect-task`,
    { method: "POST", signal, body: JSON.stringify({ task_ref: taskRef }) });
export const decideRemediationApproval = (id: string, revision: string, body: import("../types/api").RemediationApprovalWrite, revoke = false) =>
  request<import("../types/api").RemediationDetail>(`/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/${revoke ? "revoke-approval" : "approve"}`, { method: "POST", body: JSON.stringify(body) });
export const listPlanExecutions = (id: string, query = new URLSearchParams(), signal?: AbortSignal) =>
  request<{ items: import("../types/api").RemediationExecutionSummary[]; next_offset: number | null; server_time: string }>(
    `/remediations/${encodeURIComponent(id)}/executions?${query}`, { signal });
export const listRemediationExecutions = (query: URLSearchParams, signal?: AbortSignal) =>
  request<import("../types/api").RemediationExecutionHistory>(`/remediations/executions?${query}`, { signal });
export const executeRemediation = (id: string, revision: string, body: import("../types/api").RemediationExecutionWrite) =>
  request<import("../types/api").RemediationExecutionDetail>(`/remediations/${encodeURIComponent(id)}/revisions/${encodeURIComponent(revision)}/executions`, { method: "POST", body: JSON.stringify(body) });
export const getRemediationExecution = (id: string, offset = 0, signal?: AbortSignal) =>
  request<import("../types/api").RemediationExecutionDetail>(`/remediations/executions/${encodeURIComponent(id)}?offset=${offset}&limit=50`, { signal });
export const stopRemediationExecution = (id: string) =>
  request<{ status: string }>(`/remediations/executions/${encodeURIComponent(id)}/stop`, { method: "POST" });

export type InvestigationListFilters = {q?: string; status?: string; created_from?: string; created_to?: string};
export const listInvestigations = (offset = 0, filters: InvestigationListFilters = {}) => {
  const query = new URLSearchParams({offset: String(offset)});
  for (const [key, value] of Object.entries(filters)) if (value) query.set(key, value);
  return request<import("../types/api").Investigation[]>(`/investigations?${query.toString()}`);
};
export const createInvestigation = (problem: string, reported_context: Record<string, unknown>) =>
  request<import("../types/api").Investigation>("/investigations", { method: "POST", body: JSON.stringify({problem, reported_context}) });
export const getInvestigation = (id: string) =>
  request<import("../types/api").Investigation>(`/investigations/${encodeURIComponent(id)}`);
export const investigationAction = <T = import("../types/api").Investigation>(id: string, action: string, body: unknown, method = "POST") =>
  request<T>(`/investigations/${encodeURIComponent(id)}/${action}`, {method, body: JSON.stringify(body)});
export const previewInvestigationSource = (id: string, source: string, offset = 0) =>
  request<import("../types/api").InvestigationPreview>(`/investigations/${encodeURIComponent(id)}/sources/${encodeURIComponent(source)}?offset=${offset}`);
export const defaultEvidenceExtensions = ["csv", "parquet", "json", "jsonl", "log", "txt"];
export const evidenceLabels: Record<string, string> = {
  "stage-a": "Stage A · Features", "stage-b": "Stage B · Anomalies",
  "stage-c": "Stage C · Incidents", "raw-logs": "Raw logs", other: "Other",
};
export function evidenceSelection(choice?: EvidenceTypeSummary) {
  return { evidence_type: choice?.id ?? "other", evidence_type_revision_id: choice?.revision.id };
}
function selectionQuery(choice?: EvidenceTypeSummary) {
  if (!choice) return "";
  return "&" + new URLSearchParams({ evidence_type: choice.id, evidence_type_revision_id: choice.revision.id });
}
function evidenceFiles(files: File[], choice: EvidenceTypeSummary | undefined, recordPath: string) {
  const body = new FormData();
  files.forEach(file => body.append("files", file, file.name));
  body.append("evidence_type", choice?.id ?? "other");
  if (choice) body.append("evidence_type_revision_id", choice.revision.id);
  body.append("record_path", recordPath);
  return body;
}

export function recordLocation(row: InvestigationRecord) {
  const loc = row.location ?? {};
  const line = loc.line_number ?? row.source_line_number;
  return [
    row.record_kind === "extraction_warning" && "Extraction warning",
    Array.isArray(loc.section) && loc.section.join(" / "),
    loc.page_number && "Page " + loc.page_number,
    loc.table_number && "Table " + loc.table_number,
    loc.row_number && "Row " + loc.row_number,
    loc.paragraph_number && "Paragraph " + loc.paragraph_number,
    loc.document_number && "Document " + loc.document_number,
    line && "Line " + line, loc.path,
  ].filter(Boolean).join(" · ");
}

export const uploadInvestigationFiles = (id: string, files: File[], choice: EvidenceTypeSummary | undefined, recordPath: string) => {
  const body = evidenceFiles(files, choice, recordPath);
  return requestMultipart<{sources: {id: string; status: string; name: string; error?: string}[]}>(`/investigations/${encodeURIComponent(id)}/sources/upload`, body);
};
export type InvestigationS3File = {uri: string; size: number; etag?: string};
export const resolveInvestigationS3 = (id: string, uris: string[], choice?: EvidenceTypeSummary) =>
  request<{files: InvestigationS3File[]; total_bytes: number}>(
    `/investigations/${encodeURIComponent(id)}/s3/resolve`, {method: "POST", body: JSON.stringify({uris, ...evidenceSelection(choice)})});
export const listInvestigationS3 = (id: string, uri: string, token = "", browse = false, choice?: EvidenceTypeSummary) =>
  request<{files: InvestigationS3File[]; folders?: {uri: string}[]; next_token: string | null}>(
    `/investigations/${encodeURIComponent(id)}/s3?uri=${encodeURIComponent(uri)}&browse=${browse}${selectionQuery(choice)}${token ? `&token=${encodeURIComponent(token)}` : ""}`);


export type IncidentS3File = {uri: string; size: number; etag?: string};
export type IncidentS3Listing = {files: IncidentS3File[]; folders?: {uri: string}[]; next_token: string | null};
export const listIncidents = (query: URLSearchParams) =>
  request<import("../types/api").Incident[]>("/incidents?" + query.toString());
export const deleteIncident = (id: string) =>
  request<void>("/incidents/" + encodeURIComponent(id), {method: "DELETE"});
export type IncidentImportSource = import("../types/api").InvestigationSource;
export type IncidentImportFile = {uri: string; size: number; etag?: string};
export type IncidentImportListing = {files: IncidentImportFile[]; folders?: {uri: string}[]; next_token: string | null};
export const listIncidentImportSources = () =>
  request<IncidentImportSource[]>("/incidents/import/sources");
export const previewIncidentImportSource = (source: string, offset = 0) =>
  request<import("../types/api").IncidentImportPreview>(`/incidents/import/sources/${encodeURIComponent(source)}?offset=${offset}`);
export const createIncidentsFromImport = (source: string, record_numbers: number[]) =>
  request<{incident_ids: string[]; created_or_linked: number}>(`/incidents/import/sources/${encodeURIComponent(source)}/create`, {
    method: "POST", body: JSON.stringify({record_numbers}),
  });
export const uploadIncidentImportFiles = (files: File[], recordPath = "") => {
  const body = new FormData();
  files.forEach(file => body.append("files", file, file.name));
  body.append("record_path", recordPath);
  return requestMultipart<{sources: {id: string; status: string; name: string; record_count?: number; error?: string}[]}>("/incidents/import/upload", body);
};
export const listIncidentImportS3 = (uri: string, token = "", browse = true) =>
  request<IncidentImportListing>(`/incidents/import/s3?uri=${encodeURIComponent(uri)}&browse=${browse}${token ? `&token=${encodeURIComponent(token)}` : ""}`);
export const resolveIncidentImportS3 = (uris: string[]) =>
  request<{files: IncidentImportFile[]; total_bytes: number}>("/incidents/import/s3/resolve", {
    method: "POST", body: JSON.stringify({uris}),
  });
export const importIncidentS3Files = (objects: IncidentImportFile[], recordPath = "") =>
  request<{sources: {id: string; status: string; name: string; record_count?: number; error?: string}[]}>("/incidents/import/s3", {
    method: "POST", body: JSON.stringify({objects, record_path: recordPath || null}),
  });

export const createIncident = (payload: {
  incident_id: string; summary: string; start_time: string; end_time: string | null;
  severity: string; primary_service: string; services: string[];
}) => request<import("../types/api").Incident>("/incidents", {
  method: "POST", body: JSON.stringify(payload),
});
export const resolveIncident = (id: string, end_time: string) =>
  request<import("../types/api").Incident>("/incidents/" + encodeURIComponent(id) + "/resolve", {
    method: "POST", body: JSON.stringify({end_time}),
  });
export const getIncident = (id: string) =>
  request<import("../types/api").Incident>("/incidents/" + encodeURIComponent(id));
export const incidentAction = <T = import("../types/api").Incident>(id: string, action: string, body: unknown, method = "POST") =>
  request<T>("/incidents/" + encodeURIComponent(id) + "/" + action, {method, body: JSON.stringify(body)});
export const addIncidentCollectorEvidence = (id: string, tool_call_id: string) =>
  request<import("../types/api").Incident>("/incidents/" + encodeURIComponent(id) + "/sources/collector", {
    method: "POST", body: JSON.stringify({tool_call_id}),
  });
export const previewIncidentSource = (id: string, source: string, offset = 0) =>
  request<import("../types/api").InvestigationPreview>("/incidents/" + encodeURIComponent(id) + "/sources/" + encodeURIComponent(source) + "?offset=" + offset);
export const uploadIncidentFiles = (id: string, files: File[], choice: EvidenceTypeSummary | undefined, recordPath = "") => {
  const body = evidenceFiles(files, choice, recordPath);
  return requestMultipart<{sources: {id: string; status: string; name: string; error?: string}[]}>( "/incidents/" + encodeURIComponent(id) + "/sources/upload", body);
};
export const listIncidentS3 = (id: string, uri: string, choice?: EvidenceTypeSummary, token = "") =>
  request<IncidentS3Listing>("/incidents/" + encodeURIComponent(id) + "/s3?uri=" + encodeURIComponent(uri)
    + selectionQuery(choice) + (token ? "&token=" + encodeURIComponent(token) : ""));
export const resolveIncidentS3 = (id: string, uris: string[], choice?: EvidenceTypeSummary) =>
  request<{files: IncidentS3File[]; total_bytes: number}>("/incidents/" + encodeURIComponent(id) + "/s3/resolve", {
    method: "POST", body: JSON.stringify({uris, ...evidenceSelection(choice)}),
  });
export const importIncidentS3 = (id: string, objects: IncidentS3File[], choice: EvidenceTypeSummary | undefined, recordPath = "") =>
  request<{sources: {id: string; status: string; name: string; error?: string}[]}>( "/incidents/" + encodeURIComponent(id) + "/sources/s3", {
    method: "POST", body: JSON.stringify({objects, ...evidenceSelection(choice), record_path: recordPath || null}),
  });

export const getPromptSetCatalog = (signal?: AbortSignal) =>
  request<import("../types/api").PromptSetCatalogResponse>("/prompt-sets/catalog", { signal });
export const listPromptSets = (q = "", offset = 0, signal?: AbortSignal) =>
  request<import("../types/api").PromptSetListing>(`/prompt-sets?${new URLSearchParams({ q, offset: String(offset), limit: "24" })}`, { signal });
export const getPromptSet = (id: string, revisionId?: string, signal?: AbortSignal) =>
  request<import("../types/api").PromptSetDetail>(`/prompt-sets/${encodeURIComponent(id)}${revisionId ? "?revision_id=" + encodeURIComponent(revisionId) : ""}`, { signal });
export const createPromptSet = (body: { name: string; description: string; source_set_id: string; source_revision_id: string }) =>
  request<import("../types/api").PromptSetDetail>("/prompt-sets", { method: "POST", body: JSON.stringify(body) });
export const savePromptSetRevision = (id: string, body: { base_revision_id: string; prompts: Record<string, string>; description: string }) =>
  request<import("../types/api").PromptSetDetail>(`/prompt-sets/${encodeURIComponent(id)}/revisions`, { method: "POST", body: JSON.stringify(body) });
export const validatePromptSet = (prompts: Record<string, string>) =>
  request<import("../types/api").PromptValidation>("/prompt-sets/validate", { method: "POST", body: JSON.stringify({ prompts }) });
export const deletePromptSet = (id: string) =>
  request<{ id: string; deleted_at: string; retained_revisions: boolean }>(`/prompt-sets/${encodeURIComponent(id)}`, { method: "DELETE" });


export const getSkillCatalog = (signal?: AbortSignal) =>
  request<import("../types/api").SkillCatalog>("/skills/catalog", { signal });
export const listSkills = (category: import("../types/api").SkillCategory, q = "", offset = 0,
  origin: import("../types/api").SkillOrigin = "all", status = "", signal?: AbortSignal, readyOnly = false) =>
  request<import("../types/api").SkillListing>(`/skills?${new URLSearchParams({ category, q, offset: String(offset), limit: "24", origin, ...(status ? { status } : {}), ...(readyOnly ? { ready_only: "true" } : {}) })}`, { signal });
export const getSkill = (id: string, revisionId?: string, signal?: AbortSignal) =>
  request<import("../types/api").SkillDetail>(`/skills/${encodeURIComponent(id)}${revisionId ? "?revision_id=" + encodeURIComponent(revisionId) : ""}`, { signal });
export const buildSkillDocument = (metadata: import("../types/api").SkillMetadata, instructions: string, signal?: AbortSignal) =>
  request<{ path: string; text: string }>("/skills/build-document", { method: "POST", body: JSON.stringify({ metadata, instructions }), signal });
export const inspectSkill = (body: import("../types/api").SkillPackageInput, signal?: AbortSignal) =>
  request<import("../types/api").SkillInspection>("/skills/inspect", { method: "POST", body: JSON.stringify(body), signal });
export const validateSkill = (body: import("../types/api").SkillPackageInput, signal?: AbortSignal) =>
  request<import("../types/api").SkillValidation>("/skills/validate", { method: "POST", body: JSON.stringify(body), signal });
export const createSkill = (body: import("../types/api").SkillPackageInput) =>
  request<import("../types/api").SkillDetail>("/skills", { method: "POST", body: JSON.stringify(body) });
export const cloneSkill = (id: string, name: string, sourceRevisionId?: string) =>
  request<import("../types/api").SkillDetail>(`/skills/${encodeURIComponent(id)}/clone`, { method: "POST", body: JSON.stringify({ name, source_revision_id: sourceRevisionId }) });
export const saveSkillRevision = (id: string, baseRevisionId: string, resources: Record<string, string>) =>
  request<import("../types/api").SkillDetail>(`/skills/${encodeURIComponent(id)}/revisions`, { method: "POST", body: JSON.stringify({ base_revision_id: baseRevisionId, resources }) });
export const deleteSkill = (id: string) =>
  request<{ id: string; deleted_at: string; retained_revisions: boolean }>(`/skills/${encodeURIComponent(id)}`, { method: "DELETE" });


export const collectRemediationInputs = (id: string, revision: string, step: string, submission: string, signal?: AbortSignal) =>
  request<import("../types/api").RemediationInputCollection>(
    "/remediations/" + encodeURIComponent(id) + "/revisions/" + encodeURIComponent(revision) +
    "/preparation/steps/" + encodeURIComponent(step) + "/collect",
    { method: "POST", body: JSON.stringify({ submission_id: submission }), signal });
export const getRemediationInputCollection = (id: string, revision: string, collection: string, signal?: AbortSignal) =>
  request<import("../types/api").RemediationInputCollection>(
    "/remediations/" + encodeURIComponent(id) + "/revisions/" + encodeURIComponent(revision) +
    "/preparation/collections/" + encodeURIComponent(collection), { signal });

const evidenceTypesPath = "/evidence-types";
const evidenceTypePath = (id: string) => evidenceTypesPath + "/" + encodeURIComponent(id);

export function listEvidenceTypes(query: string, origin: EvidenceTypeOrigin, offset: number, signal?: AbortSignal) {
  const filters = new URLSearchParams({ query, origin, offset: String(offset), limit: "24" });
  return request<EvidenceTypeListing>(evidenceTypesPath + "?" + filters, { signal });
}

export function getEvidenceType(id: string, revisionId?: string, signal?: AbortSignal) {
  const revision = revisionId ? "?revision_id=" + encodeURIComponent(revisionId) : "";
  return request<EvidenceTypeDetail>(evidenceTypePath(id) + revision, { signal });
}

export function previewEvidenceType(file: File, options: EvidencePreviewOptions, signal: AbortSignal) {
  const body = new FormData();
  body.append("file", file);
  body.append("options", JSON.stringify(options));
  return requestMultipart<EvidenceParsingResult>(evidenceTypesPath + "/preview", body, signal);
}

export const validateEvidenceType = (definition: EvidenceTypeDefinition) =>
  request<{ valid: true; definition: EvidenceTypeDefinition; content_sha256: string }>(
    evidenceTypesPath + "/validate", { method: "POST", body: JSON.stringify(definition) });

export const createEvidenceType = (definition: EvidenceTypeDefinition) =>
  request<EvidenceTypeDetail>(evidenceTypesPath, { method: "POST", body: JSON.stringify(definition) });

export const saveEvidenceTypeRevision = (id: string, baseRevisionId: string, definition: EvidenceTypeDefinition) =>
  request<EvidenceTypeDetail>(evidenceTypePath(id) + "/revisions", {
    method: "POST", body: JSON.stringify({ base_revision_id: baseRevisionId, definition }),
  });

export const cloneEvidenceType = (id: string, name: string, sourceRevisionId: string) =>
  request<EvidenceTypeDetail>(evidenceTypePath(id) + "/clone", {
    method: "POST", body: JSON.stringify({ name, source_revision_id: sourceRevisionId }),
  });

export const deleteEvidenceType = (id: string, baseRevisionId: string) =>
  request<{ id: string; deleted_at: string; retained_revisions: boolean }>(
    evidenceTypePath(id) + "?base_revision_id=" + encodeURIComponent(baseRevisionId), { method: "DELETE" });
