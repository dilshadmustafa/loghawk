export type RunMode = "train" | "detect" | "train-detect";
export type PhaseMode = RunMode;
export type TaskArtifactType = "n8n" | "python" | "bash" | "powershell" | "windows-cmd";
export type TaskKind = "general" | "remediation" | "rollback" | "collector";
export type TaskExecutionPolicy = "manual" | "ai-assisted" | "auto-approved" | "disabled";

export interface TaskMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export interface TaskArtifact {
  arguments_schema?: Record<string, unknown> | null;
  id: string;
  version: number;
  content: string;
  created_at: string;
  approved: boolean;
  enabled: boolean;
  approved_by: string | null;
  approved_at: string | null;
}

export interface TaskRecord {
  id: string;
  name: string;
  description: string;
  userid: string | null;
  category: string;
  task_kind: TaskKind;
  execution_policy: TaskExecutionPolicy;
  artifact_type: TaskArtifactType;
  created_at: string;
  updated_at: string;
  messages?: TaskMessage[];
  latest_artifact?: TaskArtifact | null;
  artifacts?: TaskArtifact[];
  draft_artifact?: string | null;
}

export interface TaskInput {
  name: string;
  description: string;
  category: string;
  task_kind: TaskKind;
  execution_policy: TaskExecutionPolicy;
  artifact_type: TaskArtifactType;
}

export interface TaskDescriptionInput {
  description: string;
}

export interface TaskExecutionPolicyInput {
  execution_policy: TaskExecutionPolicy;
}

export interface TaskMessageInput {
  content: string;
}

export interface ExternalS3Source {
  bucket: string;
  folder: string;
  region: string;
}

export interface ConfigSet {
  id: string;
  name: string;
  external_data_use: boolean;
  source_bucket: string | null;
  source_batch: string | null;
  train_sources: ExternalS3Source[];
  detect_sources: ExternalS3Source[];
  output_bucket: string;
  output_batch: string;
  created_at: string;
  updated_at: string;
}

export interface ConfigSetDefaults {
  external_data_use: boolean;
  output_bucket: string;
  output_batch: string;
}

export interface ConfigSetInput {
  name: string;
  external_data_use: boolean;
  source_bucket?: string | null;
  source_batch?: string | null;
  train_sources: ExternalS3Source[];
  detect_sources: ExternalS3Source[];
  output_bucket?: string | null;
  output_batch?: string | null;
}

export interface Pipeline {
  id: string;
  name: string;
  config_set_id: string;
  config_set_name: string;
  run_mode: RunMode;
  latest_run: PipelineRunRecord | null;
}

export interface PipelineInput {
  name: string;
  config_set_id: string;
  run_mode: RunMode;
}

export interface PipelineRunRecord {
  id?: string;
  pipeline_id?: string;
  workflow_id: string;
  temporal_run_id: string | null;
  status: string;
  started_at: string;
  completed_at: string | null;
  error: string | null;
  pipeline_name?: string;
  config_set_name?: string;
  run_mode?: RunMode;
  temporal_ui_url?: string;
}

export interface BatchInfo {
  name: string;
  train_available: boolean;
  raw_available: boolean;
}

export interface PipelineRunStarted {
  workflow_id: string;
  mode: RunMode;
  status: string;
}

export interface PipelineRunStatus {
  workflow_id: string;
  run_id: string | null;
  status: string;
}

export type RagJobStatus = "QUEUED" | "RUNNING" | "COMPLETED" | "PARTIAL" | "FAILED";

export interface RagIngestionJob {
  id: string;
  userid: string | null;
  kind: "UPLOAD" | "WEB";
  status: RagJobStatus;
  source: string;
  files_total: number;
  files_processed: number;
  chunks_indexed: number;
  error: string | null;
  warnings: string[];
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface RagAnswer {
  answer: string;
  sources: { reference: string; source: string }[];
}

export type RcaMode = "quality" | "balanced" | "performance";
export interface RcaLimits {
  MAX_MODEL_TURNS: number;
  MAX_DISCOVERY_CALLS: number;
  MAX_EXECUTION_REQUESTS: number;
  MAX_RAG_SEARCHES: number;
  MAX_RAW_CORRELATION_CALLS?: number;
  MAX_EVIDENCE_READS?: number;
}
export interface RcaProfile {
  mode: RcaMode;
  label: string;
  description: string;
  limits: RcaLimits;
  preset_limits: RcaLimits;
  limited_by_configuration: boolean;
}
export interface RcaProfiles {
  max_selected_skills: number;
  default_mode: RcaMode;
  profiles: RcaProfile[];
  models: string[];
  default_model: string;
  reasoning_models: string[];
  default_reasoning_model: string;
  rawlog_correlation_models?: string[];
  default_rawlog_correlation_model?: string;
}
export interface RcaProgressEvent {
  id: string; collector_name: string; collector_version: string; tool_type?: string;
  status: string; arguments: Record<string, unknown> | null; run_id: string | null;
  started_at: string; completed_at: string | null; summary: string;
}
export interface RcaProgressInvocation {
  id: string; stage: string; invocation_number: number; status: string;
  tool_call_id?: string | null; configured_model?: string | null;
  started_at: string; completed_at: string | null; duration_ms: number | null;
  error_text: string | null;
  settings: { effective_timeout_seconds?: number; context_preparation?: Record<string, unknown> } | null;
}
export interface RcaLiveProgress {
  snapshot_stale?: boolean;
  investigation_id?: string;
  request_id: string; status: string; revision: string;
  created_at: string; updated_at: string; server_time: string;
  settings: Record<string, unknown> | null;
  live_progress: Record<string, unknown> | null;
  events: RcaProgressEvent[]; invocations: RcaProgressInvocation[];
  answer?: RcaAnswer;
  pending?: RcaAnswer["pending"];
}
export interface RcaMessage { role: "user" | "assistant"; content: string; }
export interface RcaLoopProgress {
  model_turns: number;
  discovery_calls: number;
  execution_requests: number;
  knowledge_searches: number;
  evidence_reads?: number;
  raw_correlation_calls?: number;
  raw_correlation_remaining_seconds?: number;
  limits: Record<string, number>;
  remaining_seconds: number;
  partial: boolean;
  stop_reason: string;
}
export interface RcaAssessment {
  observations: { text: string; references: string[] }[];
  hypotheses: { text: string; references: string[] }[];
  contradictions: { text: string; references: string[] }[];
  missing_evidence: string[];
  conclusion: { text: string; references: string[] };
  next_steps: string[];
}
export interface RcaRawCorrelationIssue {
  location: string;
  error: string;
  rejected_labels?: string[];
}

export interface RcaRawCorrelationReport {
  validation_scope?: {
    identifier_checks: "PASSED" | "NO_VALID_CHAIN" | "NOT_EVALUATED";
    validated_chain_count: number;
    causal_interpretation_verified: boolean;
    limitation_claims_verified: boolean;
  };
  correlations?: {
    identifier_value: string;
    events: { reference: string; identifier_path: string }[];
    interpretation: string;
    uncertainties: string[];
  }[];
  correlation_limitations?: string[];
  validation_issues?: RcaRawCorrelationIssue[];
  correction?: {
    status: string;
    attempts: number;
    reason?: string;
    initial_validation_issues?: RcaRawCorrelationIssue[];
    validation_issues?: RcaRawCorrelationIssue[];
    validated_chain_count?: number;
  };
  notice?: string;
  coverage?: Record<string, unknown>;
  assessment?: RcaAssessment | null;
  supporting_records?: Record<string, unknown>[];
  windows?: Record<string, unknown>[];
  next_cursor?: string | null;
  error?: string;
  status?: string;
}
export interface RcaExecutionSummary {
  loop_progress?: RcaLoopProgress | null;
  assessment?: RcaAssessment | null;
  assessment_citations?: Record<string, string>;
  request_id: string;
  request_status: string;
  discovery_calls: number;
  succeeded: number;
  failed: number;
  rejected: number;
  cancelled: number;
  running: number;
  awaiting_confirmation: boolean;
  evidence_redaction_enabled: boolean;
  summary: string;
  events: {
    tool_type?: string;
    call_id?: string;
    collector: string;
    version: string;
    status: string;
    run_id: string | null;
    reason: string | null;
    arguments?: Record<string, unknown> | null;
    evidence?: string | null;
    raw_correlation?: RcaRawCorrelationReport | null;
  }[];
}
export interface RcaCitationWarning {
  section: string; claim_index: number; label: string; reason: string; message: string;
}
export interface RcaCitationReview {
  status: "NEEDS_CITATION_REVIEW"; warnings: RcaCitationWarning[];
}
export interface RcaAnswer {
  duplicate?: boolean;
  investigation_id?: string;
  explanation?: {
    status: "RUNNING" | "COMPLETED" | "FAILED" | "CANCELLED" | "NEEDS_CITATION_REVIEW";
    citation_review?: RcaCitationReview | null;
    can_retry: boolean;
    can_regenerate: boolean;
    can_review?: boolean;
    review_status?: string | null;
    review_unavailable_reason?: string | null;
    attempts: number;
  };
  execution?: RcaExecutionSummary;
  response: string;
  status?: string;
  request_id?: string;
  pending?: {
    collector: string;
    version: string | number;
    arguments: Record<string, unknown>;
    review_arguments?: boolean;
    confirmation_id: string;
  };
}

export interface RcaStopAnswer extends RcaAnswer {
  request_id: string;
  status: string;
}

export interface BuiltinTask {
  task_kind: TaskKind;
  artifact_type: string;
  name: string;
  display_name: string;
  description: string;
  version: string;
  approved: boolean;
  enabled: boolean;
  execution_policy: TaskExecutionPolicy;
  arguments_schema: Record<string, unknown>;
  updated_at: string;
}

export interface BuiltinTaskSource {
  name: string;
  display_name: string;
  version: string;
  filename: string;
  source: string;
  arguments_schema: Record<string, unknown>;
}


export interface RcaHistoryItem {
  id: string; userid: string; origin_software: string; status: string;
  created_at: string; updated_at: string; question_text: string | null;
  execution_summary: string; explanation_status: string | null;
}
export interface RcaHistoryPage {
  items: RcaHistoryItem[]; total: number; limit: number; offset: number;
}
export interface RcaHistoryEvent {
  tool_type?: string;
  raw_correlation?: RcaRawCorrelationReport | null;
  id: string; collector_name: string; collector_version: string; status: string;
  origin_userid: string; origin_software: string; origin: string;
  run_id: string | null; arguments: Record<string, unknown> | null;
  result_text: string | null; started_at: string; completed_at: string | null;
}
export interface RcaInvocation {
  id: string; stage: string; invocation_number: number; explanation_attempt_id: string | null;
  tool_call_id?: string | null;
  configured_model: string | null; returned_model: string | null; provider: string | null;
  settings: Record<string, unknown> | null; usage: Record<string, unknown> | null;
  started_at: string; completed_at: string | null; duration_ms: number | null;
  status: string; error_text: string | null;
}
export interface RcaEvidenceView {
  id: string; tool_call_id: string | null; invocation_id: string | null; stage: string; created_at: string;
  saved_evidence_chars: number | null; input_chars: number | null; output_chars: number;
  effective_limit_chars: number | null; transformation: Record<string, unknown> | null;
  model_evidence_text: string;
}
export interface RcaHistoryDetail {
  investigation?: {investigation_id: string; snapshot: Record<string, unknown>} | null;
  id: string; userid: string; origin_software: string; status: string;
  created_at: string; updated_at: string; question_text: string | null; response_text: string | null;
  settings: Record<string, unknown> | null; events: RcaHistoryEvent[];
  invocations: RcaInvocation[]; evidence_views: RcaEvidenceView[];
  execution: RcaExecutionSummary;
  explanation?: RcaAnswer["explanation"] | null;
}

export interface InvestigationSource {
  id: string; userid?: string; name: string; status: string; evidence_type: string; format: string;
  evidence_type_name?: string | null; evidence_type_revision_id?: string | null; record_path?: string | null;
  record_count: number; error?: string; sha256?: string; original_uri?: string;
  snapshot_uri?: string; mapping: Record<string, string>; tool_call_id?: string;
  is_directly_linked?: boolean | number;
}
export interface InvestigationRecord {
  record_kind?: string | null; location?: Record<string, unknown>;
  id: string; record_number: number; source_line_number?: number | null; original_record: Record<string, unknown>;
}
export interface Investigation {
  id: string; userid: string; problem: string; status: string;
  created_at: string; updated_at: string; can_modify: boolean;
  reported_context: Record<string, unknown>;
  incidents: {id: string; userid: string; source_incident_id: string; primary_details: Record<string, unknown>}[];
  sources: InvestigationSource[];
  evidence_links: Record<string, unknown>[];
  incident_evidence: {id: string; incident_id: string; source_id: string; selection: number[] | null; can_modify_attachment: boolean}[];
  findings: {id: string; content: string; origin: string; userid: string; created_at: string;
             request_id?: string; supersedes_id?: string; evidence: unknown[]}[];
  requests: {request_id: string; created_at: string; status: string | null; origin_software: string | null; evidence_removed: boolean}[];
}
export interface InvestigationPreview extends InvestigationSource {
  records: InvestigationRecord[]; next_offset: number | null;
}

export interface IncidentImportRecord extends InvestigationRecord {
  missing_incident_fields: string[];
}
export interface IncidentImportPreview extends InvestigationSource {
  records: IncidentImportRecord[]; next_offset: number | null;
}
export interface IncidentEvidenceSource extends InvestigationSource {
  is_attached: boolean;
  attachment_selection: number[] | null;
  attached_at?: string;
}

export type RemediationStatus = "QUEUED" | "PLANNING" | "READY_FOR_REVIEW" | "NEEDS_INPUT" | "FAILED" | "INTERRUPTED" | "CANCELLED";
export interface RemediationProfiles {
  models: string[]; default_model: string; limits: Record<string, number>;
  available_skills: RcaSkill[]; max_selected_skills: number;
}
export interface RemediationSource {
  request_id: string; status: string; created_at: string; has_assessment: boolean;
  explanation_attempts: { attempt_id: string; status?: string; model?: string; created_at?: string; started_at?: string; completed_at?: string }[];
}
export type RemediationExecutionMode = "dry_run" | "execute";
export interface RemediationReceiptInput {
  source: "remediation_completed_at" | "remediation_previous_state"; path: string[];
}
export interface RemediationAction {
  task_ref: string | null; arguments: Record<string, unknown>; unresolved_inputs: string[];
  missing_task_description: string | null; binding?: Record<string, unknown> | null;
  input_bindings?: Record<string, RemediationReceiptInput>;
  readiness?: string; blockers?: string[];
}
export interface RemediationVerificationPredicate {
  path: string; operator: string; value?: unknown;
}
export type RemediationVerificationCondition = RemediationVerificationPredicate | { all: RemediationVerificationPredicate[] };
export interface RemediationVerification {
  description: string; collector: RemediationAction | null;
  predicate: RemediationVerificationCondition | null; unresolved_inputs: string[]; contract_issues?: string[];
}
export interface RemediationStep {
  step_id: string; title: string; rationale: string; evidence_references: string[]; evidence_labels?: string[];
  target_description: string; depends_on: string[]; remediation: RemediationAction; rollback: RemediationAction | null;
  rollback_requested?: boolean; verification_requested?: boolean;
  rollback_unavailable_reason: string | null; required_previous_state: string[]; preconditions: string[];
  verification: RemediationVerification[]; verification_wait_seconds?: number; readiness?: string; blockers?: string[];
}
export interface RemediationPlan {
  argument_sources?: ArgumentSource[];
  title: string; summary: string; steps: RemediationStep[];
  alternatives: { title: string; rationale: string; evidence_references: string[]; replaces_steps: string[]; suggested_action: string }[];
  missing_evidence: string[]; status?: RemediationStatus; blockers?: string[]; citation_labels?: Record<string, string>;
  execution_mode?: RemediationExecutionMode; prepared_by?: string; prepared_at?: string;
  preparation_input_sources?: Record<string, { source_id: string; arguments: Record<string, string>; observed_at: string | null; label: string; run_id: string | null }>;
  source_review?: Record<string, unknown> | null;
}
export interface RemediationEvent {
  id: string; kind: string; status: string; title: string; created_at: string; completed_at: string | null;
  details: Record<string, unknown>;
}
export interface RemediationRevision {
  id: string; number: number; status: RemediationStatus; created_at: string; started_at: string | null;
  completed_at: string | null; heartbeat_at: string | null; stop_reason: string | null; instructions: string;
  settings: {
    model: string; limits: Record<string, number>; redact_evidence: boolean;
    skill_names?: string[];
    skill_selections?: SkillSelection[];
    skills?: SkillUsage[];
    [key: string]: unknown;
  };
  source_snapshot?: Record<string, unknown>; model_plan: RemediationPlan | null; plan: RemediationPlan | null;
  plan_sha256?: string;
}
export interface RemediationDetail {
  id: string; userid: string; title: string; investigation_id: string; created_at: string; updated_at: string;
  can_modify: boolean; revisions: Pick<RemediationRevision, "id" | "number" | "status" | "created_at">[];
  revision: RemediationRevision; events: RemediationEvent[];
  approval?: RemediationApproval; can_approve?: boolean; can_revoke_approval?: boolean;
  server_time?: string; verification_issues?: string[];
}
export interface RemediationApprovalDecision {
  id: string; decision: "APPROVED" | "REVOKED"; userid: string; role: string;
  plan_sha256: string; comment: string; created_at: string;
}
export interface RemediationApproval {
  status: string; decision: RemediationApprovalDecision | null;
  history?: RemediationApprovalDecision[]; history_has_more?: boolean;
}
export interface RemediationTaskOption {
  task_ref: string; name: string; version: string; kind?: string; task_kind: string;
  policy: string; description: string; enabled: boolean; approved: boolean; blockers: string[];
}
export type RemediationTaskKind = "remediation" | "rollback" | "verification";
export type ArgumentPath = (string | number)[];
export interface ArgumentLocation {
  step_id: string; task_ref: string; kind: RemediationTaskKind; check_index: number | null;
  path: ArgumentPath; candidate_id: string;
}
export interface EvidenceOrigin {
  scope: "rca" | "plan"; source_id: string; source_path: ArgumentPath;
  label: string; target: string; revision: number | null; observed_at: string | null; run_id: string | null;
}
export type ArgumentSource = ArgumentLocation & EvidenceOrigin;
export interface EvidenceCandidate extends EvidenceOrigin {
  candidate_id: string; path: ArgumentPath; group: string; value: unknown; conflict: boolean; problem: string;
}
export interface RemediationTaskContract {
  input_guide?: RemediationInputGuide | null;
  binding: RemediationTaskOption & { schema: Record<string, unknown> | null; [key: string]: unknown };
  contract_sha256: string; result_contract: Record<string, unknown> | null;
  verification_preset: {
    remediation_ref: string; defaults: RemediationLabVerificationCriteria;
    predicate: { all: RemediationVerificationPredicate[] }; title: string; notice: string;
  } | null;
}
export interface RemediationPreparationOptions {
  argument_sources?: ArgumentLocation[];
  reviewed_evidence_labels?: string[];
  mode: RemediationExecutionMode;
  task_selections?: { task_ref: string; contract_sha256: string }[];
  input_sources?: Record<string, string>;
  source_review?: { expected_basis_sha256: string; note?: string } | null;
}
export interface RemediationPreparation {
  max_steps: number; evidence_labels: Record<string, string>;
  base_revision_id: string; draft: RemediationPlan;
  guides: RemediationInputGuide[]; suggested_changes: boolean;
  verification_guides: RemediationVerificationGuide[];
  actions: { step_id: string; kind: string; check_index: number | null; task_ref: string | null; schema: Record<string, unknown> | null }[];
  mode: RemediationExecutionMode | null; dry_run_available: boolean;
  dry_run_unavailable_for: string[];
  source_review: { basis_sha256: string; limitations: string[] }; notice: string;
}
export interface RemediationApprovalWrite {
  submission_id: string; expected_plan_sha256: string; expected_decision_id: string | null; comment: string;
}
export interface RemediationExecutionWrite {
  submission_id: string; approval_id: string; expected_plan_sha256: string;
  operation: "execute" | "verify" | "rollback"; step_id: string | null;
  preconditions_confirmed: boolean; precondition_note: string; confirm_rollback: boolean;
}
export interface RemediationExecutionAction {
  id: string; execution_id: string; step_id: string; kind: string; check_index: number;
  task_ref: string; run_id: string; status: string; predicate_passed: boolean | null;
  timeout_seconds: number; late_result: boolean; created_at: string;
  started_at: string | null; completed_at: string | null;
  arguments?: Record<string, unknown>; binding?: Record<string, unknown>;
  result?: unknown; predicate?: unknown;
}
export interface RemediationExecutionSummary {
  id: string; plan_id: string; revision_id: string; approval_id: string; plan_sha256: string;
  userid: string; mode: RemediationExecutionMode; operation: string; status: string; step_ids: string[];
  stop_requested: boolean; stop_reason: string | null; created_at: string; updated_at: string;
  started_at: string | null; completed_at: string | null;
}
export interface RemediationExecutionHistoryItem extends RemediationExecutionSummary {
  plan_title: string; revision_number: number;
}
export interface RemediationExecutionHistory {
  items: RemediationExecutionHistoryItem[]; next_offset: number | null; server_time: string;
}
export interface RemediationExecutionDetail extends RemediationExecutionSummary {
  plan_title?: string; revision_number?: number;
  verification_summary?: { requested_steps: number; not_requested_steps: number };
  actions: RemediationExecutionAction[]; latest_action: RemediationExecutionAction | null;
  actions_has_more: boolean; actions_offset: number;
  steps: { revision_id: string; step_id: string; mode: string; status: string; updated_at: string }[];
  server_time: string; can_stop: boolean; lease_expired: boolean;
  preconditions: { confirmed_by: string; confirmed_at: string; note: string; step_ids: string[] };
}
export interface RemediationListItem {
  id: string; title: string; userid: string; investigation_id: string; status: RemediationStatus;
  revision_number: number; created_at: string; updated_at: string;
}
export interface Incident {
  id: string; userid: string; source_incident_id: string;
  primary_details: Record<string, unknown>; created_at: string; updated_at: string;
  can_modify: boolean;
  can_delete?: boolean;
  evidence_count?: number;
  investigations: {id: string; problem: string; status: string; created_at: string}[];
  sources: IncidentEvidenceSource[];
}

export interface RcaSkill { name: string; description: string; version: string }

// Prompt-set authoring limits count UTF-8 bytes, independently of model tokens.
export interface PromptSetLimits { max_prompt_bytes: number; max_collection_bytes: number }
export interface PromptCatalogEntry { path: string; title: string; purpose: string; stage: string; usage: string; required_markers: string[] }
export interface PromptCatalog { format_version: number; name: string; builtin: boolean; prompts: PromptCatalogEntry[] }
export interface PromptValidation {
  status: "READY" | "DRAFT"; total_bytes: number; limits: PromptSetLimits;
  errors: { path: string; message: string }[];
  prompts: { path: string; bytes: number; errors: string[]; sha256: string | null }[];
}
export interface PromptRevisionSummary {
  id: string; number: number; status: "READY" | "DRAFT"; content_sha256: string;
  created_by: string; created_at: string | null; base_revision_id?: string | null;
}
export interface PromptRevision extends PromptRevisionSummary { prompts: Record<string, string>; validation: PromptValidation }
export interface PromptSetSummary {
  id: string; name: string; description: string; userid: string; builtin: boolean;
  head_revision_id: string; ready_revision_id: string | null;
  created_at: string | null; updated_at: string | null; deleted_at: string | null;
  cloned_from_set_id: string | null; cloned_from_revision_id: string | null;
  revision: PromptRevisionSummary | null;
  permissions: { can_edit: boolean; can_delete: boolean; can_clone: boolean };
}
export interface PromptSetDetail extends PromptSetSummary {
  revision: PromptRevision; revisions: PromptRevisionSummary[];
  revision_count: number; omitted_revision_count: number; catalog: PromptCatalog; limits: PromptSetLimits;
  events?: { id: string; actor_userid: string; action: string; revision_id: string | null; created_at: string; details: Record<string, unknown> }[];
  omitted_event_count?: number;
}
export interface PromptSetListing { items: PromptSetSummary[]; total: number; offset: number; limit: number; limits: PromptSetLimits }
export interface PromptSetCatalogResponse {
  catalog: PromptCatalog; limits: PromptSetLimits;
  permissions: { can_create: boolean; can_validate: boolean; can_view: boolean };
}

export interface RcaPromptSetSelection {
  id: string; name: string; revision_id: string; revision_number: number;
  content_sha256: string; builtin: boolean; source_request_id?: string; captured_at?: string;
}

export type RcaSkillCategory = "investigation" | "raw_log_correlation";
export interface RcaSkills { skills: RcaSkill[] }


// Authoring and explicit runtime selection share these categories.
export type SkillCategory = "investigation" | "raw_log_correlation" | "remediation";
export interface SkillSelection { skill_id: string; revision_id: string }
export interface SkillUsage {
  name: string; version: string; package_sha256?: string;
  skill_id?: string; revision_id?: string; revision_number?: number; userid?: string; builtin?: boolean;
}
export interface SelectedSkill extends SkillSelection {
  name: string; userid: string; builtin: boolean; revision_number: number; version: string;
}
export type SkillStatus = "READY" | "DRAFT";
export type SkillOrigin = "all" | "mine" | "builtin";
export type SkillMetadata = Record<string, string | Record<string, string>>;
export interface SkillLimits {
  max_skill_bytes: number; max_reference_bytes: number; max_capability_bytes: number;
  max_package_bytes: number; max_references: number;
}
export interface SkillValidation {
  status: SkillStatus; category: SkillCategory; total_bytes: number; content_sha256: string;
  errors: { path: string; message: string }[];
  files: { path: string; bytes: number; sha256: string | null; errors: string[] }[];
  limits: SkillLimits;
}
export interface SkillCapabilities {
  version: 1; required_capabilities: string[]; optional_capabilities: string[];
  metric_contract?: { profile: string; metrics: { name: string; type: "counter" | "gauge" | "histogram_bucket"; labels: string[] }[] };
}
export interface SkillInspection {
  validation: SkillValidation;
  form: { metadata: SkillMetadata; instructions: string } | null;
  capabilities: SkillCapabilities | null; capabilities_editable: boolean;
}
export interface SkillRevisionSummary {
  id: string; number: number; base_revision_id: string | null; status: SkillStatus;
  content_sha256: string; created_by: string; created_at: string | null;
}
export interface SkillRevision extends SkillRevisionSummary {
  resources: Record<string, string>; validation: SkillValidation;
}
export interface SkillSummary {
  id: string; name: string; category: SkillCategory; userid: string; builtin: boolean;
  collection: string; description: string; version: string | null;
  head_revision_id: string; ready_revision_id: string | null;
  created_at: string | null; updated_at: string | null; deleted_at: string | null;
  cloned_from_skill_id: string | null; cloned_from_revision_id: string | null;
  revision: SkillRevisionSummary;
  permissions: { can_edit: boolean; can_delete: boolean; can_clone: boolean };
}
export interface SkillCloneSource {
  format_version: number; skill_id: string; revision_id: string; category: SkillCategory;
  name: string; userid: string; builtin: boolean; resources: Record<string, string>;
  validation: SkillValidation; content_sha256: string;
}
export interface SkillDetail extends SkillSummary {
  revision: SkillRevision; revisions: SkillRevisionSummary[]; clone_source: SkillCloneSource | null;
  revision_count: number; omitted_revision_count: number; limits: SkillLimits;
  events: { id: string; actor_userid: string; action: string; revision_id: string | null; created_at: string; details: Record<string, unknown> }[];
  omitted_event_count: number;
}
export interface SkillListing { items: SkillSummary[]; total: number; offset: number; limit: number; limits: SkillLimits }
export interface SkillCatalog {
  categories: { id: SkillCategory; label: string; supports_capabilities: boolean }[];
  resources: string[]; limits: SkillLimits; max_selected_skills: number;
  permissions: { can_create: boolean; can_validate: boolean; can_view: boolean };
}
export interface SkillPackageInput { category: SkillCategory; name: string; resources: Record<string, string> }


export interface RemediationInputSource {
  candidate_ids?: Record<string, string>;
  id: string; kind: "saved" | "collection"; label: string;
  run_id: string | null; origin_revision_id: string | null;
  observed_at: string | null; context: string | null;
  arguments: Record<string, string>; field_errors: Record<string, string>;
  issues: string[]; can_apply: boolean;
}
export interface RemediationInputGuide {
  review_requirements?: { preconditions: string[]; required_previous_state: string[] };
  id: string; step_id: string; collector: string;
  target: { context: string; namespace: string; deployment: string; container: string };
  fields: Record<string, { label: string; path: string[]; maximum: number }>;
  rollback_ref: string; verification_ref: string;
  saved_sources: RemediationInputSource[]; selected_source: RemediationInputSource | null;
}
export interface RemediationInputCollection {
  collection_id: string; step_id: string; status: string;
  source: RemediationInputSource | null; error: string | null;
}


export interface RemediationLabVerificationCriteria {
  min_successful_requests: number; max_failure_percentage: number; max_sample_age_seconds: number; window_seconds: number;
}
export interface RemediationVerificationGuide {
  step_id: string; collector_ref: string; check_index: number; title: string; notice: string;
  defaults: RemediationLabVerificationCriteria;
  predicate: { all: RemediationVerificationPredicate[] }; contract: Record<string, unknown>;
}

export type EvidenceTypeOrigin = "all" | "mine" | "builtin";
export type EvidenceFormat = "pdf" | "json" | "jsonl" | "csv" | "txt" | "log" | "pos" | "docx" | "parquet" | "yaml" | "xml" | "ini";
export interface EvidencePosition { name: string; start: number; end: number }
export interface EvidenceTypeDefinition {
  name: string;
  file_format: EvidenceFormat;
  description: string;
  interpretation: string;
  rca_instructions: string;
  positions: EvidencePosition[];
}
export interface EvidencePreviewOptions {
  file_format: EvidenceFormat;
  positions: EvidencePosition[];
  builtin_id?: string;
  record_path?: string;
}
export interface EvidencePreviewRecord {
  record_number: number;
  record_kind: string;
  location: Record<string, unknown>;
  fields: Record<string, unknown>;
  excerpt?: string;
}
export interface EvidenceParsingResult {
  total_records: number;
  page_count: number;
  table_count: number;
  warning_count: number;
  records: EvidencePreviewRecord[];
  warnings: EvidencePreviewRecord[];
  response_limited: boolean;
}
export interface EvidenceTypeRevision {
  id: string;
  number: number;
  base_revision_id: string | null;
  content_sha256: string;
  created_by: string;
  created_at: string | null;
}
export interface EvidenceTypeSummary {
  extensions: string[];
  id: string;
  name: string;
  userid: string;
  builtin: boolean;
  head_revision_id: string;
  file_format: EvidenceFormat;
  description: string;
  created_at: string | null;
  updated_at: string | null;
  deleted_at: string | null;
  cloned_from_type_id: string | null;
  cloned_from_revision_id: string | null;
  permissions: { can_edit: boolean; can_clone: boolean; can_delete: boolean };
  revision: EvidenceTypeRevision;
}
export interface EvidenceTypeDetail extends EvidenceTypeSummary {
  revision: EvidenceTypeRevision & { definition: EvidenceTypeDefinition };
  revisions: EvidenceTypeRevision[];
  revision_count: number;
  events: {
    id: string; revision_id: string; action: string; actor_userid: string;
    created_at: string; details: Record<string, unknown>;
  }[];
  event_count: number;
}
export interface EvidenceTypeListing {
  items: EvidenceTypeSummary[];
  total: number;
  offset: number;
  limit: number;
}
