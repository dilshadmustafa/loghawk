"""SQLAlchemy Core metadata for Console-local and Web UI persistence."""

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    false,
    true,
)


CONSOLE_METADATA = MetaData()
SERVER_METADATA = MetaData()


def _task_tables(metadata: MetaData) -> dict[str, Table]:
    tasks = Table(
        "tasks", metadata,
        Column("id", String, primary_key=True),
        Column("name", String, nullable=False, unique=True),
        Column("description", Text, nullable=False, server_default=""),
        Column("userid", String, nullable=True),
        Column("category", String, nullable=False, server_default="Uncategorized"),
        Column("task_kind", String, nullable=False, server_default="general"),
        Column("execution_policy", String, nullable=False, server_default="manual"),
        Column("artifact_type", String, nullable=False),
        Column("created_at", String, nullable=False),
        Column("updated_at", String, nullable=False),
    )
    messages = Table(
        "task_messages", metadata,
        Column("id", String, primary_key=True),
        Column("task_id", String, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        Column("userid", String, nullable=True),
        Column("role", String, nullable=False),
        Column("content", Text, nullable=False),
        Column("created_at", String, nullable=False),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_task_messages_role"),
    )
    Index("task_messages_task_created", messages.c.task_id, messages.c.created_at, messages.c.id)
    artifacts = Table(
        "task_artifacts", metadata,
        Column("id", String, primary_key=True),
        Column("task_id", String, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        Column("userid", String, nullable=True),
        Column("version", Integer, nullable=False),
        Column("content", Text, nullable=False),
        Column("arguments_schema_json", Text, nullable=True),
        Column("created_at", String, nullable=False),
        Column("deleted_at", String, nullable=True),
        Column("approved", Boolean, nullable=False, server_default=false()),
        Column("enabled", Boolean, nullable=False, server_default=false()),
        Column("approved_by", String, nullable=True),
        Column("approved_at", String, nullable=True),
        UniqueConstraint("task_id", "version", name="uq_task_artifacts_task_version"),
    )
    return {"tasks": tasks, "task_messages": messages, "task_artifacts": artifacts}


CONSOLE_TABLES = _task_tables(CONSOLE_METADATA)
SERVER_TABLES = _task_tables(SERVER_METADATA)

console_rag_documents = Table(
    "rag_documents", CONSOLE_METADATA,
    Column("source_key", String, primary_key=True),
    Column("userid", String, nullable=True),
    Column("kind", String, nullable=False),
    Column("display_name", String, nullable=False),
    Column("content_sha256", String(64), nullable=False),
    Column("chunks_indexed", Integer, nullable=False, server_default="0"),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
Index("console_rag_documents_display_name", console_rag_documents.c.display_name)
Index("console_rag_documents_content_sha256", console_rag_documents.c.content_sha256)

rag_ingestion_jobs = Table(
    "rag_ingestion_jobs", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, nullable=True),
    Column("kind", String, nullable=False),
    Column("status", String, nullable=False),
    Column("source", Text, nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("files_total", Integer, nullable=False, server_default="0"),
    Column("files_processed", Integer, nullable=False, server_default="0"),
    Column("chunks_indexed", Integer, nullable=False, server_default="0"),
    Column("error", Text),
    Column("warnings_json", Text, nullable=False, server_default="[]"),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("completed_at", String),
)
Index("rag_ingestion_jobs_created", rag_ingestion_jobs.c.created_at)

rag_documents = Table(
    "rag_documents", SERVER_METADATA,
    Column("source_key", String, primary_key=True),
    Column("userid", String, nullable=True),
    Column("kind", String, nullable=False),
    Column("display_name", String, nullable=False),
    Column("content_sha256", String(64), nullable=False),
    Column("chunks_indexed", Integer, nullable=False, server_default="0"),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
Index("rag_documents_display_name", rag_documents.c.display_name)
Index("rag_documents_content_sha256", rag_documents.c.content_sha256)

auth_users = Table(
    "auth_users", SERVER_METADATA,
    Column("userid", String, primary_key=True),
    Column("password_hash", String, nullable=False),
    Column("role", String, nullable=False, server_default="User"),
    Column("active", Boolean, nullable=False, server_default=true()),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
auth_sessions = Table(
    "auth_sessions", SERVER_METADATA,
    Column("token_hash", String(64), primary_key=True),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("client", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("expires_at", String, nullable=False),
    Column("revoked_at", String),
)
Index("auth_sessions_userid", auth_sessions.c.userid)
Index("ix_auth_sessions_created_at", auth_sessions.c.created_at)

builtin_task_registry = Table(
    "builtin_task_registry", SERVER_METADATA,
    Column("name", String, primary_key=True),
    Column("version", String, nullable=False),
    Column("task_kind", String, nullable=False, server_default="collector"),
    Column("artifact_type", String, nullable=False, server_default="python"),
    Column("display_name", String, nullable=False),
    Column("description", Text, nullable=False),
    Column("arguments_schema_json", Text, nullable=False),
    Column("approved", Boolean, nullable=False, server_default=true()),
    Column("enabled", Boolean, nullable=False, server_default=true()),
    Column("execution_policy", String, nullable=False, server_default="manual"),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
builtin_task_runs = Table(
    "builtin_task_runs", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("task_name", String, ForeignKey("builtin_task_registry.name"), nullable=False),
    Column("task_version", String, nullable=False),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("origin", String),
    Column("origin_userid", String),
    Column("origin_software", String),
    Column("status", String, nullable=False),
    Column("argument_keys_json", Text, nullable=False),
    Column("result_summary", Text),
    Column("error_type", String),
    Column("created_at", String, nullable=True),
    Column("started_at", String, nullable=False),
    Column("completed_at", String),
)
Index("builtin_task_runs_user_started", builtin_task_runs.c.userid, builtin_task_runs.c.started_at)
Index("builtin_task_runs_name_started", builtin_task_runs.c.task_name, builtin_task_runs.c.started_at)
Index("builtin_task_runs_created_at", builtin_task_runs.c.created_at)

llm_tool_requests = Table(
    "llm_tool_requests", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("origin_software", String, nullable=False, server_default="console"),
    Column("status", String, nullable=False),
    Column("state_json", Text, nullable=False),
    Column("expires_at", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("question_text", Text, nullable=True),
    Column("response_text", Text, nullable=True),
    Column("settings_json", Text, nullable=True),
)
Index("ix_rca_history_user_date", llm_tool_requests.c.userid, llm_tool_requests.c.created_at)
Index("ix_llm_tool_requests_created_at", llm_tool_requests.c.created_at)

llm_tool_calls = Table(
    "llm_tool_calls", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("request_id", String, ForeignKey("llm_tool_requests.id", ondelete="CASCADE"), nullable=False),
    Column("origin", String, nullable=False, server_default="AI"),
    Column("origin_userid", String, nullable=False),
    Column("tool_type", String, nullable=False, server_default="collector"),
    Column("collector_name", String, nullable=False),
    Column("collector_version", String, nullable=False),
    Column("artifact_id", String, nullable=True),
    Column("origin_software", String, nullable=False, server_default="console"),
    Column("status", String, nullable=False),
    Column("arguments_json", Text, nullable=False),
    Column("run_id", String, nullable=True),
    Column("result_text", Text, nullable=True),
    Column("created_at", String, nullable=True),
    Column("started_at", String, nullable=False),
    Column("completed_at", String, nullable=True),
)

Index("ix_llm_tool_calls_created_at", llm_tool_calls.c.created_at)

rca_llm_invocations = Table(
    "rca_llm_invocations", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("request_id", String, ForeignKey("llm_tool_requests.id", ondelete="CASCADE"), nullable=False),
    Column("explanation_attempt_id", String),
    Column("stage", String, nullable=False),
    Column("invocation_number", Integer, nullable=False),
    Column("configured_model", String),
    Column("returned_model", String),
    Column("provider", String),
    Column("settings_json", Text),
    Column("started_at", String, nullable=False),
    Column("completed_at", String),
    Column("duration_ms", Float),
    Column("status", String, nullable=False),
    Column("error_text", Text),
    Column("usage_json", Text),
    Column("created_at", String, nullable=True),
)
Index("ix_rca_invocation_request", rca_llm_invocations.c.request_id, rca_llm_invocations.c.started_at)
Index("ix_rca_llm_invocations_created_at", rca_llm_invocations.c.created_at)

rca_evidence_views = Table(
    "rca_evidence_views", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("request_id", String, ForeignKey("llm_tool_requests.id", ondelete="CASCADE"), nullable=False),
    Column("tool_call_id", String, ForeignKey("llm_tool_calls.id", ondelete="CASCADE")),
    Column("invocation_id", String, ForeignKey("rca_llm_invocations.id", ondelete="CASCADE")),
    Column("stage", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("saved_evidence_chars", Integer),
    Column("input_chars", Integer),
    Column("output_chars", Integer),
    Column("effective_limit_chars", Integer),
    Column("transformation_json", Text),
    Column("model_evidence_text", Text),
)
Index("ix_rca_evidence_request", rca_evidence_views.c.request_id)
Index("ix_rca_evidence_views_created_at", rca_evidence_views.c.created_at)


task_runs = Table(
    "task_runs", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("task_id", String, ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
    Column("artifact_id", String, nullable=False),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("status", String, nullable=False),
    Column("exit_code", Integer),
    Column("stdout", Text),
    Column("stderr", Text),
    Column("error_type", String),
    Column("created_at", String, nullable=True),
    Column("started_at", String, nullable=False),
    Column("completed_at", String),
)
Index("task_runs_user_started", task_runs.c.userid, task_runs.c.started_at)
Index("task_runs_task_started", task_runs.c.task_id, task_runs.c.started_at)
Index("ix_task_runs_created_at", task_runs.c.created_at)

console_llm_history = Table(
    "console_llm_history", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("role", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
Index("console_llm_history_user_created", console_llm_history.c.userid, console_llm_history.c.created_at)
Index("ix_console_llm_history_created_at", console_llm_history.c.created_at)

console_command_history = Table(
    "console_command_history", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, ForeignKey("auth_users.userid", ondelete="CASCADE"), nullable=False),
    Column("terminal_id", String, nullable=False),
    Column("command", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
Index("console_command_history_user_terminal_created", console_command_history.c.userid, console_command_history.c.terminal_id, console_command_history.c.created_at)
Index("ix_console_command_history_created_at", console_command_history.c.created_at)

cli_command_history = Table(
    "cli_command_history", CONSOLE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("userid", String, nullable=True),
    Column("terminal_id", String, nullable=False),
    Column("command", Text, nullable=False),
    Column("created_at", String, nullable=False, server_default="CURRENT_TIMESTAMP"),
)
Index("ix_cli_command_history_created_at", cli_command_history.c.created_at)

llm_conversation_history = Table(
    "llm_conversation_history", CONSOLE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("userid", String, nullable=True),
    Column("role", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", String, nullable=False, server_default="CURRENT_TIMESTAMP"),
)
Index("ix_llm_conversation_history_created_at", llm_conversation_history.c.created_at)

Table(
    "config_sets", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False, unique=True),
    Column("external_data_use", Boolean, nullable=False),
    Column("source_bucket", String),
    Column("source_batch", String),
    Column("train_sources_json", Text, nullable=False),
    Column("detect_sources_json", Text, nullable=False),
    Column("output_bucket", String, nullable=False),
    Column("output_batch", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
pipelines = Table(
    "pipelines", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False, unique=True),
    Column("config_set_id", String, ForeignKey("config_sets.id"), nullable=False),
    Column("run_mode", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    CheckConstraint("run_mode IN ('train', 'detect', 'train-detect')", name="ck_pipelines_run_mode"),
)
runs = Table(
    "pipeline_runs", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("pipeline_id", String, ForeignKey("pipelines.id"), nullable=False),
    Column("workflow_id", String, nullable=False, unique=True),
    Column("temporal_run_id", String),
    Column("status", String, nullable=False),
    Column("created_at", String, nullable=True),
    Column("started_at", String, nullable=False),
    Column("completed_at", String),
    Column("error", Text),
)
Index("pipeline_runs_pipeline_started", runs.c.pipeline_id, runs.c.started_at)
Index("ix_pipeline_runs_created_at", runs.c.created_at)
# Partial indexes are supported by SQLite and PostgreSQL and prevent duplicate active runs.
Index(
    "one_active_run_per_pipeline",
    runs.c.pipeline_id,
    unique=True,
    sqlite_where=runs.c.status == "RUNNING",
    postgresql_where=runs.c.status == "RUNNING",
)


# Remediation plans retain their own source snapshots; RCA retention cannot cascade into them.
remediation_plans = Table(
    "remediation_plans", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, nullable=False),
    Column("title", String, nullable=False),
    Column("investigation_id", String, nullable=False),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
remediation_plan_revisions = Table(
    "remediation_plan_revisions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("plan_id", String, ForeignKey("remediation_plans.id", ondelete="CASCADE"), nullable=False),
    Column("number", Integer, nullable=False),
    Column("base_revision_id", String),
    Column("submission_id", String, nullable=False, unique=True),
    Column("submission_hash", String, nullable=False),
    Column("status", String, nullable=False),
    Column("instructions", Text, nullable=False),
    Column("source_snapshot_json", Text, nullable=False),
    Column("settings_json", Text, nullable=False),
    Column("prompt_snapshot_json", Text, nullable=False),
    Column("catalog_json", Text, nullable=False),
    Column("planning_evidence_json", Text, nullable=False),
    Column("model_plan_json", Text),
    Column("plan_json", Text),
    Column("plan_sha256", String),
    Column("stop_reason", Text),
    Column("lease_token", String),
    Column("lease_expires_at", String),
    Column("heartbeat_at", String),
    Column("created_at", String, nullable=False),
    Column("started_at", String),
    Column("completed_at", String),
    UniqueConstraint("plan_id", "number", name="uq_remediation_revision_number"),
)
remediation_plan_events = Table(
    "remediation_plan_events", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("revision_id", String, ForeignKey("remediation_plan_revisions.id", ondelete="CASCADE"), nullable=False),
    Column("kind", String, nullable=False),
    Column("status", String, nullable=False),
    Column("title", String, nullable=False),
    Column("details_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
    Column("completed_at", String),
)
Index("remediation_plans_owner_updated", remediation_plans.c.userid, remediation_plans.c.updated_at)
Index("remediation_events_revision_created", remediation_plan_events.c.revision_id, remediation_plan_events.c.created_at)
Index(
    "one_active_revision_per_remediation", remediation_plan_revisions.c.plan_id, unique=True,
    sqlite_where=remediation_plan_revisions.c.status.in_(("QUEUED", "PLANNING")),
    postgresql_where=remediation_plan_revisions.c.status.in_(("QUEUED", "PLANNING")),
)


remediation_plan_approvals = Table(
    "remediation_plan_approvals", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("revision_id", String, ForeignKey("remediation_plan_revisions.id", ondelete="CASCADE"), nullable=False),
    Column("plan_sha256", String(64), nullable=False),
    Column("decision", String, nullable=False),
    Column("userid", String, nullable=False),
    Column("role", String, nullable=False),
    Column("comment", Text, nullable=False),
    Column("previous_decision_id", String),
    Column("submission_hash", String(64), nullable=False),
    Column("created_at", String, nullable=False),
    CheckConstraint("decision IN ('APPROVED','REVOKED')", name="ck_remediation_approval_decision"),
    UniqueConstraint("revision_id", "previous_decision_id", name="uq_remediation_approval_predecessor"),
)
Index("remediation_approvals_revision_created",
      remediation_plan_approvals.c.revision_id, remediation_plan_approvals.c.created_at)
Index(
    "one_initial_remediation_approval", remediation_plan_approvals.c.revision_id, unique=True,
    sqlite_where=remediation_plan_approvals.c.previous_decision_id.is_(None),
    postgresql_where=remediation_plan_approvals.c.previous_decision_id.is_(None),
)


# Direct execution retains exact reviewed revisions and append-only action receipts.
remediation_executions = Table(
    "remediation_executions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("plan_id", String, ForeignKey("remediation_plans.id"), nullable=False),
    Column("revision_id", String, ForeignKey("remediation_plan_revisions.id"), nullable=False),
    Column("approval_id", String, ForeignKey("remediation_plan_approvals.id"), nullable=False),
    Column("plan_sha256", String(64), nullable=False),
    Column("userid", String, nullable=False),
    Column("mode", String, nullable=False),
    Column("operation", String, nullable=False),
    Column("step_ids_json", Text, nullable=False),
    Column("snapshot_json", Text, nullable=False),
    Column("request_hash", String(64), nullable=False),
    Column("status", String, nullable=False),
    Column("stop_requested", Boolean, nullable=False, server_default=false()),
    Column("stop_reason", Text),
    Column("worker_token", String),
    Column("lease_expires_at", String),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("started_at", String),
    Column("completed_at", String),
    CheckConstraint("mode IN ('dry_run','execute')", name="ck_remediation_execution_mode"),
    CheckConstraint("operation IN ('execute','verify','rollback')", name="ck_remediation_execution_operation"),
    CheckConstraint("status IN ('QUEUED','RUNNING','COMPLETED','PREVIEW_COMPLETED','ROLLED_BACK',"
                    "'PAUSED','UNKNOWN','STOPPED','INTERRUPTED')", name="ck_remediation_execution_status"),
)
remediation_execution_steps = Table(
    "remediation_execution_steps", SERVER_METADATA,
    Column("revision_id", String, ForeignKey("remediation_plan_revisions.id"), primary_key=True),
    Column("step_id", String, primary_key=True),
    Column("mode", String, primary_key=True),
    Column("status", String, nullable=False),
    Column("receipt_json", Text),
    Column("updated_at", String, nullable=False),
    CheckConstraint("mode IN ('dry_run','execute')", name="ck_remediation_execution_step_mode"),
    CheckConstraint("status IN ('APPLYING','APPLIED','VERIFIED','VERIFICATION_FAILED','PREVIEW_COMPLETED',"
                    "'PREVIEW_FAILED','ROLLING_BACK','ROLLED_BACK','REJECTED','UNKNOWN')",
                    name="ck_remediation_execution_step_status"),
)
remediation_execution_actions = Table(
    "remediation_execution_actions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("execution_id", String, ForeignKey("remediation_executions.id"), nullable=False),
    Column("step_id", String, nullable=False),
    Column("kind", String, nullable=False),
    Column("check_index", Integer, nullable=False),
    Column("task_ref", String, nullable=False),
    Column("run_id", String, nullable=False, unique=True),
    Column("status", String, nullable=False),
    Column("arguments_json", Text, nullable=False),
    Column("binding_json", Text, nullable=False),
    Column("result_json", Text),
    Column("predicate_json", Text),
    Column("predicate_passed", Boolean),
    Column("timeout_seconds", Integer, nullable=False),
    Column("late_result", Boolean, nullable=False, server_default=false()),
    Column("created_at", String, nullable=False),
    Column("started_at", String),
    Column("completed_at", String),
    CheckConstraint("kind IN ('remediation','rollback','verification')", name="ck_remediation_execution_action_kind"),
    CheckConstraint("status IN ('CLAIMED','RUNNING','COMPLETED','FAILED','REJECTED','UNKNOWN')",
                    name="ck_remediation_execution_action_status"),
    CheckConstraint("timeout_seconds > 0 AND check_index >= 0", name="ck_remediation_execution_action_bounds"),
    UniqueConstraint("execution_id", "step_id", "kind", "check_index", name="uq_remediation_execution_action"),
)
Index("remediation_executions_owner_created", remediation_executions.c.userid, remediation_executions.c.created_at)
Index("remediation_executions_revision", remediation_executions.c.revision_id, remediation_executions.c.created_at)
Index("remediation_execution_actions_created",
      remediation_execution_actions.c.execution_id, remediation_execution_actions.c.created_at)
Index(
    "one_active_direct_execution_per_plan", remediation_executions.c.plan_id, unique=True,
    sqlite_where=remediation_executions.c.status.in_(("QUEUED", "RUNNING")),
    postgresql_where=remediation_executions.c.status.in_(("QUEUED", "RUNNING")),
)


def metadata_for_role(role: str) -> MetaData:
    if role == "console":
        return CONSOLE_METADATA
    if role == "server":
        return SERVER_METADATA
    raise ValueError(f"Unknown database role: {role}")


# Investigation facts, shared evidence and immutable request context.
rca_investigations = Table(
    "rca_investigations", SERVER_METADATA,
    Column("id", String, primary_key=True), Column("userid", String, nullable=False),
    Column("problem", Text, nullable=False), Column("reported_context_json", Text, nullable=False),
    Column("status", String, nullable=False), Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
)
rca_incidents = Table(
    "rca_incidents", SERVER_METADATA,
    Column("id", String, primary_key=True), Column("userid", String, nullable=False),
    Column("source_incident_id", String), Column("primary_details_json", Text, nullable=False),
    Column("created_at", String, nullable=False), Column("updated_at", String, nullable=False),
    Column("deleted_at", String), Column("deleted_by", String),
)
rca_evidence_sources = Table(
    "rca_evidence_sources", SERVER_METADATA,
    Column("id", String, primary_key=True), Column("userid", String, nullable=False),
    Column("name", String, nullable=False), Column("original_uri", Text),
    Column("snapshot_uri", Text), Column("sha256", String), Column("size_bytes", Integer),
    Column("evidence_type", String, nullable=False), Column("format", String, nullable=False),
    Column("status", String, nullable=False), Column("error", Text),
    Column("mapping_json", Text, nullable=False), Column("record_path", String),
    Column("record_count", Integer, nullable=False), Column("tool_call_id", String),
    Column("created_at", String, nullable=False), Column("updated_at", String, nullable=False),
    Column("evidence_type_revision_id", String), Column("evidence_type_name", String),
)
rca_evidence_records = Table(
    "rca_evidence_records", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("record_number", Integer, nullable=False), Column("source_line_number", Integer),
    Column("original_record_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
    Column("record_kind", String),
    Column("location_json", Text, nullable=False, server_default="{}"),
    UniqueConstraint("source_id", "record_number", name="uq_rca_source_record"),
)
rca_investigation_incidents = Table(
    "rca_investigation_incidents", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("investigation_id", String, ForeignKey("rca_investigations.id"), nullable=False),
    Column("incident_id", String, ForeignKey("rca_incidents.id"), nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("investigation_id", "incident_id", name="uq_rca_investigation_incident"),
)
rca_incident_sources = Table(
    "rca_incident_sources", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("incident_id", String, ForeignKey("rca_incidents.id"), nullable=False),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("incident_id", "source_id", name="uq_rca_incident_source"),
)
rca_investigation_sources = Table(
    "rca_investigation_sources", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("investigation_id", String, ForeignKey("rca_investigations.id"), nullable=False),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("investigation_id", "source_id", name="uq_rca_investigation_source"),
)
rca_incident_evidence = Table(
    "rca_incident_evidence", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("incident_id", String, ForeignKey("rca_incidents.id"), nullable=False),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("selection_json", Text, nullable=False), Column("created_at", String, nullable=False),
)
rca_investigation_evidence = Table(
    "rca_investigation_evidence", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("investigation_id", String, ForeignKey("rca_investigations.id"), nullable=False),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("selection_json", Text, nullable=False), Column("created_at", String, nullable=False),
)
rca_investigation_findings = Table(
    "rca_investigation_findings", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("investigation_id", String, ForeignKey("rca_investigations.id"), nullable=False),
    Column("userid", String, nullable=False), Column("origin", String, nullable=False),
    Column("content", Text, nullable=False), Column("request_id", String),
    Column("supersedes_id", String, ForeignKey("rca_investigation_findings.id")),
    Column("created_at", String, nullable=False),
)
rca_finding_evidence = Table(
    "rca_finding_evidence", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("finding_id", String, ForeignKey("rca_investigation_findings.id"), nullable=False),
    Column("source_id", String, ForeignKey("rca_evidence_sources.id"), nullable=False),
    Column("relationship", String, nullable=False), Column("selection_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
rca_investigation_requests = Table(
    "rca_investigation_requests", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("investigation_id", String, ForeignKey("rca_investigations.id"), nullable=False),
    Column("request_id", String, nullable=False, unique=True),
    Column("snapshot_json", Text, nullable=False), Column("created_at", String, nullable=False),
)
for _table in (rca_investigations, rca_incidents, rca_evidence_sources,
               rca_evidence_records, rca_investigation_incidents, rca_incident_sources,
               rca_investigation_sources, rca_incident_evidence, rca_investigation_evidence,
               rca_investigation_findings, rca_finding_evidence,
               rca_investigation_requests):
    Index(_table.name + "_created_at", _table.c.created_at)
Index("rca_sources_owner_hash", rca_evidence_sources.c.userid, rca_evidence_sources.c.sha256)
Index("rca_records_source", rca_evidence_records.c.source_id)
Index("rca_investigation_requests_parent", rca_investigation_requests.c.investigation_id)


# Prompt authoring is server-owned; saved revisions survive soft deletion.
prompt_sets = Table(
    "prompt_sets", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False),
    Column("name_key", String, nullable=False, unique=True),
    Column("description", Text, nullable=False),
    Column("userid", String, nullable=False),
    # No circular FK: the revision is inserted in the same transaction.
    Column("head_revision_id", String),
    Column("cloned_from_set_id", String),
    Column("cloned_from_revision_id", String),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("deleted_at", String),
)
prompt_set_revisions = Table(
    "prompt_set_revisions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("prompt_set_id", String, ForeignKey("prompt_sets.id"), nullable=False),
    Column("number", Integer, nullable=False),
    Column("base_revision_id", String),
    Column("status", String, nullable=False),
    Column("prompts_json", Text, nullable=False),
    Column("validation_json", Text, nullable=False),
    Column("content_sha256", String, nullable=False),
    Column("created_by", String, nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("prompt_set_id", "number", name="uq_prompt_set_revision_number"),
)
prompt_set_events = Table(
    "prompt_set_events", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("prompt_set_id", String, ForeignKey("prompt_sets.id"), nullable=False),
    Column("revision_id", String, ForeignKey("prompt_set_revisions.id")),
    Column("actor_userid", String, nullable=False),
    Column("action", String, nullable=False),
    Column("details_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
Index("prompt_sets_owner_updated", prompt_sets.c.userid, prompt_sets.c.updated_at)
Index("prompt_set_revisions_status", prompt_set_revisions.c.prompt_set_id,
      prompt_set_revisions.c.status, prompt_set_revisions.c.number)
Index("prompt_set_events_created", prompt_set_events.c.prompt_set_id, prompt_set_events.c.created_at)


# Skill authoring is server-owned; revisions and clone baselines survive deletion.
skills = Table(
    "skills", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("category", String, nullable=False),
    Column("name", String, nullable=False),
    Column("userid", String, nullable=False),
    # No circular FK: the revision is inserted in the same transaction.
    Column("head_revision_id", String),
    Column("cloned_from_skill_id", String),
    Column("cloned_from_revision_id", String),
    Column("clone_source_json", Text),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("deleted_at", String),
    UniqueConstraint("userid", "category", "name", name="uq_skill_owner_category_name"),
)
skill_revisions = Table(
    "skill_revisions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("skill_id", String, ForeignKey("skills.id"), nullable=False),
    Column("number", Integer, nullable=False),
    Column("base_revision_id", String),
    Column("status", String, nullable=False),
    Column("resources_json", Text, nullable=False),
    Column("validation_json", Text, nullable=False),
    Column("content_sha256", String, nullable=False),
    Column("created_by", String, nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("skill_id", "number", name="uq_skill_revision_number"),
)
skill_events = Table(
    "skill_events", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("skill_id", String, ForeignKey("skills.id"), nullable=False),
    Column("revision_id", String, ForeignKey("skill_revisions.id")),
    Column("actor_userid", String, nullable=False),
    Column("action", String, nullable=False),
    Column("details_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
Index("skills_owner_category_updated", skills.c.userid, skills.c.category, skills.c.updated_at)
Index("skill_revisions_status", skill_revisions.c.skill_id,
      skill_revisions.c.status, skill_revisions.c.number)
Index("skill_events_created", skill_events.c.skill_id, skill_events.c.created_at)


# Evidence type definitions are independent of uploaded evidence and its owner.
rca_evidence_types = Table(
    "rca_evidence_types", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("userid", String, nullable=False),
    Column("name", String, nullable=False),
    Column("name_key", String, nullable=False),
    Column("head_revision_id", String, nullable=False),
    Column("cloned_from_type_id", String),
    Column("cloned_from_revision_id", String),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("deleted_at", String),
)
Index(
    "uq_rca_evidence_type_active_name",
    rca_evidence_types.c.userid, rca_evidence_types.c.name_key,
    unique=True,
    sqlite_where=rca_evidence_types.c.deleted_at.is_(None),
    postgresql_where=rca_evidence_types.c.deleted_at.is_(None),
)

rca_evidence_type_revisions = Table(
    "rca_evidence_type_revisions", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("type_id", String, ForeignKey("rca_evidence_types.id"), nullable=False),
    Column("number", Integer, nullable=False),
    Column("base_revision_id", String),
    Column("definition_json", Text, nullable=False),
    Column("content_sha256", String, nullable=False),
    Column("created_by", String, nullable=False),
    Column("created_at", String, nullable=False),
    UniqueConstraint("type_id", "number", name="uq_rca_evidence_type_revision_number"),
)

rca_evidence_type_events = Table(
    "rca_evidence_type_events", SERVER_METADATA,
    Column("id", String, primary_key=True),
    Column("type_id", String, ForeignKey("rca_evidence_types.id"), nullable=False),
    Column("revision_id", String, ForeignKey("rca_evidence_type_revisions.id"), nullable=False),
    Column("actor_userid", String, nullable=False),
    Column("action", String, nullable=False),
    Column("details_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
)
Index("rca_evidence_type_events_created", rca_evidence_type_events.c.type_id,
      rca_evidence_type_events.c.created_at)
