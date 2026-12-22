"""Durable claims and audit receipts for direct remediation execution."""
from alembic import context, op
from sqlalchemy import (
    Boolean, CheckConstraint, Column, ForeignKey, Index, Integer,
    MetaData, String, Table, Text, UniqueConstraint, false,
)

revision = "0031_remediation_executions"
down_revision = "0030_remediation_plan_approvals"
branch_labels = None
depends_on = None
SERVER_METADATA = MetaData()

# Resolve references without recreating existing parent tables.
for name in ("remediation_plans", "remediation_plan_revisions", "remediation_plan_approvals"):
    Table(name, SERVER_METADATA, Column("id", String, primary_key=True))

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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        for table in (remediation_executions, remediation_execution_steps, remediation_execution_actions):
            table.create(op.get_bind(), checkfirst=True)


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        raise RuntimeError("Remediation execution audit records must be preserved; migration is forward-only.")
