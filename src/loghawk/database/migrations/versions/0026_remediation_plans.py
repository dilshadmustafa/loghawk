"""Persist remediation plans, immutable completed revisions and planning activity."""
from alembic import context, op
from sqlalchemy import Column, ForeignKey, Index, Integer, MetaData, String, Table, Text, UniqueConstraint

revision = "0026_remediation_plans"
down_revision = "0025_investigation_loop_tool_types"
branch_labels = None
depends_on = None
SERVER_METADATA = MetaData()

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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        SERVER_METADATA.create_all(op.get_bind())

def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        SERVER_METADATA.drop_all(op.get_bind())
