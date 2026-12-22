"""Record approval decisions for exact saved remediation revisions."""
from alembic import context, op
from sqlalchemy import CheckConstraint, Column, ForeignKey, Index, MetaData, String, Table, Text, UniqueConstraint

revision = "0030_remediation_plan_approvals"
down_revision = "0029_custom_skills"
branch_labels = None
depends_on = None
SERVER_METADATA = MetaData()

# Resolve the foreign key without recreating the existing revisions table.
Table("remediation_plan_revisions", SERVER_METADATA, Column("id", String, primary_key=True))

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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        remediation_plan_approvals.create(op.get_bind(), checkfirst=True)


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        raise RuntimeError("Remediation approval audit records must be preserved; migration is forward-only.")
