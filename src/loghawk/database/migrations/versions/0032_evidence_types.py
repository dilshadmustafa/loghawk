"""Store evidence type definitions, immutable revisions and audit events."""
from alembic import context, op
from sqlalchemy import Column, ForeignKey, Index, Integer, MetaData, String, Table, Text, UniqueConstraint

revision = "0032_evidence_types"
down_revision = "0031_remediation_executions"
branch_labels = None
depends_on = None
SERVER_METADATA = MetaData()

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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        SERVER_METADATA.create_all(op.get_bind(), checkfirst=True)


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        raise RuntimeError("Evidence type revisions and audit history must be preserved.")
