"""Add server-side custom prompt sets, immutable revisions and audit events."""
from alembic import context, op
from sqlalchemy import Column, ForeignKey, Index, Integer, MetaData, String, Table, Text, UniqueConstraint

revision = "0028_prompt_sets"
down_revision = "0027_disable_metric_discovery"
branch_labels = None
depends_on = None
METADATA = MetaData()

prompt_sets = Table(
    "prompt_sets", METADATA,
    Column("id", String, primary_key=True),
    Column("name", String, nullable=False),
    Column("name_key", String, nullable=False, unique=True),
    Column("description", Text, nullable=False),
    Column("userid", String, nullable=False),
    Column("head_revision_id", String),
    Column("cloned_from_set_id", String),
    Column("cloned_from_revision_id", String),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("deleted_at", String),
)
prompt_set_revisions = Table(
    "prompt_set_revisions", METADATA,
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
    "prompt_set_events", METADATA,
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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        METADATA.create_all(op.get_bind())


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        METADATA.drop_all(op.get_bind())
