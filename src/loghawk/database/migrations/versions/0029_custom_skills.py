"""Add server-owned custom skills, immutable revisions and audit events."""
from alembic import context, op
from sqlalchemy import Column, ForeignKey, Index, Integer, MetaData, String, Table, Text, UniqueConstraint

revision = "0029_custom_skills"
down_revision = "0028_prompt_sets"
branch_labels = None
depends_on = None
METADATA = MetaData()

# Skill authoring is server-owned; revisions and clone baselines survive deletion.
skills = Table(
    "skills", METADATA,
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
    "skill_revisions", METADATA,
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
    "skill_events", METADATA,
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


def upgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        METADATA.create_all(op.get_bind())


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        raise RuntimeError("Custom skill revisions and audit history must be preserved; migration is forward-only.")
