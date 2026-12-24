"""Add creation-date indexes for evidence source memberships."""
from alembic import context, op
import sqlalchemy as sa

revision = "0033_schema_indexes"
down_revision = "0032_evidence_types"
branch_labels = None
depends_on = None

_INDEXES = (
    ("rca_incident_sources", "rca_incident_sources_created_at"),
    ("rca_investigation_sources", "rca_investigation_sources_created_at"),
)


def upgrade():
    if context.config.attributes.get("database_role", "server") != "server":
        return
    bind = op.get_bind()
    for table, name in _INDEXES:
        existing = next((index for index in sa.inspect(bind).get_indexes(table)
                         if index["name"] == name), None)
        if existing is None:
            op.create_index(name, table, ["created_at"])
        elif (existing["column_names"] != ["created_at"] or existing["unique"]
              or any(key.endswith("_where") for key in existing.get("dialect_options", {}))):
            raise RuntimeError(f"Existing index {name} has an unexpected definition.")


def downgrade():
    if context.config.attributes.get("database_role", "server") == "server":
        for table, name in reversed(_INDEXES):
            op.drop_index(name, table_name=table)
