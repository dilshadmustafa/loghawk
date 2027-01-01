"""Preserve imported type revisions and parser locations on the server."""
from alembic import context, op
import sqlalchemy as sa

revision = "0035_evidence_import_metadata"
down_revision = "0034_restore_check_constraints"
branch_labels = None
depends_on = None


def upgrade():
    if context.config.attributes.get("database_role", "server") != "server":
        return
    op.add_column("rca_evidence_sources", sa.Column("evidence_type_revision_id", sa.String()))
    op.add_column("rca_evidence_sources", sa.Column("evidence_type_name", sa.String()))
    op.add_column("rca_evidence_records", sa.Column("record_kind", sa.String()))
    op.add_column("rca_evidence_records", sa.Column(
        "location_json", sa.Text(), nullable=False, server_default="{}",
    ))


def downgrade():
    if context.config.attributes.get("database_role", "server") != "server":
        return
    op.drop_column("rca_evidence_records", "location_json")
    op.drop_column("rca_evidence_records", "record_kind")
    op.drop_column("rca_evidence_sources", "evidence_type_name")
    op.drop_column("rca_evidence_sources", "evidence_type_revision_id")
