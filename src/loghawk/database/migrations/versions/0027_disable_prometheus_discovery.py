"""Disable built-in Prometheus metric discovery on existing installations."""

from datetime import UTC, datetime

from alembic import context, op
import sqlalchemy as sa

revision = "0027_disable_metric_discovery"
down_revision = "0026_remediation_plans"
branch_labels = None
depends_on = None


def upgrade():
    if context.config.attributes.get("database_role", "server") != "server":
        return

    registry = sa.table(
        "builtin_task_registry",
        sa.column("name", sa.String()),
        sa.column("task_kind", sa.String()),
        sa.column("artifact_type", sa.String()),
        sa.column("enabled", sa.Boolean()),
        sa.column("updated_at", sa.String()),
    )
    op.get_bind().execute(
        registry.update()
        .where(
            registry.c.name == "prometheus-discover",
            registry.c.task_kind == "collector",
            registry.c.artifact_type == "python",
            registry.c.enabled == sa.true(),
        )
        .values(
            enabled=False,
            updated_at=datetime.now(UTC).isoformat(),
        )
    )


def downgrade():
    # Do not automatically enable a collector whose prior state is unknown.
    pass
