"""Explicit immutable Skill selections shared by authenticated APIs."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

SkillId = Annotated[str, StringConstraints(max_length=128, pattern=(
    r"^(?:[0-9a-f]{32}|builtin:(?:investigation|raw_log_correlation|remediation):"
    r"[a-z0-9]+(?:-[a-z0-9]+)*)$"))]
RevisionId = Annotated[str, StringConstraints(pattern=r"^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$")]


class SkillSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    skill_id: SkillId
    revision_id: RevisionId
