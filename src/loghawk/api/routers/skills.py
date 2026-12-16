"""Authenticated skill authoring APIs."""
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from loghawk.api.routers.auth import require_authenticated_user
from loghawk.api.services import skill_store as store
from loghawk.skills.authoring import (
    build_skill_md, inspect_package, limits, validate_package,
)
from loghawk.skills.loader import MAX_REFERENCES, MAX_SELECTED_SKILLS

Category = Literal[
    "investigation", "raw_log_correlation", "remediation",
]
SkillName = Annotated[
    str,
    StringConstraints(
        min_length=1, max_length=64,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    ),
]
SkillId = Annotated[
    str,
    StringConstraints(
        max_length=128,
        pattern=(
            r"^(?:[0-9a-f]{32}|builtin:"
            r"(?:investigation|raw_log_correlation|remediation):"
            r"[a-z0-9]+(?:-[a-z0-9]+)*)$"
        ),
    ),
]
RevisionId = Annotated[
    str,
    StringConstraints(
        pattern=r"^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$",
    ),
]
CustomRevisionId = Annotated[
    str, StringConstraints(pattern=r"^[0-9a-f]{32}$"),
]


def require_skill_user(
    user: dict = Depends(require_authenticated_user),
) -> dict:
    if user.get("role") not in store.ROLES:
        raise HTTPException(403, "A supported LogHawk role is required.")
    return user


router = APIRouter(dependencies=[Depends(require_skill_user)])


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ValidateSkill(StrictBody):
    category: Category
    name: SkillName
    resources: dict[str, str] = Field(
        max_length=MAX_REFERENCES + 2,
    )


class BuildDocument(StrictBody):
    metadata: dict[str, str | dict[str, str]]
    instructions: str = ""


class CloneSkill(StrictBody):
    name: SkillName
    source_revision_id: RevisionId | None = None


class SaveRevision(StrictBody):
    base_revision_id: CustomRevisionId
    resources: dict[str, str] = Field(
        max_length=MAX_REFERENCES + 2,
    )


def call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except store.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except store.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/catalog")
def catalog(user: dict = Depends(require_skill_user)) -> dict:
    return {
        "categories": [
            {"id": "investigation", "label": "Investigation",
             "supports_capabilities": True},
            {"id": "raw_log_correlation",
             "label": "Raw-Log Correlation",
             "supports_capabilities": False},
            {"id": "remediation", "label": "Remediation",
             "supports_capabilities": False},
        ],
        "resources": [
            "SKILL.md", "references/*.md", "loghawk.yaml",
        ],
        "limits": limits(),
        "max_selected_skills": MAX_SELECTED_SKILLS,
        "permissions": {
            "can_create": True, "can_validate": True,
            "can_view": True,
        },
    }


@router.get("")
def listing(
    category: Category,
    q: str = Query("", max_length=200),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    origin: Literal["all", "mine", "builtin"] = "all",
    status: Literal["READY", "DRAFT"] | None = None,
    ready_only: bool = False,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(
        store.listing, user, category,
        query=q, offset=offset, limit=limit, origin=origin, status=status, ready_only=ready_only,
    )


@router.post("/build-document")
def build_document(
    body: BuildDocument,
    user: dict = Depends(require_skill_user),
) -> dict:
    return {
        "path": "SKILL.md",
        "text": call(build_skill_md, body.metadata, body.instructions),
    }


@router.post("/inspect")
def inspect(
    body: ValidateSkill,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(inspect_package, body.category, body.name, body.resources)


@router.post("/validate")
def validate(
    body: ValidateSkill,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(
        validate_package, body.category, body.name, body.resources,
    )


@router.post("", status_code=201)
def create(
    body: ValidateSkill,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(
        store.create, user, body.category, body.name, body.resources,
    )


@router.get("/{skill_id}")
def detail(
    skill_id: SkillId,
    revision_id: RevisionId | None = Query(None),
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(store.detail, skill_id, user, revision_id)


@router.post("/{skill_id}/clone", status_code=201)
def clone(
    skill_id: SkillId,
    body: CloneSkill,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(
        store.clone, skill_id, user,
        body.name, body.source_revision_id,
    )


@router.post("/{skill_id}/revisions", status_code=201)
def save_revision(
    skill_id: SkillId,
    body: SaveRevision,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(
        store.save_revision, skill_id, user,
        body.base_revision_id, body.resources,
    )


@router.delete("/{skill_id}")
def delete(
    skill_id: SkillId,
    user: dict = Depends(require_skill_user),
) -> dict:
    return call(store.soft_delete, skill_id, user)
