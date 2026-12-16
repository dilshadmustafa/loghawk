"""Authenticated APIs for saved remediation plans and planning revisions."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from loghawk.api.routers.auth import require_authenticated_user
from loghawk.api.services import remediation_context as context
from loghawk.api.services import remediation_service as service
from loghawk.api.services import remediation_store as store
from loghawk.skills.loader import MAX_SELECTED_SKILLS
from loghawk.api.skill_schemas import SkillSelection


router = APIRouter()
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
StatusFilter = Literal["", "QUEUED", "PLANNING", "READY_FOR_REVIEW", "NEEDS_INPUT", "FAILED", "INTERRUPTED"]


class CreatePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier
    investigation_id: Identifier
    source_request_id: Identifier
    explanation_attempt_id: Identifier | None = None
    title: str = Field(default="", max_length=300)
    instructions: str = Field(default="", max_length=12000)
    model: ModelName | None = None
    redact_evidence: bool = True
    skill_names: list[ModelName] = Field(default_factory=list, max_length=MAX_SELECTED_SKILLS)
    skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)


class RevisePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier
    base_revision_id: Identifier
    instructions: str = Field(default="", max_length=12000)
    model: ModelName | None = None
    edited_plan: dict[str, Any] | None = None
    skill_names: list[ModelName] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)
    skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)


def call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except store.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _accepted(result, background_tasks, user):
    detail = call(store.detail, result["plan_id"], user, result["revision_id"])
    if result["created"] and detail["revision"]["status"] == "QUEUED":
        background_tasks.add_task(service.run_revision, result["revision_id"])
    return detail


@router.get("/profiles")
def profiles(user=Depends(require_authenticated_user)):
    return call(service.profiles)


@router.get("/sources")
def sources(
    investigation_id: Identifier,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    user=Depends(require_authenticated_user),
):
    return call(context.list_sources, investigation_id, user, limit=limit, offset=offset)


@router.get("")
def listing(
    q: str = Query("", max_length=200),
    status: StatusFilter = "",
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    user=Depends(require_authenticated_user),
):
    return call(store.listing, user, query=q, status=status, offset=offset, limit=limit)


@router.post("", status_code=202)
def create(body: CreatePlan, background_tasks: BackgroundTasks, user=Depends(require_authenticated_user)):
    result = call(service.create, body.model_dump(), user)
    return _accepted(result, background_tasks, user)


@router.get("/{plan_id}")
def detail(plan_id: Identifier, revision_id: Identifier | None = None, user=Depends(require_authenticated_user)):
    return call(store.detail, plan_id, user, revision_id)


@router.get("/{plan_id}/progress")
def progress(plan_id: Identifier, revision_id: Identifier | None = None, user=Depends(require_authenticated_user)):
    return call(store.detail, plan_id, user, revision_id, progress=True)


@router.post("/{plan_id}/revisions", status_code=202)
def revise(plan_id: Identifier, body: RevisePlan, background_tasks: BackgroundTasks, user=Depends(require_authenticated_user)):
    result = call(service.revise, plan_id, body.model_dump(), user)
    return _accepted(result, background_tasks, user)
