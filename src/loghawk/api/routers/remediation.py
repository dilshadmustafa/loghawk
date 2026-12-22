"""Authenticated APIs for saved remediation plans and planning revisions."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from loghawk.api.routers.auth import require_authenticated_user
from loghawk.api.services import remediation_context as context
from loghawk.api.services import remediation_service as service
from loghawk.api.services import remediation_store as store
from loghawk.api.services.remediation_preparation import PreparationWrite, ArgumentQuery
from loghawk.api.services import remediation_execution as execution_service
from loghawk.api.services import remediation_execution_store as execution_store
from loghawk.api.services import remediation_input_collection as input_collection
from loghawk.skills.loader import MAX_SELECTED_SKILLS
from loghawk.api.skill_schemas import SkillSelection


router = APIRouter()
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
StatusFilter = Literal["", "QUEUED", "PLANNING", "READY_FOR_REVIEW", "NEEDS_INPUT", "FAILED", "INTERRUPTED", "CANCELLED"]
PlanHash = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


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
    include_rollback: bool = True
    include_verification: bool = True
    skill_names: list[ModelName] = Field(default_factory=list, max_length=MAX_SELECTED_SKILLS)
    skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)


class RevisePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier
    base_revision_id: Identifier
    instructions: str = Field(default="", max_length=12000)
    model: ModelName | None = None
    edited_plan: dict[str, Any] | None = None
    preparation: PreparationWrite | None = None
    skill_names: list[ModelName] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)
    skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)


class InspectPreparationTask(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_ref: Annotated[str, StringConstraints(min_length=1, max_length=240)]


class ApprovalWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier
    expected_plan_sha256: PlanHash
    expected_decision_id: Identifier | None = None
    comment: str = Field(default="", max_length=2000)


class InputCollectionWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier


class ExecutionWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    submission_id: Identifier
    approval_id: Identifier
    expected_plan_sha256: PlanHash
    operation: Literal["execute", "verify", "rollback"] = "execute"
    step_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")] | None = None
    preconditions_confirmed: bool
    precondition_note: str = Field(default="", max_length=2000)
    confirm_rollback: bool = False


def call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except store.DatabaseBusy as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "2"}) from exc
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


@router.post("/{plan_id}/revisions/{revision_id}/executions", status_code=202)
def execute(plan_id: Identifier, revision_id: Identifier, body: ExecutionWrite,
            background_tasks: BackgroundTasks, user=Depends(require_authenticated_user)):
    execution_id = call(execution_store.admit, plan_id, revision_id, user, body.model_dump())
    result = call(execution_store.detail, execution_id, user, progress=True)
    if result["status"] == "QUEUED":
        background_tasks.add_task(execution_service.run, execution_id)
    return result


@router.get("/executions")
def execution_history(
    q: str = Query("", max_length=200),
    status: str = Query("", max_length=30),
    mode: Literal["", "dry_run", "execute"] = "",
    operation: Literal["", "execute", "verify", "rollback"] = "",
    plan_id: Identifier | None = None,
    created_from: str | None = Query(None, max_length=50),
    created_to: str | None = Query(None, max_length=50),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    user=Depends(require_authenticated_user),
):
    return call(execution_store.list_history, user, query=q, status=status, mode=mode,
                operation=operation, plan_id=plan_id, created_from=created_from,
                created_to=created_to, offset=offset, limit=limit)


@router.get("/executions/{execution_id}")
def execution_detail(execution_id: Identifier, progress: bool = False,
                     offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100),
                     user=Depends(require_authenticated_user)):
    return call(execution_store.detail, execution_id, user,
                progress=progress, offset=offset, limit=limit)


@router.post("/executions/{execution_id}/stop")
def stop_execution(execution_id: Identifier, user=Depends(require_authenticated_user)):
    return call(execution_store.request_stop, execution_id, user)


@router.get("/{plan_id}")
def detail(plan_id: Identifier, revision_id: Identifier | None = None, user=Depends(require_authenticated_user)):
    return call(store.detail, plan_id, user, revision_id)


@router.get("/{plan_id}/executions")
def plan_executions(plan_id: Identifier, revision_id: Identifier | None = None,
                    offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100),
                    user=Depends(require_authenticated_user)):
    return call(execution_store.list_for_plan, plan_id, user,
                revision_id=revision_id, offset=offset, limit=limit)


@router.get("/{plan_id}/progress")
def progress(plan_id: Identifier, revision_id: Identifier | None = None, user=Depends(require_authenticated_user)):
    return call(store.detail, plan_id, user, revision_id, progress=True)


@router.post("/{plan_id}/revisions/{revision_id}/stop")
def stop(plan_id: Identifier, revision_id: Identifier, user=Depends(require_authenticated_user)):
    return call(store.request_stop, plan_id, revision_id, user)


@router.post("/{plan_id}/revisions", status_code=202)
def revise(plan_id: Identifier, body: RevisePlan, background_tasks: BackgroundTasks, user=Depends(require_authenticated_user)):
    result = call(service.revise, plan_id, body.model_dump(), user)
    return _accepted(result, background_tasks, user)


@router.post("/{plan_id}/revisions/{revision_id}/approve")
def approve(plan_id: Identifier, revision_id: Identifier, body: ApprovalWrite,
            user=Depends(require_authenticated_user)):
    call(store.record_approval, plan_id, revision_id, user,
         decision="APPROVED", **body.model_dump())
    return call(store.detail, plan_id, user, revision_id)


@router.post("/{plan_id}/revisions/{revision_id}/revoke-approval")
def revoke_approval(plan_id: Identifier, revision_id: Identifier, body: ApprovalWrite,
                    user=Depends(require_authenticated_user)):
    call(store.record_approval, plan_id, revision_id, user,
         decision="REVOKED", **body.model_dump())
    return call(store.detail, plan_id, user, revision_id)


@router.get("/{plan_id}/revisions/{revision_id}/preparation")
def preparation(plan_id: Identifier, revision_id: Identifier,
                user=Depends(require_authenticated_user)):
    return call(service.preparation_detail, plan_id, revision_id, user)


@router.get("/{plan_id}/revisions/{revision_id}/preparation/tasks")
def preparation_tasks(plan_id: Identifier, revision_id: Identifier,
                      kind: Literal["remediation", "rollback", "verification"],
                      q: str = Query("", max_length=300),
                      offset: int = Query(0, ge=0, le=10000),
                      user=Depends(require_authenticated_user)):
    return call(service.preparation_tasks, plan_id, revision_id, user, kind=kind, query=q, offset=offset)


@router.post("/{plan_id}/revisions/{revision_id}/preparation/argument-values")
def preparation_argument_values(plan_id: Identifier, revision_id: Identifier,
                                body: ArgumentQuery, user=Depends(require_authenticated_user)):
    return call(service.preparation_argument_values, plan_id, revision_id, user, body)


@router.post("/{plan_id}/revisions/{revision_id}/preparation/inspect-task")
def inspect_preparation_task(plan_id: Identifier, revision_id: Identifier,
                             body: InspectPreparationTask, user=Depends(require_authenticated_user)):
    return call(service.inspect_preparation_task, plan_id, revision_id, user, body.task_ref)


@router.post("/{plan_id}/revisions/{revision_id}/preparation/steps/{step_id}/collect")
def collect_inputs(plan_id: Identifier, revision_id: Identifier,
                   step_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")],
                   body: InputCollectionWrite, user=Depends(require_authenticated_user)):
    return call(input_collection.collect, plan_id, revision_id, step_id, body.submission_id, user)


@router.get("/{plan_id}/revisions/{revision_id}/preparation/collections/{collection_id}")
def collected_inputs(plan_id: Identifier, revision_id: Identifier, collection_id: Identifier,
                     user=Depends(require_authenticated_user)):
    return call(input_collection.read, plan_id, revision_id, collection_id, user)
