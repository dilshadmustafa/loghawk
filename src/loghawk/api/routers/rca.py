"""Authenticated Web UI RCA chat using the shared collector assistant."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, StrictBool
from loghawk.api.routers.auth import require_webui_user
from loghawk.skills import list_skills
from loghawk.api.skill_schemas import SkillSelection
from loghawk.skills.loader import MAX_SELECTED_SKILLS
from loghawk.api.services import assistant_chat_service, collector_tool_service, collector_tool_store, rca_profiles

router = APIRouter(dependencies=[Depends(require_webui_user)])

class ChatRequest(BaseModel):
    messages: list[dict[str, str]] = Field(min_length=1)
    skill_names: list[str] = Field(default_factory=list, max_length=MAX_SELECTED_SKILLS)
    rawlog_correlation_skill_names: list[str] = Field(default_factory=list, max_length=MAX_SELECTED_SKILLS)
    skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)
    rawlog_correlation_skill_selections: list[SkillSelection] | None = Field(default=None, max_length=MAX_SELECTED_SKILLS)
    prompt_set_id: str | None = Field(default=None, pattern=r"^(?:promptsetbuiltin|PromptSetBuiltin|[0-9a-f]{32})$")
    prompt_set_revision_id: str | None = Field(default=None, pattern=r"^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$")
    prompt_set_source_request_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    review_arguments: StrictBool = False
    redact_evidence: StrictBool = True
    investigation_id: str | None = Field(default=None, max_length=64)
    mode: Literal["quality", "balanced", "performance"] = rca_profiles.DEFAULT_MODE
    model: str | None = Field(default=None, min_length=1, max_length=200)
    reasoning_model: str | None = Field(default=None, min_length=1, max_length=200)
    rawlog_correlation_model: str | None = Field(default=None, min_length=1, max_length=200)
    request_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")

class Confirmation(BaseModel):
    confirmation_id: str = Field(min_length=1, max_length=64)
    approved: StrictBool
    arguments: dict[str, object] | None = None

class ExplanationRequest(BaseModel):
    reasoning_model: str | None = Field(default=None, min_length=1, max_length=200)

@router.post("/chat")
def chat(body: ChatRequest, user: dict = Depends(require_webui_user)) -> dict:
    try:
        return assistant_chat_service.chat(
            body.messages, user["userid"], origin_software="web", skill_names=body.skill_names,
            rawlog_correlation_skill_names=body.rawlog_correlation_skill_names,
            skill_selections=[item.model_dump() for item in body.skill_selections] if body.skill_selections is not None else None,
            rawlog_correlation_skill_selections=[item.model_dump() for item in body.rawlog_correlation_skill_selections] if body.rawlog_correlation_skill_selections is not None else None,
            prompt_set_id=body.prompt_set_id, prompt_set_revision_id=body.prompt_set_revision_id,
            prompt_set_source_request_id=body.prompt_set_source_request_id,
            review_arguments=body.review_arguments, redact_evidence=body.redact_evidence,
            investigation_id=body.investigation_id, mode=body.mode, model=body.model,
            reasoning_model=body.reasoning_model,
            rawlog_correlation_model=body.rawlog_correlation_model, request_id=body.request_id,
        )
    except collector_tool_store.ExistingRequest as exc:
        # A duplicate follows the original request through the progress endpoint.
        return {"request_id": exc.request_id, "status": "PROCESSING", "response": "",
                "duplicate": True}
    except collector_tool_store.RequestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc),
                            headers={"X-LogHawk-Execution": "not-started"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@router.get("/skills")
def skills(category: Literal["investigation", "raw_log_correlation"] = "investigation") -> dict:
    return {"skills": list_skills(category=category)}


@router.get("/profiles")
def profiles() -> dict:
    return rca_profiles.available_profiles()


@router.get("/chat/{request_id}/progress")
def chat_progress(request_id: str, user: dict = Depends(require_webui_user)) -> dict:
    result = collector_tool_store.progress_detail(request_id, user["userid"], origin_software="web")
    if result is None:
        raise HTTPException(status_code=404, detail="RCA request not found.")
    return result


@router.post("/chat/{request_id}/stop")
def stop_rca(request_id: str, user: dict = Depends(require_webui_user)) -> dict:
    try:
        collector_tool_store.request_stop(request_id, user["userid"], origin_software="web")
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    progress = collector_tool_store.progress_detail(request_id, user["userid"], origin_software="web")
    if progress is None:
        raise HTTPException(status_code=404, detail="RCA request not found.")
    return progress.get("answer") or {"request_id": request_id, "status": progress["status"], "response": ""}


@router.post("/chat/{request_id}/confirm")
def confirm(request_id: str, body: Confirmation, user: dict = Depends(require_webui_user)) -> dict:
    try:
        return collector_tool_service.resume(request_id, user["userid"], body.confirmation_id,
                                             body.approved, origin_software="web", arguments=body.arguments)
    except collector_tool_service.ArgumentReviewError as exc:
        raise HTTPException(status_code=422, detail=str(exc),
                            headers={"X-LogHawk-Execution": "not-started"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/chat/{request_id}/explanation/retry")
def retry_explanation(
    request_id: str, body: ExplanationRequest | None = None,
    user: dict = Depends(require_webui_user),
) -> dict:
    try:
        reasoning_model = (
            rca_profiles.resolve_reasoning_model(body.reasoning_model)
            if body and body.reasoning_model is not None else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return collector_tool_service.retry_explanation(
            request_id, user["userid"], origin_software="web",
            reasoning_model=reasoning_model,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/chat/{request_id}/explanation/regenerate")
def regenerate_explanation(
    request_id: str, body: ExplanationRequest | None = None,
    user: dict = Depends(require_webui_user),
) -> dict:
    try:
        reasoning_model = (
            rca_profiles.resolve_reasoning_model(body.reasoning_model)
            if body and body.reasoning_model is not None else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return collector_tool_service.retry_explanation(
            request_id, user["userid"], origin_software="web",
            regenerate=True, reasoning_model=reasoning_model,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/chat/{request_id}/explanation/review")
def review_explanation(request_id: str, body: ExplanationRequest | None = None,
                       user: dict = Depends(require_webui_user)) -> dict:
    try:
        model = rca_profiles.resolve_reasoning_model(body.reasoning_model if body else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return collector_tool_service.review_explanation(request_id, user["userid"],
            origin_software="web", reasoning_model=model)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/history")
def history(user: dict = Depends(require_webui_user), search: str = Query("", max_length=300),
            userid: str = Query("", max_length=200), origin: str = Query("", max_length=20),
            collector: str = Query("", max_length=200), status: str = Query("", max_length=40),
            date_from: str = Query("", max_length=40), date_to: str = Query("", max_length=40),
            limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0)):
    from datetime import datetime, UTC
    from loghawk.api.services import collector_tool_store
    def utc_value(value):
        if not value:
            return ""
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("Timezone required")
            return parsed.astimezone(UTC).isoformat()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Date filters must include a timezone.") from exc
    return collector_tool_store.history_list(user, search=search, userid=userid, origin=origin,
        collector=collector, status=status, date_from=utc_value(date_from), date_to=utc_value(date_to),
        limit=limit, offset=offset)


@router.get("/history/{request_id}")
def history_detail(request_id: str, user: dict = Depends(require_webui_user)):
    from loghawk.api.services import collector_tool_store
    detail = collector_tool_store.history_detail(request_id, user)
    if detail is None:
        raise HTTPException(status_code=404, detail="RCA request not found.")
    return detail
