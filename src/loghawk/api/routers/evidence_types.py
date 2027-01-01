"""Authenticated APIs for authoring RCA evidence types."""
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from loghawk.api.routers.auth import require_authenticated_user
from loghawk.api.services import evidence_preview, evidence_type_store as store
from loghawk.api.services.evidence_type_definition import EvidenceTypeDefinition


TypeId = Annotated[
    str, StringConstraints(pattern=(
        r"^(?:[0-9a-f]{32}|stage-a|stage-b|stage-c|raw-logs|other|"
        r"source-code|config-json|config-yaml|config-xml|config-ini|plain-text|document-pdf|document-docx)$"
    )),
]
RevisionId = Annotated[
    str, StringConstraints(pattern=r"^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$"),
]


class SaveRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    base_revision_id: RevisionId
    definition: EvidenceTypeDefinition


class CloneEvidenceType(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=120)
    source_revision_id: RevisionId | None = None


def require_evidence_type_user(user: dict = Depends(require_authenticated_user)) -> dict:
    if user.get("role") not in store.ROLES:
        raise HTTPException(403, "A supported LogHawk role is required.")
    return user


Actor = Annotated[dict, Depends(require_evidence_type_user)]
router = APIRouter()


def _call(function, *args, **kwargs):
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


@router.get("")
def list_evidence_types(
    user: Actor,
    query: str = Query("", max_length=200),
    origin: Literal["all", "mine", "builtin"] = "all",
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
) -> dict:
    return _call(store.listing, user, query=query, origin=origin, offset=offset, limit=limit)


@router.post("/validate")
def validate_evidence_type(definition: EvidenceTypeDefinition, user: Actor) -> dict:
    return {"valid": True, **_call(store.validate, definition)}


@router.post("/preview")
async def preview_evidence_type(request: Request, user: Actor) -> Response:
    # Authenticate before reading the sample. Closing the form releases temporary uploads.
    async with request.form(max_files=1, max_fields=1) as form:
        sample, options = form.get("file"), form.get("options")
        if not isinstance(sample, UploadFile) or not isinstance(options, str):
            raise HTTPException(422, "Choose one sample file and supply its parsing settings.")
        data = await run_in_threadpool(
            _call, evidence_preview.preview, sample.file, sample.filename or "", options,
        )
    return Response(data, media_type="application/json", headers={"Cache-Control": "no-store"})


@router.post("", status_code=201)
def create_evidence_type(definition: EvidenceTypeDefinition, user: Actor) -> dict:
    return _call(store.create, user, definition)


@router.get("/{type_id}")
def get_evidence_type(type_id: TypeId, user: Actor, revision_id: RevisionId | None = None) -> dict:
    return _call(store.detail, type_id, user, revision_id)


@router.post("/{type_id}/revisions", status_code=201)
def save_evidence_type_revision(type_id: TypeId, body: SaveRevision, user: Actor) -> dict:
    return _call(store.save_revision, type_id, user, body.base_revision_id, body.definition)


@router.post("/{type_id}/clone", status_code=201)
def clone_evidence_type(type_id: TypeId, body: CloneEvidenceType, user: Actor) -> dict:
    return _call(store.clone, type_id, user, body.name, body.source_revision_id)


@router.delete("/{type_id}")
def delete_evidence_type(type_id: TypeId, user: Actor, base_revision_id: RevisionId | None = None) -> dict:
    return _call(store.soft_delete, type_id, user, base_revision_id)
