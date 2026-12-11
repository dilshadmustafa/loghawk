"""Authenticated prompt-set authoring APIs; no prompt or model execution here."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from loghawk.api.routers.auth import require_authenticated_user
from loghawk.api.services import prompt_set_store as store
from loghawk.prompts import catalog

router = APIRouter(dependencies=[Depends(require_authenticated_user)])
SetId = Annotated[str, StringConstraints(pattern=r"^(?:promptsetbuiltin|PromptSetBuiltin|[0-9a-f]{32})$")]
RevisionId = Annotated[str, StringConstraints(pattern=r"^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$")]
CustomRevisionId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class CreatePromptSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=2000)
    source_set_id: SetId = catalog.BUILTIN_ID
    source_revision_id: RevisionId | None = None


class ClonePromptSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=2000)
    source_revision_id: RevisionId | None = None


class ValidatePrompts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompts: dict[str, str]


class SaveRevision(ValidatePrompts):
    base_revision_id: CustomRevisionId
    description: str | None = Field(default=None, max_length=2000)


def require_prompt_author(user: dict = Depends(require_authenticated_user)) -> dict:
    if user.get("role") not in {"Administrator", "Power User"}:
        raise HTTPException(403, "Administrator or Power User role required.")
    return user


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
def prompt_catalog(user: dict = Depends(require_authenticated_user)) -> dict:
    return {"catalog": call(catalog.prompt_catalog), "limits": catalog.limits(),
            "permissions": {"can_create": user.get("role") in store.AUTHORS,
                            "can_validate": user.get("role") in store.AUTHORS,
                            "can_view": True}}


@router.get("")
def listing(q: str = Query("", max_length=200), offset: int = Query(0, ge=0),
            limit: int = Query(50, ge=1, le=100),
            user: dict = Depends(require_authenticated_user)) -> dict:
    return call(store.listing, user, query=q, offset=offset, limit=limit)


@router.post("/validate")
def validate_prompts(body: ValidatePrompts,
                     user: dict = Depends(require_prompt_author)) -> dict:
    # Preview only: this does not save a set or revision.
    return call(catalog.validate_collection, body.prompts)


@router.post("", status_code=201)
def create(body: CreatePromptSet, user: dict = Depends(require_prompt_author)) -> dict:
    return call(store.create, user, body.name, body.description,
                body.source_set_id, body.source_revision_id)


@router.get("/{set_id}")
def detail(set_id: SetId, revision_id: RevisionId | None = Query(None),
           user: dict = Depends(require_authenticated_user)) -> dict:
    return call(store.detail, set_id, user, revision_id)


@router.post("/{set_id}/clone", status_code=201)
def clone(set_id: SetId, body: ClonePromptSet,
          user: dict = Depends(require_prompt_author)) -> dict:
    return call(store.create, user, body.name, body.description, set_id, body.source_revision_id)


@router.post("/{set_id}/revisions", status_code=201)
def save_revision(set_id: SetId, body: SaveRevision,
                  user: dict = Depends(require_prompt_author)) -> dict:
    # The store enforces owner access, stale-base conflicts and built-in protection.
    return call(store.save_revision, set_id, user, body.base_revision_id,
                body.prompts, description=body.description)


@router.delete("/{set_id}")
def delete(set_id: SetId, user: dict = Depends(require_prompt_author)) -> dict:
    return call(store.soft_delete, set_id, user)
